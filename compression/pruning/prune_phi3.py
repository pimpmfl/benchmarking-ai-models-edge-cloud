#!/usr/bin/env python3
"""Width pruning of Phi-3-mini-4k-instruct with OptiPFair.

Same settings as ``prune_llm.py`` (MLP_GLU, PPM, all layers, FP16 on the CPU). Phi-3 stores
gate_proj and up_proj as one fused ``gate_up_proj`` layer, which OptiPFair does not recognise, so the
script splits it before pruning, fuses it again afterwards and writes the new ``intermediate_size``
into the config.

Output: ``<output-root>/llm/microsoft__Phi-3-mini-4k-instruct_p{10,20,30}``
"""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from common import apply_compatibility_shields, base_parser, count_params, output_dir  # noqa: E402

PRUNING_TYPE = "MLP_GLU"
NEURON_SELECTION_METHOD = "PPM"
DTYPE = torch.float16


def clear_tied_metadata(model):
    """Clear the internal tied-weight tracking, which otherwise breaks saving after the surgery."""
    model._tied_weights_keys = []
    for module in model.modules():
        if hasattr(module, "_tied_weights_keys"):
            module._tied_weights_keys = []


def unfuse_phi3_layers(model):
    print("Splitting the fused Phi-3 gate_up_proj layers...")
    for layer in model.model.layers:
        mlp = layer.mlp
        fused_weight = mlp.gate_up_proj.weight.data
        intermediate_size = fused_weight.shape[0] // 2
        hidden_size = fused_weight.shape[1]

        mlp.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False).to(fused_weight.dtype)
        mlp.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False).to(fused_weight.dtype)

        mlp.gate_proj.weight.data = fused_weight[:intermediate_size, :]
        mlp.up_proj.weight.data = fused_weight[intermediate_size:, :]
        del mlp.gate_up_proj


def refuse_phi3_layers(model):
    print("Fusing the pruned layers back into gate_up_proj...")
    for layer in model.model.layers:
        mlp = layer.mlp
        gate_w = mlp.gate_proj.weight.data
        up_w = mlp.up_proj.weight.data
        new_intermediate = gate_w.shape[0]
        hidden_size = gate_w.shape[1]

        mlp.gate_up_proj = nn.Linear(hidden_size, 2 * new_intermediate, bias=False).to(gate_w.dtype)
        mlp.gate_up_proj.weight.data = torch.cat([gate_w, up_w], dim=0)
        del mlp.gate_proj
        del mlp.up_proj


def load_model_and_tokenizer(model_name: str):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    token = os.getenv("HF_TOKEN")
    config = AutoConfig.from_pretrained(model_name, token=token, trust_remote_code=True)

    # normalise the rope_scaling entry of the remote-code config
    if hasattr(config, "rope_scaling") and config.rope_scaling is not None:
        if isinstance(config.rope_scaling, dict):
            if "rope_type" in config.rope_scaling and "type" not in config.rope_scaling:
                config.rope_scaling["type"] = config.rope_scaling["rope_type"]
            if config.rope_scaling.get("type") == "default":
                config.rope_scaling = None
        elif config.rope_scaling == "default":
            config.rope_scaling = None

    model = AutoModelForCausalLM.from_pretrained(
        model_name, config=config, token=token, torch_dtype=DTYPE,
        low_cpu_mem_usage=True, trust_remote_code=True, device_map="cpu"
    ).eval()

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=token, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def main(argv=None):
    apply_compatibility_shields()
    import optipfair as opf

    args = base_parser(__doc__.split("\n")[0], "microsoft/Phi-3-mini-4k-instruct", subdir="llm").parse_args(argv)
    model_name = args.model
    root = output_dir(args)

    for prune_pct in args.levels:
        print("\n" + "=" * 60)
        print(f"{prune_pct}% pruning of {model_name}")
        print("=" * 60)

        model, tokenizer = load_model_and_tokenizer(model_name)
        original_params = count_params(model)

        unfuse_phi3_layers(model)

        pruned_model, stats = opf.prune_model(
            model=model,
            pruning_type=PRUNING_TYPE,
            neuron_selection_method=NEURON_SELECTION_METHOD,
            pruning_percentage=prune_pct,
            layer_indices=list(range(model.config.num_hidden_layers)),
            show_progress=True,
            return_stats=True,
        )

        refuse_phi3_layers(pruned_model)

        # new intermediate size from the fused projection of the first layer
        new_inter = pruned_model.model.layers[0].mlp.gate_up_proj.weight.shape[0] // 2
        print(f"Syncing pruned intermediate_size: {new_inter}")
        pruned_model.config.intermediate_size = new_inter

        clear_tied_metadata(pruned_model)

        safe_name = model_name.replace("/", "__")
        out_dir = root / f"{safe_name}_p{prune_pct}"
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"Saving to: {out_dir}")
        pruned_model.save_pretrained(out_dir, safe_serialization=True)
        tokenizer.save_pretrained(out_dir)

        with open(out_dir / "prune_manifest.json", "w") as f:
            json.dump({"prune_pct": prune_pct, "stats": stats}, f, indent=2, default=str)

        print(f"Reduction: {1.0 - (count_params(pruned_model) / original_params):.2%}")

        del model, pruned_model
        gc.collect()


if __name__ == "__main__":
    main()
