#!/usr/bin/env python3
"""Width pruning of the language model of Ovis2-16B with OptiPFair.

The LLM backbone is taken as the largest child module of the model and pruned (MLP_GLU, PPM, all
layers); the visual tokenizer stays unchanged. The model is loaded in BF16 on the CPU
(``multimodal_max_length=32768``), the new ``intermediate_size`` is copied into the configs, and the
model is saved with safetensors.

Output: ``<output-root>/vlm/AIDC-AI__Ovis2-16B_p{10,20,30}``
"""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from common import apply_compatibility_shields, base_parser, count_params, output_dir  # noqa: E402

os.environ["HF_HUB_TRUST_REMOTE_CODE"] = "1"
DTYPE = torch.bfloat16


def apply_ovis_shields():
    """Ovis2 registers its config classes again when loaded; ignore the resulting error. Also applies
    the common tie_weights patch."""
    from transformers import AutoConfig

    if not getattr(AutoConfig, "_is_patched_for_ovis", False):
        _orig_reg = AutoConfig.register

        def _safe_reg(model_type, config, exist_ok=False):
            try:
                _orig_reg(model_type, config, exist_ok=True)
            except Exception:
                pass

        AutoConfig.register = _safe_reg
        AutoConfig._is_patched_for_ovis = True

    apply_compatibility_shields()


def get_llm_backbone(model):
    """The largest child module of Ovis (the LLM backbone)."""
    max_params = 0
    best_name = None
    for name, module in model.named_children():
        p_count = count_params(module)
        if p_count > max_params:
            max_params = p_count
            best_name = name
    return best_name, getattr(model, best_name)


def main(argv=None):
    apply_ovis_shields()
    import optipfair as opf
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = base_parser(__doc__.split("\n")[0], "AIDC-AI/Ovis2-16B", subdir="vlm").parse_args(argv)
    model_name = args.model
    root = output_dir(args)

    for prune_pct in args.levels:
        print(f"\n{'=' * 60}\nPRUNING {model_name} @ {prune_pct}% (all layers)\n{'=' * 60}")

        print("Loading VLM into system RAM...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=DTYPE,
            trust_remote_code=True,
            multimodal_max_length=32768,
            device_map="cpu"
        ).eval()

        orig_params = count_params(model)
        llm_name, llm_backbone = get_llm_backbone(model)
        n_layers = llm_backbone.config.num_hidden_layers

        print(f"Backbone '{llm_name}' detected. Pruning all {n_layers} layers...")

        pruned_llm, stats = opf.prune_model(
            model=llm_backbone,
            pruning_type="MLP_GLU",
            neuron_selection_method="PPM",
            pruning_percentage=prune_pct,
            layer_indices=list(range(n_layers)),
            show_progress=True,
            return_stats=True
        )

        setattr(model, llm_name, pruned_llm)

        new_size = llm_backbone.config.intermediate_size
        print(f"Syncing new intermediate_size ({new_size}) to root and nested configs...")

        model.config.intermediate_size = new_size
        for attr in ["llm_config", "text_config", f"{llm_name}_config"]:
            if hasattr(model.config, attr):
                getattr(model.config, attr).intermediate_size = new_size

        safe_name = model_name.replace("/", "__")
        out_dir = root / f"{safe_name}_p{prune_pct}"
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"Saving VLM to {out_dir}...")
        model.save_pretrained(out_dir, safe_serialization=True)

        try:
            model.get_text_tokenizer().save_pretrained(out_dir)
        except Exception:
            AutoTokenizer.from_pretrained(model_name).save_pretrained(out_dir)

        actual_reduction = 1.0 - (count_params(model) / orig_params)
        manifest = {
            "requested_prune_pct": prune_pct,
            "actual_total_reduction": actual_reduction,
            "new_intermediate_size": new_size,
            "optipfair_stats": stats
        }
        with open(out_dir / "prune_manifest.json", "w") as f:
            json.dump(manifest, f, indent=2, default=str)

        print(f"Completed {prune_pct}%. Total parameter reduction: {actual_reduction:.2%}")

        del model, pruned_llm, llm_backbone
        gc.collect()


if __name__ == "__main__":
    main()
