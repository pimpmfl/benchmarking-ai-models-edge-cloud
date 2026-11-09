#!/usr/bin/env python3
"""Width pruning of the LLMs with OptiPFair (all LLMs except Phi-3-mini-4k-instruct, see ``prune_phi3.py``).

The intermediate dimension of the GLU MLP block of every layer is reduced by 10, 20 and 30 %; the
neurons are selected with the Peak-to-Peak Magnitude (PPM) criterion. The model is loaded in FP16
on the CPU, pruned, and saved together with its tokenizer and a ``prune_manifest.json``. There is no
fine-tuning after pruning.

Output: ``<output-root>/llm/<org>__<model>_p{10,20,30}``

    python compression/pruning/prune_llm.py --model meta-llama/Llama-3.2-1B-Instruct

Tested with: Llama-3.2-1B-Instruct, Qwen2.5-1.5B-Instruct, gemma-2-2b-it, Llama-3.2-3B-Instruct,
gemma-1.1-7b-it, Mistral-7B-Instruct-v0.3, Qwen2-7B-Instruct, Meta-Llama-3-8B-Instruct,
Meta-Llama-3-70B-Instruct, Qwen2-72B-Instruct.
"""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from common import base_parser, count_params, output_dir  # noqa: E402

# Prune all layers, so that every layer keeps the same intermediate_size as in the config
PRESERVE_FIRST_N_LAYERS = 0
PRESERVE_LAST_N_LAYERS = 0

PRUNING_TYPE = "MLP_GLU"
NEURON_SELECTION_METHOD = "PPM"
EXPANSION_DIVISOR = None  # no rounding, keep the requested percentage

DTYPE = torch.float16


def get_middle_layer_indices(model_name: str, preserve_first: int, preserve_last: int) -> list[int]:
    from transformers import AutoConfig
    token = os.getenv("HF_TOKEN")
    cfg = AutoConfig.from_pretrained(model_name, token=token, trust_remote_code=True)
    n_layers = cfg.num_hidden_layers
    return list(range(preserve_first, n_layers - preserve_last))


def load_model_and_tokenizer(model_name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    token = os.getenv("HF_TOKEN")
    print("Loading weights into system RAM (CPU)...")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        token=token,
        torch_dtype=DTYPE,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map="cpu"
    ).eval()

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=token, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def save_manifest(out_dir: Path, model_name: str, prune_pct: int, layer_indices: list[int],
                  original_params: int, pruned_params: int, stats: dict) -> None:
    manifest = {
        "model_name": model_name,
        "pruning_type": PRUNING_TYPE,
        "requested_pruning_percentage": prune_pct,
        "original_parameters": original_params,
        "pruned_parameters": pruned_params,
        "reduction_fraction": 1.0 - (pruned_params / original_params),
        "optipfair_stats": stats,
    }
    with open(out_dir / "prune_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)


def main(argv=None):
    import optipfair as opf

    args = base_parser(__doc__.split("\n")[0], "meta-llama/Llama-3.2-1B-Instruct", subdir="llm").parse_args(argv)
    model_name = args.model
    root = output_dir(args)

    layer_indices = get_middle_layer_indices(
        model_name,
        preserve_first=PRESERVE_FIRST_N_LAYERS,
        preserve_last=PRESERVE_LAST_N_LAYERS,
    )

    print(f"Target model: {model_name}")
    print(f"Pruning all layers ({len(layer_indices)} layers total)")

    for prune_pct in args.levels:
        print("\n" + "=" * 60)
        print(f"{prune_pct}% pruning")
        print("=" * 60)

        model, tokenizer = load_model_and_tokenizer(model_name)
        original_params = count_params(model)

        pruned_model, stats = opf.prune_model(
            model=model,
            pruning_type=PRUNING_TYPE,
            neuron_selection_method=NEURON_SELECTION_METHOD,
            pruning_percentage=prune_pct,
            expansion_divisor=EXPANSION_DIVISOR,
            layer_indices=layer_indices,
            show_progress=True,
            return_stats=True,
        )

        pruned_params = count_params(pruned_model)

        safe_name = model_name.replace("/", "__")
        out_dir = root / f"{safe_name}_p{prune_pct}"
        out_dir.mkdir(parents=True, exist_ok=True)

        print("Saving pruned weights and config...")
        pruned_model.save_pretrained(out_dir, safe_serialization=True)
        tokenizer.save_pretrained(out_dir)

        save_manifest(out_dir, model_name, prune_pct, layer_indices, original_params, pruned_params, stats)

        print(f"Saved to: {out_dir}")
        print(f"Actual parameter reduction: {1.0 - (pruned_params / original_params):.2%}")

        del model, pruned_model
        gc.collect()


if __name__ == "__main__":
    main()
