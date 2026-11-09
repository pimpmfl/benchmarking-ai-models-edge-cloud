#!/usr/bin/env python3
"""Width pruning of the language model of SAIL-VL-1d6-8B with OptiPFair.

Only the Qwen backbone inside SAIL-VL is pruned (MLP_GLU, PPM, all layers); the vision encoder and
the projector stay unchanged. The model is loaded in BF16 on the CPU, the new ``intermediate_size``
is copied into the root and the nested configs, and the model is saved with safetensors.

Output: ``<output-root>/vlm/BytedanceDouyinContent__SAIL-VL-1d6-8B_p{10,20,30}``
"""
import gc
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from common import apply_compatibility_shields, base_parser, output_dir  # noqa: E402

os.environ["HF_HUB_TRUST_REMOTE_CODE"] = "1"
DTYPE = torch.bfloat16


def find_llm_backbone_sail(model):
    """The Qwen backbone inside SAIL-VL."""
    if hasattr(model, "language_model"):
        llm = model.language_model
        if hasattr(llm, "model") and hasattr(llm.model, "layers"):
            return llm.model
        elif hasattr(llm, "layers"):
            return llm

    for name, module in model.named_modules():
        if "vision" in name.lower() or "tower" in name.lower():
            continue
        if hasattr(module, "layers") and isinstance(module.layers, torch.nn.ModuleList):
            if len(module.layers) > 10:
                return module
    return None


def main(argv=None):
    apply_compatibility_shields()
    import optipfair as opf
    from transformers import AutoModel, AutoTokenizer

    args = base_parser(__doc__.split("\n")[0], "BytedanceDouyinContent/SAIL-VL-1d6-8B", subdir="vlm").parse_args(argv)
    model_name = args.model
    root = output_dir(args)

    for prune_pct in args.levels:
        print(f"\n{'=' * 60}\nPRUNING SAIL-VL @ {prune_pct}% (all layers)\n{'=' * 60}")

        model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=DTYPE,
            trust_remote_code=True,
            device_map="cpu"
        ).eval()

        orig_params = sum(p.numel() for p in model.parameters())
        llm_backbone = find_llm_backbone_sail(model)

        if not llm_backbone:
            print("CRITICAL: LLM backbone not found.")
            return

        n_layers = len(llm_backbone.layers)
        print(f"Backbone detected. Pruning all {n_layers} layers...")

        # all layers, so that intermediate_size is the same in every layer
        pruned_obj, stats = opf.prune_model(
            model=llm_backbone,
            pruning_type="MLP_GLU",
            neuron_selection_method="PPM",
            pruning_percentage=prune_pct,
            layer_indices=list(range(n_layers)),
            show_progress=True,
            return_stats=True
        )

        new_size = llm_backbone.config.intermediate_size
        print(f"Syncing new intermediate_size ({new_size}) to configs...")

        model.config.intermediate_size = new_size
        for attr in ["text_config", "llm_config", "language_config"]:
            if hasattr(model.config, attr):
                target_cfg = getattr(model.config, attr)
                if isinstance(target_cfg, dict):
                    target_cfg["intermediate_size"] = new_size
                else:
                    target_cfg.intermediate_size = new_size

        safe_name = model_name.replace("/", "__")
        out_dir = root / f"{safe_name}_p{prune_pct}"
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"Saving SAIL-VL to: {out_dir}")
        model.save_pretrained(out_dir, safe_serialization=True)

        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            tokenizer.save_pretrained(out_dir)
        except Exception:
            print("Tokenizer save failed, continuing...")

        final_params = sum(p.numel() for p in model.parameters())
        reduction = 1.0 - (final_params / orig_params)
        manifest = {
            "model": model_name,
            "pruning_pct": prune_pct,
            "new_intermediate_size": new_size,
            "actual_reduction": f"{reduction:.4%}",
            "stats": stats
        }
        with open(out_dir / "pruning_manifest.json", "w") as f:
            json.dump(manifest, f, indent=2, default=str)

        print(f"COMPLETE: {prune_pct}% | Actual reduction: {reduction:.2%}")

        del model, pruned_obj, llm_backbone
        gc.collect()


if __name__ == "__main__":
    main()
