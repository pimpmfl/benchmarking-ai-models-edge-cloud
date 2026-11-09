#!/usr/bin/env python3
"""Width pruning of the language model of R-4B with OptiPFair.

Only the LLM backbone (``model.model.language_model``) is pruned (MLP_GLU, PPM, all layers); the
vision encoder and the projector stay unchanged. The model is loaded in BF16 on the CPU, the new
``intermediate_size`` is copied into the configs (otherwise the MLP weights are re-initialised when
loading), and the model is saved with safetensors.

Output: ``<output-root>/vlm/YannQi__R-4B_p{10,20,30}``

The benchmark loads the processor of the pruned checkpoints from ``YannQi/R-4B``.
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


def find_actual_llm_backbone(model):
    """The LLM backbone inside the RModel wrapper."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        llm_module = model.model.language_model
        if hasattr(llm_module, "layers"):
            return llm_module

    for name, module in model.named_modules():
        if name.endswith("language_model") and hasattr(module, "layers"):
            return module

    return None


def main(argv=None):
    apply_compatibility_shields()
    import optipfair as opf
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = base_parser(__doc__.split("\n")[0], "YannQi/R-4B", subdir="vlm").parse_args(argv)
    model_name = args.model
    root = output_dir(args)

    for prune_pct in args.levels:
        print(f"\n{'=' * 60}\nPRUNING {model_name} @ {prune_pct}% (all layers)\n{'=' * 60}")

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="cpu"
        ).eval()

        orig_params = sum(p.numel() for p in model.parameters())
        llm_backbone = find_actual_llm_backbone(model)

        if not llm_backbone:
            print("CRITICAL ERROR: LLM backbone not found.")
            return

        n_layers = len(llm_backbone.layers)
        print(f"Backbone detected ({n_layers} layers). Pruning all layers...")

        pruned_obj, stats = opf.prune_model(
            model=llm_backbone,
            pruning_type="MLP_GLU",
            neuron_selection_method="PPM",
            pruning_percentage=prune_pct,
            layer_indices=list(range(n_layers)),
            show_progress=True,
            return_stats=True
        )

        # write the new size into the configs, otherwise the pruned MLP weights do not match when loading
        new_size = llm_backbone.config.intermediate_size
        print(f"Syncing new intermediate_size ({new_size}) to root and nested configs...")

        model.config.intermediate_size = new_size
        if hasattr(model.config, "text_config"):
            if isinstance(model.config.text_config, dict):
                model.config.text_config["intermediate_size"] = new_size
            else:
                model.config.text_config.intermediate_size = new_size

        safe_name = model_name.replace("/", "__")
        out_dir = root / f"{safe_name}_p{prune_pct}"
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"Saving VLM to: {out_dir}")
        model.save_pretrained(out_dir, safe_serialization=True)

        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            tokenizer.save_pretrained(out_dir)
        except Exception:
            print("Tokenizer save failed, skipping...")

        final_params = sum(p.numel() for p in model.parameters())
        reduction = 1.0 - (final_params / orig_params)

        manifest = {
            "model": model_name,
            "pruning_percentage": prune_pct,
            "new_intermediate_size": new_size,
            "actual_param_reduction": f"{reduction:.4%}",
            "stats": stats
        }
        with open(out_dir / "pruning_manifest.json", "w") as f:
            json.dump(manifest, f, indent=2, default=str)

        print(f"COMPLETE: {prune_pct}%. Actual reduction: {reduction:.2%}")

        del model, pruned_obj, llm_backbone
        gc.collect()


if __name__ == "__main__":
    main()
