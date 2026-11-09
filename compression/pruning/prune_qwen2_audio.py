#!/usr/bin/env python3
"""Width pruning of the language model of Qwen2-Audio-7B-Instruct with OptiPFair.

Only the LLM backbone (``model.language_model.model``) is pruned (MLP_GLU, PPM, all layers); the
audio encoder and the projector stay unchanged. The model is loaded in BF16 on the CPU, the new
``intermediate_size`` is copied into the root and the language model config, and the model is saved
with safetensors together with the processor and the tokenizer.

Output: ``<output-root>/speech/Qwen__Qwen2-Audio-7B-Instruct_p{10,20,30}``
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


def main(argv=None):
    apply_compatibility_shields()
    import optipfair as opf
    from transformers import AutoProcessor, AutoTokenizer, Qwen2AudioForConditionalGeneration

    args = base_parser(__doc__.split("\n")[0], "Qwen/Qwen2-Audio-7B-Instruct", subdir="speech").parse_args(argv)
    model_name = args.model
    root = output_dir(args)

    for prune_pct in args.levels:
        print(f"\n{'=' * 60}\nPRUNING {model_name} @ {prune_pct}% (all layers)\n{'=' * 60}")

        model = Qwen2AudioForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=DTYPE,
            trust_remote_code=True,
            device_map="cpu"
        ).eval()

        orig_params = sum(p.numel() for p in model.parameters())

        # language_model (Qwen2ForCausalLM) -> model (Qwen2Model)
        llm_backbone = model.language_model.model
        n_layers = len(llm_backbone.layers)

        print(f"Backbone detected ({n_layers} layers). Pruning all layers (PPM)...")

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
        if hasattr(model, "language_model"):
            model.language_model.config.intermediate_size = new_size

        safe_name = model_name.replace("/", "__")
        out_dir = root / f"{safe_name}_p{prune_pct}"
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"Saving to disk: {out_dir}")
        model.save_pretrained(out_dir, safe_serialization=True)

        try:
            processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
            processor.save_pretrained(out_dir)
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            tokenizer.save_pretrained(out_dir)
        except Exception as e:
            print(f"Processor/Tokenizer save issue: {e}")

        final_params = sum(p.numel() for p in model.parameters())
        reduction = 1.0 - (final_params / orig_params)
        manifest = {
            "model": model_name,
            "prune_pct": prune_pct,
            "new_intermediate_size": new_size,
            "actual_reduction": f"{reduction:.4%}",
            "stats": stats
        }
        with open(out_dir / "pruning_manifest.json", "w") as f:
            json.dump(manifest, f, indent=2, default=str)

        print(f"COMPLETE: {prune_pct}% Reduction: {reduction:.2%}")

        del model, pruned_obj, llm_backbone
        gc.collect()


if __name__ == "__main__":
    main()
