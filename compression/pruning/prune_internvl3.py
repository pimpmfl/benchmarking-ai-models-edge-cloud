#!/usr/bin/env python3
"""Width pruning of the language model of InternVL3-9B/38B/78B-Instruct with OptiPFair.

Only the LLM backbone (``model.language_model.model``) is pruned (MLP_GLU, all layers); the vision
encoder and the projector stay unchanged. The model is loaded in BF16 on the CPU.

* InternVL3-9B uses an InternLM2 backbone whose MLP layers are called w1/w3/w2; they are aliased as
  gate_proj/up_proj/down_proj for OptiPFair and the aliases are removed again before saving.
  For this model no neuron selection method is passed (OptiPFair default "MAW", which is the PPM
  criterion in OptiPFair 0.3.0) and the compatibility patch is not applied.
* InternVL3-38B/78B (Qwen2.5 backbone) are pruned with PPM after the compatibility patch.
* ``ps_version`` and ``max_dynamic_patch`` of the original config are written back before saving,
  and the new ``intermediate_size`` is copied into the configs.
* Saved with ``safe_serialization=False``.

Output: ``<output-root>/vlm/InternVL3-9B_pNN`` (9B) or ``<output-root>/vlm/OpenGVLab__InternVL3-<size>-Instruct_pNN``

    python compression/pruning/prune_internvl3.py --model OpenGVLab/InternVL3-9B-Instruct
    python compression/pruning/prune_internvl3.py --model OpenGVLab/InternVL3-78B-Instruct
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


def alias_mlp(llm_backbone):
    """InternLM2 names (w1, w3, w2) -> gate_proj, up_proj, down_proj."""
    for layer in llm_backbone.layers:
        if hasattr(layer, "feed_forward"):
            layer.mlp = layer.feed_forward
            layer.mlp.gate_proj = layer.mlp.w1
            layer.mlp.up_proj = layer.mlp.w3
            layer.mlp.down_proj = layer.mlp.w2


def sync_intermediate_size(model, new_size):
    model.config.intermediate_size = new_size
    if hasattr(model.config, "text_config"):
        if isinstance(model.config.text_config, dict):
            model.config.text_config["intermediate_size"] = new_size
        else:
            model.config.text_config.intermediate_size = new_size


def prune_9b(model_name, prune_pct, root):
    """InternVL3-9B (InternLM2 backbone)."""
    import optipfair as opf
    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(
        model_name, torch_dtype=DTYPE,
        trust_remote_code=True, device_map="cpu"
    ).eval()

    # keep the vision settings of the original config
    orig_ps = getattr(model.config, "ps_version", "v2")
    orig_patches = getattr(model.config, "max_dynamic_patch", 12)
    orig_params = sum(p.numel() for p in model.parameters())

    llm_backbone = model.language_model.model
    n_layers = len(llm_backbone.layers)

    alias_mlp(llm_backbone)

    stats = opf.prune_model(
        model=llm_backbone,
        pruning_type="MLP_GLU",
        pruning_percentage=prune_pct,
        layer_indices=list(range(n_layers)),
        show_progress=True,
        return_stats=True
    )

    new_size = llm_backbone.config.intermediate_size
    sync_intermediate_size(model, new_size)

    # write the pruned layers back to the original names and remove the aliases (shared tensors)
    print("Cleaning up shared tensors...")
    for layer in llm_backbone.layers:
        if hasattr(layer, "feed_forward") and hasattr(layer, "mlp"):
            layer.feed_forward.w1 = layer.mlp.gate_proj
            layer.feed_forward.w3 = layer.mlp.up_proj
            layer.feed_forward.w2 = layer.mlp.down_proj
            delattr(layer, "mlp")

    model.config.ps_version = orig_ps
    model.config.max_dynamic_patch = orig_patches

    final_params = sum(p.numel() for p in model.parameters())
    reduction = 1.0 - (final_params / orig_params)
    out_dir = root / f"InternVL3-9B_p{prune_pct}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Saving to: {out_dir} | Reduction: {reduction:.2%}")
    model.save_pretrained(out_dir, safe_serialization=False)

    try:
        AutoTokenizer.from_pretrained(model_name, trust_remote_code=True).save_pretrained(out_dir)
    except Exception:
        pass

    with open(out_dir / "pruning_manifest.json", "w") as f:
        json.dump({"reduction": f"{reduction:.4%}", "stats": stats}, f, indent=2, default=str)

    del model
    gc.collect()


def prune_38b_78b(model_name, prune_pct, root):
    """InternVL3-38B and InternVL3-78B (Qwen2.5 backbone)."""
    import optipfair as opf
    from transformers import AutoModel, AutoTokenizer

    load_kwargs = dict(torch_dtype=DTYPE, trust_remote_code=True, device_map="cpu")
    if "78B" in model_name:
        load_kwargs["low_cpu_mem_usage"] = True

    print("Loading model into system RAM...")
    model = AutoModel.from_pretrained(model_name, **load_kwargs).eval()

    orig_ps = getattr(model.config, "ps_version", "v2")
    orig_patches = getattr(model.config, "max_dynamic_patch", 12)
    orig_params = sum(p.numel() for p in model.parameters())

    llm_backbone = model.language_model.model
    n_layers = len(llm_backbone.layers)

    print(f"Backbone detected ({n_layers} layers). Aliasing MLP layers...")
    alias_mlp(llm_backbone)

    print(f"Pruning all {n_layers} layers (PPM)...")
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
    sync_intermediate_size(model, new_size)

    # write the pruned layers back to the original names and remove all aliases (shared tensors)
    print("Restoring the original attribute names and removing the aliases...")
    for layer in llm_backbone.layers:
        if hasattr(layer, "feed_forward"):
            layer.feed_forward.w1 = layer.mlp.gate_proj
            layer.feed_forward.w3 = layer.mlp.up_proj
            layer.feed_forward.w2 = layer.mlp.down_proj

            for target in [layer, layer.feed_forward]:
                for attr in ["gate_proj", "up_proj", "down_proj", "mlp"]:
                    if hasattr(target, attr):
                        delattr(target, attr)

    model.config.ps_version = orig_ps
    model.config.max_dynamic_patch = orig_patches

    safe_name = model_name.replace("/", "__")
    out_dir = root / f"{safe_name}_p{prune_pct}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Saving to: {out_dir} (safe_serialization=False)")
    model.save_pretrained(out_dir, safe_serialization=False)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        tokenizer.save_pretrained(out_dir)
    except Exception:
        print("Tokenizer save failed.")

    final_params = sum(p.numel() for p in model.parameters())
    reduction = 1.0 - (final_params / orig_params)
    manifest = {
        "model": model_name,
        "reduction": f"{reduction:.4%}",
        "ps_version": orig_ps,
        "max_patches": orig_patches,
        "new_intermediate_size": new_size,
        "stats": stats
    }
    with open(out_dir / "pruning_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, default=str)

    print(f"COMPLETE: {prune_pct}% Reduction: {reduction:.2%}")

    del model, pruned_obj, llm_backbone
    gc.collect()


def main(argv=None):
    args = base_parser(__doc__.split("\n")[0], "OpenGVLab/InternVL3-9B-Instruct", subdir="vlm").parse_args(argv)
    root = output_dir(args)
    is_9b = "9B" in args.model
    if not is_9b:
        apply_compatibility_shields()
        if "78B" in args.model:
            os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

    for prune_pct in args.levels:
        print(f"\n{'=' * 60}\nPRUNING {args.model} @ {prune_pct}% (all layers)\n{'=' * 60}")
        if is_9b:
            prune_9b(args.model, prune_pct, root)
        else:
            prune_38b_78b(args.model, prune_pct, root)


if __name__ == "__main__":
    main()
