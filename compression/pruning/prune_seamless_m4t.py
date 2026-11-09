#!/usr/bin/env python3
"""Depth pruning of SeamlessM4T v2 (facebook/seamless-m4t-v2-large) with OptiPFair.

SeamlessM4T v2 has no GLU MLP blocks, so OptiPFair's depth pruning is applied to the text decoder
(24 layers): the last int(24 * p / 100) layers are removed, i.e. 2, 4 and 7 layers for p10, p20 and
p30. The speech encoder stays unchanged. The model is loaded in FP16 on the CPU and saved in FP16
without safetensors (shared weights) together with the processor.

Output: ``<output-root>/speech/facebook__seamless-m4t-v2-large_depth_p{10,20,30}``
"""
import gc
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from common import base_parser, output_dir  # noqa: E402

os.environ["HF_HUB_TRUST_REMOTE_CODE"] = "1"
DTYPE = torch.float16


def main(argv=None):
    import optipfair as opf
    from transformers import AutoProcessor, SeamlessM4Tv2Model

    args = base_parser(__doc__.split("\n")[0], "facebook/seamless-m4t-v2-large", subdir="speech").parse_args(argv)
    model_name = args.model
    root = output_dir(args)

    for prune_pct in args.levels:
        print(f"\n{'=' * 60}\nDEPTH PRUNING {model_name} @ {prune_pct}%\n{'=' * 60}")

        model = SeamlessM4Tv2Model.from_pretrained(
            model_name,
            torch_dtype=DTYPE,
            low_cpu_mem_usage=True,
            device_map="cpu"
        ).eval()

        orig_params = sum(p.numel() for p in model.parameters())

        target_submodel = model.text_decoder
        orig_layer_count = len(target_submodel.layers)

        print(f"Depth pruning of the text decoder ({orig_layer_count} layers)...")
        pruned_obj, stats = opf.prune_model(
            model=target_submodel,
            pruning_type="DEPTH",
            depth_pruning_percentage=prune_pct,
            show_progress=True,
            return_stats=True
        )

        # write the new number of decoder layers into the config
        new_layer_count = len(target_submodel.layers)
        print(f"Syncing config: {orig_layer_count} layers -> {new_layer_count} layers")

        model.config.decoder_layers = new_layer_count
        if hasattr(model.config, "text_config"):
            model.config.text_config.decoder_layers = new_layer_count

        final_params = sum(p.numel() for p in model.parameters())
        reduction = 1.0 - (final_params / orig_params)

        safe_name = model_name.replace("/", "__")
        out_dir = root / f"{safe_name}_depth_p{prune_pct}"
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"Saving to: {out_dir} | Total parameter reduction: {reduction:.2%}")
        model.save_pretrained(out_dir, safe_serialization=False)  # shared weights between encoder and decoder

        try:
            AutoProcessor.from_pretrained(model_name).save_pretrained(out_dir)
        except Exception:
            pass

        with open(out_dir / "pruning_manifest.json", "w") as f:
            json.dump({
                "pruning_type": "DEPTH",
                "reduction": f"{reduction:.4%}",
                "new_layer_count": new_layer_count,
                "stats": stats
            }, f, indent=2, default=str)

        del model, pruned_obj
        gc.collect()


if __name__ == "__main__":
    main()
