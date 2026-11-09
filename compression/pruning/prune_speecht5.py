#!/usr/bin/env python3
"""Depth pruning of SpeechT5 (microsoft/speecht5_asr) with OptiPFair.

SpeechT5 has no GLU MLP blocks, so OptiPFair's depth pruning is used: it removes the last 1, 2 and
3 of the 6 decoder layers (labelled p10, p20 and p30). The model is loaded in its original
precision on the CPU, pruned, and saved without safetensors (shared weights) together with the processor.

Note on the result: OptiPFair also writes the new number of layers
into ``config.num_hidden_layers``. In ``SpeechT5Config`` this attribute is an alias of
``encoder_layers``, so the saved configs contain 5/4/3 encoder layers, and the pruned checkpoints
are loaded with only the first 5/4/3 of the 12 encoder layers (and 5/4/3 decoder layers).

Output: ``<output-root>/speech/speecht5_asr_depth_p{10,20,30}``
"""
import gc
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import base_parser, count_params, output_dir  # noqa: E402

os.environ["HF_HUB_TRUST_REMOTE_CODE"] = "1"

# pruning level -> number of removed decoder layers (of 6)
PRUNE_MAP = {10: 1, 20: 2, 30: 3}


def main(argv=None):
    import optipfair as opf
    from transformers import SpeechT5ForSpeechToText, SpeechT5Processor

    args = base_parser(__doc__.split("\n")[0], "microsoft/speecht5_asr", default_levels=PRUNE_MAP.keys(),
                       subdir="speech").parse_args(argv)
    model_name = args.model
    root = output_dir(args)

    for pct_label in args.levels:
        num_to_remove = PRUNE_MAP[pct_label]
        print(f"\n{'=' * 60}\nDEPTH PRUNING {model_name}: removing {num_to_remove} decoder layer(s)\n{'=' * 60}")

        model = SpeechT5ForSpeechToText.from_pretrained(model_name).eval()
        original_params = count_params(model)

        target_submodel = model.speecht5.decoder.wrapped_decoder
        orig_layers = len(target_submodel.layers)

        print(f"Decoder: {orig_layers} layers -> {orig_layers - num_to_remove} layers")
        pruned_obj, stats = opf.prune_model(
            model=target_submodel,
            pruning_type="DEPTH",
            num_layers_to_remove=num_to_remove,
            show_progress=True,
            return_stats=True
        )

        # the decoder layer count must match the config, otherwise loading fails
        new_layer_count = len(target_submodel.layers)
        print(f"Syncing config: decoder_layers {orig_layers} -> {new_layer_count}")
        model.config.decoder_layers = new_layer_count

        final_params = count_params(model)
        reduction = 1.0 - (final_params / original_params)

        out_dir = root / f"speecht5_asr_depth_p{pct_label}"
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"Saving to: {out_dir} | Parameter reduction: {reduction:.2%}")
        model.save_pretrained(out_dir, safe_serialization=False)  # tied weights

        try:
            processor = SpeechT5Processor.from_pretrained(model_name)
            processor.save_pretrained(out_dir)
        except Exception as e:
            print(f"Processor save failed: {e}")

        manifest = {
            "model_name": model_name,
            "pruning_method": "DEPTH",
            "new_decoder_layers": new_layer_count,
            "actual_reduction": f"{reduction:.4%}",
            "stats": stats
        }
        with open(out_dir / "pruning_manifest.json", "w") as f:
            json.dump(manifest, f, indent=2, default=str)

        del model, pruned_obj
        gc.collect()


if __name__ == "__main__":
    main()
