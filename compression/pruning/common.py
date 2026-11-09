"""Helpers shared by the pruning scripts (OptiPFair 0.3.0)."""
import argparse
from pathlib import Path


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def apply_compatibility_shields():
    """Patch Transformers so that ``tie_weights`` accepts the ``missing_keys`` argument and models
    without ``all_tied_weights_keys`` can be saved after the surgery (used for the VLMs, Qwen2-Audio
    and Phi-3)."""
    from transformers import PreTrainedModel

    PreTrainedModel.is_parallelizable = True
    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
        PreTrainedModel.all_tied_weights_keys = {}
    _orig_tie = PreTrainedModel.tie_weights

    def _patched_tie_weights(self, *args, **kwargs):
        kwargs.pop("missing_keys", None)
        return _orig_tie(self, *args, **kwargs)

    PreTrainedModel.tie_weights = _patched_tie_weights


def base_parser(description, default_model, default_levels=(10, 20, 30), subdir=""):
    """Common command line: model, pruning levels and output folder.

    The checkpoints are written to ``<output-root>/<subdir>/<name>_pNN`` (default output root
    ``checkpoints/pruned``, subfolders ``llm``, ``vlm`` and ``speech``). Set ``HF_TOKEN`` for gated
    models and ``HF_HOME`` for the download cache.
    """
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model", default=default_model, help=f"Hugging Face ID (default: {default_model})")
    p.add_argument("--levels", type=int, nargs="+", default=list(default_levels), help="pruning levels in percent")
    p.add_argument("--output-root", type=Path, default=Path("checkpoints/pruned"))
    p.set_defaults(subdir=subdir)
    return p


def output_dir(args) -> Path:
    root = args.output_root / args.subdir if args.subdir else args.output_root
    root.mkdir(parents=True, exist_ok=True)
    return root
