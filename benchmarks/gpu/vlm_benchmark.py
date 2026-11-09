#!/usr/bin/env python3
"""VLM benchmark on discrete NVIDIA GPUs (one or more GPUs of the same type).

Answers the first 100 questions of the VQAv2 validation split (``lmms-lab/VQAv2``) and logs TTFT,
TTST, inference time, tokens per second, the KV cache, the answer and the VQAv2 soft accuracy.
By default VQAv2 is streamed, so only the questions that are used are downloaded
(``--no-streaming`` downloads the whole split first; same questions in the same order).

Output folder:

    <output-root>/<output name>/<label>/<num_gpus>x<gpu_name>/
        general_logs.txt, gpu_logs.csv, llm_metrics.csv, llm_responses.csv, llm_memory.csv

The output name is the last part of the model ID or checkpoint path (``--output-name`` overrides it).
The label is the variant name, ``pruning`` for p10/p20/p30 (``--label`` overrides it).

Usage:

    python benchmarks/gpu/vlm_benchmark.py 1 L40S --model internvl3-9b --variant q0
    python benchmarks/gpu/vlm_benchmark.py 4 2070 --model ovis2-16b --variant q4
    python benchmarks/gpu/vlm_benchmark.py 2 L40S --model r-4b --variant p20 \\
        --model-path checkpoints/pruned/vlm/YannQi__R-4B_p20
    python benchmarks/gpu/vlm_benchmark.py 1 L40S --model internvl3-9b --variant kd \\
        --model-path checkpoints/kd/InternVL3-9B-Instruct-kd

Variants:
    q0           uncompressed (BF16 on GPUs with compute capability >= 8, otherwise FP16; R-4B always FP32)
    q8           bitsandbytes LLM.int8()
    q4           bitsandbytes NF4, double quantization, compute dtype = model dtype
    q3           HQQ 3-bit, group size 128
    p10/p20/p30  depth-pruned checkpoint from compression/pruning (``--model-path`` required)
    kd           merged distilled student from compression/distillation/vlm (``--model-path`` required;
                 InternVL3-9B and R-4B only)

R-4B needs its own environment (see the README).
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.common import check_visible_gpus, end_process  # noqa: E402

# model key -> (family, Hugging Face ID)
MODELS = {
    "internvl3-9b": ("internvl", "OpenGVLab/InternVL3-9B-Instruct"),
    "internvl3-38b": ("internvl", "OpenGVLab/InternVL3-38B-Instruct"),
    "internvl3-78b": ("internvl", "OpenGVLab/InternVL3-78B-Instruct"),
    "sail-vl": ("sail", "BytedanceDouyinContent/SAIL-VL-1d6-8B"),
    "ovis2-16b": ("ovis", "AIDC-AI/Ovis2-16B"),
    "r-4b": ("r4b", "YannQi/R-4B"),
}
VARIANTS = ["q0", "q8", "q4", "q3", "p10", "p20", "p30", "kd"]

KD_MODELS = ["internvl3-9b", "r-4b"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="VLM benchmark on discrete GPUs")
    p.add_argument("num_gpus", type=int,
                   help="number of GPUs; must equal the number of visible GPUs (CUDA_VISIBLE_DEVICES)")
    p.add_argument("gpu_name", help="GPU label used in the output folder, e.g. L40S, 2070, 4090")
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--model-path", help="checkpoint to load (default: the Hugging Face ID; required for p10/p20/p30/kd)")
    p.add_argument("--output-name", help="name of the model folder (default: last part of the model path)")
    p.add_argument("--label", help="name of the variant folder (default: the variant name, pruning for p10/p20/p30)")
    p.add_argument("--output-root", default="results/vlm")
    p.add_argument("--samples", type=int, default=100, help="number of VQAv2 validation questions (default 100)")
    p.add_argument("--streaming", action=argparse.BooleanOptionalAction, default=True,
                   help="stream VQAv2 and read only the first --samples questions (default); --no-streaming downloads "
                        "the whole split first (same questions in the same order)")
    p.add_argument("--max-new-tokens", type=int, default=32, help="token limit of the timed answers (default 32)")
    p.add_argument("--log-nvidia-smi", action="store_true",
                   help="write the nvidia-smi output to general_logs.txt before loading (InternVL3/SAIL-VL only)")
    args = p.parse_args(argv)
    if (args.variant.startswith("p") or args.variant == "kd") and not args.model_path:
        p.error("--model-path is required for the pruned and distilled variants")
    if args.variant == "kd" and args.model not in KD_MODELS:
        p.error("the kd variant exists for internvl3-9b and r-4b only")
    return args


def resolve_output(args, model_path):
    """Model and variant folder names (see module docstring)."""
    label = args.label or ("pruning" if args.variant in ("p10", "p20", "p30") else args.variant)
    output_name = args.output_name or model_path.rstrip("/").rsplit("/", 1)[-1]
    return output_name, label


def main(argv=None):
    args = parse_args(argv)
    check_visible_gpus(args.num_gpus)

    from benchmarks.common.resources_logger import ResourcesLogger

    family, hf_id = MODELS[args.model]
    model_path = args.model_path or hf_id
    output_name, label = resolve_output(args, model_path)
    general_path = f"{args.output_root}/{output_name}/{label}/{args.num_gpus}x{args.gpu_name}"
    token = os.environ.get("HF_TOKEN")

    if family in ("internvl", "sail"):
        from benchmarks.models import vlm_internvl
        ok = vlm_internvl.run(model_path, general_path, args.variant, ResourcesLogger,
                              pass_use_flash_attn=(family == "internvl"), limit=args.samples,
                              log_nvidia_smi=args.log_nvidia_smi, token=token,
                              streaming=args.streaming, max_new_tokens=args.max_new_tokens)
    elif family == "ovis":
        from benchmarks.models import vlm_ovis
        ok = vlm_ovis.run(model_path, general_path, args.variant, ResourcesLogger, limit=args.samples,
                          token=token, streaming=args.streaming,
                          max_new_tokens=args.max_new_tokens)
    else:
        from benchmarks.models import vlm_r4b
        ok = vlm_r4b.run(model_path, general_path, args.variant, ResourcesLogger, limit=args.samples,
                         token=token, streaming=args.streaming,
                         max_new_tokens=args.max_new_tokens)
    return 0 if ok else 1


if __name__ == "__main__":
    end_process(main())  # exit code 1 if the run failed; see benchmarks/common/__init__.py
