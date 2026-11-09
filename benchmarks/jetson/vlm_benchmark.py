#!/usr/bin/env python3
"""R-4B (8-bit and 4-bit) on the NVIDIA Jetson Orin devices.

Uses the GPU procedure (``benchmarks/models/vlm_r4b.py``) with these changes:

* ``llm_int8_enable_fp32_cpu_offload=True`` in the bitsandbytes configuration
* the tegrastats logger is used and errors are logged with the full traceback

On the Orin Nano (8 GB), the 8-bit model does not fit into memory when loading and the 4-bit model
loads but runs out of memory during inference.

Usage:

    python benchmarks/jetson/vlm_benchmark.py 1 NanoOrin --variant q4
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.common import end_process  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="R-4B on the Jetson Orin devices")
    p.add_argument("num_gpus", help="always 1 on the Jetson devices")
    p.add_argument("gpu_name", help="device label used in the output folder, e.g. NanoOrin")
    p.add_argument("--variant", required=True, choices=["q8", "q4"])
    p.add_argument("--model-path", default="YannQi/R-4B")
    p.add_argument("--output-root", default="results/vlm")
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--streaming", action=argparse.BooleanOptionalAction, default=True,
                   help="stream VQAv2 and read only the first --samples questions (default); --no-streaming downloads "
                        "the whole split first (same questions in the same order)")
    p.add_argument("--max-new-tokens", type=int, default=32, help="token limit of the timed answers (default 32)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    from benchmarks.common.resources_logger_jetson import ResourcesLogger
    from benchmarks.models import vlm_r4b

    general_path = f"{args.output_root}/{args.model_path.rsplit('/', 1)[-1]}/{args.variant}/{args.num_gpus}x{args.gpu_name}"
    ok = vlm_r4b.run(args.model_path, general_path, args.variant, ResourcesLogger, limit=args.samples,
                     token=os.environ.get("HF_TOKEN"), jetson=True, streaming=args.streaming,
                     max_new_tokens=args.max_new_tokens)
    return 0 if ok else 1


if __name__ == "__main__":
    end_process(main())  # exit code 1 if the run failed; see benchmarks/common/__init__.py
