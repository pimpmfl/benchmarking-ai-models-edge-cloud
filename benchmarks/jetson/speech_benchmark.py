#!/usr/bin/env python3
"""Speech recognition benchmark on the NVIDIA Jetson Orin Nano and Orin NX.

Same loop, metrics and output files as the GPU benchmark (``benchmarks/gpu/speech_benchmark.py``),
with these differences:

* the models are loaded in FP16 on GPU 0 (``device_map={"": 0}``, ``low_cpu_mem_usage=True``, ``.eval()``)
* SpeechT5 gets the sampling rate passed to the processor and its floating-point inputs cast to FP16
* the resource logger reads tegrastats (``resources_logger_jetson.py``)

Usage:

    python benchmarks/jetson/speech_benchmark.py 1 NanoOrin --model speecht5 --variant q4
    python benchmarks/jetson/speech_benchmark.py 1 NxOrin --model seamless --variant p10 \\
        --model-path checkpoints/pruned/speech/facebook__seamless-m4t-v2-large_depth_p10

Qwen2-Audio-7B-Instruct is not available on the Jetson devices.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.common import end_process  # noqa: E402

VARIANTS = ["q0", "q8", "q4", "p10", "p20", "p30"]
JETSON_MODELS = ["speecht5", "seamless"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Speech recognition benchmark on the Jetson Orin devices")
    p.add_argument("num_gpus", help="always 1 on the Jetson devices")
    p.add_argument("gpu_name", help="device label used in the output folder: NanoOrin or NxOrin")
    p.add_argument("--model", required=True, choices=JETSON_MODELS)
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--model-path", help="checkpoint to load (default: the Hugging Face ID; required for p10/p20/p30)")
    p.add_argument("--output-root", default="results/speech")
    p.add_argument("--samples", type=int, default=100,
                   help="number of LibriSpeech recordings (streamed, only these are downloaded; default 100)")
    p.add_argument("--max-new-tokens", type=int,
                   help="token limit of the timed transcription (default: SpeechT5 128, SeamlessM4T v2 and Qwen2-Audio 32)")
    args = p.parse_args(argv)
    if args.variant.startswith("p") and not args.model_path:
        p.error("--model-path is required for the pruned variants")
    return args


def build_quantization_config(variant):
    import torch
    from transformers import BitsAndBytesConfig
    if variant == "q8":
        return BitsAndBytesConfig(load_in_8bit=True)
    if variant == "q4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    return None


def main(argv=None):
    args = parse_args(argv)

    import torch

    from benchmarks.common.resources_logger_jetson import ResourcesLogger
    from benchmarks.common.speech_utils import run_speech_benchmark, write_to_file
    from benchmarks.models.speech import MODELS

    adapter = MODELS[args.model]
    pruned = args.variant.startswith("p")
    label = "pruning" if pruned else args.variant
    folder = f"{adapter.folder}_{args.variant}" if pruned else adapter.folder
    general_path = f"{args.output_root}/{folder}/{label}/{args.num_gpus}x{args.gpu_name}"
    general_logs_path = f"{general_path}/general_logs.txt"
    model_path = args.model_path or adapter.hf_id

    try:
        model_cls, processor_cls = adapter.classes()
        processor = processor_cls.from_pretrained(model_path)
        load_kwargs = {"device_map": {"": 0}, "dtype": torch.float16, "low_cpu_mem_usage": True}
        quantization_config = build_quantization_config(args.variant)
        if quantization_config is not None:
            load_kwargs["quantization_config"] = quantization_config
        model = model_cls.from_pretrained(model_path, **load_kwargs).eval()

        run_speech_benchmark(model, processor, adapter, general_path, logger_cls=ResourcesLogger,
                             prepare_inputs=adapter.prepare_inputs_jetson, number_of_samples=args.samples,
                             max_new_tokens=args.max_new_tokens)
    except Exception as e:
        write_to_file(general_logs_path, f"Something went wrong: {e}")
        raise


if __name__ == "__main__":
    main()
    end_process()  # see benchmarks/common/__init__.py
