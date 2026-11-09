#!/usr/bin/env python3
"""Speech recognition benchmark on discrete NVIDIA GPUs (one or more GPUs of the same type).

Transcribes the first 100 samples of the LibriSpeech "clean" validation split and logs TTFT, TTST,
inference time, tokens per second, the transcript and the WER (see ``benchmarks/common/speech_utils.py``).

Output folder:

    <output-root>/<model folder>[_pNN]/<label>/<num_gpus>x<gpu_name>/
        general_logs.txt, gpu_logs.csv, llm_metrics.csv, llm_responses.csv

Usage:

    python benchmarks/gpu/speech_benchmark.py 1 L40S --model speecht5 --variant q0
    python benchmarks/gpu/speech_benchmark.py 4 2070 --model seamless --variant q8
    python benchmarks/gpu/speech_benchmark.py 1 2070 --model qwen2-audio --variant p20 \\
        --model-path checkpoints/pruned/speech/Qwen__Qwen2-Audio-7B-Instruct_p20

Models: speecht5 (microsoft/speecht5_asr), seamless (facebook/seamless-m4t-v2-large),
qwen2-audio (Qwen/Qwen2-Audio-7B-Instruct).

Variants:
    q0           uncompressed model, loaded without a dtype argument
    q8           bitsandbytes LLM.int8()
    q4           bitsandbytes NF4, double quantization, FP16 compute dtype
    p10/p20/p30  depth-pruned checkpoint from compression/pruning (``--model-path`` required);
                 output folder "<model folder>_pNN/pruning"
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.common import check_visible_gpus, end_process  # noqa: E402

VARIANTS = ["q0", "q8", "q4", "p10", "p20", "p30"]


def parse_args(argv=None):
    from benchmarks.models.speech import MODELS
    p = argparse.ArgumentParser(description="Speech recognition benchmark on discrete GPUs")
    p.add_argument("num_gpus", type=int,
                   help="number of GPUs; must equal the number of visible GPUs (CUDA_VISIBLE_DEVICES)")
    p.add_argument("gpu_name", help="GPU label used in the output folder, e.g. L40S, 2070, 4090")
    p.add_argument("--model", required=True, choices=sorted(MODELS))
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
    check_visible_gpus(args.num_gpus)

    from benchmarks.common.resources_logger import ResourcesLogger
    from benchmarks.common.speech_utils import run_speech_benchmark, write_to_file
    from benchmarks.models.speech import MODELS, Qwen2Audio

    adapter = MODELS[args.model]
    pruned = args.variant.startswith("p")
    label = "pruning" if pruned else args.variant
    folder = f"{adapter.folder}_{args.variant}" if pruned else adapter.folder
    general_path = f"{args.output_root}/{folder}/{label}/{args.num_gpus}x{args.gpu_name}"
    general_logs_path = f"{general_path}/general_logs.txt"
    model_path = args.model_path or adapter.hf_id  # gated models: set HF_TOKEN in the environment

    try:
        model_cls, processor_cls = adapter.classes()
        processor = processor_cls.from_pretrained(model_path)
        if pruned and adapter is Qwen2Audio:
            # pruned Qwen2-Audio: all weights on the first GPU
            model = model_cls.from_pretrained(model_path, device_map={"": "cuda:0"}, trust_remote_code=True,
                                              low_cpu_mem_usage=True)
        else:
            load_kwargs = {"device_map": "auto"}
            quantization_config = build_quantization_config(args.variant)
            if quantization_config is not None:
                load_kwargs["quantization_config"] = quantization_config
            model = model_cls.from_pretrained(model_path, **load_kwargs)

        run_speech_benchmark(model, processor, adapter, general_path, logger_cls=ResourcesLogger,
                             prepare_inputs=adapter.prepare_inputs_gpu, number_of_samples=args.samples,
                             max_new_tokens=args.max_new_tokens)
    except Exception as e:
        write_to_file(general_logs_path, f"Something went wrong: {e}")
        raise


if __name__ == "__main__":
    main()
    end_process()  # see benchmarks/common/__init__.py
