#!/usr/bin/env python3
"""LLM benchmark on the NVIDIA Jetson Orin Nano and Orin NX.

Same procedure, prompts and outputs as the GPU benchmark (``benchmarks/gpu/llm_benchmark.py``), with
these differences:

* the models are loaded in FP16 on ``cuda:0`` (also the KV cache metric uses FP16)
* the tegrastats logger (``resources_logger_jetson.py``) runs over the whole question loop of a model
  (KV cache measurement, TTFT/TTST calls and answers), not only during the answers

Usage:

    python benchmarks/jetson/llm_benchmark.py 1 NanoOrin --variant q0 --models meta-llama/Llama-3.2-1B-Instruct
    python benchmarks/jetson/llm_benchmark.py 1 NxOrin --variant q4 --models Qwen/Qwen2.5-1.5B-Instruct \\
        --sleep-between-models 20
    python benchmarks/jetson/llm_benchmark.py 1 NxOrin --variant q3 \\
        --models checkpoints/gptq/meta-llama/Llama-3.2-1B-Instruct-gptqmodel-3bit
    python benchmarks/jetson/llm_benchmark.py 1 NxOrin --variant pruning \\
        --models checkpoints/pruned/llm/meta-llama__Llama-3.2-1B-Instruct_p10

Options:

* ``--sleep-between-models N``: wait N seconds after each model, so that the memory is released.
* 3-bit (``--variant q3``): needs a separate environment with Transformers 4.57.1, Optimum 2.0.0 and
  GPTQModel 4.2.5. GPTQModel is imported through ``benchmarks/jetson/gptq_jetson_fix.py`` (skips its
  cuSOLVER warm-up, which fails on the Jetson). On the Orin Nano, set
  ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`` (``run_jetson.sh`` does this).
"""
import argparse
import gc
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

VARIANTS = ["q0", "q8", "q4", "q3", "pruning", "kd"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="LLM benchmark on the Jetson Orin devices")
    p.add_argument("num_gpus", help="always 1 on the Jetson devices")
    p.add_argument("gpu_name", help="device label used in the output folder: NanoOrin or NxOrin")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--label", help="name of the variant folder (default: the variant name)")
    p.add_argument("--output-root", default="results/llm")
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--streaming", action=argparse.BooleanOptionalAction, default=True,
                   help="stream the dataset and read only the first --samples rows (default); --no-streaming downloads "
                        "the whole split first (same rows in the same order)")
    p.add_argument("--sleep-between-models", type=float, default=0,
                   help="seconds to wait after each model so that memory is released (default 0)")
    return p.parse_args(argv)


ARGS = parse_args() if __name__ == "__main__" else None

if ARGS is not None and ARGS.variant == "q3":
    # must happen before Transformers loads a GPTQ checkpoint
    import benchmarks.jetson.gptq_jetson_fix  # noqa: F401,E402

import torch  # noqa: E402
from benchmarks.common.data import load_first_rows  # noqa: E402
from transformers import AutoTokenizer, BitsAndBytesConfig  # noqa: E402

from benchmarks.common.llm_utils import (  # noqa: E402
    SQUAD_PROMPT, SYSTEM_INSTRUCTION, embedding_device, ensure_parent_dir, exact_match, get_model_precision,
    get_weights_bytes, load_causal_lm, log_llm_metrics, log_memory_metrics_to_csv,
    measure_kv_cache_and_activation_memory, time_from_first_to_second_token, time_to_first_token,
    tokens_per_second_and_inference_time, warmup_round, write_to_file,
)
from benchmarks.common.resources_logger_jetson import ResourcesLogger  # noqa: E402

DTYPE = torch.float16


def build_quantization_config(variant):
    if variant == "q8":
        return BitsAndBytesConfig(load_in_8bit=True)
    if variant == "q4":
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                  bnb_4bit_compute_dtype=DTYPE)
    return None


def benchmark_model(model_to_benchmark, args, label, bnb_config):
    directory_name = f"{args.num_gpus}x{args.gpu_name}"
    run_dir = f"{args.output_root}/{model_to_benchmark.rsplit('/', 1)[-1]}/{label}/{directory_name}"
    log_path = f"{run_dir}/process_log.txt"
    ensure_parent_dir(log_path)
    model = None
    logger = None
    try:
        write_to_file(f"{model_to_benchmark} | model setup/download...", log_path)

        hf_token = os.environ.get("HF_TOKEN")
        tokenizer = AutoTokenizer.from_pretrained(model_to_benchmark, token=hf_token)
        load_kwargs = dict(
            token=hf_token,
            torch_dtype=DTYPE,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
            device_map="cuda:0",
            ignore_mismatched_sizes=True,
        )
        if bnb_config is not None:
            load_kwargs["quantization_config"] = bnb_config
        model = load_causal_lm(model_to_benchmark, load_kwargs, lambda message: write_to_file(message, log_path))

        prec = get_model_precision(model)
        weights = get_weights_bytes(model)
        write_to_file(f"{model_to_benchmark} | dtype/precision: {prec} | weights: {weights}", log_path)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        squad = load_first_rows("rajpurkar/squad", args.samples, args.streaming)

        first = squad[0]
        warmup_round(model, tokenizer, SQUAD_PROMPT.format(context=first["context"], question=first["question"]),
                     model_to_benchmark, max_new_tokens=args.max_new_tokens)

        correct = 0
        n = 0
        write_to_file(f"{model_to_benchmark} | finished warmup, starting benchmarks", log_path)

        # On the Jetson devices the logger runs over the whole question loop
        logger = ResourcesLogger(filename=f"{run_dir}/gpu_logs.csv", new_file=True)
        logger.start()
        for i, ex in enumerate(squad):
            context = ex["context"]
            question = ex["question"]
            gold = ex["answers"]["text"][0] if ex["answers"]["text"] else ""

            if "gemma" in model_to_benchmark.lower():  # Gemma has no system role
                messages = [
                    {"role": "user", "content": f"Context:\n{SYSTEM_INSTRUCTION} {context}\n\nQuestion:\n{question}"}
                ]
            else:
                messages = [
                    {"role": "system", "content": SYSTEM_INSTRUCTION},
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{question}"}
                ]
            chat_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            device = embedding_device(model)
            inputs = tokenizer(chat_prompt, return_tensors="pt").to(device)

            memory_metrics = measure_kv_cache_and_activation_memory(model, inputs, DTYPE)
            memory_metrics_path = f"{run_dir}/llm_memory.csv"
            ensure_parent_dir(memory_metrics_path)
            log_memory_metrics_to_csv(memory_metrics, write_header_row=(i == 0), path=memory_metrics_path)
            del memory_metrics

            first_token_time = time_to_first_token(model, inputs)
            second_token_time = time_from_first_to_second_token(model, inputs, first_token_time)
            general_resources_path = f"{run_dir}/gpu_logs.csv"
            ensure_parent_dir(general_resources_path)
            inference_time, tokens_per_sec, generated_text, input_ids_length = tokens_per_second_and_inference_time(
                model, inputs, tokenizer, path=general_resources_path, is_new_run=(i == 0),
                logger_cls=None, max_new_tokens=args.max_new_tokens)

            correct += exact_match(generated_text, gold)
            n += 1

            llm_metrics_path = f"{run_dir}/llm_metrics.csv"
            llm_responses_path = f"{run_dir}/llm_responses.csv"
            ensure_parent_dir(llm_metrics_path)
            ensure_parent_dir(llm_responses_path)
            log_llm_metrics(first_token_time, second_token_time, tokens_per_sec, inference_time, generated_text,
                            input_ids_length, llm_metrics_path=llm_metrics_path, llm_responses_path=llm_responses_path,
                            is_new_run=(i == 0))

        logger.stop()
        logger = None
        acc = correct / max(n, 1)
        write_to_file(f"{model_to_benchmark} | SQuAD EM accuracy over {n} samples: {acc:.4f}", log_path)
        return True
    except Exception as e:
        if logger is not None:
            logger.stop()
        write_to_file(f"Something went wrong with model {model_to_benchmark}: {e}", log_path)
        return False
    finally:
        del model
        gc.collect()
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()
        if args.sleep_between_models:
            write_to_file(f"{model_to_benchmark} | Sleeping {args.sleep_between_models:g} seconds to flush VRAM/Swap...",
                          log_path)
            time.sleep(args.sleep_between_models)


def main(args=None):
    args = args or ARGS or parse_args()
    label = args.label or args.variant
    bnb_config = build_quantization_config(args.variant)
    failed = [m for m in args.models if not benchmark_model(m, args, label, bnb_config)]
    return 1 if failed else 0  # exit code 1 if at least one model failed (the errors are in the log files)


if __name__ == "__main__":
    sys.exit(main())
