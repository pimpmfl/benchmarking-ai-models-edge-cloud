#!/usr/bin/env python3
"""LLM benchmark on discrete NVIDIA GPUs (one or more GPUs of the same type).

For every model, the first ``--samples`` questions of the SQuAD v1.1 validation split are answered.
By default SQuAD is streamed, so only the questions that are used are downloaded (``--no-streaming``
downloads the whole split first; same questions in the same order).
Per question the script logs the KV cache size, TTFT, TTST, inference time, tokens per second and
the answer; the resource logger records power, utilization and memory during the answer.

Output (one folder per model, variant and setup):

    <output-root>/<model folder name>/<label>/<num_gpus>x<gpu_name>/
        process_log.txt   precision, weights, EM accuracy, errors
        llm_metrics.csv   first_token_time, second_token_time, tokens_per_sec, inference_time, input_ids_length
        llm_responses.csv generated_text
        llm_memory.csv    KV cache measurement per question
        gpu_logs.csv      nvidia-smi + psutil rows (only during the answers)

Usage:

    python benchmarks/gpu/llm_benchmark.py 1 L40S --variant q0 --models meta-llama/Llama-3.2-1B-Instruct
    python benchmarks/gpu/llm_benchmark.py 4 2070 --variant q4 --models Qwen/Qwen2.5-1.5B-Instruct
    python benchmarks/gpu/llm_benchmark.py 1 L40S --variant q3 --models checkpoints/gptq/meta-llama/Llama-3.2-1B-Instruct-gptqmodel-3bit
    python benchmarks/gpu/llm_benchmark.py 1 L40S --variant pruning --models checkpoints/pruned/llm/meta-llama__Llama-3.2-1B-Instruct_p10

Variants:
    q0       uncompressed model (BF16 on GPUs with compute capability >= 8, otherwise FP16)
    q8       bitsandbytes LLM.int8() (load_in_8bit=True)
    q4       bitsandbytes NF4 with double quantization
    q3       GPTQ checkpoint created with compression/quantization/quantize_gptq_llm.py
    pruning  checkpoint created with compression/pruning/prune_llm.py (prune_phi3.py for Phi-3)
    kd       merged student checkpoint from compression/distillation/llm
For q3, pruning and kd no quantization_config is passed to ``from_pretrained`` (passing ``None``
would overwrite the GPTQ configuration stored in the checkpoint).

Gated models (Llama, Gemma) need a Hugging Face token in the environment variable HF_TOKEN.
"""
import argparse
import gc
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402
from benchmarks.common import check_visible_gpus  # noqa: E402
from benchmarks.common.data import load_first_rows  # noqa: E402
from transformers import AutoTokenizer, BitsAndBytesConfig  # noqa: E402

from benchmarks.common.llm_utils import (  # noqa: E402
    SQUAD_PROMPT, SYSTEM_INSTRUCTION, embedding_device, ensure_parent_dir, exact_match, get_model_precision,
    get_weights_bytes, load_causal_lm, log_llm_metrics, log_memory_metrics_to_csv,
    measure_kv_cache_and_activation_memory, pick_runtime_dtype, time_from_first_to_second_token, time_to_first_token,
    tokens_per_second_and_inference_time, warmup_round, write_to_file,
)
from benchmarks.common.resources_logger import ResourcesLogger  # noqa: E402

VARIANTS = ["q0", "q8", "q4", "q3", "pruning", "kd"]


def build_quantization_config(variant):
    """bitsandbytes configuration for q8/q4, ``None`` (= argument not passed) for all other variants."""
    if variant == "q8":
        return BitsAndBytesConfig(load_in_8bit=True)
    if variant == "q4":
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                  bnb_4bit_compute_dtype=pick_runtime_dtype())
    return None


def benchmark_model(model_to_benchmark, args, label, bnb_config, logger_kwargs):
    multiple_gpus = args.num_gpus > 1
    directory_name = f"{args.num_gpus}x{args.gpu_name}"
    run_dir = f"{args.output_root}/{model_to_benchmark.rsplit('/', 1)[-1]}/{label}/{directory_name}"
    log_path = f"{run_dir}/process_log.txt"
    ensure_parent_dir(log_path)

    def log(message):
        write_to_file(message, log_path)

    model = None
    try:
        log(f"{model_to_benchmark} | model setup/download...")

        hf_token = os.environ.get("HF_TOKEN")
        tokenizer = AutoTokenizer.from_pretrained(model_to_benchmark, token=hf_token)
        dtype = pick_runtime_dtype()
        load_kwargs = dict(
            token=hf_token,
            torch_dtype=dtype,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
            device_map="auto" if multiple_gpus else "cuda",
            ignore_mismatched_sizes=True,
        )
        if bnb_config is not None:
            load_kwargs["quantization_config"] = bnb_config
        model = load_causal_lm(model_to_benchmark, load_kwargs, log)

        prec = get_model_precision(model)
        weights = get_weights_bytes(model)
        log(f"{model_to_benchmark} | dtype/precision: {prec} | weights: {weights}")

        if tokenizer.pad_token is None:  # avoid warnings
            tokenizer.pad_token = tokenizer.eos_token

        squad = load_first_rows("rajpurkar/squad", args.samples, args.streaming)

        first = squad[0]
        warmup_round(model, tokenizer, SQUAD_PROMPT.format(context=first["context"], question=first["question"]),
                     model_to_benchmark, max_new_tokens=args.max_new_tokens)

        correct = 0
        n = 0
        log(f"{model_to_benchmark} | finished warmup, starting benchmarks")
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

            memory_metrics = measure_kv_cache_and_activation_memory(model, inputs, dtype)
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
                logger_cls=ResourcesLogger, max_new_tokens=args.max_new_tokens, logger_kwargs=logger_kwargs)

            correct += exact_match(generated_text, gold)
            n += 1

            llm_metrics_path = f"{run_dir}/llm_metrics.csv"
            llm_responses_path = f"{run_dir}/llm_responses.csv"
            ensure_parent_dir(llm_metrics_path)
            ensure_parent_dir(llm_responses_path)
            log_llm_metrics(first_token_time, second_token_time, tokens_per_sec, inference_time, generated_text,
                            input_ids_length, llm_metrics_path=llm_metrics_path, llm_responses_path=llm_responses_path,
                            is_new_run=(i == 0))

        acc = correct / max(n, 1)
        log(f"{model_to_benchmark} | SQuAD EM accuracy over {n} samples: {acc:.4f}")
        return True
    except Exception as e:
        log(f"Something went wrong with model {model_to_benchmark}: {e}")
        return False
    finally:
        del model
        gc.collect()
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("num_gpus", type=int,
                   help="number of GPUs; must equal the number of visible GPUs (CUDA_VISIBLE_DEVICES)")
    p.add_argument("gpu_name", help="GPU label used in the output folder, e.g. L40S, 2070, 4090, A100")
    p.add_argument("--models", nargs="+", required=True, help="Hugging Face IDs or local checkpoint folders")
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--label", help="name of the variant folder (default: the variant name)")
    p.add_argument("--output-root", default="results/llm")
    p.add_argument("--samples", type=int, default=100, help="number of SQuAD validation questions (default 100)")
    p.add_argument("--streaming", action=argparse.BooleanOptionalAction, default=True,
                   help="stream the dataset and read only the first --samples rows (default); --no-streaming downloads "
                        "the whole split first (same rows in the same order)")
    p.add_argument("--max-new-tokens", type=int, default=256,
                   help="token limit of the warm-up and of the answers (default 256)")
    p.add_argument("--visible-gpus-only", action="store_true",
                   help="log only the GPUs listed in CUDA_VISIBLE_DEVICES (for machines where nvidia-smi shows more "
                        "GPUs than the run uses)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    check_visible_gpus(args.num_gpus)
    label = args.label or args.variant
    bnb_config = build_quantization_config(args.variant)
    logger_kwargs = {"visible_devices_only": True} if args.visible_gpus_only else None
    failed = [m for m in args.models if not benchmark_model(m, args, label, bnb_config, logger_kwargs)]
    return 1 if failed else 0  # exit code 1 if at least one model failed (the errors are in the log files)


if __name__ == "__main__":
    sys.exit(main())
