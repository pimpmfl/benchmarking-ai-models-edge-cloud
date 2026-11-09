"""Measurement helpers for the LLM benchmarks (discrete GPUs and Jetson devices).

All LLM benchmarks use the same procedure per SQuAD v1.1 question:

1. ``measure_kv_cache_and_activation_memory``: one prefill forward pass with ``use_cache=True``;
   the size of the returned key/value tensors is the KV cache metric.
2. ``time_to_first_token``: ``generate`` with exactly one new token (wall-clock time, all GPUs
   synchronized before and after).
3. ``time_from_first_to_second_token``: ``generate`` with exactly two new tokens minus the time of
   step 2.
4. ``tokens_per_second_and_inference_time``: the complete answer (greedy decoding, up to
   ``max_new_tokens`` tokens). On the GPUs, the resource logger only runs during this call.

The token limit of the warm-up and of the answers is the parameter ``max_new_tokens``.
"""
import csv
import json
import os
import re
import string
import time
from collections import Counter, defaultdict

import torch

SYSTEM_INSTRUCTION = "Answer with a SHORT PHRASE copied from the context. Output ONLY the phrase (no extra words, no punctuation)."

SQUAD_PROMPT = (
    "Context: {context}\n\n"
    "Question: {question}\n\n"
    "Answer with a short phrase."
)


# --------------------------------------------------------------------------- general helpers
def write_to_file(message: str, path: str):
    """Append a timestamped message to a text file and print it."""
    print(message)
    with open(path, "a") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")


def ensure_parent_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _sync_all():
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


def embedding_device(model):
    return model.get_input_embeddings().weight.device


def bytes_to_human_readable(byte_count: int) -> str:
    """Format a number of bytes as an IEC string (KiB, MiB, GiB, ...)."""
    value = float(byte_count)
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if value < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TiB"


def get_dtype_element_size_bytes(dtype) -> int:
    return torch.tensor([], dtype=dtype).element_size()


def pick_runtime_dtype():
    """BF16 on GPUs with compute capability >= 8 (Ampere and newer), otherwise FP16."""
    if not torch.cuda.is_available():
        return torch.float32
    min_major = min(torch.cuda.get_device_capability(i)[0] for i in range(torch.cuda.device_count()))
    return torch.bfloat16 if min_major >= 8 else torch.float16


def load_causal_lm(model_id, load_kwargs, log):
    """``AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)``, in eval mode.

    The models are loaded with SDPA attention. If the model class does not support SDPA in the installed
    Transformers version (e.g. Gemma 2 in newer versions), the model is loaded with eager attention instead
    and ``log`` gets a message about it.
    """
    from transformers import AutoModelForCausalLM
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs).eval()
    except Exception as e:
        if load_kwargs.get("attn_implementation") != "sdpa" or "scaled_dot_product_attention" not in str(e):
            raise
    log(f"{model_id} | SDPA attention is not supported for this model in this Transformers version, "
        f"loading it with eager attention")
    return AutoModelForCausalLM.from_pretrained(model_id, **{**load_kwargs, "attn_implementation": "eager"}).eval()


# --------------------------------------------------------------------------- KV cache metric
def compute_theoretical_kv_cache_bytes(config, batch_size: int, sequence_length: int, kv_dtype=None) -> int:
    """layers * batch * seq_len * num_key_value_heads * head_dim * 2 (K and V) * bytes_per_element"""
    num_layers = int(getattr(config, "num_hidden_layers", 0))
    num_attention_heads = int(getattr(config, "num_attention_heads", 0))
    num_key_value_heads = int(getattr(config, "num_key_value_heads", num_attention_heads))  # GQA-aware
    head_dim = int(getattr(config, "hidden_size", 0)) // max(num_attention_heads, 1)

    if kv_dtype is None:
        kv_dtype = getattr(config, "kv_cache_dtype", None) or getattr(config, "torch_dtype", torch.float16)
    element_size = get_dtype_element_size_bytes(kv_dtype)

    return num_layers * batch_size * sequence_length * num_key_value_heads * head_dim * 2 * element_size


def get_kv_cache_size_from_past_key_values(past_key_values):
    """Sum the sizes of the K and V tensors. Returns (total_bytes, bytes_by_device)."""
    total_bytes = 0
    bytes_by_device = {}
    if past_key_values is None:
        return 0, {}

    for layer_cache in past_key_values:  # typically (K, V, ...)
        for tensor in layer_cache[:2]:   # only K and V
            if isinstance(tensor, torch.Tensor):
                size_bytes = tensor.numel() * tensor.element_size()
                total_bytes += size_bytes
                device_key = str(tensor.device)
                bytes_by_device[device_key] = bytes_by_device.get(device_key, 0) + size_bytes
    return total_bytes, bytes_by_device


def measure_kv_cache_and_activation_memory(model, model_inputs, dtype):
    """Run one prefill forward pass (use_cache=True) and return the KV cache and memory figures."""
    sequence_length = int(model_inputs["input_ids"].shape[1])
    batch_size = int(model_inputs["input_ids"].shape[0])

    # baseline memory with the weights already loaded
    baseline_allocated_bytes_by_device_index = {}
    if torch.cuda.is_available():
        for device_index in range(torch.cuda.device_count()):
            torch.cuda.synchronize(device_index)
            baseline_allocated_bytes_by_device_index[device_index] = torch.cuda.memory_allocated(device_index)
            torch.cuda.reset_peak_memory_stats(device_index)

    # prefill forward pass to materialize past_key_values
    with torch.inference_mode():
        _sync_all()
        outputs = model(**model_inputs, use_cache=True)
        _sync_all()

    past_key_values = getattr(outputs, "past_key_values", None)
    kv_measured_total_bytes, kv_measured_bytes_by_device = get_kv_cache_size_from_past_key_values(past_key_values)

    kv_theoretical_total_bytes = compute_theoretical_kv_cache_bytes(
        model.config, batch_size, sequence_length, kv_dtype=dtype
    )

    # peak memory growth during the forward pass
    peak_growth_bytes_by_device = {}
    if torch.cuda.is_available():
        for device_index in range(torch.cuda.device_count()):
            torch.cuda.synchronize(device_index)
            peak_bytes = torch.cuda.max_memory_allocated(device_index)
            growth = max(0, peak_bytes - baseline_allocated_bytes_by_device_index.get(device_index, 0))
            peak_growth_bytes_by_device[f"cuda:{device_index}"] = growth

    # upper bound for activations/workspaces
    activations_upper_bound_bytes_by_device = {
        device_key: max(0, peak_growth_bytes_by_device.get(device_key, 0) - kv_measured_bytes_by_device.get(device_key, 0))
        for device_key in peak_growth_bytes_by_device
    }

    return {
        "sequence_length": sequence_length,
        "kv_measured_total_bytes": kv_measured_total_bytes,
        "kv_measured_total_human": bytes_to_human_readable(kv_measured_total_bytes),
        "kv_measured_bytes_by_device": kv_measured_bytes_by_device,
        "kv_measured_bytes_by_device_human": {k: bytes_to_human_readable(v) for k, v in kv_measured_bytes_by_device.items()},
        "kv_theoretical_total_bytes": kv_theoretical_total_bytes,
        "kv_theoretical_total_human": bytes_to_human_readable(kv_theoretical_total_bytes),
        "peak_growth_bytes_by_device": peak_growth_bytes_by_device,
        "peak_growth_bytes_by_device_human": {k: bytes_to_human_readable(v) for k, v in peak_growth_bytes_by_device.items()},
        "activations_upper_bound_bytes_by_device": activations_upper_bound_bytes_by_device,
        "activations_upper_bound_bytes_by_device_human": {k: bytes_to_human_readable(v) for k, v in activations_upper_bound_bytes_by_device.items()},
    }


def log_memory_metrics_to_csv(memory_metrics_dict, write_header_row=True, path="llm_memory.csv"):
    """Append one row of memory metrics (per-device values as JSON strings) to llm_memory.csv."""
    with open(path, "a", newline="") as file_handle:
        writer = csv.writer(file_handle)
        if write_header_row:
            writer.writerow([
                "sequence_length",
                "kv_measured_total_bytes",
                "kv_theoretical_total_bytes",
                "kv_measured_bytes_by_device_json",
                "peak_growth_bytes_by_device_json",
                "activations_upper_bound_bytes_by_device_json",
                "kv_measured_total_human",
                "kv_theoretical_total_human",
            ])
        writer.writerow([
            memory_metrics_dict["sequence_length"],
            memory_metrics_dict["kv_measured_total_bytes"],
            memory_metrics_dict["kv_theoretical_total_bytes"],
            json.dumps(memory_metrics_dict["kv_measured_bytes_by_device"]),
            json.dumps(memory_metrics_dict["peak_growth_bytes_by_device"]),
            json.dumps(memory_metrics_dict["activations_upper_bound_bytes_by_device"]),
            memory_metrics_dict["kv_measured_total_human"],
            memory_metrics_dict["kv_theoretical_total_human"],
        ])


# --------------------------------------------------------------------------- prompts and timing
def warmup_round(model, tokenizer, message, model_to_benchmark, max_new_tokens=256):
    """Two complete generations on the first question to keep one-time costs out of the measurements."""
    if "gemma" in model_to_benchmark.lower():
        messages = [{"role": "user", "content": f"Context:\n{SYSTEM_INSTRUCTION} {message}"}]
    else:
        messages = [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": message},
        ]
    chat_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    device = embedding_device(model)
    inputs = tokenizer(chat_prompt, return_tensors="pt").to(device)

    with torch.inference_mode():
        for _ in range(2):
            _sync_all()
            _ = model.generate(
                **inputs,
                use_cache=True,
                min_new_tokens=1,
                max_new_tokens=max_new_tokens,
                num_beams=1,
                do_sample=False
            )
            _sync_all()
    return


def time_to_first_token(model, inputs):
    _sync_all()
    start = time.time()
    with torch.inference_mode():
        _ = model.generate(
            **inputs,
            use_cache=True,
            min_new_tokens=1,
            max_new_tokens=1,
            num_beams=1,
            do_sample=False
        )
    _sync_all()
    return time.time() - start


def time_from_first_to_second_token(model, inputs, time_to_first):
    _sync_all()
    start = time.time()
    with torch.inference_mode():
        _ = model.generate(
            **inputs,
            use_cache=True,
            min_new_tokens=2,
            max_new_tokens=2,
            num_beams=1,
            do_sample=False
        )
    _sync_all()
    return time.time() - start - time_to_first


def tokens_per_second_and_inference_time(model, inputs, tokenizer, path, is_new_run=True,
                                         logger_cls=None, max_new_tokens=256, logger_kwargs=None):
    """Generate the complete answer and measure inference time and tokens per second.

    If ``logger_cls`` is given (GPU runs), a resource logger writes to ``path`` during this call
    only. The Jetson benchmark passes ``None`` because its logger runs over the whole question loop.
    """
    logger = None
    if logger_cls is not None:
        logger = logger_cls(filename=path, new_file=is_new_run, **(logger_kwargs or {}))
        logger.start()

    _sync_all()
    start_time = time.time()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            use_cache=True,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False
        )
    _sync_all()
    end_time = time.time()
    if logger is not None:
        logger.stop()

    full_ids = outputs[0]
    input_ids_length = inputs["input_ids"].shape[1]
    generated_ids = full_ids[input_ids_length:]

    num_tokens = int(generated_ids.shape[0])
    inference_time = end_time - start_time
    tokens_per_sec = num_tokens / inference_time

    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return inference_time, tokens_per_sec, generated_text, input_ids_length


def log_llm_metrics(first_token_time, second_token_time, tokens_per_sec, inference_time, generated_text,
                    input_ids_length, llm_metrics_path, llm_responses_path, is_new_run=True):
    with open(llm_metrics_path, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new_run:
            writer.writerow(["first_token_time", "second_token_time", "tokens_per_sec", "inference_time", "input_ids_length"])
        writer.writerow([first_token_time, second_token_time, tokens_per_sec, inference_time, input_ids_length])

    with open(llm_responses_path, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new_run:
            writer.writerow(["generated_text"])
        writer.writerow([generated_text])


# --------------------------------------------------------------------------- model information
def get_model_precision(model):
    info = {}
    info["config_dtype"] = str(getattr(model.config, "torch_dtype", None))
    info["loaded_in_8bit"] = bool(getattr(model, "is_loaded_in_8bit", False))
    info["loaded_in_4bit"] = bool(getattr(model, "is_loaded_in_4bit", False))

    p_dtypes = Counter(p.dtype for p in model.parameters())
    b_dtypes = Counter(b.dtype for b in model.buffers())
    info["param_dtypes"] = {str(k): v for k, v in p_dtypes.items()}
    info["buffer_dtypes"] = {str(k): v for k, v in b_dtypes.items()}
    info["dominant_param_dtype"] = str(p_dtypes.most_common(1)[0][0]) if p_dtypes else None

    devices = {str(p.device) for p in model.parameters()}
    info["devices"] = sorted(devices)
    info["hf_device_map"] = getattr(model, "hf_device_map", None)
    return info


def bytes_to_str(n: int) -> str:
    for u in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if n < 1024 or u == "TiB":
            return f"{n:.2f} {u}"
        n /= 1024
    return f"{n:.2f} TiB"


def get_weights_bytes(model):
    """Total size of all parameter tensors (shared/tied tensors counted once).

    Note: GPTQ (3-bit) checkpoints store the quantized weights as buffers, so this value only covers
    the remaining parameters for them; use the size of the checkpoint files instead.
    """
    seen = set()
    total_bytes = 0
    by_device = defaultdict(int)

    for p in model.parameters():
        if not hasattr(p, "data") or p.data is None:
            continue
        key = (p.data_ptr(), p.numel(), p.dtype)
        if key in seen:
            continue
        seen.add(key)

        b = p.numel() * p.element_size()
        total_bytes += b
        by_device[str(p.device)] += b

    return {
        "total_bytes": int(total_bytes),
        "total_bytes_human": bytes_to_str(total_bytes),
        "by_device_bytes": {k: int(v) for k, v in by_device.items()},
        "by_device_human": {k: bytes_to_str(v) for k, v in by_device.items()},
    }


# --------------------------------------------------------------------------- SQuAD exact match
_def_art = re.compile(r"\b(a|an|the)\b", flags=re.IGNORECASE)


def _normalize(text: str) -> str:
    text = text.lower()
    text = _def_art.sub(" ", text)                                           # remove articles
    text = "".join(ch for ch in text if ch not in set(string.punctuation))  # strip ASCII punctuation
    return " ".join(text.split())                                            # collapse whitespace


_ANSWER_PREFIX = re.compile(r"^(answer|final answer)\s*:\s*", flags=re.IGNORECASE)


def exact_match(pred: str, gold: str) -> int:
    """Exact match with the first gold answer, after the SQuAD normalization (``_normalize``).

    A leading "Answer:" or "Final answer:" is removed first (same rule as in ``normalize_vqa`` of
    ``vlm_utils.py``).
    """
    pred = _ANSWER_PREFIX.sub("", pred.strip())
    return int(_normalize(pred) == _normalize(gold))
