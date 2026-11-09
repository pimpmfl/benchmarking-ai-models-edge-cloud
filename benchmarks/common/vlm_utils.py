"""Helpers shared by the VLM benchmarks (GPU and Jetson): model information, CSV logging and the
VQAv2 soft accuracy.

Output files written per run (same columns as the LLM benchmarks):

    llm_metrics.csv    first_token_time, second_token_time, tokens_per_sec, inference_time, input_ids_length
    llm_responses.csv  generated_text
    llm_memory.csv     KV cache measurement per question (one prefill forward pass)
"""
import csv
import json
import os
import re
import string
from collections import Counter, defaultdict

import torch


# -------------------------
# model information
# -------------------------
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
    """Size of the weights in total and per device. Shared/tied parameters are counted once (data_ptr())."""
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


def _sync_all():
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


# -------------------------
# CSV / text logging
# -------------------------
def log_memory_metrics_to_csv(memory_metrics_dict, write_header_row=True, path="llm_memory.csv"):
    """Append one row of memory metrics. Per-device dicts are stored as JSON strings."""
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


def ensure_parent_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def write_to_file(path: str, *args, sep=" ", end="\n"):
    ensure_parent_dir(path)
    with open(path, "a", encoding="utf-8") as f:
        f.write(sep.join(map(str, args)) + end)


# -------------------------
# VQAv2 soft accuracy
# -------------------------
def normalize_vqa(text: str) -> str:
    if text is None:
        return ""

    text = text.lower().strip()

    # remove wrapper words that models sometimes still output, e.g. "Answer: down"
    text = re.sub(r"^(answer|final answer)\s*:\s*", "", text)

    # keep only the first line (models sometimes add extra lines)
    text = text.split("\n")[0].strip()

    # remove punctuation (.,!? etc)
    text = text.translate(str.maketrans("", "", string.punctuation))

    # collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def vqa_soft_accuracy(pred: str, answers):
    """min(1, matching annotator answers / 3); ``answers`` is the VQAv2 list of (usually 10) dicts {"answer": ...}."""
    pred_n = normalize_vqa(pred)

    match_count = 0
    for a in answers:
        gt = a["answer"] if isinstance(a, dict) and "answer" in a else str(a)
        if normalize_vqa(gt) == pred_n:
            match_count += 1

    return min(1.0, match_count / 3.0)


VQA_PROMPT = "<image>\nQuestion: {question}\nAnswer with ONE short word or phrase only:"
