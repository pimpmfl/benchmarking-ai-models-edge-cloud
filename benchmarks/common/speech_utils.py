"""Helpers and benchmark loop shared by the speech recognition benchmarks (GPU and Jetson).

The model-specific parts (extra ``generate`` arguments, decoding of the output) are passed in
through a model adapter (``benchmarks/models/speech.py``).

Per audio sample the loop measures TTFT, TTST, inference time, tokens per second and the WER on
the first 100 samples of the LibriSpeech "clean" validation split. Output files in ``general_path``:

    general_logs.txt   precision, weights, reference/hypothesis/WER per sample, overall WER
    gpu_logs.csv       resource logger rows (only during the transcriptions)
    llm_metrics.csv    first_token_time, second_token_time, tokens_per_sec, inference_time, audio_seconds
    llm_responses.csv  generated_text
"""
import csv
import os
import re
import time
from collections import Counter, defaultdict

import torch


def ensure_parent_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def write_to_file(path: str, *args, sep=" ", end="\n"):
    ensure_parent_dir(path)
    with open(path, "a", encoding="utf-8") as f:
        f.write(sep.join(map(str, args)) + end)


def log_llm_metrics(first_token_time, second_token_time, tokens_per_sec, inference_time, generated_text, audio_seconds,
                    llm_metrics_path, llm_responses_path, is_new_run=True):
    with open(llm_metrics_path, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new_run:
            writer.writerow(["first_token_time", "second_token_time", "tokens_per_sec", "inference_time", "audio_seconds"])

        writer.writerow([first_token_time, second_token_time, tokens_per_sec, inference_time, audio_seconds])

    with open(llm_responses_path, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new_run:
            writer.writerow(["generated_text"])
        writer.writerow([generated_text])


def _sync_all():
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


def normalize_asr_text(s: str) -> str:
    """Lower case, remove punctuation except apostrophes, collapse whitespace (applied before the WER)."""
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def bytes_to_str(n: int) -> str:
    for u in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if n < 1024 or u == "TiB":
            return f"{n:.2f} {u}"
        n /= 1024
    return f"{n:.2f} TiB"


def get_model_precision(model):
    info = {}
    info["config_dtype"] = str(getattr(model.config, "torch_dtype", None))
    info["loaded_in_8bit"] = bool(getattr(model, "is_loaded_in_8bit", False))
    info["loaded_in_4bit"] = bool(getattr(model, "is_loaded_in_4bit", False))

    p_dtypes = Counter(p.dtype for p in model.parameters())
    info["dominant_param_dtype"] = str(p_dtypes.most_common(1)[0][0]) if p_dtypes else None

    devices = {str(p.device) for p in model.parameters()}
    info["devices"] = sorted(devices)
    info["hf_device_map"] = getattr(model, "hf_device_map", None)

    return info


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
        "total_bytes_human": bytes_to_str(total_bytes),
        "by_device_human": {k: bytes_to_str(v) for k, v in by_device.items()},
    }


def time_to_first_token(model, inputs, gen_kwargs):
    _sync_all()
    start = time.time()
    with torch.inference_mode():
        _sync_all()
        _ = model.generate(**inputs, max_new_tokens=1, **gen_kwargs)
        _sync_all()
    return time.time() - start


def time_from_first_to_second_token(model, inputs, time_to_first, gen_kwargs):
    """Duration of a 2-token generate call minus the TTFT measured in a separate 1-token call."""
    _sync_all()
    start = time.time()
    with torch.inference_mode():
        _sync_all()
        _ = model.generate(**inputs, max_new_tokens=2, **gen_kwargs)
        _sync_all()
    return time.time() - start - time_to_first


def tokens_per_second_and_inference_time(model, inputs, path, adapter, processor, logger_cls, is_new_run=True,
                                         max_new_tokens=None):
    """Timed transcription; ``max_new_tokens=None`` uses the token limit of the model (``adapter.max_new_tokens``)."""
    if max_new_tokens is None:
        max_new_tokens = adapter.max_new_tokens
    # --- timed region begins ---
    logger = logger_cls(filename=path, new_file=is_new_run)
    logger.start()

    _sync_all()
    start_time = time.time()

    with torch.inference_mode():
        generate_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.2,
                                      top_p=0.9, **adapter.gen_kwargs)

    _sync_all()
    end_time = time.time()

    logger.stop()
    # --- timed region ends ---

    inference_time = end_time - start_time

    response, num_tokens = adapter.decode(processor, generate_ids, inputs)
    tokens_per_sec = num_tokens / max(inference_time, 1e-9)

    return inference_time, tokens_per_sec, response


def run_speech_benchmark(model, processor, adapter, general_path, logger_cls, prepare_inputs, number_of_samples=100,
                         max_new_tokens=None):
    """Benchmark loop (identical for all speech models, GPUs and Jetson devices).

    LibriSpeech is streamed, so only the first ``number_of_samples`` recordings are downloaded.
    ``max_new_tokens=None`` uses the token limit of the model (SpeechT5 128, SeamlessM4T v2 and Qwen2-Audio 32).
    """
    import evaluate
    import librosa
    from datasets import load_dataset

    general_logs_path = f"{general_path}/general_logs.txt"
    device = model.get_input_embeddings().weight.device

    precision = get_model_precision(model)
    weights = get_weights_bytes(model)

    write_to_file(general_logs_path, f"Precision: {precision}")
    write_to_file(general_logs_path, f"Weights: {weights}")

    # Every generate call passes max_new_tokens. A max_length in the generation config of the model (SpeechT5: 450)
    # does not change the output, but Transformers warns about the two settings in every call.
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None and getattr(generation_config, "max_length", None) is not None:
        generation_config.max_length = None

    dataset = load_dataset("openslr/librispeech_asr", "clean", split="validation", streaming=True)
    wer_metric = evaluate.load("wer")

    wers = []

    for i, sample in enumerate(dataset.take(number_of_samples), start=1):
        audio_array = sample["audio"]["array"]
        sampling_rate = sample["audio"]["sampling_rate"]
        ref = sample["text"]

        target_sampling_rate = adapter.target_sampling_rate(processor)
        if sampling_rate != target_sampling_rate:
            write_to_file(general_logs_path, f"sampling rate and target rate not the same... sampling: {sampling_rate}/target: {target_sampling_rate}")
            audio_array = librosa.resample(audio_array, orig_sr=sampling_rate, target_sr=target_sampling_rate)

        inputs = prepare_inputs(processor, audio_array, target_sampling_rate, device)

        # warmup
        if i == 1:
            _ = time_to_first_token(model, inputs, adapter.gen_kwargs)

        ttfs = time_to_first_token(model, inputs, adapter.gen_kwargs)
        ttst = time_from_first_to_second_token(model, inputs, ttfs, adapter.gen_kwargs)

        gpu_logs_path = f"{general_path}/gpu_logs.csv"
        ensure_parent_dir(gpu_logs_path)
        inference_time, tokens_per_sec, response = tokens_per_second_and_inference_time(
            model, inputs, path=gpu_logs_path, adapter=adapter, processor=processor, logger_cls=logger_cls,
            is_new_run=(i == 1), max_new_tokens=max_new_tokens)
        audio_seconds = float(len(audio_array) / target_sampling_rate)

        llm_metrics_path = f"{general_path}/llm_metrics.csv"
        llm_responses_path = f"{general_path}/llm_responses.csv"
        ensure_parent_dir(llm_metrics_path)
        ensure_parent_dir(llm_responses_path)
        log_llm_metrics(ttfs, ttst, tokens_per_sec, inference_time, response, audio_seconds,
                        llm_metrics_path=llm_metrics_path, llm_responses_path=llm_responses_path, is_new_run=(i == 1))

        ref_n = normalize_asr_text(ref)
        hyp_n = normalize_asr_text(response)
        wer = wer_metric.compute(predictions=[hyp_n], references=[ref_n])
        write_to_file(general_logs_path, f"\nExpected: {ref_n}\nActual: {hyp_n}\nWER: {wer}\n")
        wers.append(wer)

    overall_wer = sum(wers) / max(len(wers), 1)

    write_to_file(general_logs_path, "\n====================")
    write_to_file(general_logs_path, f"Overall WER over {len(wers)} samples: {overall_wer:.4f}")
    return overall_wer
