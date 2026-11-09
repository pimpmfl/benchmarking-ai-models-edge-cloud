"""R-4B: benchmark procedure.

Differences to InternVL3 (``vlm_internvl.py``):

* loaded with ``AutoModel`` (remote code) in FP32 in all variants (also the 4-bit compute dtype is FP32),
  ``device_map="auto"``; separate environment (see the README)
* inputs from the processor chat template with ``thinking_mode="short"`` (non-thinking answers)
* 1 warm-up call with 8 new tokens; calls go to ``model.generate``
* the generated tokens are counted from the returned ids (prompt removed)
* KV cache measured with one forward pass of the whole model
* pruned checkpoints: the processor is loaded from ``YannQi/R-4B`` (``fix_mistral_regex=True``) and
  the image is passed as a list
"""
import gc
import time
import traceback

import torch

from benchmarks.common.vlm_utils import (
    _sync_all, ensure_parent_dir, get_model_precision, get_weights_bytes, log_llm_metrics,
    log_memory_metrics_to_csv, vqa_soft_accuracy, write_to_file,
)

BASE_MODEL_ID = "YannQi/R-4B"


def build_r4b_inputs(processor, model, image, question_text, thinking_mode="short", image_as_list=False):
    """Inputs as recommended by the R-4B model card (chat template with thinking_mode, then the processor)."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": f"Question: {question_text}\nAnswer with ONE short word or phrase only:",
                },
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        thinking_mode=thinking_mode,  # "short" = non-thinking, fastest and best for short VQA answers
    )

    inputs = processor(images=[image] if image_as_list else image, text=text, return_tensors="pt")

    # inputs on the embedding device (device_map="auto")
    device = model.get_input_embeddings().weight.device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    input_ids_length = int(inputs["input_ids"].shape[1])
    return inputs, input_ids_length


def time_to_first_token_r4b(model, inputs):
    _sync_all()
    start = time.time()
    with torch.inference_mode():
        _ = model.generate(**inputs, max_new_tokens=1, do_sample=True, temperature=0.2, top_p=0.9)
    _sync_all()
    return time.time() - start


def time_from_first_to_second_token_r4b(model, inputs, time_to_first):
    _sync_all()
    start = time.time()
    with torch.inference_mode():
        _ = model.generate(**inputs, max_new_tokens=2, do_sample=True, temperature=0.2, top_p=0.9)
    _sync_all()
    return time.time() - start - time_to_first


def tokens_per_second_and_inference_time_r4b(model, processor, inputs, input_ids_length, path, logger_cls,
                                             is_new_run=True, max_new_tokens=32):
    logger = logger_cls(filename=path, new_file=is_new_run)
    logger.start()

    _sync_all()
    start_time = time.time()

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True, temperature=0.2, top_p=0.9
        )

    _sync_all()
    end_time = time.time()
    logger.stop()

    # generated_ids contains prompt + answer
    output_ids = generated_ids[0][input_ids_length:]
    num_tokens = int(output_ids.shape[0])

    inference_time = end_time - start_time
    tokens_per_sec = num_tokens / max(inference_time, 1e-9)

    generated_text = processor.decode(
        output_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()

    return inference_time, tokens_per_sec, generated_text, input_ids_length


def measure_kv_cache_and_activation_memory_generic_vlm(model, inputs, dtype):
    """One prefill forward pass with use_cache=True; KV cache from outputs.past_key_values."""
    model_inputs = dict(inputs)
    model_inputs.pop("use_cache", None)

    baseline_allocated = {}
    if torch.cuda.is_available():
        for di in range(torch.cuda.device_count()):
            torch.cuda.synchronize(di)
            baseline_allocated[di] = torch.cuda.memory_allocated(di)
            torch.cuda.reset_peak_memory_stats(di)

    with torch.inference_mode():
        _sync_all()
        outputs = model(**model_inputs, use_cache=True, return_dict=True)
        _sync_all()

    past_key_values = getattr(outputs, "past_key_values", None)

    kv_measured_total_bytes = 0
    kv_measured_bytes_by_device = {}

    if past_key_values is not None:
        for layer_cache in past_key_values:
            for tensor in layer_cache[:2]:  # (K, V)
                if isinstance(tensor, torch.Tensor):
                    b = tensor.numel() * tensor.element_size()
                    kv_measured_total_bytes += b
                    devk = str(tensor.device)
                    kv_measured_bytes_by_device[devk] = kv_measured_bytes_by_device.get(devk, 0) + b

    # theoretical KV cache (text config if present)
    cfg = getattr(model.config, "text_config", model.config)
    N = int(model_inputs["input_ids"].shape[1])
    batch_size = int(model_inputs["input_ids"].shape[0])

    num_layers = int(getattr(cfg, "num_hidden_layers", 0))
    num_attention_heads = int(getattr(cfg, "num_attention_heads", 0))
    num_key_value_heads = int(getattr(cfg, "num_key_value_heads", num_attention_heads))
    head_dim = int(getattr(cfg, "hidden_size", 0)) // max(num_attention_heads, 1)
    element_size = torch.tensor([], dtype=dtype).element_size()

    kv_theoretical_total_bytes = num_layers * batch_size * N * num_key_value_heads * head_dim * 2 * element_size

    peak_growth_bytes_by_device = {}
    if torch.cuda.is_available():
        for di in range(torch.cuda.device_count()):
            torch.cuda.synchronize(di)
            peak = torch.cuda.max_memory_allocated(di)
            growth = max(0, peak - baseline_allocated.get(di, 0))
            peak_growth_bytes_by_device[f"cuda:{di}"] = growth

    activations_upper_bound_bytes_by_device = {
        dev: max(0, peak_growth_bytes_by_device.get(dev, 0) - kv_measured_bytes_by_device.get(dev, 0))
        for dev in peak_growth_bytes_by_device
    }

    return {
        "sequence_length": N,
        "kv_measured_total_bytes": int(kv_measured_total_bytes),
        "kv_theoretical_total_bytes": int(kv_theoretical_total_bytes),
        "kv_measured_bytes_by_device": {k: int(v) for k, v in kv_measured_bytes_by_device.items()},
        "peak_growth_bytes_by_device": {k: int(v) for k, v in peak_growth_bytes_by_device.items()},
        "activations_upper_bound_bytes_by_device": {k: int(v) for k, v in activations_upper_bound_bytes_by_device.items()},
        "kv_measured_total_human": str(int(kv_measured_total_bytes)),
        "kv_theoretical_total_human": str(int(kv_theoretical_total_bytes)),
    }


def build_quantization_config(variant, jetson=False):
    """bitsandbytes/HQQ configuration; with jetson=True, CPU offload of FP32 modules is allowed."""
    from transformers import BitsAndBytesConfig, HqqConfig
    extra = {"llm_int8_enable_fp32_cpu_offload": True} if jetson else {}
    if variant == "q8":
        return BitsAndBytesConfig(load_in_8bit=True, **extra)
    if variant == "q4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float32,
            **extra,
        )
    if variant == "q3":
        return HqqConfig(nbits=3, group_size=128)
    return None


def run(model_id, general_path, variant, logger_cls, limit=100, name_in_logs=None, token=None, jetson=False,
        streaming=True, max_new_tokens=32):
    """Benchmark one R-4B checkpoint and write the results to ``general_path`` (``False`` if it failed).

    ``streaming=False`` downloads the whole VQAv2 split and then takes the first ``limit`` rows (same rows as
    with streaming); ``max_new_tokens`` is the token limit of the timed answers (default 32).

    ``jetson=True``: CPU offload allowed in the bitsandbytes configuration, full traceback written to the
    log on errors.
    """
    from benchmarks.common.data import load_first_rows
    from transformers import AutoModel, AutoProcessor

    pruned = variant in ("p10", "p20", "p30")
    quantization_config = build_quantization_config(variant, jetson=jetson)
    name = name_in_logs or model_id
    general_logs_path = f"{general_path}/general_logs.txt"
    write_to_file(general_logs_path, f"{name} | model setup/download...")
    try:
        model = AutoModel.from_pretrained(
            model_id,
            token=token,
            torch_dtype=torch.float32,
            trust_remote_code=True,
            device_map="auto",
            quantization_config=quantization_config,  # passed also when None
            low_cpu_mem_usage=True
        ).eval()

        if pruned:  # the pruned checkpoints use the processor of the base model
            processor = AutoProcessor.from_pretrained(BASE_MODEL_ID, trust_remote_code=True, fix_mistral_regex=True)
        else:
            processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

        precision = get_model_precision(model)
        weights = get_weights_bytes(model)
        write_to_file(general_logs_path, f"{name} | dtype/precision: {precision} | weights: {weights}")

        vqa = load_first_rows("lmms-lab/VQAv2", limit, streaming)

        # warmup
        warm = vqa[0]
        warm_inputs, warm_input_len = build_r4b_inputs(processor, model, warm["image"], warm["question"],
                                                       thinking_mode="short", image_as_list=pruned)
        with torch.inference_mode():
            _ = model.generate(**warm_inputs, max_new_tokens=8, do_sample=True, temperature=0.2, top_p=0.9)

        correct_sum = 0.0
        n = 0

        write_to_file(general_logs_path, f"{name} | finished warmup, starting benchmarks")
        for i, ex in enumerate(vqa):
            question_text = ex["question"]
            answers = ex["answers"]
            image = ex["image"]

            inputs, input_ids_length = build_r4b_inputs(processor, model, image, question_text, thinking_mode="short",
                                                        image_as_list=pruned)

            # memory metrics (same columns as for the LLMs)
            memory_metrics = measure_kv_cache_and_activation_memory_generic_vlm(model, inputs, dtype=torch.float32)
            memory_metrics_path = f"{general_path}/llm_memory.csv"
            ensure_parent_dir(memory_metrics_path)
            log_memory_metrics_to_csv(memory_metrics, write_header_row=(i == 0), path=memory_metrics_path)

            first_token_time = time_to_first_token_r4b(model, inputs)
            second_token_time = time_from_first_to_second_token_r4b(model, inputs, first_token_time)

            general_resources_path = f"{general_path}/gpu_logs.csv"
            ensure_parent_dir(general_resources_path)

            inference_time, tokens_per_sec, generated_text, input_ids_length = tokens_per_second_and_inference_time_r4b(
                model, processor, inputs, input_ids_length, path=general_resources_path, logger_cls=logger_cls,
                is_new_run=(i == 0), max_new_tokens=max_new_tokens
            )

            score = vqa_soft_accuracy(generated_text, answers)
            correct_sum += score
            n += 1

            llm_metrics_path = f"{general_path}/llm_metrics.csv"
            llm_responses_path = f"{general_path}/llm_responses.csv"
            ensure_parent_dir(llm_metrics_path)
            ensure_parent_dir(llm_responses_path)

            log_llm_metrics(
                first_token_time, second_token_time,
                tokens_per_sec, inference_time,
                generated_text, input_ids_length,
                llm_metrics_path=llm_metrics_path,
                llm_responses_path=llm_responses_path,
                is_new_run=(i == 0),
            )

        acc = correct_sum / max(n, 1)
        write_to_file(general_logs_path, f"{name} | VQAv2 soft accuracy over {n} samples: {acc:.4f}")

        del model
        gc.collect()
        for di in range(torch.cuda.device_count()):
            with torch.cuda.device(di):
                torch.cuda.empty_cache()
    except Exception as e:
        if jetson:
            error_trace = traceback.format_exc()
            write_to_file(general_logs_path, f"Crash Traceback for {name}:\n{error_trace}")
            print(error_trace)
        else:
            write_to_file(general_logs_path, f"Something went wrong with model: {name}: {e}")
        return False
    return True
