"""Ovis2-16B: benchmark procedure.

Differences to InternVL3 (``vlm_internvl.py``):

* loaded with ``AutoModelForCausalLM`` (remote code), ``multimodal_max_length=32768`` and ``device_map="auto"``
* inputs from ``model.preprocess_inputs`` with up to 12 image partitions; calls go to ``model.generate``
* 2 warm-up calls with 8 new tokens
* TTST is clipped at 0 (``max(0, t2 - TTFT)``)
* the generated tokens are counted from the returned ids (prompt removed)
* KV cache measured with one forward pass of the whole model (``labels`` set to -100)
"""
import gc
import time

import torch

from benchmarks.common.vlm_utils import (
    VQA_PROMPT, _sync_all, ensure_parent_dir, get_model_precision, get_weights_bytes, log_llm_metrics,
    log_memory_metrics_to_csv, vqa_soft_accuracy, write_to_file,
)

MAX_PARTITION = 12


def measure_kv_cache_and_activation_memory_generic_vlm(model, inputs, dtype):
    """One prefill forward pass with use_cache=True; KV cache from outputs.past_key_values."""
    model_inputs = dict(inputs)
    model_inputs.pop("use_cache", None)
    if "labels" not in model_inputs:
        model_inputs["labels"] = torch.full_like(model_inputs["input_ids"], -100)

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


def ovis_prepare_inputs(model, text_tokenizer, visual_tokenizer, query, images, max_partition):
    """Everything needed for model.generate()."""
    prompt, input_ids, pixel_values = model.preprocess_inputs(
        query,
        images,
        max_partition=max_partition
    )

    attention_mask = torch.ne(input_ids, text_tokenizer.pad_token_id)

    text_device = next(model.parameters()).device
    input_ids = input_ids.unsqueeze(0).to(device=text_device)
    attention_mask = attention_mask.unsqueeze(0).to(device=text_device)

    if pixel_values is not None:
        pixel_values = pixel_values.to(dtype=visual_tokenizer.dtype, device=visual_tokenizer.device)

    # Ovis expects pixel_values as a list
    pixel_values = [pixel_values]

    input_ids_length = int(input_ids.shape[1])

    return prompt, input_ids, attention_mask, pixel_values, input_ids_length


def warmup_round_ovis(model, text_tokenizer, visual_tokenizer, image, question, dtype, max_partition=9):
    query = VQA_PROMPT.format(question=question)
    _, input_ids, attention_mask, pixel_values, _ = ovis_prepare_inputs(
        model, text_tokenizer, visual_tokenizer,
        query=query, images=[image],
        max_partition=max_partition
    )

    gen_kwargs = dict(
        max_new_tokens=8,
        do_sample=True,
        top_p=0.9,
        temperature=0.2,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=text_tokenizer.pad_token_id,
        use_cache=True
    )

    for _ in range(2):
        with torch.inference_mode():
            _sync_all()
            _ = model.generate(
                input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                **gen_kwargs
            )
            _sync_all()


def ovis_time_for_n_tokens(model, text_tokenizer, input_ids, attention_mask, pixel_values, n_tokens):
    gen_kwargs = dict(
        max_new_tokens=n_tokens,
        do_sample=True,
        top_p=0.9,
        temperature=0.2,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=text_tokenizer.pad_token_id,
        use_cache=True
    )

    _sync_all()
    start = time.time()
    with torch.inference_mode():
        _ = model.generate(
            input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            **gen_kwargs
        )
    _sync_all()
    return time.time() - start


def ovis_time_to_first_token(model, text_tokenizer, input_ids, attention_mask, pixel_values):
    return ovis_time_for_n_tokens(model, text_tokenizer, input_ids, attention_mask, pixel_values, n_tokens=1)


def ovis_time_from_first_to_second_token(model, text_tokenizer, input_ids, attention_mask, pixel_values, time_to_first):
    t2 = ovis_time_for_n_tokens(model, text_tokenizer, input_ids, attention_mask, pixel_values, n_tokens=2)
    return max(0.0, t2 - time_to_first)


def tokens_per_second_and_inference_time_ovis(model, text_tokenizer, input_ids, attention_mask, pixel_values,
                                              input_ids_length, path, logger_cls, is_new_run=True, max_new_tokens=32):
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        top_p=0.9,
        temperature=0.2,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=text_tokenizer.pad_token_id,
        use_cache=True
    )

    logger = logger_cls(filename=path, new_file=is_new_run)
    logger.start()

    _sync_all()
    start_time = time.time()

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            **gen_kwargs
        )[0]

    _sync_all()
    end_time = time.time()

    logger.stop()

    inference_time = end_time - start_time

    if output_ids.numel() > input_ids_length:
        gen_ids = output_ids[input_ids_length:]
    else:
        gen_ids = output_ids

    generated_text = text_tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    num_new_tokens = int(gen_ids.shape[0])
    tokens_per_sec = num_new_tokens / max(inference_time, 1e-9)

    return inference_time, tokens_per_sec, generated_text, input_ids_length


def build_quantization_config(variant, dtype):
    from transformers import BitsAndBytesConfig, HqqConfig
    if variant == "q8":
        return BitsAndBytesConfig(load_in_8bit=True)
    if variant == "q4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    if variant == "q3":
        return HqqConfig(nbits=3, group_size=128)
    return None


def run(model_to_benchmark, general_path, variant, logger_cls, limit=100, name_in_logs=None, token=None,
        streaming=True, max_new_tokens=32):
    """Benchmark one Ovis2 checkpoint and write the results to ``general_path`` (``False`` if it failed).

    ``streaming=False`` downloads the whole VQAv2 split and then takes the first ``limit`` rows (same rows as
    with streaming); ``max_new_tokens`` is the token limit of the timed answers (default 32).
    """
    from benchmarks.common.data import load_first_rows
    from transformers import AutoModelForCausalLM

    major, minor = torch.cuda.get_device_capability()
    is_ampere_or_newer = major >= 8  # Ampere=8.x, Ada=8.9, Hopper=9.x

    dtype = torch.bfloat16 if is_ampere_or_newer else torch.float16

    quantization_config = build_quantization_config(variant, dtype)
    name = name_in_logs or model_to_benchmark
    general_logs_path = f"{general_path}/general_logs.txt"

    try:
        write_to_file(general_logs_path, f"{name} | model setup/download...")

        model = AutoModelForCausalLM.from_pretrained(
            model_to_benchmark,
            token=token,
            torch_dtype=dtype,
            trust_remote_code=True,
            multimodal_max_length=32768,  # needed for Ovis
            device_map="auto",
            quantization_config=quantization_config,  # passed also when None
        ).eval()
        text_tokenizer = model.get_text_tokenizer()
        visual_tokenizer = model.get_visual_tokenizer()
        precision = get_model_precision(model)
        weights = get_weights_bytes(model)
        write_to_file(general_logs_path, f"{name} | dtype/precision: {precision} | weights: {weights}")

        vqa = load_first_rows("lmms-lab/VQAv2", limit, streaming)

        warmup_data = vqa[0]
        warmup_round_ovis(
            model=model,
            text_tokenizer=text_tokenizer,
            visual_tokenizer=visual_tokenizer,
            image=warmup_data["image"],
            question=warmup_data["question"],
            dtype=dtype,
            max_partition=MAX_PARTITION
        )

        correct_sum = 0.0
        n = 0
        write_to_file(general_logs_path, f"{name} | finished warmup, starting benchmarks")
        for i, ex in enumerate(vqa):
            question_text = ex["question"]
            answers = ex["answers"]
            image = ex["image"]

            query = VQA_PROMPT.format(question=question_text)
            prompt, input_ids, attention_mask, pixel_values, input_ids_length = ovis_prepare_inputs(
                model=model,
                text_tokenizer=text_tokenizer,
                visual_tokenizer=visual_tokenizer,
                query=query,
                images=[image],
                max_partition=MAX_PARTITION
            )

            inputs_for_mem = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "pixel_values": pixel_values,
            }

            memory_metrics = measure_kv_cache_and_activation_memory_generic_vlm(
                model=model,
                inputs=inputs_for_mem,
                dtype=dtype
            )
            memory_metrics_path = f"{general_path}/llm_memory.csv"
            ensure_parent_dir(memory_metrics_path)
            log_memory_metrics_to_csv(memory_metrics, write_header_row=(i == 0), path=memory_metrics_path)
            del memory_metrics

            first_token_time = ovis_time_to_first_token(model, text_tokenizer, input_ids, attention_mask, pixel_values)
            second_token_time = ovis_time_from_first_to_second_token(model, text_tokenizer, input_ids, attention_mask,
                                                                     pixel_values, first_token_time)
            general_resources_path = f"{general_path}/gpu_logs.csv"
            ensure_parent_dir(general_resources_path)
            inference_time, tokens_per_sec, generated_text, input_ids_length = tokens_per_second_and_inference_time_ovis(
                model=model,
                text_tokenizer=text_tokenizer,
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                input_ids_length=input_ids_length,
                path=general_resources_path,
                logger_cls=logger_cls,
                is_new_run=(i == 0),
                max_new_tokens=max_new_tokens,
            )
            score = vqa_soft_accuracy(generated_text, answers)
            correct_sum += score
            n += 1

            llm_metrics_path = f"{general_path}/llm_metrics.csv"
            llm_responses_path = f"{general_path}/llm_responses.csv"
            ensure_parent_dir(llm_metrics_path)
            ensure_parent_dir(llm_responses_path)
            log_llm_metrics(first_token_time, second_token_time, tokens_per_sec, inference_time, generated_text,
                            input_ids_length, llm_metrics_path=llm_metrics_path, llm_responses_path=llm_responses_path,
                            is_new_run=(i == 0))

        acc = correct_sum / max(n, 1)
        write_to_file(general_logs_path, f"{name} | VQAv2 accuracy over {n} samples: {acc:.4f}")

        del model
        gc.collect()
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()

    except Exception as e:
        write_to_file(general_logs_path, f"Something went wrong with model: {name}: {e}")
        return False
    return True
