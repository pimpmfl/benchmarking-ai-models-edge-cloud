"""InternVL3 (9B, 38B, 78B) and SAIL-VL-1d6-8B: benchmark procedure.

SAIL-VL uses the InternVL code base (remote code, ``model.chat``), so both share this module; the
only difference is that ``use_flash_attn`` is passed to InternVL3 only.

Procedure per model:

* compute dtype BF16 on GPUs with compute capability >= 8, otherwise FP16 (FlashAttention only on
  the same GPUs)
* layers split over the GPUs with ``split_model`` (first GPU holds the vision model and counts as half a GPU)
* images tiled into up to 12 tiles of 448x448 plus a thumbnail (``load_image_from_pil``)
* 2 warm-up ``chat`` calls with the first question
* per question: KV cache measurement (prefill of the language model), TTFT (1 token), TTST
  (2 tokens minus TTFT), timed answer with up to 32 new tokens; sampling with temperature 0.2 and
  top-p 0.9 in all calls; VQAv2 soft accuracy
"""
import math
import subprocess
import time
import gc

import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode

from benchmarks.common.vlm_utils import (
    VQA_PROMPT, _sync_all, ensure_parent_dir, get_model_precision, get_weights_bytes, log_llm_metrics,
    log_memory_metrics_to_csv, vqa_soft_accuracy, write_to_file,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# -------------------------
# image preprocessing (InternVL model card)
# -------------------------
def build_transform(input_size):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images


def load_image(image_file, input_size=448, max_num=12):
    """For images saved locally (expects a file path)."""
    image = Image.open(image_file).convert('RGB')
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(image) for image in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values


def load_image_from_pil(pil_image, input_size=448, max_num=12):
    image = pil_image.convert('RGB')
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(img) for img in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values


def split_model(model_name, token=None):
    """Device map of the InternVL model card: the first GPU holds the vision model and counts as half a GPU."""
    from transformers import AutoConfig
    device_map = {}
    world_size = torch.cuda.device_count()
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True, token=token)
    num_layers = config.llm_config.num_hidden_layers
    num_layers_per_gpu = math.ceil(num_layers / (world_size - 0.5))
    num_layers_per_gpu = [num_layers_per_gpu] * world_size
    num_layers_per_gpu[0] = math.ceil(num_layers_per_gpu[0] * 0.5)
    layer_cnt = 0
    for i, num_layer in enumerate(num_layers_per_gpu):
        for j in range(num_layer):
            device_map[f'language_model.model.layers.{layer_cnt}'] = i
            layer_cnt += 1
    device_map['vision_model'] = 0
    device_map['mlp1'] = 0
    device_map['language_model.model.tok_embeddings'] = 0
    device_map['language_model.model.embed_tokens'] = 0
    device_map['language_model.output'] = 0
    device_map['language_model.model.norm'] = 0
    device_map['language_model.model.rotary_emb'] = 0
    device_map['language_model.lm_head'] = 0
    device_map[f'language_model.model.layers.{num_layers - 1}'] = 0

    return device_map


# -------------------------
# KV cache measurement (prefill of the language model with the image embeddings injected)
# -------------------------
def embedding_device_internvl(model):
    return model.language_model.get_input_embeddings().weight.device


def internvl_build_query(tokenizer, model, question: str, num_patches: int,
                         IMG_START_TOKEN="<img>", IMG_END_TOKEN="</img>", IMG_CONTEXT_TOKEN="<IMG_CONTEXT>"):
    """Builds the same prompt as InternVL ``chat()``: conversation template + <image> expanded to
    <img> + <IMG_CONTEXT> * K + </img>."""
    if "<image>" not in question:
        question = "<image>\n" + question

    # fresh copy of the model's conversation template (otherwise it keeps the history)
    template = model.conv_template
    template = template.copy()
    template.system_message = model.system_message

    template.append_message(template.roles[0], question)
    template.append_message(template.roles[1], None)
    query = template.get_prompt()

    image_tokens = IMG_START_TOKEN + (IMG_CONTEXT_TOKEN * model.num_image_token * num_patches) + IMG_END_TOKEN
    query = query.replace("<image>", image_tokens, 1)

    return query


def internvl_prepare_inputs_embeds(model, input_ids, pixel_values, image_flags=None):
    """Embedding replacement of InternVL ``forward()`` without torch.distributed.get_rank()."""
    if model.img_context_token_id is None:
        raise ValueError("model.img_context_token_id is None. You must set it via tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>')")

    # 1) text embeddings [B, N, C]
    input_embeds = model.language_model.get_input_embeddings()(input_ids)

    # 2) vision embeddings per tile [vit_bs, T, C]
    vit_embeds = model.extract_feature(pixel_values)

    if image_flags is not None:
        image_flags = image_flags.squeeze(-1)  # [vit_bs]
        vit_embeds = vit_embeds[image_flags == 1]

    B, N, C = input_embeds.shape
    flat_embeds = input_embeds.reshape(B * N, C)
    flat_ids = input_ids.reshape(B * N)

    selected = (flat_ids == model.img_context_token_id)

    vit_flat = vit_embeds.reshape(-1, C)
    n_token = min(int(selected.sum().item()), vit_flat.size(0))

    # replace only what exists (safe fallback)
    if n_token > 0:
        idx = torch.nonzero(selected, as_tuple=False).squeeze(-1)
        idx = idx[:n_token]
        flat_embeds[idx] = vit_flat[:n_token]

    return flat_embeds.reshape(B, N, C)


def measure_kv_cache_and_activation_memory_internvl(model, tokenizer, question, pixel_values, dtype):
    """KV cache (measured and theoretical) and peak memory growth per GPU of one prefill forward pass."""
    device = embedding_device_internvl(model)
    vision_device = next(model.vision_model.parameters()).device

    # pixel_values must be on the vision device (usually cuda:0)
    pixel_values = pixel_values.to(device=vision_device, dtype=dtype)

    num_patches = int(pixel_values.shape[0])

    query = internvl_build_query(tokenizer, model, question, num_patches)
    model_inputs = tokenizer(query, return_tensors="pt")
    input_ids = model_inputs["input_ids"].to(device)
    attention_mask = model_inputs["attention_mask"].to(device)

    # needed for the replacement of the image tokens
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")

    image_flags = torch.ones((num_patches, 1), dtype=torch.long, device=vision_device)

    # baseline memory with the weights loaded
    baseline_allocated = {}
    if torch.cuda.is_available():
        for di in range(torch.cuda.device_count()):
            torch.cuda.synchronize(di)
            baseline_allocated[di] = torch.cuda.memory_allocated(di)
            torch.cuda.reset_peak_memory_stats(di)

    with torch.inference_mode():
        inputs_embeds = internvl_prepare_inputs_embeds(model, input_ids, pixel_values, image_flags=image_flags)

        for di in range(torch.cuda.device_count()):
            torch.cuda.synchronize(di)

        # prefill of the language model (creates the KV cache)
        outputs = model.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=True,
            return_dict=True
        )

        for di in range(torch.cuda.device_count()):
            torch.cuda.synchronize(di)

    # ---- KV cache measured bytes ----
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

    # ---- KV cache theoretical bytes (same formula as for the LLMs) ----
    N = int(input_ids.shape[1])
    batch_size = int(input_ids.shape[0])

    lm_cfg = model.language_model.config
    num_layers = int(getattr(lm_cfg, "num_hidden_layers", 0))
    num_attention_heads = int(getattr(lm_cfg, "num_attention_heads", 0))
    num_key_value_heads = int(getattr(lm_cfg, "num_key_value_heads", num_attention_heads))
    head_dim = int(getattr(lm_cfg, "hidden_size", 0)) // max(num_attention_heads, 1)

    element_size = torch.tensor([], dtype=dtype).element_size()
    kv_theoretical_total_bytes = num_layers * batch_size * N * num_key_value_heads * head_dim * 2 * element_size

    # ---- peak memory growth per device ----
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
        "kv_measured_total_human": str(kv_measured_total_bytes),
        "kv_theoretical_total_human": str(kv_theoretical_total_bytes),
        "kv_measured_bytes_by_device_human": {k: str(v) for k, v in kv_measured_bytes_by_device.items()},
        "peak_growth_bytes_by_device_human": {k: str(v) for k, v in peak_growth_bytes_by_device.items()},
        "activations_upper_bound_bytes_by_device_human": {k: str(v) for k, v in activations_upper_bound_bytes_by_device.items()},
    }


# -------------------------
# timing
# -------------------------
def warmup_round(model, tokenizer, image, prompt, generation_config, dtype):
    pixel_values = load_image_from_pil(image, max_num=12).to(dtype).cuda()

    for _ in range(2):
        with torch.inference_mode():
            _sync_all()
            _ = model.chat(tokenizer, pixel_values, prompt, generation_config)
            _sync_all()
    return


def time_to_first_token(model, tokenizer, pixel_values, prompt):
    generation_config = dict(max_new_tokens=1, do_sample=True, temperature=0.2, top_p=0.9)

    _sync_all()
    start = time.time()
    with torch.inference_mode():
        _sync_all()
        _ = model.chat(tokenizer, pixel_values, prompt, generation_config)
        _sync_all()
    return time.time() - start


def time_from_first_to_second_token(model, tokenizer, pixel_values, prompt, time_to_first):
    generation_config = dict(max_new_tokens=2, do_sample=True, temperature=0.2, top_p=0.9)

    _sync_all()
    start = time.time()
    with torch.inference_mode():
        _sync_all()
        _ = model.chat(tokenizer, pixel_values, prompt, generation_config)
        _sync_all()
    return time.time() - start - time_to_first


def tokens_per_second_and_inference_time(model, tokenizer, pixel_values, prompt, path, logger_cls, is_new_run=True,
                                         max_new_tokens=32):
    generation_config = dict(max_new_tokens=max_new_tokens, do_sample=True, temperature=0.2, top_p=0.9)

    # prompt length as in chat(): template + expanded image tokens
    num_patches = int(pixel_values.shape[0])
    IMG_START_TOKEN = "<img>"
    IMG_END_TOKEN = "</img>"
    IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"

    template = model.conv_template.copy()
    template.system_message = model.system_message
    template.append_message(template.roles[0], prompt)
    template.append_message(template.roles[1], None)
    query = template.get_prompt()

    image_tokens = IMG_START_TOKEN + (IMG_CONTEXT_TOKEN * model.num_image_token * num_patches) + IMG_END_TOKEN
    query = query.replace("<image>", image_tokens, 1)

    device = model.language_model.get_input_embeddings().weight.device
    inputs = tokenizer(query, return_tensors="pt").to(device)
    input_ids_length = int(inputs["input_ids"].shape[1])

    # --- timed region begins ---
    logger = logger_cls(filename=path, new_file=is_new_run)
    logger.start()

    _sync_all()
    start_time = time.time()

    with torch.inference_mode():
        generated_text = model.chat(tokenizer, pixel_values, prompt, generation_config)

    _sync_all()
    end_time = time.time()

    logger.stop()
    # --- timed region ends ---

    inference_time = end_time - start_time

    # chat() returns a string, so the number of generated tokens is obtained by re-tokenizing the answer
    num_tokens = len(tokenizer(generated_text, add_special_tokens=False).input_ids)
    tokens_per_sec = num_tokens / max(inference_time, 1e-9)

    return inference_time, tokens_per_sec, generated_text.strip(), input_ids_length


# -------------------------
# benchmark
# -------------------------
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


def run(model_to_benchmark, general_path, variant, logger_cls, pass_use_flash_attn=True, limit=100,
        log_nvidia_smi=False, name_in_logs=None, token=None, streaming=True, max_new_tokens=32):
    """Benchmark one InternVL3/SAIL-VL checkpoint and write the results to ``general_path`` (``False`` if it failed).

    ``streaming=False`` downloads the whole VQAv2 split and then takes the first ``limit`` rows (same rows as
    with streaming); ``max_new_tokens`` is the token limit of the timed answers (default 32).
    """
    from benchmarks.common.data import load_first_rows
    from transformers import AutoModel, AutoTokenizer

    major, minor = torch.cuda.get_device_capability()
    is_ampere_or_newer = major >= 8  # Ampere=8.x, Ada=8.9, Hopper=9.x

    dtype = torch.bfloat16 if is_ampere_or_newer else torch.float16
    use_flash = is_ampere_or_newer

    quantization_config = build_quantization_config(variant, dtype)
    name = name_in_logs or model_to_benchmark
    general_logs_path = f"{general_path}/general_logs.txt"

    try:
        write_to_file(general_logs_path, f"{name} | model setup/download...")

        if log_nvidia_smi:
            nvidia_result = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
            if nvidia_result.returncode == 0:
                write_to_file(general_logs_path, f"success: {nvidia_result.stdout}")
            else:
                write_to_file(general_logs_path, f"error: {nvidia_result.stderr}")

        device_map = split_model(model_to_benchmark, token=token)
        load_kwargs = dict(
            token=token,
            torch_dtype=dtype,
            quantization_config=quantization_config,  # passed also when None
            low_cpu_mem_usage=True,
        )
        if pass_use_flash_attn:  # InternVL3 only, not SAIL-VL
            load_kwargs["use_flash_attn"] = use_flash
        model = AutoModel.from_pretrained(
            model_to_benchmark,
            trust_remote_code=True,
            device_map=device_map,
            **load_kwargs).eval()
        tokenizer = AutoTokenizer.from_pretrained(model_to_benchmark, trust_remote_code=True, use_fast=False)
        precision = get_model_precision(model)
        weights = get_weights_bytes(model)
        write_to_file(general_logs_path, f"{name} | dtype/precision: {precision} | weights: {weights}")

        vqa = load_first_rows("lmms-lab/VQAv2", limit, streaming)

        generation_config = dict(max_new_tokens=32, do_sample=True, temperature=0.2, top_p=0.9)

        warmup_data = vqa[0]
        warmup_prompt = VQA_PROMPT.format(question=warmup_data['question'])
        warmup_round(model, tokenizer, warmup_data["image"], warmup_prompt, generation_config, dtype)

        correct_sum = 0.0
        n = 0
        write_to_file(general_logs_path, f"{name} | finished warmup, starting benchmarks")
        for i, ex in enumerate(vqa):
            question_text = ex["question"]
            answers = ex["answers"]
            image = ex["image"]

            pixel_values = load_image_from_pil(image, max_num=12).to(dtype).cuda()

            prompt = VQA_PROMPT.format(question=question_text)

            memory_metrics = measure_kv_cache_and_activation_memory_internvl(
                model=model,
                tokenizer=tokenizer,
                question=prompt,            # same prompt as passed to model.chat()
                pixel_values=pixel_values,  # image tiles
                dtype=dtype
            )
            memory_metrics_path = f"{general_path}/llm_memory.csv"
            ensure_parent_dir(memory_metrics_path)
            log_memory_metrics_to_csv(memory_metrics, write_header_row=(i == 0), path=memory_metrics_path)
            del memory_metrics

            first_token_time = time_to_first_token(model, tokenizer, pixel_values, prompt)
            second_token_time = time_from_first_to_second_token(model, tokenizer, pixel_values, prompt, first_token_time)
            general_resources_path = f"{general_path}/gpu_logs.csv"
            ensure_parent_dir(general_resources_path)
            inference_time, tokens_per_sec, generated_text, input_ids_length = tokens_per_second_and_inference_time(
                model, tokenizer, pixel_values, prompt, path=general_resources_path, logger_cls=logger_cls,
                is_new_run=(i == 0), max_new_tokens=max_new_tokens)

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
