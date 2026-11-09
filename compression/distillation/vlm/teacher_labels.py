#!/usr/bin/env python3
"""Step 1 of the VLM distillation: answers of the teacher (InternVL3-78B-Instruct) for VQAv2.

The teacher answers the first 10,000 questions of the VQAv2 training split (``HuggingFaceM4/VQAv2``)
in BF16 with greedy decoding and at most 32 new tokens, using the prompt of the benchmark. The
images are saved as JPEG files and every answer is appended to a JSONL file in the conversation
format of the InternVL training code:

    {"id": i, "image": "image_i.jpg", "conversations": [{"from": "human", "value": "<image>\\n<question>"},
                                                        {"from": "gpt", "value": "<teacher answer>"}]}

The same file is the training data of both students (InternVL3-9B and R-4B). Already labelled
questions are skipped, so the script can be restarted.

The layers of the teacher are split over all visible GPUs (``split_model``).

    python compression/distillation/vlm/teacher_labels.py --data-dir kd_data
"""
import argparse
import json
import math
import os

import torch
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size):
    return T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff, best_ratio = ratio_diff, ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = sorted(set((i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1)
                               for j in range(1, n + 1) if i * j <= max_num), key=lambda x: x[0] * x[1])
    target_aspect_ratio = find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_width, orig_height, image_size)
    target_width, target_height = image_size * target_aspect_ratio[0], image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))
    processed_images = [resized_img.crop(((i % (target_width // image_size)) * image_size,
                                          (i // (target_width // image_size)) * image_size,
                                          ((i % (target_width // image_size)) + 1) * image_size,
                                          ((i // (target_width // image_size)) + 1) * image_size))
                        for i in range(blocks)]
    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


def load_image_from_pil(pil_image, input_size=448, max_num=12):
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(pil_image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    return torch.stack([transform(img) for img in images])


def split_model(model_name):
    from transformers import AutoConfig
    device_map = {}
    world_size = torch.cuda.device_count()
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    num_layers = config.llm_config.num_hidden_layers

    num_layers_per_gpu = math.ceil(num_layers / (world_size - 0.5))
    num_layers_per_gpu = [num_layers_per_gpu] * world_size
    num_layers_per_gpu[0] = math.ceil(num_layers_per_gpu[0] * 0.5)

    layer_cnt = 0
    for i, num_layer in enumerate(num_layers_per_gpu):
        for j in range(num_layer):
            if layer_cnt < num_layers:
                device_map[f'language_model.model.layers.{layer_cnt}'] = i
                layer_cnt += 1

    device_map['vision_model'] = 0
    device_map['mlp1'] = 0
    device_map['language_model.model.embed_tokens'] = 0
    device_map['language_model.model.norm'] = 0
    device_map['language_model.lm_head'] = 0
    device_map['language_model.model.rotary_emb'] = 0
    device_map[f'language_model.model.layers.{num_layers - 1}'] = 0

    return device_map


def generate(teacher_id, images_dir, output_jsonl, samples):
    from datasets import load_dataset
    from transformers import AutoModel, AutoTokenizer

    os.makedirs(images_dir, exist_ok=True)

    # skip questions that are already labelled
    done_indices = set()
    if os.path.exists(output_jsonl):
        with open(output_jsonl, "r") as f:
            for line in f:
                try:
                    done_indices.add(json.loads(line)["id"])
                except Exception:
                    continue

    print(f"Resuming: {len(done_indices)} samples already labelled.")
    dataset = load_dataset("HuggingFaceM4/VQAv2", split=f"train[:{samples}]")

    print(f"Loading teacher model: {teacher_id}")
    device_map = split_model(teacher_id)

    model = AutoModel.from_pretrained(
        teacher_id,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map=device_map
    ).eval()

    tokenizer = AutoTokenizer.from_pretrained(teacher_id, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    gen_config = dict(max_new_tokens=32, do_sample=False)

    with open(output_jsonl, "a") as f:
        for i, entry in enumerate(dataset):
            if i in done_indices:
                continue

            img_filename = f"image_{i}.jpg"
            img_save_path = os.path.join(images_dir, img_filename)
            if not os.path.exists(img_save_path):
                entry["image"].convert("RGB").save(img_save_path)

            pixel_values = load_image_from_pil(entry["image"]).to(torch.bfloat16).to(0)
            prompt = f"<image>\nQuestion: {entry['question']}\nAnswer with ONE short word or phrase only:"

            with torch.inference_mode():
                response = model.chat(tokenizer, pixel_values, prompt, gen_config)

            data_item = {
                "id": i,
                "image": img_filename,  # relative to the "root" in internvl_training_meta.json
                "conversations": [
                    {"from": "human", "value": f"<image>\n{entry['question']}"},
                    {"from": "gpt", "value": response.strip()}
                ]
            }
            f.write(json.dumps(data_item) + "\n")
            f.flush()

            if i % 10 == 0:
                print(f"Progress: {i}/{samples} | Q: {entry['question']} | A: {response.strip()}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--teacher", default="OpenGVLab/InternVL3-78B-Instruct")
    p.add_argument("--samples", type=int, default=10000, help="first N questions of the VQAv2 training split")
    p.add_argument("--data-dir", default="kd_data", help="folder for images/ and teacher_answers.jsonl")
    args = p.parse_args(argv)
    generate(args.teacher, os.path.join(args.data_dir, "images"), os.path.join(args.data_dir, "teacher_answers.jsonl"),
             args.samples)


if __name__ == "__main__":
    main()
