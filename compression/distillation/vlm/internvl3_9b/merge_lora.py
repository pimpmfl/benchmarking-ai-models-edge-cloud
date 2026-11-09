#!/usr/bin/env python3
"""Step 3 of the VLM distillation for InternVL3-9B-Instruct: merge the LoRA weights into the model.

Reads the LoRA matrices (lora_A, lora_B) from the safetensors files written by ``finetune_lora.sh``,
adds delta W = (B @ A) * alpha / r (computed in FP32, r = 128, alpha = 256) to the matching weights
of the BF16 base model on the CPU and saves the merged model with the tokenizer of the LoRA run.
The merged folder is the "kd" checkpoint of ``benchmarks/gpu/vlm_benchmark.py``.

    python compression/distillation/vlm/internvl3_9b/merge_lora.py \\
        --lora-path /path/to/InternVL3-9B-Instruct-kd-lora --output checkpoints/kd/InternVL3-9B-Instruct-kd
"""
import argparse
import glob
import os


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base", default="OpenGVLab/InternVL3-9B-Instruct")
    p.add_argument("--lora-path", required=True, help="output folder of finetune_lora.sh")
    p.add_argument("--output", required=True, help="folder for the merged model")
    p.add_argument("--r", type=int, default=128)
    p.add_argument("--lora-alpha", type=int, default=256)
    args = p.parse_args(argv)

    import torch
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    scale = args.lora_alpha / args.r

    print("1. Loading the base model (CPU)...")
    model = AutoModel.from_pretrained(
        args.base,
        token=os.environ.get("HF_TOKEN"),
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map="cpu"
    )
    state_dict = model.state_dict()

    print("2. Reading the LoRA matrices from the DeepSpeed shards...")
    lora_tensors = {}
    for shard in glob.glob(os.path.join(args.lora_path, "*.safetensors")):
        for k, v in load_file(shard).items():
            if "lora_A" in k or "lora_B" in k:
                lora_tensors[k] = v
    print(f"   Found {len(lora_tensors)} LoRA matrices.")

    print("3. Merging...")
    merged_count = 0
    for k_a, tensor_A in lora_tensors.items():
        if "lora_A" not in k_a:
            continue
        k_b = k_a.replace("lora_A", "lora_B")
        if k_b not in lora_tensors:
            continue
        tensor_B = lora_tensors[k_b]

        # language_model.base_model.model.model.layers.0.attention.wqkv.lora_A.default.weight
        # -> language_model.model.layers.0.attention.wqkv.weight
        base_key = k_a.replace(".base_model.model.", ".")
        base_key = base_key.replace(".lora_A.default", "")

        if base_key not in state_dict:
            print(f"WARNING: no base weight for {base_key}")
            continue

        delta_W = (tensor_B.to(torch.float32) @ tensor_A.to(torch.float32)) * scale
        state_dict[base_key].add_(delta_W.to(state_dict[base_key].dtype))
        merged_count += 1

    print(f"   Merged {merged_count} LoRA layers.")

    print(f"4. Saving the merged model to: {args.output}")
    model.save_pretrained(args.output, safe_serialization=True)

    print("5. Saving the tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.lora_path, trust_remote_code=True)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
