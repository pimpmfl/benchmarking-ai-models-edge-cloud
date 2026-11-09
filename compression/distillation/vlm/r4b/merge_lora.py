#!/usr/bin/env python3
"""Step 3 of the VLM distillation for R-4B: merge the LoRA adapter into the model (PEFT).

Loads the base model in BF16 on the CPU (``tie_word_embeddings=False``), applies the adapter from
``train_student.py`` with ``merge_and_unload`` and saves the merged model with the processor of the
base model. The merged folder is the "kd" checkpoint of ``benchmarks/gpu/vlm_benchmark.py``.

    python compression/distillation/vlm/r4b/merge_lora.py \
        --adapter checkpoints/kd/R-4B-kd-lora/final_lora_adapter --output checkpoints/kd/R-4B-kd
"""
import argparse


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base", default="YannQi/R-4B")
    p.add_argument("--adapter", required=True, help="<output-dir>/final_lora_adapter of train_student.py")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoProcessor

    print("1. Loading the base model (CPU)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
        tie_word_embeddings=False
    )

    print("2. Loading and merging the LoRA adapter...")
    model_with_lora = PeftModel.from_pretrained(base_model, args.adapter)
    merged_model = model_with_lora.merge_and_unload()

    # keep the (untied) embedding weights in the saved state dict
    import transformers.modeling_utils
    transformers.modeling_utils.remove_tied_weights_from_state_dict = lambda state_dict, model: state_dict

    print(f"3. Saving the merged model to {args.output}...")
    merged_model.save_pretrained(args.output, safe_serialization=True)

    processor = AutoProcessor.from_pretrained(args.base, trust_remote_code=True)
    processor.save_pretrained(args.output)


if __name__ == "__main__":
    main()
