#!/usr/bin/env python3
"""Merge LoRA checkpoints of single epochs into standalone 16-bit models (Unsloth).

Each checkpoint folder written by ``train_student.py`` contains the base model reference and the
adapter; it is loaded, merged and saved as ``<prefix>_<name>``.

    python compression/distillation/llm/merge_checkpoints.py \\
        epoch_1=checkpoints/kd/Llama-3.2-1B-Instruct-kd/checkpoint-1563 \\
        epoch_2=checkpoints/kd/Llama-3.2-1B-Instruct-kd/checkpoint-3126 \\
        --prefix checkpoints/kd/Llama-3.2-1B-Instruct-kd     # -> ..._epoch_1, ..._epoch_2
"""
import argparse


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("checkpoints", nargs="+", help="name=checkpoint_folder")
    p.add_argument("--prefix", default="checkpoints/kd/merged", help="the models are saved as <prefix>_<name>")
    args = p.parse_args(argv)

    from unsloth import FastLanguageModel

    for item in args.checkpoints:
        name, path = item.split("=", 1)
        print(f"Merging {name}...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=path,  # loads base model + adapter
            max_seq_length=1024,
            load_in_4bit=False,
        )
        save_path = f"{args.prefix}_{name}"
        model.save_pretrained_merged(save_path, tokenizer, save_method="merged_16bit")
        print(f"Saved to {save_path}")


if __name__ == "__main__":
    main()
