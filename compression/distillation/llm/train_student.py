#!/usr/bin/env python3
"""Step 2 of the LLM distillation: fine-tune a student on the teacher answers (LoRA, Unsloth + TRL).

The student (Llama-3.2-1B-Instruct, Llama-3.2-3B-Instruct or Meta-Llama-3-8B-Instruct) is loaded in
BF16 and trained with LoRA adapters (r = 32, alpha = 32, dropout 0) on the attention and MLP
projections. Training text = teacher prompt + teacher answer + <|eot_id|>. 3 epochs, effective batch
size 32 (4 x 8 gradient accumulation), learning rate 1e-4 with cosine schedule and 10 % warm-up,
AdamW with weight decay 0.01, maximum sequence length 1024, seed 3407. A checkpoint is saved after
every epoch; at the end the adapters are merged into the weights and saved in 16 bit.

Needs Unsloth and TRL (see the README).

    python compression/distillation/llm/train_student.py --student meta-llama/Llama-3.2-1B-Instruct \\
        --data kd_data/squad_teacher_answers.jsonl

``--resume-from-checkpoint`` continues an interrupted run.
``merge_checkpoints.py`` merges the checkpoints of single epochs.
"""
import argparse


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--student", default="meta-llama/Llama-3.2-1B-Instruct")
    p.add_argument("--data", default="kd_data/squad_teacher_answers.jsonl", help="output of teacher_labels.py")
    p.add_argument("--output-dir", help="default: checkpoints/kd/<last part of the student ID>-kd")
    p.add_argument("--resume-from-checkpoint", help="checkpoint folder to continue from")
    args = p.parse_args(argv)

    from unsloth import FastLanguageModel  # noqa: I001 (Unsloth must be imported before TRL/Transformers)
    from datasets import load_dataset
    from transformers import TrainingArguments
    from trl import SFTTrainer

    output_dir = args.output_dir or f"checkpoints/kd/{args.student.rstrip('/').rsplit('/', 1)[-1]}-kd"

    # 1. student in BF16
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.student,
        max_seq_length=1024,
        load_in_4bit=False,
    )
    tokenizer.pad_token = tokenizer.eos_token

    # 2. LoRA adapters
    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=32,
        lora_dropout=0,
    )

    # 3. teacher data
    dataset = load_dataset("json", data_files=args.data, split="train")

    def formatting_prompts_func(examples):
        texts = []
        for instruction, output in zip(examples["instruction"], examples["teacher_label"]):
            texts.append(f"{instruction}{output}<|eot_id|>")
        return {"text": texts}

    dataset = dataset.map(formatting_prompts_func, batched=True)

    # 4. training, 3 epochs
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=1024,
        args=TrainingArguments(
            per_device_train_batch_size=4,
            gradient_accumulation_steps=8,  # effective batch size 32
            num_train_epochs=3,
            learning_rate=1e-4,
            lr_scheduler_type="cosine",
            warmup_ratio=0.1,
            bf16=True,
            fp16=False,
            optim="adamw_torch",
            weight_decay=0.01,
            logging_steps=50,
            save_strategy="epoch",  # one checkpoint per epoch
            output_dir=output_dir,
            seed=3407,
        ),
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # 5. merge the adapters and save the final model (epoch 3)
    model.save_pretrained_merged(output_dir, tokenizer, save_method="merged_16bit")
    print(f"Training complete. Merged model saved to '{output_dir}'")


if __name__ == "__main__":
    main()
