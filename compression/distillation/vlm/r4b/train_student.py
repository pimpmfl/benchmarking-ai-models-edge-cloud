#!/usr/bin/env python3
"""Step 2 of the VLM distillation for R-4B: LoRA fine-tuning on the teacher answers (Transformers Trainer + PEFT).

The student is loaded in BF16 and trained with LoRA adapters (r = 128, alpha = 256, dropout 0.05) on
all modules named q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj and down_proj. Training text =
chat template of the question (with the image) and the teacher answer; the loss is computed on the
answer only (prompt and padding masked with -100). 2 epochs, 1 sample per GPU with 4 gradient
accumulation steps (effective batch size 16 on 4 GPUs), learning rate 2e-5 with cosine schedule and
3 % warm-up, BF16, gradient checkpointing. The script resumes from the last checkpoint in the
output folder and saves the adapter to ``<output-dir>/final_lora_adapter``. Afterwards: merge_lora.py.

Needs PEFT (see the README).

    torchrun --nproc_per_node=4 compression/distillation/vlm/r4b/train_student.py \\
        --data-dir kd_data --output-dir checkpoints/kd/R-4B-kd-lora
"""
import argparse
import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    TrainingArguments,
    Trainer,
    TrainerCallback
)
from transformers.trainer_utils import get_last_checkpoint
from peft import LoraConfig, get_peft_model

# Transformers 5.x: clear the legacy list of tied weight names, so that the tied embeddings of the
# remote-code model are resolved by Transformers itself.
from transformers.modeling_utils import PreTrainedModel

_original_post_init = PreTrainedModel.post_init

def _patched_post_init(self, *args, **kwargs):
    # Completely clear the legacy string list if present
    if hasattr(self, "_tied_weights_keys"):
        self._tied_weights_keys = {}

    # Continue with the standard Hugging Face boot sequence
    _original_post_init(self, *args, **kwargs)

PreTrainedModel.post_init = _patched_post_init

class ClearCacheCallback(TrainerCallback):
    """Forces PyTorch to clear fragmented memory at the end of every epoch."""
    def on_epoch_end(self, args, state, control, **kwargs):
        torch.cuda.empty_cache()

STUDENT_ID = "YannQi/R-4B"

# --- 1. LOCAL DATASET DEFINITION ---
class LocalDistilledDataset(Dataset):
    def __init__(self, jsonl_path, image_dir, processor):
        self.processor = processor
        self.image_dir = image_dir

        # Load the JSONL entries into memory
        with open(jsonl_path, "r") as f:
            self.data = [json.loads(line) for line in f]

        print(f"Loaded {len(self.data)} local entries from {jsonl_path}.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Parse the custom conversations format
        # Assumes format: [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]
        human_text = item["conversations"][0]["value"].replace("<image>\n", "").strip()
        gpt_text = item["conversations"][1]["value"].strip()

        # Construct the absolute path to the local image
        image_path = os.path.join(self.image_dir, item["image"])
        image = Image.open(image_path).convert("RGB")

        # 1. Standard VLM conversational formatting for the full sequence
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": human_text}]},
            {"role": "assistant", "content": [{"type": "text", "text": gpt_text}]}
        ]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=False)

        # 2. Format just the prompt to calculate mask lengths
        prompt_messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": human_text}]}
        ]
        prompt_text = self.processor.apply_chat_template(prompt_messages, add_generation_prompt=True)

        # 3. Process the inputs directly through the native processor
        inputs = self.processor(images=[image], text=text, return_tensors="pt")
        prompt_inputs = self.processor(images=[image], text=prompt_text, return_tensors="pt")

        # Remove the batch dimension added by the processor
        inputs = {k: v[0] if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        inputs["prompt_len"] = prompt_inputs.input_ids.shape[1]

        return inputs

# --- 2. CUSTOM DATA COLLATOR ---
def data_collator(batch, processor):
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id

    input_ids_list = []
    attention_mask_list = []
    labels_list = []

    # Dynamically find all visual keys R-4B uses
    other_keys = [k for k in batch[0].keys() if k not in ["input_ids", "attention_mask", "prompt_len"]]
    collated_others = {k: [] for k in other_keys}

    max_len = max(len(item["input_ids"]) for item in batch)

    for item in batch:
        input_ids = item["input_ids"]
        prompt_len = item["prompt_len"]

        pad_len = max_len - len(input_ids)

        # Pad the sequences dynamically
        padded_input_ids = torch.cat([input_ids, torch.full((pad_len,), pad_token_id, dtype=input_ids.dtype)])
        padded_attention_mask = torch.cat([item["attention_mask"], torch.zeros(pad_len, dtype=item["attention_mask"].dtype)])

        labels = padded_input_ids.clone()
        labels[:prompt_len] = -100 # Mask out the prompt
        labels[padded_attention_mask == 0] = -100 # Mask out padding

        input_ids_list.append(padded_input_ids)
        attention_mask_list.append(padded_attention_mask)
        labels_list.append(labels)

        for k in other_keys:
            collated_others[k].append(item[k])

    final_batch = {
        "input_ids": torch.stack(input_ids_list),
        "attention_mask": torch.stack(attention_mask_list),
        "labels": torch.stack(labels_list),
    }

    # Pack the visual tensors safely
    for k in other_keys:
        if isinstance(collated_others[k][0], torch.Tensor):
            # Explicitly protect the shape of image_sizes so the unpacking logic doesn't crash
            if k == "image_sizes":
                # Stack ensures it stays [batch_size, 2]
                final_batch[k] = torch.stack(collated_others[k])
                # In case the processor originally gave us [1, 2], remove the extra dimension
                if final_batch[k].dim() == 3:
                    final_batch[k] = final_batch[k].squeeze(1)
            elif collated_others[k][0].dim() == 0:
                final_batch[k] = torch.stack(collated_others[k])
            else:
                final_batch[k] = torch.cat(collated_others[k], dim=0)
        else:
            final_batch[k] = collated_others[k]

    return final_batch

# --- 3. MAIN TRAINING FUNCTION ---
def train(JSONL_PATH, IMAGE_DIR, OUTPUT_DIR):  # noqa: N803
    print(f"Loading Student Model: {STUDENT_ID}")

    processor = AutoProcessor.from_pretrained(STUDENT_ID, trust_remote_code=True)

    # no device_map: torchrun runs one copy of the model per GPU (data parallel)
    model = AutoModelForCausalLM.from_pretrained(
        STUDENT_ID,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    # Adjusted LoRA modules for the Qwen architecture backbone
    lora_config = LoraConfig(
        r=128,
        lora_alpha=256,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)

    # Only print parameters on the main process thread to avoid cluttering logs
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        model.print_trainable_parameters()

    train_dataset = LocalDistilledDataset(JSONL_PATH, IMAGE_DIR, processor)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4, # Adjusted down for 4 GPUs (Effective Batch Size = 16)
        learning_rate=2e-5,
        num_train_epochs=2,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=1,
        save_strategy="epoch",
        bf16=True,
        report_to="none",
        remove_unused_columns=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        label_names=["labels"],

        # --- MULTI-CPU DATALOADER BOOST ---
        # With 32 CPUs total across 4 tasks, assigning 6 workers per GPU
        # maximizes JPEG decoding without resource thrashing.
        dataloader_num_workers=6,
        dataloader_pin_memory=True,
        ddp_find_unused_parameters=False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=lambda b: data_collator(b, processor),
        callbacks=[ClearCacheCallback()]
    )

    # ==========================================
    # --- CHECKPOINT RESUMING LOGIC ---
    # ==========================================
    last_checkpoint = None
    if os.path.isdir(OUTPUT_DIR):
        last_checkpoint = get_last_checkpoint(OUTPUT_DIR)

    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        print("--- Starting Training ---")
        if last_checkpoint is not None:
            print(f"Found checkpoint! Resuming from: {last_checkpoint}")
        else:
            print("No checkpoint found. Starting fresh.")

    # Pass the checkpoint directly to the trainer
    trainer.train(resume_from_checkpoint=last_checkpoint)

    # ==========================================
    # --- SAVING FINAL ADAPTER ---
    # ==========================================
    # Only save the weights from the primary GPU worker process
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        model.save_pretrained(os.path.join(OUTPUT_DIR, "final_lora_adapter"))
        processor.save_pretrained(os.path.join(OUTPUT_DIR, "final_lora_adapter"))
        print(f"Training Complete. Model saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LoRA fine-tuning of R-4B on the teacher answers")
    parser.add_argument("--data-dir", default="kd_data", help="folder with teacher_answers.jsonl and images/ (teacher_labels.py)")
    parser.add_argument("--output-dir", default="checkpoints/kd/R-4B-kd-lora")
    cli = parser.parse_args()
    train(os.path.join(cli.data_dir, "teacher_answers.jsonl"), os.path.join(cli.data_dir, "images"), cli.output_dir)
