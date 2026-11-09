#!/usr/bin/env bash
# Step 2 of the VLM distillation for InternVL3-9B-Instruct: LoRA fine-tuning with the official InternVL
# training code (https://github.com/OpenGVLab/InternVL, folder internvl_chat).
#
# Usage: copy this script and internvl_training_meta.json into InternVL/internvl_chat, set the paths in
# internvl_training_meta.json (images/ and teacher_answers.jsonl from ../teacher_labels.py) and run
#
#   OUTPUT_DIR=/path/to/InternVL3-9B-Instruct-kd-lora bash finetune_lora.sh
#
# Settings: vision encoder, projector and LLM frozen, LoRA rank 128 on the LLM, 2 epochs, global batch size 8
# (4 GPUs x 2 per GPU), learning rate 2e-5 (cosine, 3 % warm-up), weight decay 0.05, BF16, DeepSpeed ZeRO stage 1,
# maximum sequence length 4096, up to 12 image tiles of 448x448 plus a thumbnail.
# The script resumes from the latest checkpoint in OUTPUT_DIR. Afterwards: merge_lora.py.
set -x

GPUS=${GPUS:-4}
BATCH_SIZE=${BATCH_SIZE:-8}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-2}
GRADIENT_ACC=$((BATCH_SIZE / PER_DEVICE_BATCH_SIZE / GPUS))

export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export MASTER_PORT=${MASTER_PORT:-34229}
export TF_CPP_MIN_LOG_LEVEL=3
export LAUNCHER=pytorch

OUTPUT_DIR=${OUTPUT_DIR:-InternVL3-9B-Instruct-kd-lora}
LOG_FILE=${LOG_FILE:-${OUTPUT_DIR}/training_log.txt}

mkdir -p "$OUTPUT_DIR"

RESUME_ARG=""
LATEST_CHECKPOINT=$(ls -d "${OUTPUT_DIR}"/checkpoint-* 2>/dev/null | sort -V | tail -n 1)
if [ -n "$LATEST_CHECKPOINT" ]; then
  RESUME_ARG="--resume_from_checkpoint ${LATEST_CHECKPOINT}"
  echo "Resuming training from: ${LATEST_CHECKPOINT}"
else
  echo "No checkpoint found, starting from step 0."
fi

torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --nproc_per_node=${GPUS} \
  --master_port=${MASTER_PORT} \
  internvl/train/internvl_chat_finetune.py \
  --model_name_or_path "OpenGVLab/InternVL3-9B-Instruct" \
  --conv_style "internvl2_5" \
  --use_fast_tokenizer False \
  --output_dir ${OUTPUT_DIR} \
  --meta_path "internvl_training_meta.json" \
  --overwrite_output_dir False \
  ${RESUME_ARG} \
  --save_strategy "steps" \
  --save_steps 150 \
  --save_total_limit 1 \
  --force_image_size 448 \
  --max_dynamic_patch 12 \
  --down_sample_ratio 0.5 \
  --drop_path_rate 0.0 \
  --freeze_llm True \
  --freeze_mlp True \
  --freeze_backbone True \
  --use_llm_lora 128 \
  --vision_select_layer -1 \
  --dataloader_num_workers 3 \
  --bf16 True \
  --num_train_epochs 2 \
  --per_device_train_batch_size ${PER_DEVICE_BATCH_SIZE} \
  --gradient_accumulation_steps ${GRADIENT_ACC} \
  --evaluation_strategy "no" \
  --learning_rate 2e-5 \
  --weight_decay 0.05 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type "cosine" \
  --logging_steps 1 \
  --max_seq_length 4096 \
  --do_train True \
  --grad_checkpoint True \
  --group_by_length True \
  --dynamic_image_size True \
  --use_thumbnail True \
  --ps_version 'v2' \
  --deepspeed "zero_stage1_config.json" \
  --report_to "tensorboard" \
  2>&1 | tee -a "$LOG_FILE"
