#!/usr/bin/env bash
set -e

export WANDB_API_KEY='your_wandb_key'
export OMP_NUM_THREADS=10
export MKL_NUM_THREADS=10
export WANDB_BASE_URL=https://api.bandw.top

export NCCL_DEBUG=INFO

current_time=$(date +"%Y%m%d_%H%M%S")
task_suite_name=libero_10_no_noops

export LR=2e-4
export MAX_EPOCHS=12
export MAX_STEPS=$((12684 * $MAX_EPOCHS))


CUDA_VISIBLE_DEVICES=0 torchrun --nnodes 1 --nproc-per-node 1 vla-scripts/finetune.py \
  --vla_path ckpts/openvla-7b \
  --data_root_dir data/libero/ \
  --dataset_name $task_suite_name \
  --run_root_dir ckpts \
  --use_l1_regression True \
  --grad_accumulation_steps 1 \
  --use_midi True \
  --use_midi_downstream True \
  --use_diffusion False \
  --use_film False \
  --num_images_in_input 2 \
  --use_proprio True \
  --batch_size 8 \
  --learning_rate $LR \
  --max_steps $MAX_STEPS \
  --save_freq 12684 \
  --save_latest_checkpoint_only False \
  --merge_lora_during_training False \
  --image_aug True \
  --lora_rank 32 \
  --wandb_entity "your_wandb_entity" \
  --wandb_project "your_wandb_project" \
  --scheduler CosineAnnealingLR \
  --lr_warmup_steps 500 \
  --withlongtail False \
  --run_id_override "cos_lr-$task_suite_name-$current_time--lr_$LR--epoch_$MAX_EPOCHS" \
  > logs/cos_lr-$task_suite_name-$current_time--lr_$LR--epoch_$MAX_EPOCHS.log 2>&1 &

