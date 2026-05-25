export OMP_NUM_THREADS=10
export MKL_NUM_THREADS=10
export GPU_ID=0
export TASK_ID=0
export CKPT_PATH='/chkpt'
export LONG_NAME="${CKPT_PATH##*/}"

export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa

if [[ -f "$CKPT_PATH/model-00001-of-00004.safetensors" ]]; then
  echo "Found $CKPT_PATH/model-00001-of-00004.safetensors, skip merging."
  CUDA_VISIBLE_DEVICES=$GPU_ID python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint $CKPT_PATH \
  --task_suite_name libero_10 \
  --use_midi_downstream True \
  --use_midi True \
  --task_id $TASK_ID \
  > "eval_logs/${LONG_NAME}___${TASK_ID}.log" 2>&1 &
else
  echo "Not found, run merging..."
  CUDA_VISIBLE_DEVICES=$GPU_ID python vla-scripts/merge_lora_weights_and_save.py \
    --base_checkpoint your_base_checkpoint_path \
    --lora_finetuned_checkpoint "$CKPT_PATH"

  CUDA_VISIBLE_DEVICES=$GPU_ID python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint $CKPT_PATH \
  --task_suite_name libero_10 \
  --use_midi_downstream True \
  --use_midi True \
  --task_id $TASK_ID \
  > "eval_logs/${LONG_NAME}___${TASK_ID}.log" 2>&1 &
fi







