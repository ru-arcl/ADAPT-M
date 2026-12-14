#!/bin/bash
# InternVL2-8B VLA (VLM frozen + CVAE-ACT action expert) single-task fine-tune.
# Continues from the InternVL2-8B RoboTwin SFT ckpt; trains only the ACT/CVAE action head
# (DETR-style, ResNet18 per camera, KL+L1) on the frozen VLM's last-token hidden state.
# 8-GPU torchrun + DeepSpeed ZeRO-1. z-score norm (mean/std) from dataset_stats_all_task.pkl.
# Large batch for high GPU power. Saves latest model every epoch (spot-resume safe).
#   TASK=task_0 SHORT=bbh GPUS=8 bash train_internvl8b_vla_task.sh
set -x
export ZSH_VERSION="${ZSH_VERSION:-}"
# RoboTwin_t44 (transformers 4.44) — the legacy InternVL train code breaks on the RoboTwin
# env's transformers 4.57 (evaluation_strategy rename, dict.eos_token_id). t44 = compatible.
set +u; source ~/.bashrc; conda activate RoboTwin_t44; set -u
set -o pipefail   # so `python ... | tee` returns python's exit code, not tee's
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY 2>/dev/null || true

TASK=${TASK:?e.g. task_0}
SHORT=${SHORT:?e.g. bbh}
GPUS=${GPUS:-8}
# LARGE batch for high power: per-device 8 (up from the repo's 4); global = per_device*GPUS*grad_acc
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-8}
BATCH_SIZE=${BATCH_SIZE:-512}
GRADIENT_ACC=$(( BATCH_SIZE / PER_DEVICE_BATCH_SIZE / GPUS ))
[ "$GRADIENT_ACC" -lt 1 ] && GRADIENT_ACC=1
NUM_EPOCHS=${NUM_EPOCHS:-30}          # "一直训练": long schedule
SAVE_LIMIT=${SAVE_LIMIT:-3}           # keep latest N ckpts (8B ~16GB each)
SAVE_STRATEGY=${SAVE_STRATEGY:-epoch} # "steps" -> preemption-robust (loses only SAVE_STEPS, not a whole epoch)
SAVE_STEPS=${SAVE_STEPS:-500}         # used only when SAVE_STRATEGY=steps
MASTER_PORT=${MASTER_PORT:-$((20000 + RANDOM % 20000))}

LEGACY=/path/to/Code/VLA_RL_litao_0327_RL_LOOP/InternVL/internvl_chat
META=${META:-${LEGACY}/shell/data/RoboTwin/single_task_D405_v0306/${TASK}_${SHORT}.json}
VLM_CKPT=/path/to/Code/Dataset/ckpt_dir/internvl_sft_model/033126_robotwin_internvl_8B_full_9_ALL_tasks_D405_v0306/checkpoint-42140
OUTPUT_DIR=${OUTPUT_DIR:-/path/to/dataset/model_garden/internvla_8b_vla/${TASK}_${SHORT}_D405_v0306}
mkdir -p "$OUTPUT_DIR"

# toolchain from the legacy shell (local CUDA + conda compilers for DETR/deformable ops)
export CUDA_HOME=/path/to/cuda-12.1
export PATH="$CUDA_HOME/bin:${PATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"   # :- guard: unset on some nodes under set -u
export CC="${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-gcc"
export CXX="${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="$CXX"
export PYTHONPATH="${LEGACY}:${PYTHONPATH:-}"
export TF_CPP_MIN_LOG_LEVEL=3 LAUNCHER=pytorch
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}  # reduce fragmentation OOM
# per-job triton + inductor caches: many concurrent jobs sharing ~/.triton race on the
# autotune .pickle.tmp rename (FileNotFoundError) — isolate per task.
export TRITON_CACHE_DIR="${OUTPUT_DIR}/.triton_cache"
export TORCHINDUCTOR_CACHE_DIR="${OUTPUT_DIR}/.inductor_cache"
# torch_extensions: DeepSpeed fused ops + DETR deformable-attn JIT-compile into
# ~/.cache/torch_extensions and race across concurrent jobs (FileNotFoundError). Isolate per job.
export TORCH_EXTENSIONS_DIR="${OUTPUT_DIR}/.torch_ext"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
cd "$LEGACY"

# spot-resume: resume from the latest COMPLETE checkpoint. A ckpt whose save was interrupted
# (node died mid-write) is missing trainer_state.json / shards -> resuming from it crash-loops.
# So walk newest->oldest and pick the first one that has trainer_state.json AND all model shards.
# Delete the incomplete newer ones so save_total_limit accounting + HF's own scan stay consistent.
RESUME_ARG=""
for ck in $(ls -d "${OUTPUT_DIR}"/checkpoint-* 2>/dev/null | sort -t- -k2 -nr); do
  nshard=$(ls "${ck}"/model-*-of-*.safetensors 2>/dev/null | wc -l)
  nexpect=$(ls "${ck}"/model-*-of-*.safetensors 2>/dev/null | head -1 | grep -oE 'of-[0-9]+' | grep -oE '[0-9]+')
  if [ -f "${ck}/trainer_state.json" ] && [ -n "$nexpect" ] && [ "$nshard" -eq "$nexpect" ] && ls -d "${ck}"/global_step* >/dev/null 2>&1; then
    RESUME_ARG="--resume_from_checkpoint ${ck}"; echo "[resume] from ${ck} (complete: ${nshard}/${nexpect} shards)"; break
  else
    echo "[resume] SKIP incomplete ${ck} (shards ${nshard}/${nexpect:-?}, trainer_state=$( [ -f ${ck}/trainer_state.json ] && echo yes || echo NO )) -> removing"
    rm -rf "${ck}"
  fi
done
[ -z "$RESUME_ARG" ] && echo "[resume] no complete checkpoint -> fresh start"

echo "[internvl8b-vla $(date)] task=${TASK}(${SHORT}) GPUS=${GPUS} per_dev=${PER_DEVICE_BATCH_SIZE} grad_acc=${GRADIENT_ACC} global=$((PER_DEVICE_BATCH_SIZE*GPUS*GRADIENT_ACC))"
python -m torch.distributed.run \
  --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 \
  --nproc_per_node=${GPUS} --master_port=${MASTER_PORT} \
  internvl/train/internvla_finetune_action_head_with_distribution_plan_2_robotwin_D405.py \
  --model_name_or_path "${VLM_CKPT}" \
  --conv_style "internlm2-chat" \
  --output_dir "${OUTPUT_DIR}" \
  --meta_path "${META}" \
  --overwrite_output_dir True \
  --force_image_size 448 --max_dynamic_patch 6 --down_sample_ratio 0.5 --drop_path_rate 0.1 \
  --freeze_llm False --freeze_mlp False --freeze_backbone True --vision_select_layer -1 \
  --dataloader_num_workers 4 --bf16 True \
  --per_device_train_batch_size ${PER_DEVICE_BATCH_SIZE} \
  --gradient_accumulation_steps ${GRADIENT_ACC} \
  --save_strategy "${SAVE_STRATEGY}" --save_steps ${SAVE_STEPS} \
  --num_train_epochs ${NUM_EPOCHS} --save_total_limit ${SAVE_LIMIT} \
  --learning_rate 4e-5 --weight_decay 0.05 --warmup_ratio 0.03 --lr_scheduler_type "cosine" \
  --logging_steps 1 --max_seq_length 4096 --do_train True --grad_checkpoint True \
  --group_by_length False --dynamic_image_size True --use_thumbnail True --ps_version 'v2' \
  --deepspeed "zero_stage1_config.json" --report_to "tensorboard" ${RESUME_ARG} \
  2>&1 | tee -a "${OUTPUT_DIR}/training_log.txt"
rc=${PIPESTATUS[0]}
if [ "$rc" -eq 0 ]; then
  touch "${OUTPUT_DIR}/.train_done"
  echo "[internvl8b-vla DONE $(date)] ${OUTPUT_DIR}"
else
  echo "[internvl8b-vla FAILED rc=$rc $(date)] ${OUTPUT_DIR}"; exit "$rc"
fi
