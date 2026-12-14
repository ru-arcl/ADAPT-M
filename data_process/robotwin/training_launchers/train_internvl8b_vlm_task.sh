#!/bin/bash
# InternVL2-8B **VLM** single-task fine-tune (stage-1 SFT, no action head).
# Trains the LLM + MLP projector (ViT frozen) on one RoboTwin task's v0306 jsonl from
# robotwin_internvl_data_D405_filterd. 8-GPU torchrun + DeepSpeed ZeRO-1, bf16, grad-ckpt.
# "一直训练": long epoch schedule + auto-resume from the latest checkpoint (spot-safe).
# "只存 latest": save_strategy=epoch + save_total_limit=1.
# "拉满显存": per-device batch 8 (2x the legacy 4), max_dynamic_patch 6.
#   TASK=task_0 SHORT=bbh GPUS=8 bash scripts/sft/train_internvl8b_vlm_task.sh
set -x
export ZSH_VERSION="${ZSH_VERSION:-}"
# RoboTwin_t44 (transformers 4.44): the legacy InternVL train code breaks on 4.57.
set +u; source ~/.bashrc; conda activate RoboTwin_t44; set -u
set -o pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY 2>/dev/null || true

TASK=${TASK:?e.g. task_0}
SHORT=${SHORT:?e.g. bbh}
GPUS=${GPUS:-8}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-8}   # VRAM-maxing; drop to 4 if OOM
BATCH_SIZE=${BATCH_SIZE:-256}
GRADIENT_ACC=$(( BATCH_SIZE / PER_DEVICE_BATCH_SIZE / GPUS ))
[ "$GRADIENT_ACC" -lt 1 ] && GRADIENT_ACC=1
NUM_EPOCHS=${NUM_EPOCHS:-50}          # "一直训练"
SAVE_LIMIT=${SAVE_LIMIT:-1}           # keep ONLY the latest ckpt (8B ~16GB each)
MASTER_PORT=${MASTER_PORT:-$((20000 + RANDOM % 20000))}

LEGACY=/path/to/Code/VLA_RL_litao_0327_RL_LOOP/InternVL/internvl_chat
META=${META:-${LEGACY}/shell/data/RoboTwin/single_task_D405_v0306/${TASK}_${SHORT}.json}
BASE_MODEL=${BASE_MODEL:-/path/to/dataset/model_garden/base_model/v1-20250806-121548/checkpoint-25001}
LR=${LR:-4e-5}
TAG=${TAG:-}                          # optional suffix to run a 2nd variant of the same task
OUTPUT_DIR=${OUTPUT_DIR:-/path/to/dataset/model_garden/internvl_sft_model/0722_vlmft_${TASK}_${SHORT}_D405_v0306${TAG}}
mkdir -p "$OUTPUT_DIR"

# toolchain (local CUDA + conda compilers for the DeepSpeed fused ops)
export CUDA_HOME=/path/to/cuda-12.1
export PATH="$CUDA_HOME/bin:${PATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CC="${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-gcc"
export CXX="${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="$CXX"
export PYTHONPATH="${LEGACY}:${PYTHONPATH:-}"
export TF_CPP_MIN_LOG_LEVEL=3 LAUNCHER=pytorch
# per-job JIT caches: concurrent jobs race on the shared ~/.triton / ~/.cache/torch_extensions
export TRITON_CACHE_DIR="${OUTPUT_DIR}/.triton_cache"
export TORCHINDUCTOR_CACHE_DIR="${OUTPUT_DIR}/.inductor_cache"
export TORCH_EXTENSIONS_DIR="${OUTPUT_DIR}/.torch_ext"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
cd "$LEGACY"

# prebuild fused_adam single-process (avoid multi-rank JIT race)
python -c "from torch.utils.cpp_extension import verify_ninja_availability; verify_ninja_availability(); \
from deepspeed.ops.adam import FusedAdam; print('FusedAdam prebuild OK')" || true

# spot-resume: continue from the latest epoch checkpoint if one exists
RESUME_ARG=""
LAST_CKPT=$(ls -d "${OUTPUT_DIR}"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
if [ -n "$LAST_CKPT" ]; then RESUME_ARG="--resume_from_checkpoint ${LAST_CKPT}"; echo "[resume] from ${LAST_CKPT}"; fi

echo "[internvl8b-vlmft $(date)] task=${TASK}(${SHORT}) GPUS=${GPUS} per_dev=${PER_DEVICE_BATCH_SIZE} grad_acc=${GRADIENT_ACC} global=$((PER_DEVICE_BATCH_SIZE*GPUS*GRADIENT_ACC)) epochs=${NUM_EPOCHS}"
python -m torch.distributed.run \
  --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 \
  --nproc_per_node=${GPUS} --master_port=${MASTER_PORT} \
  internvl/train/internvl_chat_finetune.py \
  --model_name_or_path "${BASE_MODEL}" \
  --conv_style "internlm2-chat" \
  --output_dir "${OUTPUT_DIR}" \
  --meta_path "${META}" \
  --overwrite_output_dir True \
  --force_image_size 448 --max_dynamic_patch 6 --down_sample_ratio 0.5 --drop_path_rate 0.1 \
  --freeze_llm False --freeze_mlp False --freeze_backbone True --vision_select_layer -1 \
  --dataloader_num_workers 4 --bf16 True \
  --num_train_epochs ${NUM_EPOCHS} \
  --per_device_train_batch_size ${PER_DEVICE_BATCH_SIZE} \
  --gradient_accumulation_steps ${GRADIENT_ACC} \
  --evaluation_strategy "no" --save_strategy "epoch" --save_total_limit ${SAVE_LIMIT} \
  --learning_rate ${LR} --weight_decay 0.05 --warmup_ratio 0.03 --lr_scheduler_type "cosine" \
  --logging_steps 1 --max_seq_length 4096 --do_train True --grad_checkpoint True \
  --group_by_length True --dynamic_image_size True --use_thumbnail True --ps_version 'v2' \
  --deepspeed "zero_stage1_config.json" --report_to "tensorboard" ${RESUME_ARG} \
  2>&1 | tee -a "${OUTPUT_DIR}/training_log.txt"
rc=${PIPESTATUS[0]}
if [ "$rc" -eq 0 ]; then
  touch "${OUTPUT_DIR}/.train_done"
  echo "[internvl8b-vlmft DONE $(date)] ${OUTPUT_DIR}"
else
  echo "[internvl8b-vlmft FAILED rc=$rc $(date)] ${OUTPUT_DIR}"; exit "$rc"
fi
