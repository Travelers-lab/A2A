#!/bin/bash
set -e

## 环境变量设置
export NCCL_IB_HCA=mlx5_5:1,mlx5_6:1,mlx5_12:8,mlx5_13:8
# 禁用 InfiniBand，使用本地回环
export NCCL_SOCKET_IFNAME=lo
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
unset NCCL_IB_GID_INDEX
export PDSH_RCMD_TYPE=ssh

## 指定项目路径
export PYTHONPATH=/mnt/data/easy-mirro-vla_train_midea:$PYTHONPATH

## 模型和数据路径
MODEL_PATH=/path/to/mirro_checkpoint
PRETRAIN_VLM_PATH=/path/to/paligemma_tokenizer
NOISE_DATA_DIR=/path/to/train_noise_data
VAL_DATA_DIR=/path/to/val_noise_data
OUTPUT_DIR=/mnt/data/easy-mirro-vla_train_midea/checkpoints/noise_net_mh_init
LOG_DIR=${OUTPUT_DIR}/logs

## 训练参数
TARGET_TIMESTEP=4
BATCH_SIZE=32
NUM_EPOCHS=10
LEARNING_RATE=1e-4
WEIGHT_CLS=0.1
SAVE_INTERVAL=1
LOGGING_STEPS=10
NUM_WORKERS=4
GRADIENT_ACCUMULATION_STEPS=1

## Embedding 和 Noise 维度
EMBED_DIM=1024
NOISE_DIM=14

## 创建目录
mkdir -p ${OUTPUT_DIR}
mkdir -p ${LOG_DIR}

echo "=============================================="
echo "Training noise_net only (Multi-Hypothesis)"
echo "=============================================="
echo "MODEL_PATH=${MODEL_PATH}"
echo "PRETRAIN_VLM_PATH=${PRETRAIN_VLM_PATH}"
echo "NOISE_DATA_DIR=${NOISE_DATA_DIR}"
echo "VAL_DATA_DIR=${VAL_DATA_DIR}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "/mnt/data/easy-mirro-vla_train_midea/models/train_noise.py target_timestep=${TARGET_TIMESTEP}"
echo "BATCH_SIZE=${BATCH_SIZE}"
echo "NUM_EPOCHS=${NUM_EPOCHS}"
echo "LEARNING_RATE=${LEARNING_RATE}"
echo "=============================================="

python /mnt/data/easy-mirro-vla_train_midea/models/train_noise.py \
    --model_path ${MODEL_PATH} \
    --pretrain_vlm_path ${PRETRAIN_VLM_PATH} \
    --noise_data_dir ${NOISE_DATA_DIR} \
    --val_data_dir ${VAL_DATA_DIR} \
    --output_dir ${OUTPUT_DIR} \
    --target_timestep ${TARGET_TIMESTEP} \
    --embed_dim ${EMBED_DIM} \
    --noise_dim ${NOISE_DIM} \
    --batch_size ${BATCH_SIZE} \
    --num_train_epochs ${NUM_EPOCHS} \
    --learning_rate ${LEARNING_RATE} \
    --weight_cls ${WEIGHT_CLS} \
    --save_steps ${SAVE_INTERVAL} \
    --logging_steps ${LOGGING_STEPS} \
    --num_workers ${NUM_WORKERS} \
    --gradient_accumulation_steps ${GRADIENT_ACCUMULATION_STEPS} \
    2>&1 | tee ${LOG_DIR}/train_noise_$(date +%Y%m%d_%H%M%S).log