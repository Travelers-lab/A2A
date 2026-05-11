#!/bin/bash
export NCCL_IB_HCA=mlx5_5:1,mlx5_6:1,mlx5_12:8,mlx5_13:8
# 禁用 InfiniBand，使用本地回环
export NCCL_SOCKET_IFNAME=lo
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
unset NCCL_IB_GID_INDEX  # 不需要
#export NCCL_P2P_LEVEL=NVL
# export  NCCL_DEBUG=INFO
export PDSH_RCMD_TYPE=ssh
## 指定项目路径
export PYTHONPATH=/home/ubuntu/wcj_code/easy-mirro-vla_train_midea

## 预训练权重地址
mnop=/home/ubuntu/Downloads/pi0/wangcj208-other-nzo4/

ANNO_DIR=/data/share/1919650160032350208/efs/nas-backup/total_annotation
TASKNAME=random_folding_shirts

OUTPUT=../results/mirro_results/${TASKNAME}

if [ -d "$OUTPUT" ]; then
   echo 'output exists'
else
   echo '!!output not exists!!'
   mkdir -p $OUTPUT
fi

echo "Calculating norm stats..."
python3 data_utils/get_norm_stats_by_task.py --task_name $TASKNAME --ckpt_dir $OUTPUT

deepspeed --master_port 29604 --num_gpus=1 --num_nodes=1 ./training/train_mirro.py \
  --deepspeed scripts/zero2.json \
  --use_reasoning_as_instructions False \
  --flash_attn False \
  --chunk_size 50 \
  --vla_model_name 'mirro' \
  --task_name $TASKNAME \
  --relative_control False \
  --annotation_dir $ANNO_DIR \
  --pretrain_vlm_backbone_path $mnop \
  --bf16 True \
  --output_dir $OUTPUT \
  --max_steps 200000 \
  --resize_image_size "(224,224)" \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --save_strategy "steps" \
  --save_steps 10000 \
  --save_total_limit 50 \
  --learning_rate 2e-5 \
  --weight_decay 0. \
  --warmup_ratio 0.01 \
  --lr_scheduler_type "cosine" \
  --logging_steps 10 \
  --tf32 True \
  --model_max_length 2048 \
  --gradient_checkpointing False \
  --dataloader_num_workers 8 \
  --report_to tensorboard \
  --logging_dir $OUTPUT/log | tee $OUTPUT/log.log
