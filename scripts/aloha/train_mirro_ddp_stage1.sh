#!/bin/bash
export NCCL_BLOCKING_WAIT=1
export NCCL_IB_GID_INDEX=3
export NCCL_TIMEOUT_MINUTES=30
export NCCL_SOCKET_IFNAME=eth0,en0
export NCCL_NSOCKS_PERTHREAD=1
export NCCL_P2P_LEVEL=NVL
export WORLD_SIZE=72
export MASTER_ADDR=$(cat /etc/volcano/worker.host | head -n 1 | awk '{print $1}')
cat /etc/volcano/worker.host | sed 's/$/& slots=8/g' > /etc/aiosjob.hostfile
export PYTHONPATH=/data/private/2026/easy-mirro

## 预训练权重地址
mnop=/data/share/1919650160032350208/zhuj/ckpt/pi0

ANNO_DIR=/data/share/1919650160032350208/efs/nas-backup/total_annotation
TASKNAME=random_folding_shirts

OUTPUT=../results/mirro_results/${TASKNAME}

if [ -d "$OUTPUT" ]; then
   echo 'output exists'
else
   echo '!!output not exists!!'
   mkdir -p $OUTPUT
fi

# echo "Calculating norm stats..."
# python3 data_utils/get_norm_stats_by_task.py --task_name $TASKNAME --ckpt_dir $OUTPUT

deepspeed --master_port 29604 --num_gpus=8 --num_nodes=9 --hostfile /etc/aiosjob.hostfile --no_ssh --node_rank ${VC_TASK_INDEX} --master_addr ${MASTER_ADDR} ./training/train_mirro.py \
  --deepspeed scripts/zero2.json \
  --use_reasoning_as_instructions False \
  --flash_attn False \
  --chunk_size 50 \
  --vla_model_name 'mirro_s2' \
  --generate_reasoning True \
  --task_name $TASKNAME \
  --relative_control False \
  --annotation_dir $ANNO_DIR \
  --pretrain_vlm_backbone_path $mnop \
  --bf16 True \
  --output_dir $OUTPUT \
  --max_steps 400000 \
  --resize_image_size "(224,224)" \
  --per_device_train_batch_size 6 \
  --gradient_accumulation_steps 1 \
  --save_strategy "steps" \
  --save_steps 20000 \
  --save_total_limit 20 \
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
