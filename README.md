# Easy Mirro
## 1. 项目说明
本项目提供一个简单的`pi0`版本`mirro`训练代码框架

## 2. 环境配置

### （1）直接安装
```bash
conda create -n mirro python=3.10 -y
conda activate mirro
pip install -r requirements.txt
``` 

### （2）使用镜像
火山云可以直接使用如下镜像，不用自行配置环境：
```bash
registry-cn-guian.midea.com/aios/pi0-h20:snap-zhujian41-v20251126163907
``` 
环境启动命令：
```bash
conda activate mirro
``` 

## 3. 训练
### （1）单机训练
适合在单卡开发环境下调通模型，可直接运行下面脚本：
```bash
bash scripts/aloha/train_mirro.sh
``` 
`scripts/aloha/train_mirro.sh`脚本中有以下需要修改：

1. 修改为自己的mirro项目路径：
```bash
export PYTHONPATH=/data/share/1919650160032350208/sty/easy-mirro
``` 


2. 修改为自己的预训练pi0权重地址：
```bash
mnop=/data/share/1919650160032350208/zhuj/ckpt/pi0
``` 


3. 修改为数据集的标注存储地址：
```bash
ANNO_DIR=/data/share/1919650160032350208/efs/nas-backup/total_annotation
``` 


4. 修改`taskname`与`constants.py`中的数据集列表名对应：
```bash
TASKNAME=random_folding_shirts
``` 
这里，`data_utils/constants.py`脚本中需要修改`taskname`，与上面脚本中对应，`dataset_dir`中列出需要使用的数据集

一个示例如下：
```bash
TASK_CONFIGS = {
    'random_folding_shirts': {
        'dataset_dir': ["/data/share/1919650160032350208/efs/nas-backup/compressed_data/static_aloha_vr/random_folding_shirts_basket_1folded_xdyna_zby_20251028_compressed",],
        'episode_len': 1000,
        'camera_names': ['cam_high', 'cam_left_wrist', 'cam_right_wrist']
    },
}
``` 

5. 修改为自己的输出路径
```bash
OUTPUT=./train_results/mirro_results/${TASKNAME}
``` 


### （2）多机训练
可直接运行：
```bash
bash scripts/aloha/train_mirro_ddp.sh
``` 

多机训练脚本`scripts/aloha/train_mirro_ddp.sh`在单机训练脚本`scripts/aloha/train_mirro.sh`的基础上，还需要修改以下地方
```bash
export WORLD_SIZE=16
``` 
修改为多机多卡的总GPU数，如2台机器每个机器8卡，则为16

同时修改：
```bash
deepspeed --num_gpus=8 --num_nodes=2
``` 