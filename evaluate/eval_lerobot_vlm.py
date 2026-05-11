import sys
import time
import os
import torch
import numpy as np
import pickle
import yaml
from pathlib import Path
from tqdm import tqdm
from PIL import Image
from torchvision import transforms
import warnings
warnings.filterwarnings("ignore")

# ====================== 关键修正：移除Dataset_list，仅导入必要依赖 ======================
sys.path.append('/data/zhujian41/2026/easy-mirro')  # 你的项目根路径
from data_utils.get_dataset import make_dataset  # 仅保留make_dataset

# 原有导入保留
from evaluate.eval_mirro import * 
from transformers import AutoModel, AutoTokenizer

# 全局变量初始化
reasoning = ""
check_s2 = 1
query_frequency = 2

# ====================== 加载YAML配置函数（复用你的代码）======================
def load_yaml_config(config_path: str | Path) -> dict:
    """加载YAML配置文件为Python字典（safe_load避免安全风险）"""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"YAML配置文件不存在：{config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config

def eval_bc_custom(policy, deploy_env, policy_config):
    global reasoning
    global check_s2
    global query_frequency
    set_seed(0)
    rand_crop_resize = True

    policy.eval()
    policy = policy.to("cuda")

    # 仅适配MultiLeRobotDataset：使用num_frames作为总样本数
    max_timesteps = deploy_env.dataset.num_frames  
    print(f"Start Evaluation on MultiLeRobotDataset (Total samples: {max_timesteps})")
    print(f"YAML配置路径: {deploy_env.cfg_path}")
    print(f"数据集根路径: {deploy_env.cfg_dict.get('root', [])}")

    correct = 0
    total = 0

    for t in tqdm(range(0, max_timesteps, 20000)):
        # 提取MultiLeRobotDataset样本（接口兼容）
        obs_dict, current_raw_lang, current_ans = deploy_env.get_obs(['cam_left_wrist', 'cam_right_wrist', 'cam_top'])
        
        # 预处理数据（原有逻辑保留）
        cur_state_np_raw, traj_rgb_np = get_obs(obs_dict, True)

        # 图片resize & crop（原有逻辑保留）
        curr_image = torch.from_numpy(traj_rgb_np).float().cuda()
        if rand_crop_resize:
            original_size = curr_image.shape[-2:]
            ratio = 0.95
            curr_image = curr_image[...,
                         int(original_size[0] * (1 - ratio) / 2): int(original_size[0] * (1 + ratio) / 2),
                         int(original_size[1] * (1 - ratio) / 2): int(original_size[1] * (1 + ratio) / 2)]
            curr_image = curr_image.squeeze(0)
            resize_transform = transforms.Resize(original_size, antialias=True)
            curr_image = resize_transform(curr_image)
            traj_rgb_np = curr_image.unsqueeze(0)
            traj_rgb_np = traj_rgb_np.cpu().numpy()

        policy.reset()
        with torch.inference_mode():
            # 模型输入准备（原有逻辑保留）
            batch = prepare_inputs(traj_rgb_np, cur_state_np_raw, current_raw_lang, state_repr=getattr(policy.config, "state_repr", "continuous"))
            batch['is_s1'] = (not getattr(policy.config, "moe", False)) | (t % check_s2 != 0)
            batch['is_s1'] = False
            batch['is_vl_data'] = torch.tensor([True])
            batch['generate_reasoning'] = policy_config['generate_reasoning']

            # 模型推理
            action, outputs_text = policy.select_action(batch)
        
        # 准确率统计（增强匹配逻辑）
        pred_text = outputs_text.strip()
        gt_text = str(current_ans).strip()
        
        pred_option = pred_text  # 完整文本匹配；选项类可改为 pred_text[0]
        is_correct = False
        
        # 双向包含匹配，兼容MultiLeRobotDataset的reasoning格式
        if (pred_option.lower().replace(" ", "") in gt_text.lower().replace(" ", "") or 
            gt_text.lower().replace(" ", "") in pred_option.lower().replace(" ", "")):
            correct += 1
            is_correct = True
        
        total += 1
        
        # 打印样本信息（含数据集来源）
        dataset_name = deploy_env.get_dataset_name(t)
        print(f"\nDataset: {dataset_name} | Task: {current_raw_lang[:50]}...")
        print(f"GT (Reasoning): {gt_text[:100]}... | Pred: {pred_text[:100]}... | Correct: {is_correct}")
        
    # 输出最终准确率
    acc = correct / total if total > 0 else 0
    print("="*60)
    print(f"Final MultiLeRobotDataset Accuracy: {acc * 100:.2f}% ({correct}/{total})")
    print("="*60)


class MultiLeRobotDataEnv():
    """
    仅适配MultiLeRobotDataset的伪环境（移除Dataset_list依赖）
    完全基于YAML + make_dataset初始化
    """
    def __init__(
        self,
        cfg_path: str | Path = "yaml/cfg.yaml",  # YAML配置文件路径
        target_im_size: int = 480  # 适配原评测的图片尺寸
    ):
        self.time_step = 0
        self.target_im_size = target_im_size
        self.cfg_path = cfg_path

        # ====================== 核心：加载YAML配置 + 调用make_dataset创建MultiLeRobotDataset ======================
        print(f"Loading YAML config from: {self.cfg_path}")
        try:
            # 1. 加载YAML配置
            self.cfg_dict = load_yaml_config(self.cfg_path)
            
            # 2. 调用make_dataset创建MultiLeRobotDataset
            self.dataset = make_dataset(self.cfg_dict)
            
            # 3. 验证是否为MultiLeRobotDataset（检查核心属性）
            if not hasattr(self.dataset, "_datasets") or not hasattr(self.dataset, "num_frames"):
                raise TypeError("make_dataset返回的不是合法的MultiLeRobotDataset")
            
            self.total_samples = self.dataset.num_frames
            self.root_list = self.cfg_dict.get("root", [])  # 从YAML获取多数据集根路径
            self.vl_dataset_offset = len(self.root_list)  # VLDataset在MultiLeRobotDataset中的起始索引

            print(f"Successfully loaded MultiLeRobotDataset!")
            print(f"- Total samples: {self.total_samples}")
            print(f"- Sub-datasets count: {len(self.dataset._datasets)}")

        except Exception as e:
            print(f"Error loading MultiLeRobotDataset: {e}")
            self.total_samples = 0
            self.dataset = []
            self.cfg_dict = {}
            self.root_list = []
            self.vl_dataset_offset = 0
        
        # 相机字段映射（仅适配MultiLeRobotDataset的统一字段）
        self.camera_names = ['cam_left_wrist', 'cam_right_wrist', 'cam_top']
        self.cam_mapping = {
            'cam_left_wrist': 'observation.images.cam_left_wrist',
            'cam_right_wrist': 'observation.images.cam_right_wrist',
            'cam_top': 'observation.images.cam_high'
        }

    def step(self, action, mode=''):
        """空实现，兼容原接口"""
        pass

    def reset(self):
        """重置时间步"""
        self.time_step = 0

    def get_dataset_name(self, idx: int) -> str:
        """
        仅针对MultiLeRobotDataset：根据全局索引获取样本所属子数据集名称
        无需Dataset_list，直接从root路径和子数据集结构推导
        """
        if self.total_samples == 0 or not hasattr(self.dataset, "_datasets"):
            return "Unknown-MultiLeRobotDataset"
        
        current_idx = 0
        # 1. 遍历MultiLeRobotDataset的子数据集（_datasets属性）
        for ds_idx, sub_ds in enumerate(self.dataset._datasets):
            ds_len = sub_ds.num_frames
            if current_idx <= idx < current_idx + ds_len:
                # 判断子数据集类型并返回名称
                if ds_idx < len(self.root_list):
                    # 前N个是root_list中的数据集（RoboCOIN/RealSourceData/midea）
                    root_path = self.root_list[ds_idx]
                    return f"MultiLeRobot-{root_path.split('/')[-1]}"
                else:
                    # 后续是VLDataset
                    return f"MultiLeRobot-VLDataset-{ds_idx - len(self.root_list) + 1}"
            current_idx += ds_len
        
        return "Unknown-MultiLeRobotDataset"

    def get_obs(self, keys):
        """
        仅适配MultiLeRobotDataset：提取样本并统一格式
        """
        # 初始化空观测
        obs = {'images': {}, 'joints': np.zeros(14, dtype=np.float32)}
        raw_lang = ""
        ans = ""

        if self.total_samples == 0 or not self.dataset:
            for k in self.camera_names:
                obs['images'][k] = np.zeros((self.target_im_size, int(self.target_im_size * 4/3), 3), dtype=np.uint8)
            return obs, raw_lang, ans

        # 从MultiLeRobotDataset提取样本
        idx = self.time_step % self.total_samples
        sample = self.dataset[idx]

        # 提取MultiLeRobotDataset的核心字段
        raw_lang = sample.get('task', "")  # 所有子数据集统一的task字段
        ans = sample.get('reasoning', "")  # 所有子数据集统一的reasoning字段
        state = sample.get('observation.state', torch.zeros(14))
        obs['joints'] = state.cpu().numpy().astype(np.float32)

        # 处理图片数据（仅适配MultiLeRobotDataset的图片格式）
        for cam_name in keys:
            dataset_cam_key = self.cam_mapping.get(cam_name, 'observation.images.cam_high')
            img_tensor = sample.get(dataset_cam_key, torch.zeros(3, 224, 224))

            # 格式转换：Tensor→Numpy + CHW→HWC + float[0,1]→uint8[0,255]
            img_np = img_tensor.cpu().numpy()
            img_np = np.transpose(img_np, (1, 2, 0))
            img_np = (img_np * 255).astype(np.uint8)

            # 适配目标尺寸
            if img_np.shape[0] != self.target_im_size:
                resize_transform = transforms.Resize(
                    (self.target_im_size, int(self.target_im_size * 4/3)),
                    antialias=True
                )
                img_pil = Image.fromarray(img_np)
                img_pil_resized = resize_transform(img_pil)
                img_np = np.array(img_pil_resized)

            obs['images'][cam_name] = img_np

        self.time_step += 200000
        return obs, raw_lang, ans


if __name__ == '__main__':
    # ====================== 配置参数 ======================
    # 1. 模型配置（保持不变）
    policy_config = {
        #"model_path": "/data/share/1919650160032350208/foundation_model/easy-mirro/mirro_results/random_folding_shirts_v1/checkpoint-80000",
        "model_path": "/data/private/2026/results/mirro_results/random_folding_shirts/checkpoint-100000",
        "pretrain_vlm_path": "/data/share/1919650160032350208/zhuj/ckpt/pi0", 
        'control_mode': 'absolute',
        'generate_reasoning': True,
        'query_frequency': 2,
    }

    # 2. YAML配置路径（修改为你的实际路径）
    yaml_config = {
        "cfg_path": "yaml/cfg_bk.yaml",  # 替换为你的cfg.yaml实际路径
        "target_im_size": 480
    }

    # 全局图片尺寸
    global im_size
    im_size = yaml_config['target_im_size']

    # ====================== 加载模型（原有逻辑保留）======================
    print("Loading Policy Model...")
    policy = AutoModel.from_pretrained(policy_config['model_path'], ignore_mismatched_sizes=True)
    policy.language_tokenizer = AutoTokenizer.from_pretrained(policy_config['pretrain_vlm_path'])
    p = '/'.join(policy_config['model_path'].split('/')[:-1])
    
    # # 加载数据集统计信息（可选）
    # stats_path = os.path.join(p, "dataset_stats.pkl")
    # if os.path.exists(stats_path):
    #     with open(stats_path, 'rb') as f:
    #         stats = pickle.load(f)
    #     policy.set_normalize(stats)
    # else:
    #     print(f"Warning: {stats_path} not found. Normalization might be incorrect.")

    if getattr(policy.config, "moe", False):
        policy._init_moe_for_inference()
    
    # 模型精度转换（原有逻辑保留）
    policy.model.state_proj.to(torch.bfloat16)
    policy.model.action_in_proj.to(torch.bfloat16)
    policy.model.action_out_proj.to(torch.bfloat16)
    policy.model.action_time_mlp_in.to(torch.bfloat16)
    policy.model.action_time_mlp_out.to(torch.bfloat16)
    policy.model.action_out_proj.to(torch.float32)

    # ====================== 实例化环境（仅适配MultiLeRobotDataset）======================
    multi_robot_env = MultiLeRobotDataEnv(
        cfg_path=yaml_config['cfg_path'],
        target_im_size=yaml_config['target_im_size']
    ) 

    # ====================== 开始评估 ======================
    eval_bc_custom(policy, multi_robot_env, policy_config)

    print("MultiLeRobotDataset Evaluation Finished.")
    exit()