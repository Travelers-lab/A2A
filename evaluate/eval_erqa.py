import sys
import time
import os
import torch
import numpy as np
import pickle
from tqdm import tqdm
from PIL import Image
from torchvision import transforms
from datasets import load_dataset  # 新增：用于加载ERQA数据集

# 添加你的项目路径
sys.path.append('/data/share/1919650160032350208/foundation_model/easy-mirro')
from evaluate.eval_mirro import * 
from transformers import AutoModel, AutoTokenizer

# 全局变量初始化
reasoning = ""
check_s2 = 1
query_frequency = 2

def eval_bc_custom(policy, deploy_env, policy_config):
    global reasoning
    global check_s2
    global query_frequency
    set_seed(0)
    rand_crop_resize = True

    policy.eval()
    policy = policy.to("cuda")

    # 设置最大步数为数据集的大小
    max_timesteps = deploy_env.num_episodes
    print(f"Start Evaluation on ERQA dataset (Total: {max_timesteps})")

    correct = 0
    total = 0

    for t in tqdm(range(max_timesteps)):
        # 获取观测数据、问题(raw_lang)和答案(current_ans)
        obs_dict, current_raw_lang, current_ans = deploy_env.get_obs(['cam_left_wrist', 'cam_right_wrist', 'cam_top', 'joints'])
        
        # 预处理数据
        cur_state_np_raw, traj_rgb_np = get_obs(obs_dict, True)

        # 处理图片 resize & crop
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
            # 准备输入 Batch
            batch = prepare_inputs(traj_rgb_np, cur_state_np_raw, current_raw_lang, state_repr=getattr(policy.config, "state_repr", "continuous"))
            batch['is_s1'] = (not getattr(policy.config, "moe", False)) | (t % check_s2 != 0)
            batch['is_s1'] = False
            batch['is_vl_data'] = torch.tensor([True]) # 标记为 VL 数据
            batch['generate_reasoning'] = policy_config['generate_reasoning']

            # 模型推理
            action, outputs_text = policy.select_action(batch)
        
        # --- 统计准确率逻辑 ---
        pred_text = outputs_text.strip()
        gt_text = str(current_ans).strip()
        
        # 简单的后处理：通常取第一个字符作为选项 (A, B, C, D)
        # 如果模型输出比较长（例如 "The answer is A"），尝试提取第一个非空字符或按需解析
        pred_option = pred_text#[0] if len(pred_text) > 0 else ""
        
        is_correct = False
        # 不区分大小写进行比较
        if pred_option.lower() == gt_text.lower():
            correct += 1
            is_correct = True
        
        total += 1
        
        # 打印当前样本结果
        print(f"\nTask: {current_raw_lang}")
        print(f"GT: {gt_text} | Pred: {pred_text} | Correct: {is_correct}")
        
    # 循环结束后打印总准确率
    acc = correct / total if total > 0 else 0
    print("="*30)
    print(f"Final ERQA Accuracy: {acc * 100:.2f}% ({correct}/{total})")
    print("="*30)


class ERQAEnv():
    """
    专门用于适配 ERQA 数据集的伪环境
    """
    def __init__(self):
        self.time_step = 0
        
        # 加载数据集
        print("Loading ERQA dataset...")
        try:
            ds = load_dataset("/data/share/1919650160032350208/sty/vqa_bench/ERQA")
            self.dataset = ds["test"]
            self.num_episodes = len(self.dataset)
            print(f"Loaded {self.num_episodes} entries from ERQA test set.")
        except Exception as e:
            print(f"Error loading dataset: {e}")
            self.num_episodes = 0
            self.dataset = []
        
        self.camera_names = ['cam_left_wrist', 'cam_right_wrist', 'cam_top']
        self.im_size = 480 # 保持默认图片大小

    def step(self, action, mode=''):
        pass

    def reset(self):
        pass

    def get_obs(self, keys):
        obs = {'images': {}, 'joints': np.zeros(14)}
        raw_lang = ""
        ans = ""

        if self.num_episodes == 0:
            for k in self.camera_names:
                obs['images'][k] = np.zeros((self.im_size, self.im_size * 4 // 3, 3), dtype=np.uint8)
            return obs, raw_lang, ans

        # 获取当前样本
        idx = self.time_step % self.num_episodes
        example = self.dataset[idx]
        
        # 提取问题和答案
        raw_lang = example['question']
        ans = example['answer']
        
        # 提取图片 (ERQA dataset 中 images 是一个 list，通常取第一个)
        # 这里的图片已经是 PIL Image 对象，不需要路径读取
        pil_img = example['images'][0].convert('RGB')
        
        img_array_hwc = np.zeros((self.im_size, self.im_size * 4 // 3, 3), dtype=np.uint8)
        
        if pil_img:
            # Resize 图片以适配模型输入要求 (480x640)
            resize_transform = transforms.Resize((self.im_size, self.im_size * 4 // 3), antialias=True)
            pil_img_resized = resize_transform(pil_img)
            img_array_hwc = np.array(pil_img_resized) # 转为 Numpy (H, W, C)

        # 填充观测字典
        # 模拟VL数据：只有第一个相机有图片，其他是黑图
        for i, cam_name in enumerate(self.camera_names):
            if cam_name in keys:
                if i == 0:  # 假设模型主要看 cam_left_wrist 位置的图作为 VL 输入
                    obs['images'][cam_name] = img_array_hwc
                else:
                    obs['images'][cam_name] = np.zeros((self.im_size, self.im_size*4//3, 3), dtype=np.uint8)
        
        self.time_step += 1
        return obs, raw_lang, ans


if __name__ == '__main__':
    # 配置保持不变
    policy_config = {
        # "model_path": "/data/share/1919650160032350208/sty/mix_training/mirro/train_results/mirro_results_vl/random_folding_shirts/checkpoint-1000",
        # "model_path": "/data/share/1919650160032350208/sty/mirro/train_results/mirro_results_vl/pick_and_place/checkpoint-5000",
        "model_path": "/data/share/1919650160032350208/foundation_model/easy-mirro/mirro_results/random_folding_shirts/checkpoint-20000",
        "pretrain_vlm_path": "/data/share/1919650160032350208/zhuj/ckpt/pi0", 
        'control_mode': 'absolute',
        'generate_reasoning': True,
        'query_frequency': 2,
    }
    
    global im_size
    im_size = 480 

    # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>policy<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    print("Loading Policy Model...")
    policy = AutoModel.from_pretrained(policy_config['model_path'],ignore_mismatched_sizes=True)
    policy.language_tokenizer = AutoTokenizer.from_pretrained(policy_config['pretrain_vlm_path'])
    p = '/'.join(policy_config['model_path'].split('/')[:-1])
    
    # 尝试加载 dataset_stats.pkl，如果找不到可能需要跳过或给默认值
    stats_path = os.path.join(p, "dataset_stats.pkl")
    if os.path.exists(stats_path):
        with open(stats_path, 'rb') as f:
            stats = pickle.load(f)
        policy.set_normalize(stats)
    else:
        print(f"Warning: {stats_path} not found. Normalization might be incorrect.")

    if getattr(policy.config, "moe", False):
        policy._init_moe_for_inference()
    
    # 转换模型精度
    policy.model.state_proj.to(torch.bfloat16)
    policy.model.action_in_proj.to(torch.bfloat16)
    policy.model.action_out_proj.to(torch.bfloat16)
    policy.model.action_time_mlp_in.to(torch.bfloat16)
    policy.model.action_time_mlp_out.to(torch.bfloat16)
    policy.model.action_out_proj.to(torch.float32)

    # --- 实例化新的 ERQA 环境 ---
    erqa_env = ERQAEnv() 

    # --- 开始评估 ---
    eval_bc_custom(policy, erqa_env, policy_config)

    print("Evaluation Finished.")
    exit()