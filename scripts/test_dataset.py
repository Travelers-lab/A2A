import yaml
from pathlib import Path
import torch
from data_utils.get_dataset import make_dataset

import numpy as np
from PIL import Image


def load_yaml_config(config_path: str | Path) -> dict:
    """加载YAML配置文件为Python字典"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)  # safe_load避免安全风险
    return config

if __name__ == "__main__":
    # 加载配置
    cfg_dict = load_yaml_config("yaml/cfg_bk.yaml")
    
    cfg_dict["dataset"]["video_backend"]="pyav"
    
    dataset = make_dataset(cfg_dict)

# if hasattr(cfg.policy, "drop_n_last_frames"):
#     shuffle = False
#     sampler = EpisodeAwareSampler(
#         dataset.meta.episodes["dataset_from_index"],
#         dataset.meta.episodes["dataset_to_index"],
#         episode_indices_to_use=dataset.episodes,
#         drop_n_last_frames=cfg.policy.drop_n_last_frames,
#         shuffle=True,
#     )
# else:
#     shuffle = True
#     sampler = None

    shuffle = True
    sampler = None

    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=1,
        batch_size=1,
        shuffle=False,
        sampler=None,
        pin_memory=True,
        drop_last=False,
        prefetch_factor=1,
    )

    #dataloader.dataset[0]
    for batch_data in dataloader:
        img = batch_data["observation.images.cam_high"]
        
        img_np = img[0].cpu().numpy()  # 形状：(C, H, W)
    
        # 3. 调整维度：CHW（通道在前）→ HWC（通道在后，PIL要求的格式）
        img_np = np.transpose(img_np, (1, 2, 0))

        # 4. 数据类型转换：float[0,1] → uint8[0,255]（PNG图片要求的格式）
        img_np = ((img_np+1)* 255/2).astype(np.uint8)

        # 5. 创建PIL图片对象并保存为PNG
        img_pil = Image.fromarray(img_np)
        img_pil.save("cam_high_sample.png")
        
        break


# dataloader = torch.utils.data.DataLoader(
#     dataset,
#     num_workers=cfg.num_workers,
#     batch_size=cfg.batch_size,
#     shuffle=shuffle and not cfg.dataset.streaming,
#     sampler=sampler,
#     pin_memory=device.type == "cuda",
#     drop_last=False,
#     prefetch_factor=2 if cfg.num_workers > 0 else None,
# )


#     from data_utils.lerobot_dataset import VLDataset

#     dataset = VLDataset()

#     shuffle = True
#     sampler = None

#     dataloader = torch.utils.data.DataLoader(
#         dataset,
#         num_workers=2,
#         batch_size=1,
#         shuffle=True,
#         sampler=None,
#         pin_memory=True,
#         drop_last=False,
#         prefetch_factor=2,
#     )

#     print(dataloader.dataset[0])