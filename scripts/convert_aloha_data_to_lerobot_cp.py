"""
Script to convert Aloha hdf5 data to the LeRobot dataset v2.0 format.

Example usage: uv run examples/aloha_real/convert_aloha_data_to_lerobot.py --raw-dir /path/to/raw/data --repo-id <org>/<dataset-name>
"""

import dataclasses
from pathlib import Path
import shutil
from typing import Literal
#from constants import TASK_CONFIGS
import h5py
# from lerobot.datasets.lerobot_dataset import LEROBOT_HOME
from lerobot.datasets.lerobot_dataset import LeRobotDataset
# from lerobot.datasets.push_dataset_to_hub._download_raw import download_raw
import numpy as np
import torch
import tqdm
import tyro
import json
import os
CAMERA_NAMES=[
        "cam_high",
        # "cam_low",
        "cam_left_wrist",
        "cam_right_wrist",
    ]

@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = True
    tolerance_s: float = 0.0001
    image_writer_processes: int = 16
    image_writer_threads: int = 8
    video_backend: str | None = None


DEFAULT_DATASET_CONFIG = DatasetConfig()


def create_empty_dataset(
    repo_id: str,                     # 数据集仓库ID，格式: "组织名/数据集名"
    robot_type: str,                  # 机器人类型，如 "aloha" 或 "mobile_aloha"
    mode: Literal["video", "image"] = "video",  # 数据存储模式：视频或图像序列
    *,
    has_velocity: bool = False,       # 是否包含速度数据
    root: str = None,                 # 数据集根目录路径
    has_effort: bool = False,         # 是否包含力矩数据
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,  # 数据集配置参数
) -> LeRobotDataset:
    """
    创建一个空的LeRobot数据集，设置数据结构和特征定义。
    
    返回值:
        LeRobotDataset: 初始化好的空数据集对象，包含以下特征：
            - observation.state: (14,) float32 数组，机器人关节状态
            - action: (14,) float32 数组，机器人动作
            - observation.velocity: 可选，(14,) float32 数组，关节速度
            - observation.effort: 可选，(14,) float32 数组，关节力矩
            - observation.images.[camera_name]: (3, 480, 640) 图像数据
    """
    motors = [
        "right_waist",
        "right_shoulder",
        "right_elbow",
        "right_forearm_roll",
        "right_wrist_angle",
        "right_wrist_rotate",
        "right_gripper",
        "left_waist",
        "left_shoulder",
        "left_elbow",
        "left_forearm_roll",
        "left_wrist_angle",
        "left_wrist_rotate",
        "left_gripper",
    ]
    cameras = CAMERA_NAMES

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": [
                motors,
            ],
        },
        "action": {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": [
                motors,
            ],
        },
    }

    if has_velocity:
        features["observation.velocity"] = {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": [
                motors,
            ],
        }

    if has_effort:
        features["observation.effort"] = {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": [
                motors,
            ],
        }

    for cam in cameras:
        features[f"observation.images.{cam}"] = {
            "dtype": mode,
            "shape": (3, 480, 640),
            "names": [
                "channels",
                "height",
                "width",
            ],
        }

    # if Path(LEROBOT_HOME / repo_id).exists():
    #     shutil.rmtree(LEROBOT_HOME / repo_id)

    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=50,
        root=root,
        robot_type=robot_type,
        features=features,
        use_videos=dataset_config.use_videos,
        tolerance_s=dataset_config.tolerance_s,
        image_writer_processes=dataset_config.image_writer_processes,
        image_writer_threads=dataset_config.image_writer_threads,
        video_backend=dataset_config.video_backend,
    )


def get_cameras(hdf5_files: list[Path]) -> list[str]:
    """
    从HDF5文件中获取可用的相机列表。
    
    参数:
        hdf5_files: list[Path] - HDF5文件路径列表
        
    返回值:
        list[str]: 相机名称列表，不包含深度相机
    """
    with h5py.File(hdf5_files[0], "r") as ep:
        # ignore depth channel, not currently handled
        return [key for key in ep["/observations/images"].keys() if "depth" not in key]  # noqa: SIM118


def has_velocity(hdf5_files: list[Path]) -> bool:
    """
    检查HDF5文件是否包含速度数据。
    
    参数:
        hdf5_files: list[Path] - HDF5文件路径列表
        
    返回值:
        bool: 如果数据集包含速度数据返回True，否则返回False
    """
    with h5py.File(hdf5_files[0], "r") as ep:
        return "/observations/qvel" in ep


def has_effort(hdf5_files: list[Path]) -> bool:
    """
    检查HDF5文件是否包含力矩数据。
    
    参数:
        hdf5_files: list[Path] - HDF5文件路径列表
        
    返回值:
        bool: 如果数据集包含力矩数据返回True，否则返回False
    """
    with h5py.File(hdf5_files[0], "r") as ep:
        return "/observations/effort" in ep


def load_raw_images_per_camera(ep: h5py.File, cameras: list[str]) -> dict[str, np.ndarray]:
    """
    从HDF5文件中加载每个相机的图像数据。
    
    参数:
        ep: h5py.File - 打开的HDF5文件对象
        cameras: list[str] - 相机名称列表
        
    返回值:
        dict[str, np.ndarray]: 相机名称到图像数据的映射
            - 键: 相机名称
            - 值: 形状为(帧数, 高度, 宽度, 通道数)的图像数组
    """
    imgs_per_cam = {}
    for camera in cameras:
        uncompressed = ep[f"/observations/images/{camera}"].ndim == 4

        if uncompressed:
            # load all images in RAM
            imgs_array = ep[f"/observations/images/{camera}"][:]
        else:
            import cv2

            # load one compressed image after the other in RAM and uncompress
            imgs_array = []
            for data in ep[f"/observations/images/{camera}"]:
                #imgs_array.append(cv2.cvtColor(cv2.imdecode(data, 1), cv2.COLOR_BGR2RGB))
                imgs_array.append(cv2.imdecode(data, 1))
            imgs_array = np.array(imgs_array)

        imgs_per_cam[camera] = imgs_array
    return imgs_per_cam


def load_raw_episode_data(
    ep_path: Path,
) -> tuple[dict[str, np.ndarray], torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """
    从HDF5文件中加载一个片段的原始数据。
    
    参数:
        ep_path: Path - HDF5文件路径
        
    返回值:
        tuple: 包含以下元素的元组：
            - dict[str, np.ndarray]: 相机名称到图像数据的映射
            - torch.Tensor: 机器人关节状态数据，形状为(帧数, 关节数)
            - torch.Tensor: 机器人动作数据，形状为(帧数, 关节数)
            - torch.Tensor | None: 速度数据，如果存在的话
            - torch.Tensor | None: 力矩数据，如果存在的话
    """
    with h5py.File(ep_path, "r") as ep:
        try:  # only used for agelix and franka
            if 'temp' in ep:
                qpos = ep['/temp/qpos'][()]
                action = ep['/temp/action'][()][:]
            else:
                qpos = ep['/observations/qpos'][()]
                action = ep['/action'][()][:]
        except:  # for mobile aloha
            qpos = np.concatenate([
                ep['/state/joint_position/left'][()][:-1],
                ep['/state/joint_position/right'][()][:-1],
                # root['/state/base_vel'][()][:-1]
            ], axis=1)
            action = np.concatenate([
                ep['/state/joint_position/left'][()][1:],
                ep['/state/joint_position/right'][()][1:],
                # root['/action/base_vel'][()][:-1]
            ], axis=1)
        qpos = qpos.astype(np.float32)
        action = action.astype(np.float32)
        velocity = None
        if "/observations/qvel" in ep:
            velocity = torch.from_numpy(ep["/observations/qvel"][:])

        effort = None
        if "/observations/effort" in ep:
            effort = torch.from_numpy(ep["/observations/effort"][:])

        imgs_per_cam = load_raw_images_per_camera(
            ep,
            CAMERA_NAMES,
        )

    return imgs_per_cam, qpos, action, velocity, effort


def populate_dataset(
    dataset: LeRobotDataset,          # 目标数据集对象
    hdf5_files: list[Path],           # HDF5文件路径列表
    task: str,                        # 任务名称
    episodes: list[int] | None = None,# 要处理的片段索引列表
    anno_data_json: list[Path] | None = None,  # 标注数据JSON
) -> (LeRobotDataset, list):
    """
    将原始数据填充到数据集中。
    
    参数:
        dataset: LeRobotDataset - 目标数据集对象
        hdf5_files: list[Path] - HDF5文件路径列表
        task: str - 任务名称
        episodes: list[int] | None - 要处理的片段索引列表，None表示处理所有片段
        anno_data_json: list[Path] | None - 标注数据JSON
        
    返回值:
        tuple:
            - LeRobotDataset: 填充后的数据集对象
            - list: 标注数据列表，每个元素是一个字典，包含片段索引和对应的语言描述
    """
    if episodes is None:
        episodes = range(len(hdf5_files))
    anno_jsonl = []
    for ep_idx in tqdm.tqdm(episodes[:], desc='Remaining episodes in each task:'):
        ep_path = hdf5_files[ep_idx]
        temp = anno_data_json[str(ep_path).split("/")[-1].split(".")[0]]

        index_list = [e['end_frame'] for e in temp['actions']]
        reasoning_list = [e['description'] for e in temp['actions']]
        cur_language_reasoning = dict(index_list=index_list, reasoning_list=reasoning_list, instructions=temp['title'])
        imgs_per_cam, state, action, velocity, effort = load_raw_episode_data(ep_path)
        num_frames = state.shape[0]

        for i in range(num_frames):
            frame = {
                "observation.state": state[i],
                "action": action[i],
            }

            for camera, img_array in imgs_per_cam.items():
                frame[f"observation.images.{camera}"] = img_array[i]

            if velocity is not None:
                frame["observation.velocity"] = velocity[i]
            if effort is not None:
                frame["observation.effort"] = effort[i]

            dataset.add_frame(frame, task=task)
        anno_jsonl.append({dataset.episode_buffer["episode_index"]: cur_language_reasoning})
        print(anno_jsonl)
        dataset.save_episode()

    return dataset, anno_jsonl


def port_aloha(
    raw_dir: Path,                    # 原始数据目录路径
    annotation_dir: Path,             # 标注数据目录路径
    repo_id: str,                     # 数据集仓库ID
    raw_repo_id: str | None = None,   # 原始数据仓库ID
    save_path: Path | None = None,    # 保存路径
    task: str = "DEBUG",              # 任务名称
    *,
    episodes: list[int] | None = None,# 要处理的片段索引列表
    push_to_hub: bool = True,         # 是否推送到hub
    is_mobile: bool = False,          # 是否为移动机器人
    mode: Literal["video", "image"] = "image",  # 数据存储模式
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,  # 数据集配置
):
    """
    将Aloha机器人的原始数据转换为LeRobot数据集格式。
    
    参数:
        raw_dir: Path - 原始数据目录路径
        annotation_dir: Path - 标注数据目录路径
        repo_id: str - 数据集仓库ID
        raw_repo_id: str | None - 原始数据仓库ID，用于下载原始数据
        save_path: Path | None - 数据集保存路径
        task: str - 任务名称，默认为"DEBUG"
        episodes: list[int] | None - 要处理的片段索引列表
        push_to_hub: bool - 是否将数据集推送到hub
        is_mobile: bool - 是否为移动机器人数据
        mode: Literal["video", "image"] - 数据存储模式
        dataset_config: DatasetConfig - 数据集配置参数
    """
    save_path = Path(os.path.join(save_path, repo_id))
    if (save_path).exists():
        shutil.rmtree(save_path)

    # if not raw_dir.exists():
    #     if raw_repo_id is None:
    #         raise ValueError("raw_repo_id must be provided if raw_dir does not exist")
    #     download_raw(raw_dir, repo_id=raw_repo_id)

    hdf5_files = sorted(raw_dir.glob("*.hdf5"))

    dataset = create_empty_dataset(
        repo_id,
        robot_type="mobile_aloha" if is_mobile else "aloha",
        mode=mode,
        root=save_path,
        has_effort=has_effort(hdf5_files),
        has_velocity=has_velocity(hdf5_files),
        dataset_config=dataset_config,
    )

    #dir_name, task = str(raw_dir).split('/')[-2:]
    dir_name = annotation_dir
    task = repo_id
    
    with open(os.path.join(annotation_dir, f"{dir_name}/{task}/{task}.json"), 'r') as f:
        anno_data_json = json.load(f)

    dataset, anno_jsonl = populate_dataset(
        dataset,
        hdf5_files,
        task=task,
        episodes=episodes,
        anno_data_json=anno_data_json,
    )
    # dataset.consolidate()

    with open(os.path.join(save_path, "meta/tasks.jsonl"), 'w', encoding='utf-8') as jsonl_file:
        for item in anno_jsonl:
            # The 'ensure_ascii=False' option handles non-ASCII characters
            json_record = json.dumps(item, ensure_ascii=False)
            jsonl_file.write(json_record + '\n')
    # if push_to_hub:
    #     dataset.push_to_hub()


if __name__ == "__main__":
    # tyro.cli(port_aloha)
    #tasks_list = ["./random_folding_shirts_basket_1folded_xdyna_zby_20251028_compressed"]
#     raw_dir="/data/private/2026/easy-mirro/random_folding_shirts_basket_1folded_xdyna_zby_20251028_compressed"
#     repo_id=""
#     annotation_dir="/data/share/1919650160032350208/efs/nas-backup/total_annotation/static_aloha_vr"
#     save_path="./convert_lerobot_dataset"

#     # for each in tqdm.tqdm(tasks_list, desc='Converting each task.'):
#     #     print(each)
#     #     repo_id = each.split("/")[-1] + '_lerobot'
#     port_aloha(
#         raw_dir=Path(raw_dir),
#         annotation_dir=Path(annotation_dir),
#         repo_id=repo_id,
#         save_path=Path(save_path),
#         mode='video',
#     )

    annotation_dir="/data/share/1919650160032350208/efs/nas-backup/total_annotation/static_aloha_vr"
    #save_path="./convert_lerobot_dataset"
    save_path="./tmp"
    
    task_list =  ["/data/private/2026/dataset/midea_folding_shirts/random_folding_shirts_basket_1folded_xdyna_zby_20251203_compressed",
      "/data/private/2026/dataset/midea_folding_shirts/random_folding_shirts_basket_2folded_xdyna_zp_20251203_compressed",
      "/data/private/2026/dataset/midea_folding_shirts/random_folding_shirts_basket_0folded_xdyna_zby_20251204_compressed",
      "/data/private/2026/dataset/midea_folding_shirts/random_folding_shirts_basket_1folded_xdyna_zp_20251204_compressed",]
    
    for i in range(len(task_list)):
        raw_dir = task_list[i]
        repo_id = raw_dir.split("/")[-1]
        
        port_aloha(
        raw_dir=Path(raw_dir),
        annotation_dir=Path(annotation_dir),
        repo_id=repo_id,
        save_path=Path(save_path),
        mode='video',
    )
        