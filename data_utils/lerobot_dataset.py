from collections.abc import Callable
from pathlib import Path
import datasets
import numpy as np
import packaging.version
import pandas as pd
import PIL.Image
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.utils
import logging
import h5py
import torchvision.transforms.functional as F
import os
import json
from torchvision import transforms
from PIL import Image

logger = logging.getLogger(__name__)

from data_utils.lerobot_utils import (
    DEFAULT_EPISODES_PATH,
    DEFAULT_FEATURES,
    DEFAULT_IMAGE_PATH,
    INFO_PATH,
    _validate_feature_names,
    check_delta_timestamps,
    check_version_compatibility,
    create_empty_dataset_info,
    create_lerobot_dataset_card,
    embed_images,
    flatten_dict,
    get_delta_indices,
    get_file_size_in_mb,
    get_hf_features_from_features,
    get_safe_version,
    hf_transform_to_torch,
    is_valid_version,
    load_episodes,
    load_info,
    load_nested_dataset,
    load_stats,
    load_tasks,
    update_chunk_file_indices,
    validate_episode_buffer,
    validate_frame,
    write_info,
    write_json,
    write_stats,
    write_tasks,
)

from data_utils.lerobot_video_utils import (
    VideoFrame,
    concatenate_video_files,
    decode_video_frames,
    encode_video_frames,
    get_safe_default_codec,
    get_video_duration_in_s,
    get_video_info,
)

Dataset_list = ["RoboCOIN", "RealSourceData", "midea", "xdof", "agibot"]

class VLDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        vl_data_json: str = "/data/share/1919650160032350208/foundation_model/vl_data/high_quality_data_0203.jsonl",
        chunk_size: int = 50,
        qpos_dim: int = 14,
        resize_hw: tuple = (224, 224)
    ):
        super().__init__()

        self.chunk_size = chunk_size
        self.qpos_dim = qpos_dim
        self.resize_hw = resize_hw

        # 【核心修改 1】：千万不要在这里 json.loads！
        # 直接把原始字符串存下来，极大地减轻 DataLoader 子进程的内存和垃圾回收负担
        with open(vl_data_json, 'r', encoding='utf-8') as f:
            self.vl_data_list = [line.strip() for line in f if line.strip()]

        # 初始化图像预处理变换
        self.resize_transform = transforms.Resize(
            self.resize_hw,
            antialias=True
        )

    def __len__(self) -> int:
        return len(self.vl_data_list)

    @property
    def num_frames(self) -> int:  
        return len(self.vl_data_list)

    def __getitem__(self, index: int) -> dict:
        
        # 【核心修改 1 配合】：在多进程的 worker 内部实时解析 json
        source = json.loads(self.vl_data_list[index])

        raw_lang = source["instruction"]
        reasoning = source["answer"] 
        
        if len(raw_lang)>1024:
            raw_lang=raw_lang[:1024]
            
        if len(reasoning)>1024:
            reasoning=reasoning[:1024]

        full_img_path = source["metadata"]["full_image_path"]
        
        # 【核心修改 2】：使用 with 确保文件句柄被系统释放，防止内存泄漏
        with Image.open(full_img_path) as pil_img:
            img_array = torch.from_numpy(np.array(pil_img.convert("RGB")))
            
        # 【核心修改 3】：增加 .contiguous()，确保内存连续！
        # 这一步是解决 rebuild_storage_fd 和 DataLoader 共享内存崩溃的关键！
        img_array = img_array.permute(2, 0, 1).contiguous().float() / 255.0
        img = self.resize_transform(img_array)

        qpos_data = torch.ones((self.qpos_dim,)).float()
        action_data = torch.zeros((self.chunk_size, self.qpos_dim)).float()
        is_pad = torch.ones((self.chunk_size,)).bool()

        sample = {}

        sample['observation.images.cam_high'] = img
        sample['observation.images.cam_left_wrist'] = torch.zeros_like(img)
        sample['observation.images.cam_right_wrist'] = torch.zeros_like(img)

        sample['task'] = raw_lang
        sample['reasoning'] = reasoning
        sample["is_s1"] = torch.tensor([False], dtype=torch.bool)
        sample['observation.state'] = qpos_data
        sample['action'] = action_data
        sample['action_is_pad'] = is_pad
        sample['is_vl_data'] = False

        return sample

# class VLDataset(torch.utils.data.Dataset):

#     def __init__(
#         self,
#         vl_data_json: str = "/data/share/1919650160032350208/foundation_model/vl_data/high_quality_data_0203.jsonl",
#         chunk_size: int = 50,
#         qpos_dim: int = 14,
#         resize_hw: tuple = (224, 224)
#     ):
#         super().__init__()

#         self.chunk_size = chunk_size
#         self.qpos_dim = qpos_dim
#         self.resize_hw = resize_hw

#         # 加载 VL 原始数据
#         with open(vl_data_json, 'r', encoding='utf-8') as f:
#             self.vl_data_list = [json.loads(line) for line in f if line.strip()]


#         #self.vl_data_list = self.vl_data_list[:int(max_robot_data_len / 10)]


#         # 初始化图像预处理变换
#         self.resize_transform = transforms.Resize(
#             self.resize_hw,
#             antialias=True
#         )

#     def __len__(self) -> int:
#         return len(self.vl_data_list)

#     @property
#     def num_frames(self) -> int:  
#         return len(self.vl_data_list)

#     def __getitem__(self, index: int) -> dict:
        
#         source = self.vl_data_list[index]

#         raw_lang = source["instruction"]
#         reasoning = source["answer"]
        
#         if len(raw_lang)>1024:
#             raw_lang=raw_lang[:1024]
            
#         if len(reasoning)>1024:
#             reasoning=reasoning[:1024]

#         full_img_path = source["metadata"]["full_image_path"]
#         img_array = torch.from_numpy(np.array(Image.open(full_img_path).convert("RGB"))).permute(2, 0, 1).float() / 255.0
#         img = self.resize_transform(img_array)

#         qpos_data = torch.ones((self.qpos_dim,)).float()
#         action_data = torch.zeros((self.chunk_size, self.qpos_dim)).float()
#         is_pad = torch.ones((self.chunk_size,)).bool()

#         sample = {}

#         sample['observation.images.cam_high'] = 2*img-1#.cpu().numpy()
#         sample['observation.images.cam_left_wrist'] = torch.zeros_like(img)#.cpu().numpy()
#         sample['observation.images.cam_right_wrist'] = torch.zeros_like(img)#.cpu().numpy()

        
#         sample['task'] = raw_lang
#         sample['reasoning'] = reasoning
#         sample["is_s1"] = torch.tensor([False], dtype=torch.bool)
#         sample['observation.state'] = qpos_data
#         sample['action'] = action_data
#         sample['action_is_pad'] = is_pad
#         sample['is_vl_data'] = False

#         return sample

class LeRobotDatasetMetadata:
    def __init__(
        self,
        root: str | Path | None = None,
        metadata_buffer_size: int = 10,
    ):
        self.root = Path(root) 
        self.writer = None
        self.latest_episode = None
        self.metadata_buffer: list[dict] = []
        self.metadata_buffer_size = metadata_buffer_size

        self.load_metadata()

    def _flush_metadata_buffer(self) -> None:
        """Write all buffered episode metadata to parquet file."""
        if not hasattr(self, "metadata_buffer") or len(self.metadata_buffer) == 0:
            return

        combined_dict = {}
        for episode_dict in self.metadata_buffer:
            for key, value in episode_dict.items():
                if key not in combined_dict:
                    combined_dict[key] = []
                # Extract value and serialize numpy arrays
                # because PyArrow's from_pydict function doesn't support numpy arrays
                val = value[0] if isinstance(value, list) else value
                combined_dict[key].append(val.tolist() if isinstance(val, np.ndarray) else val)

        first_ep = self.metadata_buffer[0]
        chunk_idx = first_ep["meta/episodes/chunk_index"][0]
        file_idx = first_ep["meta/episodes/file_index"][0]

        table = pa.Table.from_pydict(combined_dict)

        if not self.writer:
            path = Path(self.root / DEFAULT_EPISODES_PATH.format(chunk_index=chunk_idx, file_index=file_idx))
            path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = pq.ParquetWriter(
                path, schema=table.schema, compression="snappy", use_dictionary=True
            )

        self.writer.write_table(table)

        self.latest_episode = self.metadata_buffer[-1]
        self.metadata_buffer.clear()

    def _close_writer(self) -> None:
        """Close and cleanup the parquet writer if it exists."""
        self._flush_metadata_buffer()

        writer = getattr(self, "writer", None)
        if writer is not None:
            writer.close()
            self.writer = None

    def __del__(self):
        """
        Trust the user to call .finalize() but as an added safety check call the parquet writer to stop when calling the destructor
        """
        self._close_writer()

    def load_metadata(self):
        self.info = load_info(self.root)
        self.tasks = load_tasks(self.root)
        self.episodes = load_episodes(self.root)
        self.stats = load_stats(self.root)

    @property
    def _version(self) -> packaging.version.Version:
        """Codebase version used to create this dataset."""
        return packaging.version.parse(self.info["codebase_version"])

    def get_data_file_path(self, ep_index: int) -> Path:
        if self.episodes is None:
            self.episodes = load_episodes(self.root)
        if ep_index >= len(self.episodes):
            raise IndexError(
                f"Episode index {ep_index} out of range. Episodes: {len(self.episodes) if self.episodes else 0}"
            )
        ep = self.episodes[ep_index]
        chunk_idx = ep["data/chunk_index"]
        file_idx = ep["data/file_index"]
        fpath = self.data_path.format(chunk_index=chunk_idx, file_index=file_idx)
        return Path(fpath)

    def get_video_file_path(self, ep_index: int, vid_key: str) -> Path:
        if self.episodes is None:
            self.episodes = load_episodes(self.root)
        if ep_index >= len(self.episodes):
            raise IndexError(
                f"Episode index {ep_index} out of range. Episodes: {len(self.episodes) if self.episodes else 0}"
            )
        ep = self.episodes[ep_index]
        chunk_idx = ep[f"videos/{vid_key}/chunk_index"]
        file_idx = ep[f"videos/{vid_key}/file_index"]
        fpath = self.video_path.format(video_key=vid_key, chunk_index=chunk_idx, file_index=file_idx)
        return Path(fpath)

    @property
    def data_path(self) -> str:
        """Formattable string for the parquet files."""
        return self.info["data_path"]

    @property
    def video_path(self) -> str | None:
        """Formattable string for the video files."""
        return self.info["video_path"]

    @property
    def robot_type(self) -> str | None:
        """Robot type used in recording this dataset."""
        return self.info["robot_type"]

    @property
    def fps(self) -> int:
        """Frames per second used during data collection."""
        return self.info["fps"]

    @property
    def features(self) -> dict[str, dict]:
        """All features contained in the dataset."""
        return self.info["features"]

    @property
    def image_keys(self) -> list[str]:
        """Keys to access visual modalities stored as images."""
        return [key for key, ft in self.features.items() if ft["dtype"] == "image"]

    @property
    def video_keys(self) -> list[str]:
        """Keys to access visual modalities stored as videos."""
        return [key for key, ft in self.features.items() if ft["dtype"] == "video"]

    @property
    def camera_keys(self) -> list[str]:
        """Keys to access visual modalities (regardless of their storage method)."""
        return [key for key, ft in self.features.items() if ft["dtype"] in ["video", "image"]]

    @property
    def names(self) -> dict[str, list | dict]:
        """Names of the various dimensions of vector modalities."""
        return {key: ft["names"] for key, ft in self.features.items()}

    @property
    def shapes(self) -> dict:
        """Shapes for the different features."""
        return {key: tuple(ft["shape"]) for key, ft in self.features.items()}

    @property
    def total_episodes(self) -> int:
        """Total number of episodes available."""
        return self.info["total_episodes"]

    @property
    def total_frames(self) -> int:
        """Total number of frames saved in this dataset."""
        return self.info["total_frames"]

    @property
    def total_tasks(self) -> int:
        """Total number of different tasks performed in this dataset."""
        return self.info["total_tasks"]

    @property
    def chunks_size(self) -> int:
        """Max number of files per chunk."""
        return self.info["chunks_size"]

    @property
    def data_files_size_in_mb(self) -> int:
        """Max size of data file in mega bytes."""
        return self.info["data_files_size_in_mb"]

    @property
    def video_files_size_in_mb(self) -> int:
        """Max size of video file in mega bytes."""
        return self.info["video_files_size_in_mb"]

    def get_task_index(self, task: str) -> int | None:
        """
        Given a task in natural language, returns its task_index if the task already exists in the dataset,
        otherwise return None.
        """
        if task in self.tasks.index:
            return int(self.tasks.loc[task].task_index)
        else:
            return None

    def save_episode_tasks(self, tasks: list[str]):
        if len(set(tasks)) != len(tasks):
            raise ValueError(f"Tasks are not unique: {tasks}")

        if self.tasks is None:
            new_tasks = tasks
            task_indices = range(len(tasks))
            self.tasks = pd.DataFrame({"task_index": task_indices}, index=tasks)
        else:
            new_tasks = [task for task in tasks if task not in self.tasks.index]
            new_task_indices = range(len(self.tasks), len(self.tasks) + len(new_tasks))
            for task_idx, task in zip(new_task_indices, new_tasks, strict=False):
                self.tasks.loc[task] = task_idx

        if len(new_tasks) > 0:
            # Update on disk
            write_tasks(self.tasks, self.root)

    def _save_episode_metadata(self, episode_dict: dict) -> None:
        """Buffer episode metadata and write to parquet in batches for efficiency.

        This function accumulates episode metadata in a buffer and flushes it when the buffer
        reaches the configured size. This reduces I/O overhead by writing multiple episodes
        at once instead of one row at a time.

        Notes: We both need to update parquet files and HF dataset:
        - `pandas` loads parquet file in RAM
        - `datasets` relies on a memory mapping from pyarrow (no RAM). It either converts parquet files to a pyarrow cache on disk,
          or loads directly from pyarrow cache.
        """
        # Convert to list format for each value
        episode_dict = {key: [value] for key, value in episode_dict.items()}
        num_frames = episode_dict["length"][0]

        if self.latest_episode is None:
            # Initialize indices and frame count for a new dataset made of the first episode data
            chunk_idx, file_idx = 0, 0
            if self.episodes is not None and len(self.episodes) > 0:
                # It means we are resuming recording, so we need to load the latest episode
                # Update the indices to avoid overwriting the latest episode
                chunk_idx = self.episodes[-1]["meta/episodes/chunk_index"]
                file_idx = self.episodes[-1]["meta/episodes/file_index"]
                latest_num_frames = self.episodes[-1]["dataset_to_index"]
                episode_dict["dataset_from_index"] = [latest_num_frames]
                episode_dict["dataset_to_index"] = [latest_num_frames + num_frames]

                # When resuming, move to the next file
                chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, self.chunks_size)
            else:
                episode_dict["dataset_from_index"] = [0]
                episode_dict["dataset_to_index"] = [num_frames]

            episode_dict["meta/episodes/chunk_index"] = [chunk_idx]
            episode_dict["meta/episodes/file_index"] = [file_idx]
        else:
            chunk_idx = self.latest_episode["meta/episodes/chunk_index"][0]
            file_idx = self.latest_episode["meta/episodes/file_index"][0]

            latest_path = (
                self.root / DEFAULT_EPISODES_PATH.format(chunk_index=chunk_idx, file_index=file_idx)
                if self.writer is None
                else self.writer.where
            )

            if Path(latest_path).exists():
                latest_size_in_mb = get_file_size_in_mb(Path(latest_path))
                latest_num_frames = self.latest_episode["episode_index"][0]

                av_size_per_frame = latest_size_in_mb / latest_num_frames if latest_num_frames > 0 else 0.0

                if latest_size_in_mb + av_size_per_frame * num_frames >= self.data_files_size_in_mb:
                    # Size limit is reached, flush buffer and prepare new parquet file
                    self._flush_metadata_buffer()
                    chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, self.chunks_size)
                    self._close_writer()

            # Update the existing pandas dataframe with new row
            episode_dict["meta/episodes/chunk_index"] = [chunk_idx]
            episode_dict["meta/episodes/file_index"] = [file_idx]
            episode_dict["dataset_from_index"] = [self.latest_episode["dataset_to_index"][0]]
            episode_dict["dataset_to_index"] = [self.latest_episode["dataset_to_index"][0] + num_frames]

        # Add to buffer
        self.metadata_buffer.append(episode_dict)
        self.latest_episode = episode_dict

        if len(self.metadata_buffer) >= self.metadata_buffer_size:
            self._flush_metadata_buffer()

    def save_episode(
        self,
        episode_index: int,
        episode_length: int,
        episode_tasks: list[str],
        episode_stats: dict[str, dict],
        episode_metadata: dict,
    ) -> None:
        episode_dict = {
            "episode_index": episode_index,
            "tasks": episode_tasks,
            "length": episode_length,
        }
        episode_dict.update(episode_metadata)
        episode_dict.update(flatten_dict({"stats": episode_stats}))
        self._save_episode_metadata(episode_dict)

        # Update info
        self.info["total_episodes"] += 1
        self.info["total_frames"] += episode_length
        self.info["total_tasks"] = len(self.tasks)
        self.info["splits"] = {"train": f"0:{self.info['total_episodes']}"}

        write_info(self.info, self.root)

        self.stats = aggregate_stats([self.stats, episode_stats]) if self.stats is not None else episode_stats
        write_stats(self.stats, self.root)

    def update_video_info(self, video_key: str | None = None) -> None:
        """
        Warning: this function writes info from first episode videos, implicitly assuming that all videos have
        been encoded the same way. Also, this means it assumes the first episode exists.
        """
        if video_key is not None and video_key not in self.video_keys:
            raise ValueError(f"Video key {video_key} not found in dataset")

        video_keys = [video_key] if video_key is not None else self.video_keys
        for key in video_keys:
            if not self.features[key].get("info", None):
                video_path = self.root / self.video_path.format(video_key=key, chunk_index=0, file_index=0)
                self.info["features"][key]["info"] = get_video_info(video_path)

    def update_chunk_settings(
        self,
        chunks_size: int | None = None,
        data_files_size_in_mb: int | None = None,
        video_files_size_in_mb: int | None = None,
    ) -> None:
        """Update chunk and file size settings after dataset creation.

        This allows users to customize storage organization without modifying the constructor.
        These settings control how episodes are chunked and how large files can grow before
        creating new ones.

        Args:
            chunks_size: Maximum number of files per chunk directory. If None, keeps current value.
            data_files_size_in_mb: Maximum size for data parquet files in MB. If None, keeps current value.
            video_files_size_in_mb: Maximum size for video files in MB. If None, keeps current value.
        """
        if chunks_size is not None:
            if chunks_size <= 0:
                raise ValueError(f"chunks_size must be positive, got {chunks_size}")
            self.info["chunks_size"] = chunks_size

        if data_files_size_in_mb is not None:
            if data_files_size_in_mb <= 0:
                raise ValueError(f"data_files_size_in_mb must be positive, got {data_files_size_in_mb}")
            self.info["data_files_size_in_mb"] = data_files_size_in_mb

        if video_files_size_in_mb is not None:
            if video_files_size_in_mb <= 0:
                raise ValueError(f"video_files_size_in_mb must be positive, got {video_files_size_in_mb}")
            self.info["video_files_size_in_mb"] = video_files_size_in_mb

        # Update the info file on disk
        write_info(self.info, self.root)

    def get_chunk_settings(self) -> dict[str, int]:
        """Get current chunk and file size settings.

        Returns:
            Dict containing chunks_size, data_files_size_in_mb, and video_files_size_in_mb.
        """
        return {
            "chunks_size": self.chunks_size,
            "data_files_size_in_mb": self.data_files_size_in_mb,
            "video_files_size_in_mb": self.video_files_size_in_mb,
        }

    def __repr__(self):
        feature_keys = list(self.features)
        return (
            f"{self.__class__.__name__}({{\n"
            f"    Root ID: '{self.root}',\n"
            f"    Total episodes: '{self.total_episodes}',\n"
            f"    Total frames: '{self.total_frames}',\n"
            f"    Features: '{feature_keys}',\n"
            "})',\n"
        )

class LeRobotDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        root: str | Path | None = None,
        episodes: list[int] | None = None,
        image_transforms: Callable | None = None,
        delta_timestamps: dict[str, list[float]] | None = None,
        tolerance_s: float = 1e-3,
        revision: str | None = None,
        video_backend: str = "torchcodec",
        batch_encoding_size: int = 1,
        with_video_key: bool = True,
        training_stage: str = "stage2"
    ):
        """
        2 modes are available for instantiating this class, depending on 2 different use cases:

        1. Your dataset already exists:
            - On your local disk in the 'root' folder. This is typically the case when you recorded your
              dataset locally and you may or may not have pushed it to the hub yet. Instantiating this class
              with 'root' will load your dataset directly from disk. This can happen while you're offline (no
              internet connection).

            - On the Hugging Face Hub at the address https://huggingface.co/datasets/{repo_id} and not on
              your local disk in the 'root' folder. Instantiating this class with this 'repo_id' will download
              the dataset from that address and load it, pending your dataset is compliant with
              codebase_version v3.0. If your dataset has been created before this new format, you will be
              prompted to convert it using our conversion script from v2.1 to v3.0, which you can find at
              lerobot/datasets/v30/convert_dataset_v21_to_v30.py.


        2. Your dataset doesn't already exists (either on local disk or on the Hub): you can create an empty
           LeRobotDataset with the 'create' classmethod. This can be used for recording a dataset or port an
           existing dataset to the LeRobotDataset format.


        In terms of files, LeRobotDataset encapsulates 3 main things:
            - metadata:
                - info contains various information about the dataset like shapes, keys, fps etc.
                - stats stores the dataset statistics of the different modalities for normalization
                - tasks contains the prompts for each task of the dataset, which can be used for
                  task-conditioned training.
            - hf_dataset (from datasets.Dataset), which will read any values from parquet files.
            - videos (optional) from which frames are loaded to be synchronous with data from parquet files.

        A typical LeRobotDataset looks like this from its root path:
        .
        ├── data
        │   ├── chunk-000
        │   │   ├── file-000.parquet
        │   │   ├── file-001.parquet
        │   │   └── ...
        │   ├── chunk-001
        │   │   ├── file-000.parquet
        │   │   ├── file-001.parquet
        │   │   └── ...
        │   └── ...
        ├── meta
        │   ├── episodes
        │   │   ├── chunk-000
        │   │   │   ├── file-000.parquet
        │   │   │   ├── file-001.parquet
        │   │   │   └── ...
        │   │   ├── chunk-001
        │   │   │   └── ...
        │   │   └── ...
        │   ├── info.json
        │   ├── stats.json
        │   └── tasks.parquet
        └── videos
            ├── observation.images.laptop
            │   ├── chunk-000
            │   │   ├── file-000.mp4
            │   │   ├── file-001.mp4
            │   │   └── ...
            │   ├── chunk-001
            │   │   └── ...
            │   └── ...
            ├── observation.images.phone
            │   ├── chunk-000
            │   │   ├── file-000.mp4
            │   │   ├── file-001.mp4
            │   │   └── ...
            │   ├── chunk-001
            │   │   └── ...
            │   └── ...
            └── ...

        Note that this file-based structure is designed to be as versatile as possible. Multiple episodes are
        consolidated into chunked files which improves storage efficiency and loading performance. The
        structure of the dataset is entirely described in the info.json file, which can be easily downloaded
        or viewed directly on the hub before downloading any actual data. The type of files used are very
        simple and do not need complex tools to be read, it only uses .parquet, .json and .mp4 files (and .md
        for the README).

        Args:
            root (Path | None, optional): Local directory to use for downloading/writing files. You can also
                set the LEROBOT_HOME environment variable to point to a different location. Defaults to
                '~/.cache/huggingface/lerobot'.
            episodes (list[int] | None, optional): If specified, this will only load episodes specified by
                their episode_index in this list. Defaults to None.
            image_transforms (Callable | None, optional): You can pass standard v2 image transforms from
                torchvision.transforms.v2 here which will be applied to visual modalities (whether they come
                from videos or images). Defaults to None.
            delta_timestamps (dict[list[float]] | None, optional): _description_. Defaults to None.
            tolerance_s (float, optional): Tolerance in seconds used to ensure data timestamps are actually in
                sync with the fps value. It is used at the init of the dataset to make sure that each
                timestamps is separated to the next by 1/fps +/- tolerance_s. This also applies to frames
                decoded from video files. It is also used to check that `delta_timestamps` (when provided) are
                multiples of 1/fps. Defaults to 1e-4.
            revision (str, optional): An optional Git revision id which can be a branch name, a tag, or a
                commit hash. Defaults to current codebase version tag.
            force_cache_sync (bool, optional): Flag to sync and refresh local files first. If True and files
                are already present in the local cache, this will be faster. However, files loaded might not
                be in sync with the version on the hub, especially if you specified 'revision'. Defaults to
                False.
            download_videos (bool, optional): Flag to download the videos. Note that when set to True but the
                video files are already present on local disk, they won't be downloaded again. Defaults to
                True.
            video_backend (str | None, optional): Video backend to use for decoding videos. Defaults to torchcodec when available int the platform; otherwise, defaults to 'pyav'.
                You can also use the 'pyav' decoder used by Torchvision, which used to be the default option, or 'video_reader' which is another decoder of Torchvision.
            batch_encoding_size (int, optional): Number of episodes to accumulate before batch encoding videos.
                Set to 1 for immediate encoding (default), or higher for batched encoding. Defaults to 1.
        """
        super().__init__()
        self.root = Path(root)
        self.image_transforms = image_transforms
        self.delta_timestamps = delta_timestamps
        self.episodes = episodes
        self.tolerance_s = tolerance_s
        self.revision = revision
        self.video_backend = video_backend #if video_backend else get_safe_default_codec()
        self.delta_indices = None
        self.batch_encoding_size = batch_encoding_size
        self.episodes_since_last_encoding = 0
        
        self.with_video_key = with_video_key

        # Unused attributes
        self.image_writer = None
        self.episode_buffer = None
        self.writer = None
        self.latest_episode = None
        self._current_file_start_frame = None  # Track the starting frame index of the current parquet file

        self.root.mkdir(exist_ok=True, parents=True)

        self.training_stage = training_stage

        # Load metadata
        self.meta = LeRobotDatasetMetadata(
           self.root
        )

        # Track dataset state for efficient incremental writing
        self._lazy_loading = False
        self._recorded_frames = self.meta.total_frames
        self._writer_closed_for_reading = False

        # Load actual data
        self.hf_dataset = self.load_hf_dataset()

        # Create mapping from absolute indices to relative indices when only a subset of the episodes are loaded
        # Build a mapping: absolute_index -> relative_index_in_filtered_dataset
        self._absolute_to_relative_idx = None
        if self.episodes is not None:
            self._absolute_to_relative_idx = {
                abs_idx.item() if isinstance(abs_idx, torch.Tensor) else abs_idx: rel_idx
                for rel_idx, abs_idx in enumerate(self.hf_dataset["index"])
            }

        # Setup delta_indices
        if self.delta_timestamps is not None:
            check_delta_timestamps(self.delta_timestamps, self.fps, self.tolerance_s)
            self.delta_indices = get_delta_indices(self.delta_timestamps, self.fps)

    def _close_writer(self) -> None:
        """Close and cleanup the parquet writer if it exists."""
        writer = getattr(self, "writer", None)
        if writer is not None:
            writer.close()
            self.writer = None

    def __del__(self):
        """
        Trust the user to call .finalize() but as an added safety check call the parquet writer to stop when calling the destructor
        """
        self._close_writer()

    def load_hf_dataset(self) -> datasets.Dataset:
        """hf_dataset contains all the observations, states, actions, rewards, etc."""
        features = get_hf_features_from_features(self.features)
        hf_dataset = load_nested_dataset(self.root / "data", features=features, episodes=self.episodes)
        hf_dataset.set_transform(hf_transform_to_torch)
        return hf_dataset

    def create_hf_dataset(self) -> datasets.Dataset:
        features = get_hf_features_from_features(self.features)
        ft_dict = {col: [] for col in features}
        hf_dataset = datasets.Dataset.from_dict(ft_dict, features=features, split="train")
        hf_dataset.set_transform(hf_transform_to_torch)
        return hf_dataset

    @property
    def fps(self) -> int:
        """Frames per second used during data collection."""
        return self.meta.fps

    @property
    def num_frames(self) -> int:
        """Number of frames in selected episodes.

        Note: When episodes a subset of the full dataset is requested, we must return the
        actual loaded data length (len(self.hf_dataset)) rather than metadata total_frames.
        self.meta.total_frames is the total number of frames in the full dataset.
        """
        if self.episodes is not None and self.hf_dataset is not None:
            return len(self.hf_dataset)
        return self.meta.total_frames

    @property
    def num_episodes(self) -> int:
        """Number of episodes selected."""
        return len(self.episodes) if self.episodes is not None else self.meta.total_episodes

    @property
    def features(self) -> dict[str, dict]:
        return self.meta.features

    @property
    def hf_features(self) -> datasets.Features:
        """Features of the hf_dataset."""
        if self.hf_dataset is not None:
            return self.hf_dataset.features
        else:
            return get_hf_features_from_features(self.features)

    def _get_query_indices(self, idx: int, ep_idx: int) -> tuple[dict[str, list[int | bool]]]:
        ep = self.meta.episodes[ep_idx]
        ep_start = ep["dataset_from_index"]
        ep_end = ep["dataset_to_index"]
        query_indices = {
            key: [max(ep_start, min(ep_end - 1, idx + delta)) for delta in delta_idx]
            for key, delta_idx in self.delta_indices.items()
        }
        padding = {  # Pad values outside of current episode range
            f"{key}_is_pad": torch.BoolTensor(
                [(idx + delta < ep_start) | (idx + delta >= ep_end) for delta in delta_idx]
            )
            for key, delta_idx in self.delta_indices.items()
        }
        return query_indices, padding

    def _get_query_timestamps(
        self,
        current_ts: float,
        query_indices: dict[str, list[int]] | None = None,
    ) -> dict[str, list[float]]:
        query_timestamps = {}
        for key in self.meta.video_keys:
            if query_indices is not None and key in query_indices:
                if self._absolute_to_relative_idx is not None:
                    relative_indices = [self._absolute_to_relative_idx[idx] for idx in query_indices[key]]
                    timestamps = self.hf_dataset[relative_indices]["timestamp"]
                else:
                    timestamps = self.hf_dataset[query_indices[key]]["timestamp"]
                query_timestamps[key] = torch.stack(timestamps).tolist()
            else:
                query_timestamps[key] = [current_ts]

        return query_timestamps

    def _query_hf_dataset(self, query_indices: dict[str, list[int]]) -> dict:
        """
        Query dataset for indices across keys, skipping video keys.

        Tries column-first [key][indices] for speed, falls back to row-first.

        Args:
            query_indices: Dict mapping keys to index lists to retrieve

        Returns:
            Dict with stacked tensors of queried data (video keys excluded)
        """
        result: dict = {}
        for key, q_idx in query_indices.items():
            if key in self.meta.video_keys:
                continue
            # Map absolute indices to relative indices if needed
            relative_indices = (
                q_idx
                if self._absolute_to_relative_idx is None
                else [self._absolute_to_relative_idx[idx] for idx in q_idx]
            )
            try:
                result[key] = torch.stack(self.hf_dataset[key][relative_indices])
            except (KeyError, TypeError, IndexError):
                result[key] = torch.stack(self.hf_dataset[relative_indices][key])
        return result

    def _query_videos(self, query_timestamps: dict[str, list[float]], ep_idx: int) -> dict[str, torch.Tensor]:
        """Note: When using data workers (e.g. DataLoader with num_workers>0), do not call this function
        in the main process (e.g. by using a second Dataloader with num_workers=0). It will result in a
        Segmentation Fault. This probably happens because a memory reference to the video loader is created in
        the main process and a subprocess fails to access it.
        """
        ep = self.meta.episodes[ep_idx]
        item = {}
        for vid_key, query_ts in query_timestamps.items():
            # Episodes are stored sequentially on a single mp4 to reduce the number of files.
            # Thus we load the start timestamp of the episode on this mp4 and,
            # shift the query timestamp accordingly.
            from_timestamp = ep[f"videos/{vid_key}/from_timestamp"]
            shifted_query_ts = [from_timestamp + ts for ts in query_ts]

            video_path = self.root / self.meta.get_video_file_path(ep_idx, vid_key)
            #frames = decode_video_frames(video_path, shifted_query_ts, self.tolerance_s, "torchcodec")
            #frames = decode_video_frames(video_path, shifted_query_ts, self.tolerance_s, "pyav")
            frames = decode_video_frames(video_path, shifted_query_ts, self.tolerance_s, self.video_backend)
            item[vid_key] = frames.squeeze(0)

        return item

    def _ensure_hf_dataset_loaded(self):
        """Lazy load the HF dataset only when needed for reading."""
        if self._lazy_loading or self.hf_dataset is None:
            # Close the writer before loading to ensure parquet file is properly finalized
            if self.writer is not None:
                self._close_writer()
                self._writer_closed_for_reading = True
            self.hf_dataset = self.load_hf_dataset()
            self._lazy_loading = False

    def __len__(self):
        return self.num_frames

    def __getitem__(self, idx) -> dict:
        # Ensure dataset is loaded when we actually need to read from it
        self._ensure_hf_dataset_loaded()
        item = self.hf_dataset[idx] #['observation.state', 'action', 'timestamp', 'frame_index', 'episode_index', 'index', 'task_index']
        ep_idx = item["episode_index"].item()

        query_indices = None
        if self.delta_indices is not None:
            query_indices, padding = self._get_query_indices(idx, ep_idx)
            query_result = self._query_hf_dataset(query_indices)
            item = {**item, **padding}
            for key, val in query_result.items():
                item[key] = val

        if self.with_video_key:
            if len(self.meta.video_keys) > 0:
                current_ts = item["timestamp"].item()
                query_timestamps = self._get_query_timestamps(current_ts, query_indices)
                video_frames = self._query_videos(query_timestamps, ep_idx)
                item = {**video_frames, **item}

        if self.image_transforms is not None:
            image_keys = self.meta.camera_keys
            for cam in image_keys:
                item[cam] = self.image_transforms(item[cam])

        # Add task as a string
        task_idx = item["task_index"].item()
        item["task"] = self.meta.tasks.iloc[task_idx].name
        
        ## =================================== get dataset name ==============================================================
        dataset_name = ""
        for dataset_index in range(len(Dataset_list)):   
            if Dataset_list[dataset_index] in str(self.root):            
                dataset_name= Dataset_list[dataset_index]
        
        ## =================================== process data according to stages and datasets ==================================
        if dataset_name == "RoboCOIN":
            ## normalize image, action and state

            ## todo： generate actions from states
            min = self.meta.stats["action"]["min"]
            max = self.meta.stats["action"]["max"]
            item['action'] = 2 * (item['action'] - min) / (max - min + 1e-6) - 1.0
            
            min = self.meta.stats["observation.state"]["min"]
            max = self.meta.stats["observation.state"]["max"]
            item['observation.state'] = 2 * (item['observation.state'] - min) / (max - min + 1e-6) - 1.0

            # mean = self.meta.stats["action"]["mean"]
            # std = self.meta.stats["action"]["std"]
            # item['action'] = (item['action'] - mean) / std
            
            # mean = self.meta.stats["observation.state"]["mean"]
            # std = self.meta.stats["observation.state"]["std"]
            # item['observation.state'] = (item['observation.state'] - mean) /std

            item['observation.images.cam_high_rgb'] = item['observation.images.cam_high_rgb']
            item['observation.images.cam_left_wrist_rgb'] = item['observation.images.cam_left_wrist_rgb']
            item['observation.images.cam_right_wrist_rgb'] = item['observation.images.cam_right_wrist_rgb']

            ## resize images
            item['observation.images.cam_high_rgb'] = F.resize(
                item['observation.images.cam_high_rgb'],
                size=(224,224),
                interpolation=F.InterpolationMode.BILINEAR,  
                antialias=True 
            )
            
            item['observation.images.cam_right_wrist_rgb'] = F.resize(
                item['observation.images.cam_right_wrist_rgb'],
                size=(224,224),
                interpolation=F.InterpolationMode.BILINEAR,  
                antialias=True 
            )
            
            item['observation.images.cam_left_wrist_rgb'] = F.resize(
                item['observation.images.cam_left_wrist_rgb'],
                size=(224,224),
                interpolation=F.InterpolationMode.BILINEAR,  
                antialias=True 
            )

            ## get subtask
            sub_task_ann_path = os.path.join(str(self.root), "annotations/subtask_annotations.jsonl")
            
            index = {}
            with open(sub_task_ann_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:  # 跳过空行
                        data = json.loads(line)
                        index[data['subtask_index']] = data['subtask']  # 按index索引完整内容

            ## remap the sample
            new_item = {}
            
            new_item['observation.images.cam_high'] = item['observation.images.cam_high_rgb']
            new_item['observation.images.cam_right_wrist'] = item['observation.images.cam_right_wrist_rgb']
            new_item['observation.images.cam_left_wrist'] = item['observation.images.cam_left_wrist_rgb']

            new_item['task'] = item['task']
            new_item['reasoning'] = index[item["subtask_annotation"][0].item()]
            new_item['is_s1'] = torch.tensor([False])
            new_item['is_vl_data'] = False
            new_item['action_is_pad'] = item['action_is_pad']

            ## =============== just generate data for vlm ====================
            if self.training_stage == "stage1":
                
                new_item['observation.state'] = torch.zeros((14))
                new_item['action'] = torch.zeros((50,14))
                
            ## =============== just generate data for vla ====================
            elif self.training_stage == "stage2":

                new_item['observation.state'] = item['observation.state']
                new_item['action'] = item['action']
              
            return new_item
        
        elif dataset_name == "RealSourceData":

            ## normalize image, action and state

            min = self.meta.stats["action"]["min"]
            max = self.meta.stats["action"]["max"]
            item['action'] = 2 * (item['action'] - min) / (max - min + 1e-6) - 1.0
            
            min = self.meta.stats["observation.state"]["min"]
            max = self.meta.stats["observation.state"]["max"]
            item['observation.state'] = 2 * (item['observation.state'] - min) / (max - min + 1e-6) - 1.0

            # mean = self.meta.stats["action"]["mean"]
            # std = self.meta.stats["action"]["std"]
            # item['action'] = (item['action'] - mean) / std
            
            # mean = self.meta.stats["observation.state"]["mean"]
            # std = self.meta.stats["observation.state"]["std"]
            # item['observation.state'] = (item['observation.state'] - mean) /std
            
            item['observation.images.head_camera'] = item['observation.images.head_camera']
            item['observation.images.left_hand_camera'] = item['observation.images.left_hand_camera']
            item['observation.images.right_hand_camera'] = item['observation.images.right_hand_camera']

            ## resize images
            item['observation.images.head_camera'] = F.resize(
                item['observation.images.head_camera'],
                size=(224,224),
                interpolation=F.InterpolationMode.BILINEAR,  
                antialias=True 
            )
            
            item['observation.images.right_hand_camera'] = F.resize(
                item['observation.images.right_hand_camera'],
                size=(224,224),
                interpolation=F.InterpolationMode.BILINEAR,  
                antialias=True 
            )
            
            item['observation.images.left_hand_camera'] = F.resize(
                item['observation.images.left_hand_camera'],
                size=(224,224),
                interpolation=F.InterpolationMode.BILINEAR,  
                antialias=True 
            )

            ## get subtask
            sub_task_ann_path = os.path.join(str(self.root), "meta/sub_tasks.jsonl")

            anno = {}
            with open(sub_task_ann_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        data = json.loads(line)
                        anno[data['episode_index']] = data

            epi_idx = item['episode_index'].item()
            frame_idx = item['frame_index'].item()

            sub_task = None
            for step in anno[epi_idx]['task_steps']:
                if step['start_frame'] <= frame_idx <= step['end_frame']:
                    sub_task = step['description']

            if sub_task is None:
                sub_task = "null"

            ## remap the sample
            new_item = {}
            
            new_item['observation.images.cam_high'] = item['observation.images.head_camera']
            new_item['observation.images.cam_right_wrist'] = item['observation.images.right_hand_camera']
            new_item['observation.images.cam_left_wrist'] = item['observation.images.left_hand_camera']

            new_item['task'] = item['task']
            new_item['reasoning'] = sub_task
            new_item['is_s1'] = torch.tensor([False])
            new_item['is_vl_data'] = False
            
            #print(item)

            ## =============== just generate data for vlm ====================
            if self.training_stage == "stage1":
                
                new_item['observation.state'] = torch.zeros((14))
                new_item['action'] = torch.zeros((50,14))
                new_item['action_is_pad'] = torch.zeros(50).bool()
            
            return new_item

        ## agibot
        elif dataset_name == "agibot":
            
            ## normalize image, action and state

            min = self.meta.stats["action"]["min"]
            max = self.meta.stats["action"]["max"]
            item['action'] = 2 * (item['action'] - min) / (max - min + 1e-6) - 1.0
            
            min = self.meta.stats["observation.state"]["min"]
            max = self.meta.stats["observation.state"]["max"]
            item['observation.state'] = 2 * (item['observation.state'] - min) / (max - min + 1e-6) - 1.0
            
            # mean = self.meta.stats["action"]["mean"]
            # std = self.meta.stats["action"]["std"]
            # item['action'] = (item['action'] - mean) / std
            
            # mean = self.meta.stats["observation.state"]["mean"]
            # std = self.meta.stats["observation.state"]["std"]
            # item['observation.state'] = (item['observation.state'] - mean) /std
            
            
            item['observation.images.head'] = item['observation.images.head']
            item['observation.images.hand_left'] = item['observation.images.hand_left']
            item['observation.images.hand_right'] = item['observation.images.hand_right']

            ## resize images
            item['observation.images.head'] = F.resize(
                item['observation.images.head'],
                size=(224,224),
                interpolation=F.InterpolationMode.BILINEAR,  
                antialias=True 
            )
            
            item['observation.images.hand_left'] = F.resize(
                item['observation.images.hand_left'],
                size=(224,224),
                interpolation=F.InterpolationMode.BILINEAR,  
                antialias=True 
            )
            
            item['observation.images.hand_right'] = F.resize(
                item['observation.images.hand_right'],
                size=(224,224),
                interpolation=F.InterpolationMode.BILINEAR,  
                antialias=True 
            )
            
            ## get subtask
            sub_task_ann_path = os.path.join(str(self.root), "meta/task_info.json")
             
            with open(sub_task_ann_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            epi_idx = item['episode_index'].item()
            frame_idx = item['frame_index'].item()
            
            sub_task = None
            episode = None
            if 0 <= epi_idx < len(data):
                candidate = data[epi_idx]
                if candidate['episode_id'] == epi_idx:
                    episode = candidate

            if not episode:
                for item in data:
                    if item['episode_id'] == epi_idx:
                        episode = item
                        break
            if not episode:
                sub_task = "null"
                
            for action in episode['label_info']['action_config']:
                if action['start_frame'] <= frame_idx <= action['end_frame']:
                    sub_task = action['action_text']
                    break
            
            if sub_task is None:
                sub_task = "null"
            
            ## remap the sample
            new_item = {}
            
            new_item['observation.images.cam_high'] = item['observation.images.head']
            new_item['observation.images.cam_right_wrist'] = item['observation.images.hand_right']
            new_item['observation.images.cam_left_wrist'] = item['observation.images.hand_left']

            new_item['task'] = item['task']
            new_item['reasoning'] = sub_task
            new_item['is_s1'] = torch.tensor([False])
            new_item['is_vl_data'] = False
            
            # print(new_item['task'])
            # print(new_item['reasoning'])
            #print(item)

            ## =============== just generate data for vlm ====================
            if self.training_stage == "stage1":
                
                new_item['observation.state'] = torch.zeros((14))
                new_item['action'] = torch.zeros((50,14))
                new_item['action_is_pad'] = torch.zeros(50).bool()
            
            return new_item

        ## xdof
        elif dataset_name == "xdof":
            
            ## normalize image, action and state

            # min = self.meta.stats["action"]["min"]
            # max = self.meta.stats["action"]["max"]
            # item['action'] = 2 * (item['action'] - min) / (max - min + 1e-6) - 1.0
            
            # min = self.meta.stats["observation.state"]["min"]
            # max = self.meta.stats["observation.state"]["max"]
            # item['observation.state'] = 2 * (item['observation.state'] - min) / (max - min + 1e-6) - 1.0
            
            mean = self.meta.stats["action"]["mean"]
            std = self.meta.stats["action"]["std"]
            item['action'] = (item['action'] - mean) / std
            
            mean = self.meta.stats["observation.state"]["mean"]
            std = self.meta.stats["observation.state"]["std"]
            item['observation.state'] = (item['observation.state'] - mean) /std
            
            
            item['observation.images.cam_high'] = item['observation.images.cam_high']
            item['observation.images.cam_left_wrist'] = item['observation.images.cam_left_wrist']
            item['observation.images.cam_right_wrist'] = item['observation.images.cam_right_wrist']

            ## resize images
            item['observation.images.cam_high'] = F.resize(
                item['observation.images.cam_high'],
                size=(224,224),
                interpolation=F.InterpolationMode.BILINEAR,  
                antialias=True 
            )
            
            item['observation.images.cam_right_wrist'] = F.resize(
                item['observation.images.cam_right_wrist'],
                size=(224,224),
                interpolation=F.InterpolationMode.BILINEAR,  
                antialias=True 
            )
            
            item['observation.images.cam_left_wrist'] = F.resize(
                item['observation.images.cam_left_wrist'],
                size=(224,224),
                interpolation=F.InterpolationMode.BILINEAR,  
                antialias=True 
            )
            
            ## get subtask
            sub_task_ann_path = os.path.join(str(self.root), "meta/sub_tasks.jsonl")
            
            epi_idx = item['episode_index'].item()
            frame_idx = item['frame_index'].item()
            sub_task = None
            with open(sub_task_ann_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

                    ep_data = json.loads(line)

                    if str(epi_idx) not in ep_data:
                        continue
                    
                    data = ep_data[str(epi_idx)]
                    index_list = data['index_list']
                    reasoning_list = data['reasoning_list']
                    
                    for i in range(len(index_list)):
                        start = index_list[i-1] if i > 0 else 0
                        end = index_list[i]
                        if start <= frame_idx < end:
                            sub_task = reasoning_list[i]
                    
                if sub_task is None:
                    sub_task = "null"
            
            ## remap the sample
            new_item = {}
            
            new_item['observation.images.cam_high'] = item['observation.images.cam_high']
            new_item['observation.images.cam_right_wrist'] = item['observation.images.cam_right_wrist']
            new_item['observation.images.cam_left_wrist'] = item['observation.images.cam_left_wrist']

            new_item['task'] = item['task']
            new_item['reasoning'] = sub_task
            new_item['is_s1'] = torch.tensor([False])
            new_item['is_vl_data'] = False
            
            #print(item)

            ## =============== just generate data for vlm ====================
            if self.training_stage == "stage1":
                
                new_item['observation.state'] = torch.zeros((14))
                new_item['action'] = torch.zeros((50,14))
                new_item['action_is_pad'] = torch.zeros(50).bool()
                
            elif self.training_stage == "stage2":
                
                new_item['observation.state'] = item['observation.state']
                new_item['action'] = item['action']
                new_item['action_is_pad'] = torch.zeros(50).bool()
            
            return new_item
        
        ## midea
        #elif dataset_name == "midea":
        else:
            
            ## normalize image, action and state

            # min = self.meta.stats["action"]["min"]
            # max = self.meta.stats["action"]["max"]
            # item['action'] = 2 * (item['action'] - min) / (max - min + 1e-6) - 1.0
            
            # min = self.meta.stats["observation.state"]["min"]
            # max = self.meta.stats["observation.state"]["max"]
            # item['observation.state'] = 2 * (item['observation.state'] - min) / (max - min + 1e-6) - 1.0
            
            mean = self.meta.stats["action"]["mean"]
            std = self.meta.stats["action"]["std"]
            item['action'] = (item['action'] - mean) / std
            
            mean = self.meta.stats["observation.state"]["mean"]
            std = self.meta.stats["observation.state"]["std"]
            item['observation.state'] = (item['observation.state'] - mean) /std
            
            
            item['observation.images.cam_high'] = item['observation.images.cam_high']
            item['observation.images.cam_left_wrist'] = item['observation.images.cam_left_wrist']
            item['observation.images.cam_right_wrist'] = item['observation.images.cam_right_wrist']

            ## resize images
            item['observation.images.cam_high'] = F.resize(
                item['observation.images.cam_high'],
                size=(224,224),
                interpolation=F.InterpolationMode.BILINEAR,  
                antialias=True 
            )
            
            item['observation.images.cam_right_wrist'] = F.resize(
                item['observation.images.cam_right_wrist'],
                size=(224,224),
                interpolation=F.InterpolationMode.BILINEAR,  
                antialias=True 
            )
            
            item['observation.images.cam_left_wrist'] = F.resize(
                item['observation.images.cam_left_wrist'],
                size=(224,224),
                interpolation=F.InterpolationMode.BILINEAR,  
                antialias=True 
            )
            
            ## remap the sample
            new_item = {}

            new_item['observation.images.cam_high'] = item['observation.images.cam_high']
            new_item['observation.images.cam_right_wrist'] = item['observation.images.cam_right_wrist']
            new_item['observation.images.cam_left_wrist'] = item['observation.images.cam_left_wrist']
            new_item['observation.state'] = item['observation.state']
            new_item['action'] = item['action']
            new_item['action_is_pad'] = item['action_is_pad']
            new_item['task'] = item['task']
            ## todo: use reasoning
            new_item['reasoning'] = item['task']
            new_item['is_s1'] = torch.tensor([False])
            new_item['is_vl_data'] = False
             
            return new_item

        # if self.video_backend == "pyav":
        #     ## rename arrange items
        #     new_item = {}
        #     # new_item['observation.images.cam_high'] = item['observation.images.cam_high_rgb']
        #     # new_item['observation.images.cam_right_wrist'] = item['observation.images.cam_right_wrist_rgb']
        #     # new_item['observation.images.cam_left_wrist'] = item['observation.images.cam_left_wrist_rgb']
        #     # new_item['observation.state'] = item['observation.state']
        #     # new_item['action'] = item['action']
        #     # new_item['action_is_pad'] = item['action_is_pad']
        #     # new_item['task'] = item['task']
        #     # new_item['reasoning'] = item['task']
        #     # new_item['is_s1'] = torch.tensor([False])
        #     # new_item['is_vl_data'] = False
            
        #     new_item['observation.images.cam_high'] = item['observation.images.cam_high']
        #     new_item['observation.images.cam_right_wrist'] = item['observation.images.cam_right_wrist']
        #     new_item['observation.images.cam_left_wrist'] = item['observation.images.cam_left_wrist']
        #     new_item['observation.state'] = item['observation.state']
        #     new_item['action'] = item['action']
        #     new_item['action_is_pad'] = item['action_is_pad']
        #     new_item['task'] = item['task']
        #     new_item['reasoning'] = item['task']
        #     new_item['is_s1'] = torch.tensor([False])
        #     new_item['is_vl_data'] = False
             
        #     return new_item
        # else:
            # return item

    def __repr__(self):
        feature_keys = list(self.features)
        return (
            f"{self.__class__.__name__}({{\n"
            f"    Root ID: '{self.root}',\n"
            f"    Number of selected episodes: '{self.num_episodes}',\n"
            f"    Number of selected samples: '{self.num_frames}',\n"
            f"    Features: '{feature_keys}',\n"
            "})',\n"
        )

    def finalize(self):
        """
        Close the parquet writers. This function needs to be called after data collection/conversion, else footer metadata won't be written to the parquet files.
        The dataset won't be valid and can't be loaded as ds = LeRobotDataset(repo_id=repo, root=HF_LEROBOT_HOME.joinpath(repo))
        """
        self._close_writer()
        self.meta._close_writer()

    def create_episode_buffer(self, episode_index: int | None = None) -> dict:
        current_ep_idx = self.meta.total_episodes if episode_index is None else episode_index
        ep_buffer = {}
        # size and task are special cases that are not in self.features
        ep_buffer["size"] = 0
        ep_buffer["task"] = []
        for key in self.features:
            ep_buffer[key] = current_ep_idx if key == "episode_index" else []
        return ep_buffer

    # TODO(Steven): consider move this to utils
    def _get_image_file_path(self, episode_index: int, image_key: str, frame_index: int) -> Path:
        fpath = DEFAULT_IMAGE_PATH.format(
            image_key=image_key, episode_index=episode_index, frame_index=frame_index
        )
        return self.root / fpath

    def _get_image_file_dir(self, episode_index: int, image_key: str) -> Path:
        return self._get_image_file_path(episode_index, image_key, frame_index=0).parent

    def _save_image(
        self, image: torch.Tensor | np.ndarray | PIL.Image.Image, fpath: Path, compress_level: int = 1
    ) -> None:
        if self.image_writer is None:
            if isinstance(image, torch.Tensor):
                image = image.cpu().numpy()
            write_image(image, fpath, compress_level=compress_level)
        else:
            self.image_writer.save_image(image=image, fpath=fpath, compress_level=compress_level)

    def add_frame(self, frame: dict) -> None:
        """
        This function only adds the frame to the episode_buffer. Apart from images — which are written in a
        temporary directory — nothing is written to disk. To save those frames, the 'save_episode()' method
        then needs to be called.
        """
        # Convert torch to numpy if needed
        for name in frame:
            if isinstance(frame[name], torch.Tensor):
                frame[name] = frame[name].numpy()

        validate_frame(frame, self.features)

        if self.episode_buffer is None:
            self.episode_buffer = self.create_episode_buffer()

        # Automatically add frame_index and timestamp to episode buffer
        frame_index = self.episode_buffer["size"]
        timestamp = frame.pop("timestamp") if "timestamp" in frame else frame_index / self.fps
        self.episode_buffer["frame_index"].append(frame_index)
        self.episode_buffer["timestamp"].append(timestamp)
        self.episode_buffer["task"].append(frame.pop("task"))  # Remove task from frame after processing

        # Add frame features to episode_buffer
        for key in frame:
            if key not in self.features:
                raise ValueError(
                    f"An element of the frame is not in the features. '{key}' not in '{self.features.keys()}'."
                )

            if self.features[key]["dtype"] in ["image", "video"]:
                img_path = self._get_image_file_path(
                    episode_index=self.episode_buffer["episode_index"], image_key=key, frame_index=frame_index
                )
                if frame_index == 0:
                    img_path.parent.mkdir(parents=True, exist_ok=True)
                compress_level = 1 if self.features[key]["dtype"] == "video" else 6
                self._save_image(frame[key], img_path, compress_level)
                self.episode_buffer[key].append(str(img_path))
            else:
                self.episode_buffer[key].append(frame[key])

        self.episode_buffer["size"] += 1

    def save_episode(
        self,
        episode_data: dict | None = None,
        parallel_encoding: bool = True,
    ) -> None:
        """
        This will save to disk the current episode in self.episode_buffer.

        Video encoding is handled automatically based on batch_encoding_size:
        - If batch_encoding_size == 1: Videos are encoded immediately after each episode
        - If batch_encoding_size > 1: Videos are encoded in batches.

        Args:
            episode_data (dict | None, optional): Dict containing the episode data to save. If None, this will
                save the current episode in self.episode_buffer, which is filled with 'add_frame'. Defaults to
                None.
            parallel_encoding (bool, optional): If True, encode videos in parallel using ProcessPoolExecutor.
                Defaults to True on Linux, False on macOS as it tends to use all the CPU available already.
        """
        episode_buffer = episode_data if episode_data is not None else self.episode_buffer

        validate_episode_buffer(episode_buffer, self.meta.total_episodes, self.features)

        # size and task are special cases that won't be added to hf_dataset
        episode_length = episode_buffer.pop("size")
        tasks = episode_buffer.pop("task")
        episode_tasks = list(set(tasks))
        episode_index = episode_buffer["episode_index"]

        episode_buffer["index"] = np.arange(self.meta.total_frames, self.meta.total_frames + episode_length)
        episode_buffer["episode_index"] = np.full((episode_length,), episode_index)

        # Update tasks and task indices with new tasks if any
        self.meta.save_episode_tasks(episode_tasks)

        # Given tasks in natural language, find their corresponding task indices
        episode_buffer["task_index"] = np.array([self.meta.get_task_index(task) for task in tasks])

        for key, ft in self.features.items():
            # index, episode_index, task_index are already processed above, and image and video
            # are processed separately by storing image path and frame info as meta data
            if key in ["index", "episode_index", "task_index"] or ft["dtype"] in ["image", "video"]:
                continue
            episode_buffer[key] = np.stack(episode_buffer[key])

        # Wait for image writer to end, so that episode stats over images can be computed
        self._wait_image_writer()
        ep_stats = compute_episode_stats(episode_buffer, self.features)

        ep_metadata = self._save_episode_data(episode_buffer)
        has_video_keys = len(self.meta.video_keys) > 0
        use_batched_encoding = self.batch_encoding_size > 1

        if has_video_keys and not use_batched_encoding:
            num_cameras = len(self.meta.video_keys)
            if parallel_encoding and num_cameras > 1:
                # TODO(Steven): Ideally we would like to control the number of threads per encoding such that:
                # num_cameras * num_threads = (total_cpu -1)
                with concurrent.futures.ProcessPoolExecutor(max_workers=num_cameras) as executor:
                    future_to_key = {
                        executor.submit(
                            _encode_video_worker,
                            video_key,
                            episode_index,
                            self.root,
                            self.fps,
                        ): video_key
                        for video_key in self.meta.video_keys
                    }

                    results = {}
                    for future in concurrent.futures.as_completed(future_to_key):
                        video_key = future_to_key[future]
                        try:
                            temp_path = future.result()
                            results[video_key] = temp_path
                        except Exception as exc:
                            logging.error(f"Video encoding failed for {video_key}: {exc}")
                            raise exc

                for video_key in self.meta.video_keys:
                    temp_path = results[video_key]
                    ep_metadata.update(
                        self._save_episode_video(video_key, episode_index, temp_path=temp_path)
                    )
            else:
                for video_key in self.meta.video_keys:
                    ep_metadata.update(self._save_episode_video(video_key, episode_index))

        # `meta.save_episode` need to be executed after encoding the videos
        self.meta.save_episode(episode_index, episode_length, episode_tasks, ep_stats, ep_metadata)

        if has_video_keys and use_batched_encoding:
            # Check if we should trigger batch encoding
            self.episodes_since_last_encoding += 1
            if self.episodes_since_last_encoding == self.batch_encoding_size:
                start_ep = self.num_episodes - self.batch_encoding_size
                end_ep = self.num_episodes
                self._batch_save_episode_video(start_ep, end_ep)
                self.episodes_since_last_encoding = 0

        if not episode_data:
            # Reset episode buffer and clean up temporary images (if not already deleted during video encoding)
            self.clear_episode_buffer(delete_images=len(self.meta.image_keys) > 0)

    def _batch_save_episode_video(self, start_episode: int, end_episode: int | None = None) -> None:
        """
        Batch save videos for multiple episodes.

        Args:
            start_episode: Starting episode index (inclusive)
            end_episode: Ending episode index (exclusive). If None, encodes all episodes from start_episode to the current episode.
        """
        if end_episode is None:
            end_episode = self.num_episodes

        logging.info(
            f"Batch encoding {self.batch_encoding_size} videos for episodes {start_episode} to {end_episode - 1}"
        )

        chunk_idx = self.meta.episodes[start_episode]["data/chunk_index"]
        file_idx = self.meta.episodes[start_episode]["data/file_index"]
        episode_df_path = self.root / DEFAULT_EPISODES_PATH.format(chunk_index=chunk_idx, file_index=file_idx)
        episode_df = pd.read_parquet(episode_df_path)

        for ep_idx in range(start_episode, end_episode):
            logging.info(f"Encoding videos for episode {ep_idx}")

            if (
                self.meta.episodes[ep_idx]["data/chunk_index"] != chunk_idx
                or self.meta.episodes[ep_idx]["data/file_index"] != file_idx
            ):
                # The current episode is in a new chunk or file.
                # Save previous episode dataframe and update the Hugging Face dataset by reloading it.
                episode_df.to_parquet(episode_df_path)
                self.meta.episodes = load_episodes(self.root)

                # Load new episode dataframe
                chunk_idx = self.meta.episodes[ep_idx]["data/chunk_index"]
                file_idx = self.meta.episodes[ep_idx]["data/file_index"]
                episode_df_path = self.root / DEFAULT_EPISODES_PATH.format(
                    chunk_index=chunk_idx, file_index=file_idx
                )
                episode_df = pd.read_parquet(episode_df_path)

            # Save the current episode's video metadata to the dataframe
            video_ep_metadata = {}
            for video_key in self.meta.video_keys:
                video_ep_metadata.update(self._save_episode_video(video_key, ep_idx))
            video_ep_metadata.pop("episode_index")
            video_ep_df = pd.DataFrame(video_ep_metadata, index=[ep_idx]).convert_dtypes(
                dtype_backend="pyarrow"
            )  # allows NaN values along with integers

            episode_df = episode_df.combine_first(video_ep_df)
            episode_df.to_parquet(episode_df_path)
            self.meta.episodes = load_episodes(self.root)

    def _save_episode_data(self, episode_buffer: dict) -> dict:
        """Save episode data to a parquet file and update the Hugging Face dataset of frames data.

        This function processes episodes data from a buffer, converts it into a Hugging Face dataset,
        and saves it as a parquet file. It handles both the creation of new parquet files and the
        updating of existing ones based on size constraints. After saving the data, it reloads
        the Hugging Face dataset to ensure it is up-to-date.

        Notes: We both need to update parquet files and HF dataset:
        - `pandas` loads parquet file in RAM
        - `datasets` relies on a memory mapping from pyarrow (no RAM). It either converts parquet files to a pyarrow cache on disk,
          or loads directly from pyarrow cache.
        """
        # Convert buffer into HF Dataset
        ep_dict = {key: episode_buffer[key] for key in self.hf_features}
        ep_dataset = datasets.Dataset.from_dict(ep_dict, features=self.hf_features, split="train")
        ep_dataset = embed_images(ep_dataset)
        ep_num_frames = len(ep_dataset)

        if self.latest_episode is None:
            # Initialize indices and frame count for a new dataset made of the first episode data
            chunk_idx, file_idx = 0, 0
            global_frame_index = 0
            self._current_file_start_frame = 0
            # However, if the episodes already exists
            # It means we are resuming recording, so we need to load the latest episode
            # Update the indices to avoid overwriting the latest episode
            if self.meta.episodes is not None and len(self.meta.episodes) > 0:
                latest_ep = self.meta.episodes[-1]
                global_frame_index = latest_ep["dataset_to_index"]
                chunk_idx = latest_ep["data/chunk_index"]
                file_idx = latest_ep["data/file_index"]

                # When resuming, move to the next file
                chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, self.meta.chunks_size)
                self._current_file_start_frame = global_frame_index
        else:
            # Retrieve information from the latest parquet file
            latest_ep = self.latest_episode
            chunk_idx = latest_ep["data/chunk_index"]
            file_idx = latest_ep["data/file_index"]
            global_frame_index = latest_ep["index"][-1] + 1

            latest_path = self.root / self.meta.data_path.format(chunk_index=chunk_idx, file_index=file_idx)
            latest_size_in_mb = get_file_size_in_mb(latest_path)

            frames_in_current_file = global_frame_index - self._current_file_start_frame
            av_size_per_frame = (
                latest_size_in_mb / frames_in_current_file if frames_in_current_file > 0 else 0
            )

            # Determine if a new parquet file is needed
            if (
                latest_size_in_mb + av_size_per_frame * ep_num_frames >= self.meta.data_files_size_in_mb
                or self._writer_closed_for_reading
            ):
                # Size limit is reached or writer was closed for reading, prepare new parquet file
                chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, self.meta.chunks_size)
                self._close_writer()
                self._writer_closed_for_reading = False
                self._current_file_start_frame = global_frame_index

        ep_dict["data/chunk_index"] = chunk_idx
        ep_dict["data/file_index"] = file_idx

        # Write the resulting dataframe from RAM to disk
        path = self.root / self.meta.data_path.format(chunk_index=chunk_idx, file_index=file_idx)
        path.parent.mkdir(parents=True, exist_ok=True)

        table = ep_dataset.with_format("arrow")[:]
        if not self.writer:
            self.writer = pq.ParquetWriter(
                path, schema=table.schema, compression="snappy", use_dictionary=True
            )
        self.writer.write_table(table)

        metadata = {
            "data/chunk_index": chunk_idx,
            "data/file_index": file_idx,
            "dataset_from_index": global_frame_index,
            "dataset_to_index": global_frame_index + ep_num_frames,
        }

        # Store metadata with episode data for next episode
        self.latest_episode = {**ep_dict, **metadata}

        # Mark that the HF dataset needs reloading (lazy loading approach)
        # This avoids expensive reloading during sequential recording
        self._lazy_loading = True
        # Update recorded frames count for efficient length tracking
        self._recorded_frames += ep_num_frames

        return metadata

    def _save_episode_video(
        self,
        video_key: str,
        episode_index: int,
        temp_path: Path | None = None,
    ) -> dict:
        # Encode episode frames into a temporary video
        if temp_path is None:
            ep_path = self._encode_temporary_episode_video(video_key, episode_index)
        else:
            ep_path = temp_path

        ep_size_in_mb = get_file_size_in_mb(ep_path)
        ep_duration_in_s = get_video_duration_in_s(ep_path)

        if (
            episode_index == 0
            or self.meta.latest_episode is None
            or f"videos/{video_key}/chunk_index" not in self.meta.latest_episode
        ):
            # Initialize indices for a new dataset made of the first episode data
            chunk_idx, file_idx = 0, 0
            if self.meta.episodes is not None and len(self.meta.episodes) > 0:
                # It means we are resuming recording, so we need to load the latest episode
                # Update the indices to avoid overwriting the latest episode
                old_chunk_idx = self.meta.episodes[-1][f"videos/{video_key}/chunk_index"]
                old_file_idx = self.meta.episodes[-1][f"videos/{video_key}/file_index"]
                chunk_idx, file_idx = update_chunk_file_indices(
                    old_chunk_idx, old_file_idx, self.meta.chunks_size
                )
            latest_duration_in_s = 0.0
            new_path = self.root / self.meta.video_path.format(
                video_key=video_key, chunk_index=chunk_idx, file_index=file_idx
            )
            new_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(ep_path), str(new_path))
        else:
            # Retrieve information from the latest updated video file using latest_episode
            latest_ep = self.meta.latest_episode
            chunk_idx = latest_ep[f"videos/{video_key}/chunk_index"][0]
            file_idx = latest_ep[f"videos/{video_key}/file_index"][0]

            latest_path = self.root / self.meta.video_path.format(
                video_key=video_key, chunk_index=chunk_idx, file_index=file_idx
            )
            latest_size_in_mb = get_file_size_in_mb(latest_path)
            latest_duration_in_s = latest_ep[f"videos/{video_key}/to_timestamp"][0]

            if latest_size_in_mb + ep_size_in_mb >= self.meta.video_files_size_in_mb:
                # Move temporary episode video to a new video file in the dataset
                chunk_idx, file_idx = update_chunk_file_indices(chunk_idx, file_idx, self.meta.chunks_size)
                new_path = self.root / self.meta.video_path.format(
                    video_key=video_key, chunk_index=chunk_idx, file_index=file_idx
                )
                new_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(ep_path), str(new_path))
                latest_duration_in_s = 0.0
            else:
                # Update latest video file
                concatenate_video_files(
                    [latest_path, ep_path],
                    latest_path,
                )

        # Remove temporary directory
        shutil.rmtree(str(ep_path.parent))

        # Update video info (only needed when first episode is encoded since it reads from episode 0)
        if episode_index == 0:
            self.meta.update_video_info(video_key)
            write_info(self.meta.info, self.meta.root)  # ensure video info always written properly

        metadata = {
            "episode_index": episode_index,
            f"videos/{video_key}/chunk_index": chunk_idx,
            f"videos/{video_key}/file_index": file_idx,
            f"videos/{video_key}/from_timestamp": latest_duration_in_s,
            f"videos/{video_key}/to_timestamp": latest_duration_in_s + ep_duration_in_s,
        }
        return metadata

    def clear_episode_buffer(self, delete_images: bool = True) -> None:
        # Clean up image files for the current episode buffer
        if delete_images:
            # Wait for the async image writer to finish
            if self.image_writer is not None:
                self._wait_image_writer()
            episode_index = self.episode_buffer["episode_index"]
            if isinstance(episode_index, np.ndarray):
                episode_index = episode_index.item() if episode_index.size == 1 else episode_index[0]
            for cam_key in self.meta.camera_keys:
                img_dir = self._get_image_file_dir(episode_index, cam_key)
                if img_dir.is_dir():
                    shutil.rmtree(img_dir)

        # Reset the buffer
        self.episode_buffer = self.create_episode_buffer()

    def start_image_writer(self, num_processes: int = 0, num_threads: int = 4) -> None:
        if isinstance(self.image_writer, AsyncImageWriter):
            logging.warning(
                "You are starting a new AsyncImageWriter that is replacing an already existing one in the dataset."
            )

        self.image_writer = AsyncImageWriter(
            num_processes=num_processes,
            num_threads=num_threads,
        )

    def stop_image_writer(self) -> None:
        """
        Whenever wrapping this dataset inside a parallelized DataLoader, this needs to be called first to
        remove the image_writer in order for the LeRobotDataset object to be pickleable and parallelized.
        """
        if self.image_writer is not None:
            self.image_writer.stop()
            self.image_writer = None

    def _wait_image_writer(self) -> None:
        """Wait for asynchronous image writer to finish."""
        if self.image_writer is not None:
            self.image_writer.wait_until_done()

    def _encode_temporary_episode_video(self, video_key: str, episode_index: int) -> Path:
        """
        Use ffmpeg to convert frames stored as png into mp4 videos.
        Note: `encode_video_frames` is a blocking call. Making it asynchronous shouldn't speedup encoding,
        since video encoding with ffmpeg is already using multithreading.
        """
        return _encode_video_worker(video_key, episode_index, self.root, self.fps)
 

class MultiLeRobotDataset(torch.utils.data.Dataset):
    """A dataset consisting of multiple underlying `LeRobotDataset`s.

    The underlying `LeRobotDataset`s are effectively concatenated, and this class adopts much of the API
    structure of `LeRobotDataset`.
    """

    def __init__(
        self,
        root: list | None = None,
        episodes: dict | None = None,
        image_transforms: Callable | None = None,
        delta_timestamps: dict[str, list[float]] | None = None,
        tolerances_s: dict | None = None,
        download_videos: bool = True,
        video_backend: str | None = None,
        training_stage: str = "stage2",
        add_VL_data: bool = True
    ):
        super().__init__()
        self.root = root
        ##self.tolerances_s = tolerances_s if tolerances_s else dict.fromkeys(repo_ids, 0.0001)
        # Construct the underlying datasets passing everything but `transform` and `delta_timestamps` which
        # are handled by this class.
        self._datasets = [
            LeRobotDataset(
                root=Path(single_root),
                episodes=None,
                image_transforms=image_transforms,
                delta_timestamps=delta_timestamps[single_root],
                video_backend=video_backend,
                training_stage=training_stage
            )
            for single_root in self.root
        ]


            
        print("====================================================================")
        print("all data len:", self.num_frames)

        # if add_VL_data:
        #     vl_num = 0
        #     for add_i in range(2):
        #         VL_dataset = VLDataset()
        #         self._datasets.append(VL_dataset)
        #         vl_num = VL_dataset.num_frames
        #     print("all vl_data len:", 2*vl_num)
            

        # Disable any data keys that are not common across all of the datasets. Note: we may relax this
        # restriction in future iterations of this class. For now, this is necessary at least for being able
        # to use PyTorch's default DataLoader collate function.
        # self.disabled_features = set()
        # intersection_features = set(self._datasets[0].features)
        # for ds in self._datasets:
        #     intersection_features.intersection_update(ds.features)
        # if len(intersection_features) == 0:
        #     raise RuntimeError(
        #         "Multiple datasets were provided but they had no keys common to all of them. "
        #         "The multi-dataset functionality currently only keeps common keys."
        #     )
        # for root_id, ds in zip(self.root, self._datasets, strict=True):
        #     extra_keys = set(ds.features).difference(intersection_features)
        #     logging.warning(
        #         f"keys {extra_keys} of {root_id} were disabled as they are not contained in all the "
        #         "other datasets."
        #     )
        #     self.disabled_features.update(extra_keys)

        self.image_transforms = image_transforms
        self.delta_timestamps = delta_timestamps
        # TODO(rcadene, aliberts): We should not perform this aggregation for datasets
        # with multiple robots of different ranges. Instead we should have one normalization
        # per robot.
        ## self.stats = aggregate_stats([dataset.meta.stats for dataset in self._datasets])

    @property
    def repo_id_to_index(self):
        """Return a mapping from dataset repo_id to a dataset index automatically created by this class.

        This index is incorporated as a data key in the dictionary returned by `__getitem__`.
        """
        return {repo_id: i for i, repo_id in enumerate(self.repo_ids)}

    @property
    def fps(self) -> int:
        """Frames per second used during data collection.

        NOTE: Fow now, this relies on a check in __init__ to make sure all sub-datasets have the same info.
        """
        return self._datasets[0].meta.info["fps"]

    @property
    def video(self) -> bool:
        """Returns True if this dataset loads video frames from mp4 files.

        Returns False if it only loads images from png files.

        NOTE: Fow now, this relies on a check in __init__ to make sure all sub-datasets have the same info.
        """
        return self._datasets[0].meta.info.get("video", False)

    @property
    def features(self) -> datasets.Features:
        features = {}
        for dataset in self._datasets:
            features.update({k: v for k, v in dataset.hf_features.items() if k not in self.disabled_features})
        return features

    @property
    def camera_keys(self) -> list[str]:
        """Keys to access image and video stream from cameras."""
        keys = []
        for key, feats in self.features.items():
            if isinstance(feats, (datasets.Image | VideoFrame)):
                keys.append(key)
        return keys

    @property
    def video_frame_keys(self) -> list[str]:
        """Keys to access video frames that requires to be decoded into images.

        Note: It is empty if the dataset contains images only,
        or equal to `self.cameras` if the dataset contains videos only,
        or can even be a subset of `self.cameras` in a case of a mixed image/video dataset.
        """
        video_frame_keys = []
        for key, feats in self.features.items():
            if isinstance(feats, VideoFrame):
                video_frame_keys.append(key)
        return video_frame_keys

    @property
    def num_frames(self) -> int:
        """Number of samples/frames."""
        return sum(d.num_frames for d in self._datasets)

    @property
    def num_episodes(self) -> int:
        """Number of episodes."""
        return sum(d.num_episodes for d in self._datasets)

    @property
    def tolerance_s(self) -> float:
        """Tolerance in seconds used to discard loaded frames when their timestamps
        are not close enough from the requested frames. It is only used when `delta_timestamps`
        is provided or when loading video frames from mp4 files.
        """
        # 1e-4 to account for possible numerical error
        return 1 / self.fps - 1e-4

    def __len__(self):
        return self.num_frames

#     def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
#         if idx >= len(self):
#             raise IndexError(f"Index {idx} out of bounds.")
#         # Determine which dataset to get an item from based on the index.
#         start_idx = 0
#         dataset_idx = 0
#         for dataset in self._datasets:
#             if idx >= start_idx + dataset.num_frames:
#                 start_idx += dataset.num_frames
#                 dataset_idx += 1
#                 continue
#             break
#         else:
#             raise AssertionError("We expect the loop to break out as long as the index is within bounds.")
#         item = self._datasets[dataset_idx][idx - start_idx]
#         item["dataset_index"] = torch.tensor(dataset_idx)
#         # for data_key in self.disabled_features:
#         #     if data_key in item:
#         #         del item[data_key]

#         return item
    
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        try:
            # 第一步：校验索引是否越界（先做基础校验）
            if idx >= len(self):
                raise IndexError(f"Index {idx} out of bounds (total length: {len(self)}).")
            
            # 第二步：确定对应的数据集和内部索引
            start_idx = 0
            dataset_idx = 0
            for dataset in self._datasets:
                if idx >= start_idx + dataset.num_frames:
                    start_idx += dataset.num_frames
                    dataset_idx += 1
                    continue
                break
            else:
                raise AssertionError("We expect the loop to break out as long as the index is within bounds.")
            
            # 第三步：核心数据加载（最容易出现坏值的部分）
            item = self._datasets[dataset_idx][idx - start_idx]
            item["dataset_index"] = torch.tensor(dataset_idx)
            
            # （可选）禁用不需要的特征（原注释代码保留，如需启用可取消注释）
            # for data_key in self.disabled_features:
            #     if data_key in item:
            #         del item[data_key]
            
            return item
        
        except Exception as e:
            # 捕获所有异常，避免单个坏样本导致NCCL报错
            print(f"Failed to load sample at index {idx}: {type(e).__name__} - {str(e)}")
            
            while True:
                try:
                    # 随机生成一个合法索引
                    random_valid_idx = torch.randint(0, len(self), size=(1,)).item()
                    
                    # 重复正常逻辑获取随机样本
                    rand_start_idx = 0
                    rand_dataset_idx = 0
                    for dataset in self._datasets:
                        if random_valid_idx >= rand_start_idx + dataset.num_frames:
                            rand_start_idx += dataset.num_frames
                            rand_dataset_idx += 1
                            continue
                        break
                    
                    rand_item = self._datasets[rand_dataset_idx][random_valid_idx - rand_start_idx]
                    rand_item["dataset_index"] = torch.tensor(rand_dataset_idx)

                    # 验证随机样本是否合法（避免连续取到坏样本）
                    if isinstance(rand_item, dict) and "dataset_index" in rand_item:
                        return rand_item
                    
                except:
                    # 若随机索引也出错，继续生成新索引
                    continue

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(\n"
            f"  Root IDs: '{self.root}',\n"
            f"  Number of Samples: {self.num_frames},\n"
            f"  Number of Episodes: {self.num_episodes},\n"
            f"  Type: {'video (.mp4)' if self.video else 'image (.png)'},\n"
            f"  Recorded Frames per Second: {self.fps},\n"
            f"  Camera Keys: {self.camera_keys},\n"
            f"  Video Frame Keys: {self.video_frame_keys if self.video else 'N/A'},\n"
            f"  Transformations: {self.image_transforms},\n"
            f")"
        )


class NoiseDataset(torch.utils.data.Dataset):
    """
    Dataset for Multi-Hypothesis Noise Network Training.

    Loads pre-computed embeddings and intermediate noise from HDF5 files.
    Supports filtering by a single target timestep.

    HDF5 file structure expected:
        /sample_{i}/embeds         - [embed_dim] or [T, embed_dim]
        /sample_{i}/intermediate_noise - [noise_dim] or [T, noise_dim]
        /sample_{i}/timestep      - scalar
        /sample_{i}/denoised_action (optional) - [action_dim]

    Each sample contains:
        - embeds: Input embeddings [embed_dim] or [T, embed_dim]
        - noise: Intermediate noise target [noise_dim] or [T, noise_dim]
        - timestep: Timestep value
        - denoised_action: (optional) [action_dim]

    Args:
        data_path: Path to the data directory containing HDF5 files
        target_timestep: Single timestep to filter (default: 4)
        embed_dim: Expected embedding dimension
        noise_dim: Expected noise dimension
        split: "train" or "val" for data split (optional)
        max_samples: Maximum number of samples to load (optional, for debugging)
        flatten_noise: Whether to flatten noise to 1D (default: False)
        return_denoised_action: Whether to return denoised_action (default: False)
    """

    def __init__(
        self,
        data_path: str | list | None = None,
        target_timestep: int = 4,
        embed_dim: int | None = None,
        noise_dim: int | None = None,
        split: str | None = None,
        max_samples: int | None = None,
        flatten_noise: bool = False,
        return_denoised_action: bool = False,
    ):
        super().__init__()
        self.data_path = Path(data_path) if data_path else None

        if not isinstance(target_timestep, int):
            raise TypeError("target_timestep must be an int.")

        self.target_timestep = target_timestep

        self.embed_dim = embed_dim
        self.noise_dim = noise_dim
        self.split = split
        self.max_samples = max_samples
        self.flatten_noise = flatten_noise
        self.return_denoised_action = return_denoised_action

        self.samples = []
        self.h5_cache = {}
        self.chunk_size = None

        if data_path is not None:
            self._load_index()

    def _infer_shapes(self):
        """Auto-detect embed_dim, noise_dim, chunk_size from the first sample."""
        import h5py
        sample = self.samples[0]
        with h5py.File(sample["file_path"], "r") as f:
            group = f[sample["sample_key"]]
            embeds_shape = group["embeds"].shape
            noise_shape = group["intermediate_noise"].shape

        actual_embed_dim = embeds_shape[-1]
        actual_noise_dim = noise_shape[-1]
        actual_chunk_size = noise_shape[0] if len(noise_shape) > 1 else 1

        if self.embed_dim is None:
            self.embed_dim = actual_embed_dim
            logger.info(f"Auto-detected embed_dim={self.embed_dim}")
        elif self.embed_dim != actual_embed_dim:
            logger.warning(
                f"Configured embed_dim={self.embed_dim} does not match "
                f"actual data embed_dim={actual_embed_dim}. Using {actual_embed_dim}."
            )
            self.embed_dim = actual_embed_dim

        if self.noise_dim is None:
            self.noise_dim = actual_noise_dim
            logger.info(f"Auto-detected noise_dim={self.noise_dim}")
        elif self.noise_dim != actual_noise_dim:
            logger.warning(
                f"Configured noise_dim={self.noise_dim} does not match "
                f"actual data noise_dim={actual_noise_dim}. Using {actual_noise_dim}."
            )
            self.noise_dim = actual_noise_dim

        self.chunk_size = actual_chunk_size
        logger.info(f"Chunk size: {self.chunk_size}")

    def _load_index(self):
        """Build sample index by scanning HDF5 files."""
        if isinstance(self.data_path, list):
            h5_files = []
            for p in self.data_path:
                h5_files.extend(Path(p).glob("*.h5"))
                h5_files.extend(Path(p).glob("*.hdf5"))
        else:
            h5_files = list(Path(self.data_path).glob("*.h5"))
            h5_files.extend(Path(self.data_path).glob("*.hdf5"))

        if len(h5_files) == 0:
            raise FileNotFoundError(
                f"No HDF5 files found in {self.data_path}. "
                f"Expected files with .h5 or .hdf5 extension."
            )

        logger.info(f"Found {len(h5_files)} HDF5 files")

        timestep_counts = {}
        skipped_missing = 0
        skipped_timestep = 0

        for h5_path in h5_files:
            try:
                import h5py
                with h5py.File(h5_path, "r") as f:
                    sample_keys = sorted([k for k in f.keys() if k.startswith("sample_")])

                    for sample_key in sample_keys:
                        try:
                            group = f[sample_key]

                            if "timestep" not in group:
                                skipped_missing += 1
                                continue
                            timestep = int(group["timestep"][()])

                            if timestep != self.target_timestep:
                                skipped_timestep += 1
                                continue

                            timestep_counts[timestep] = timestep_counts.get(timestep, 0) + 1

                            self.samples.append({
                                "file_path": str(h5_path),
                                "sample_key": sample_key,
                                "timestep": timestep,
                            })

                        except Exception as e:
                            logger.warning(f"Error reading {sample_key} in {h5_path}: {e}")
                            skipped_missing += 1
                            continue

            except Exception as e:
                logger.warning(f"Error opening {h5_path}: {e}")
                continue

        if len(self.samples) == 0:
            raise ValueError(
                f"No valid noise samples found. Please check data_path and target_timestep.\n"
                f"Skipped due to missing fields: {skipped_missing}\n"
                f"Skipped due to timestep filter: {skipped_timestep}"
            )

        if self.max_samples is not None:
            self.samples = self.samples[:self.max_samples]

        logger.info(f"Loaded {len(self.samples)} samples")
        logger.info(f"Target timestep: {self.target_timestep}")
        logger.info(f"Timestep distribution: {timestep_counts}")

        if len(self.samples) > 0:
            self._infer_shapes()
            logger.info(f"Flatten noise: {self.flatten_noise}")

    def _get_sample_info(self, idx: int) -> dict:
        """Get sample info without loading full data."""
        import h5py
        sample = self.samples[idx]
        with h5py.File(sample["file_path"], "r") as f:
            group = f[sample["sample_key"]]
            embeds_shape = group["embeds"].shape
            noise_shape = group["intermediate_noise"].shape
            has_denoised = "denoised_action" in group
        return {
            "embeds_shape": embeds_shape,
            "noise_shape": noise_shape,
            "has_denoised_action": has_denoised,
        }

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        """
        Get a single sample.

        Returns:
            dict with keys:
                - embeds: Input embeddings [embed_dim] or [T, embed_dim]
                - noise: Noise target [noise_dim] or [T, noise_dim]
                - timestep: Timestep value
                - denoised_action: (optional) [action_dim]
        """
        import h5py

        sample = self.samples[idx]
        file_path = sample["file_path"]
        sample_key = sample["sample_key"]

        if file_path in self.h5_cache:
            f = self.h5_cache[file_path]
        else:
            f = h5py.File(file_path, "r")
            if len(self.h5_cache) < 8:
                self.h5_cache[file_path] = f
            else:
                oldest_key = next(iter(self.h5_cache))
                if file_path != oldest_key:
                    self.h5_cache[oldest_key].close()
                    del self.h5_cache[oldest_key]
                    self.h5_cache[file_path] = f

        group = f[sample_key]

        embeds = torch.from_numpy(group["embeds"][()])
        noise = torch.from_numpy(group["intermediate_noise"][()])
        timestep = sample["timestep"]

        if self.flatten_noise:
            noise = noise.flatten()

        result = {
            "embeds": embeds.float(),
            "noise": noise.float(),
            "timestep": torch.tensor(timestep, dtype=torch.long),
        }

        if self.return_denoised_action and "denoised_action" in group:
            result["denoised_action"] = torch.from_numpy(group["denoised_action"][()]).float()

        return result

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(\n"
            f"  Data Path: '{self.data_path}',\n"
            f"  Number of Samples: {len(self.samples)},\n"
            f"  Target Timestep: {self.target_timestep},\n"
            f"  Embed Dim: {self.embed_dim},\n"
            f"  Noise Dim: {self.noise_dim},\n"
            f"  Flatten Noise: {self.flatten_noise},\n"
            f"  Return Denoised Action: {self.return_denoised_action},\n"
f")"
)
