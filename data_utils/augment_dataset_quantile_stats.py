#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
This script augments existing LeRobot datasets with quantile statistics.

Most datasets created before the quantile feature was added do not contain
quantile statistics (q01, q10, q50, q90, q99) in their metadata. This script:

1. Loads an existing LeRobot dataset in v3.0 format
2. Checks if it already contains quantile statistics
3. If missing, computes quantile statistics for all features
4. Updates the dataset metadata with the new quantile statistics

Usage:

```bash
python src/lerobot/datasets/v30/augment_dataset_quantile_stats.py \
    --repo-id=lerobot/pusht \
```
"""

import argparse
import concurrent.futures
import logging
from pathlib import Path
import re

import numpy as np
import torch
from requests import HTTPError
from tqdm import tqdm

from data_utils.compute_stats import DEFAULT_QUANTILES, aggregate_stats, get_feature_stats
from data_utils.lerobot_dataset_stat import LeRobotDataset
from data_utils.lerobot_utils import write_stats

import time
import os
import av

import psutil
import gc
import multiprocessing

import tempfile
import shutil 
import datetime

import os
import time
import multiprocessing
import threading
from multiprocessing import Queue, Process, Value
from threading import Lock

process = psutil.Process(os.getpid())

def get_memory_usage():
    """获取当前进程的内存占用（返回MB）"""
    mem_info = process.memory_info()
    rss_mb = mem_info.rss / 1024 / 1024  # 物理内存（核心）
    vms_mb = mem_info.vms / 1024 / 1024  # 虚拟内存（参考）
    return rss_mb, vms_mb


def read_mp4_pyav_worker(video_paths, temp_dir):
    """
    子进程工作函数：解码多个视频帧，跨视频拼接帧数据，每1000帧保存一个npy文件，无数据回传，确保内存完全释放
    :param video_paths: 视频路径列表（按顺序处理）
    :param temp_dir: 临时目录路径（用于保存帧数据）
    """
    # 配置批次大小（每1000帧保存一个文件）
    BATCH_SIZE = 1000
    
    # 生成唯一文件前缀（避免多次调用/多进程冲突）：合并标识_时间戳(微秒)_进程ID
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")  # 精确到微秒
    pid = os.getpid()  # 当前进程ID
    # 用merged标识多视频合并，避免和单视频前缀冲突
    unique_prefix = f"merged_videos_ts_{timestamp}_pid_{pid}"
    
    # 初始化核心变量（全局累积，跨视频生效）
    container = None
    batch_frames = []  # 临时存储当前批次帧数据（跨视频累积）
    batch_idx = 0      # 批次编号（全局递增）
    total_frames = 0   # 所有视频累计处理帧数
    processed_videos = 0  # 已处理的视频数量

    try:
        start_time = time.time()
        
        # 遍历视频列表，依次处理每个视频
        for video_idx, video_path in enumerate(video_paths):
            print(f"\n📽️ 开始处理第{video_idx+1}/{len(video_paths)}个视频：{video_path}")
            video_name = Path(video_path).stem
            processed_videos += 1
            video_frames = 0  # 单个视频处理的帧数
            
            try:
                # 优化pyav解码参数，启用多线程+CUDA加速
                container = av.open(
                    video_path,
                    options={
                        "hwaccel": "cuda",
                        "hwaccel_device": "cuda:0",
                        "hwaccel_output_format": "cuda",
                    }
                )

                stream = container.streams.video[0]
                stream.thread_type = 'AUTO'  # 核心修改：自动线程类型，提升解码效率
                
                # 解码当前视频的帧，跨视频累积到batch_frames
                all_frames_count = 0
                for packet in container.demux(stream):
                    for frame in packet.decode():
                        # 每4帧取1帧（保持原逻辑）
                        if all_frames_count % 10 != 0:
                            all_frames_count += 1
                            continue
                        all_frames_count += 1
                        
                        # 转换为RGB格式的numpy数组 (H, W, 3)
                        frame_np = frame.to_ndarray(format="rgb24")
                        
                        # 添加到全局批次（跨视频累积）
                        batch_frames.append(frame_np)
                        total_frames += 1
                        video_frames += 1
                        
                        # 达到批次大小则保存并清空
                        if len(batch_frames) >= BATCH_SIZE:
                            batch_file = f"{unique_prefix}_batch_{batch_idx:04d}.npy"
                            batch_path = os.path.join(temp_dir, batch_file)
                            # 启用压缩，allow_pickle=False提升速度
                            np.save(
                                batch_path, 
                                np.array(batch_frames)
                            )
                            print(f"✅ 保存批次{batch_idx}：{batch_path} | 帧数：{len(batch_frames)}")
                            
                            del batch_frames[:]  # 清空当前批次
                            # 每10个批次调用一次GC，降低开销
                            if batch_idx % 10 == 0:
                                gc.collect()
                            batch_idx += 1
                
                print(f"✅ 第{video_idx+1}个视频处理完成 | 本视频有效帧数：{video_frames} | 累计总帧数：{total_frames}")
                
            except Exception as e:
                print(f"❌ 处理第{video_idx+1}个视频{video_path}失败：{str(e)}")
                # 异常时释放当前视频的资源
                if container:
                    try:
                        container.close()
                    except:
                        pass
                # 保留已累积的batch_frames，继续处理下一个视频
                continue
            finally:
                # 确保当前视频的容器关闭
                if container:
                    try:
                        container.close()
                        print(f"🔒 已关闭视频{video_name}的容器（PID:{pid}）")
                    except Exception as e:
                        print(f"⚠️ 关闭视频{video_name}容器失败：{str(e)}")
                    container = None  # 重置容器变量
        
        # # 处理所有视频完成后，剩余的不足1000帧的数据（核心：恢复并确保执行）
        # if len(batch_frames) > 0:
        #     batch_file = f"{unique_prefix}_batch_{batch_idx:04d}.npy"
        #     batch_path = os.path.join(temp_dir, batch_file)
        #     np.save(batch_path, np.array(batch_frames))
        #     print(f"✅ 保存最后批次{batch_idx}：{batch_path} | 帧数：{len(batch_frames)}")
        #     del batch_frames[:]
        #     gc.collect()
        
        # 输出处理完成统计信息
        total_time = time.time() - start_time
        print(f"\n🎉 子进程(PID:{pid})所有视频处理完成！")
        print(f"   处理视频总数：{processed_videos}/{len(video_paths)} | 总耗时：{total_time:.2f}秒 | 总有效帧数：{total_frames}")
        print(f"   保存批次总数：{batch_idx + 1}个 | 临时目录：{temp_dir}")
        
    except Exception as e:
        print(f"❌ 子进程(PID:{pid})整体处理失败：{str(e)}")
        # 异常时强制释放批次内存
        if batch_frames:
            del batch_frames[:]
        gc.collect()
    finally:
        # 最终垃圾回收，释放所有可回收内存
        gc.collect()


def run_video_processor(video_path, temp_dir):
    """
    启动独立子进程处理视频（核心：子进程退出后操作系统会回收所有内存）
    :param video_path: 视频文件路径
    :param temp_dir: 帧数据保存目录
    """
    # 创建子进程（完全隔离内存空间）
    process = multiprocessing.Process(
        target=read_mp4_pyav_worker,
        args=(video_path, temp_dir)
    )
    
    # 启动并等待子进程完成
    print(f"🚀 启动视频处理子进程（PID:{process.pid}）：{video_path}")
    process.start()
    process.join()
    
    # 检查子进程退出状态
    if process.exitcode == 0:
        print(f"✅ 子进程(PID:{process.pid})正常退出，内存已完全释放")
    else:
        print(f"❌ 子进程(PID:{process.pid})异常退出，退出码：{process.exitcode}")


def has_quantile_stats(stats: dict[str, dict] | None, quantile_list_keys: list[str] | None = None) -> bool:
    """Check if dataset statistics already contain quantile information.

    Args:
        stats: Dataset statistics dictionary

    Returns:
        True if quantile statistics are present, False otherwise
    """
    if quantile_list_keys is None:
        quantile_list_keys = [f"q{int(q * 100):02d}" for q in DEFAULT_QUANTILES]

    if stats is None:
        return False

    for feature_stats in stats.values():
        if any(q_key in feature_stats for q_key in quantile_list_keys):
            return True

    return False


def process_single_episode(dataset: LeRobotDataset, episode_idx: int) -> dict:
    """Process a single episode and return its statistics.

    Args:
        dataset: The LeRobot dataset
        episode_idx: Index of the episode to process

    Returns:
        Dictionary containing episode statistics
    """
    print(f"Computing stats for episode {episode_idx}")

    start_idx = dataset.meta.episodes[episode_idx]["dataset_from_index"]
    end_idx = dataset.meta.episodes[episode_idx]["dataset_to_index"]
    
    #start_time = time.time()
    
    collected_data: dict[str, list] = {}
    for idx in range(start_idx, end_idx):
        
        item = dataset[idx]
        for key, value in item.items():
            if key not in dataset.features:
                continue

            if key not in collected_data:
                collected_data[key] = []
            collected_data[key].append(value)
            
    #print(len(collected_data["observation.images.cam_left_wrist"]))
    #print(collected_data["observation.images.cam_left_wrist"][0].shape)
             
    #end_time = time.time()
    #print(f"episode {episode_idx} stage 1 process time {end_time-start_time}")

    ep_stats = {}
    for key, data_list in collected_data.items():
        
        
        if dataset.features[key]["dtype"] == "string":
            continue

        data = torch.stack(data_list).cpu().numpy()
        if dataset.features[key]["dtype"] in ["image", "video"]:
            if data.dtype == np.uint8:
                data = data.astype(np.float32) / 255.0

            axes_to_reduce = (0, 2, 3)
            keepdims = True
        else:
            axes_to_reduce = 0
            keepdims = data.ndim == 1
        
        start_time = time.time()
        
        ep_stats[key] = get_feature_stats(
            data, axis=axes_to_reduce, keepdims=keepdims, quantile_list=DEFAULT_QUANTILES
        )
        
        #end_time = time.time()

        #print(f"episode {episode_idx}:{key} process time",end_time-start_time)

        if dataset.features[key]["dtype"] in ["image", "video"]:
            ep_stats[key] = {
                k: v if k == "count" else np.squeeze(v, axis=0) for k, v in ep_stats[key].items()
            }
    # if episode_idx == 0:  
    #     print(ep_stats)    

    return ep_stats

def process_column_queue(col_idx, frames, result_queue):
    
    axes_to_reduce = (0, 2, 3)
    keepdims = True
    
    try:
        result = {}
        result["stat"] = get_feature_stats(
            np.expand_dims(frames[:, col_idx, :, :], axis=1),
            axis=axes_to_reduce,
            keepdims=keepdims,
            quantile_list=DEFAULT_QUANTILES
        )
        result = {
            k: v if k == "count" else np.squeeze(v, axis=0)
            for k, v in result["stat"].items()
        }
        result_queue.put((col_idx, result))  # 把结果放入队列
        print(f"列 {col_idx} 处理完成，已放入队列")
    except Exception as e:
        result_queue.put((col_idx, None))
        print(f"列 {col_idx} 处理出错：{e}")

def merge_results(col_results):
    """
    合并三个列的统计结果，按键拼接数组
    :param col_results: 格式为 [(0, res0), (1, res1), (2, res2)] 的列表
    :return: 合并后的字典（匹配目标格式）
    """
    # 按列索引排序（确保0、1、2顺序）
    sorted_results = sorted(col_results, key=lambda x: x[0])
    res_list = [res for _, res in sorted_results if res is not None]
    
    if len(res_list) != 3:
        raise ValueError("必须获取3个有效列的结果才能合并")
    
    merged = {}
    all_keys = res_list[0].keys()
    
    for key in all_keys:
        if key == "count":
            merged[key] = res_list[0][key]  # count值共用
        else:
            # 沿axis=0拼接三个列的数组
            arrays_to_merge = [res[key] for res in res_list]
            merged[key] = np.concatenate(arrays_to_merge, axis=0)
    
    return merged


def compute_quantile_stats_for_dataset(dataset: LeRobotDataset, root) -> dict[str, dict]:
    """Compute quantile statistics for all episodes in the dataset.

    Args:
        dataset: The LeRobot dataset to compute statistics for

    Returns:
        Dictionary containing aggregated statistics with quantiles

    Note:
        Video decoding operations are not thread-safe, so we process episodes sequentially
        when video keys are present. For datasets without videos, we use parallel processing
        with ThreadPoolExecutor for better performance.
    """
    print(f"Computing quantile statistics for dataset with {dataset.num_episodes} episodes")

    episode_stats_list = []
    #has_videos = len(dataset.meta.video_keys) > 0

    # if has_videos:
    #     print("Dataset contains video keys - using sequential processing for thread safety")
    #     for episode_idx in tqdm(range(dataset.num_episodes), desc="Processing episodes"):
    #         ep_stats = process_single_episode(dataset, episode_idx)
    #         episode_stats_list.append(ep_stats)
    
    # init_rss, init_vms = get_memory_usage()
    # print(f"初始内存 - 物理内存：{init_rss:.2f} MB | 虚拟内存：{init_vms:.2f} MB")
    
#     TEMP_DIR = "./video_frames_temp"
    
#     os.mkdir(TEMP_DIR)
    
#     s1 = time.time()
#     for video_key in os.listdir(os.path.join(root, "videos")):
        
#         #video_dict[video_key] = []
#         tmp_key_save_dir = os.path.join(TEMP_DIR, video_key)
#         os.mkdir(tmp_key_save_dir)
        
#         video_path = os.path.join(root, "videos", video_key, "chunk-000")
#         video_path_list = [os.path.join(video_path, video_file) for video_file in os.listdir(video_path)]
            
#         # 启动子进程处理（核心：子进程退出后内存100%释放）
#         run_video_processor(video_path_list, tmp_key_save_dir)
        
#         gc.collect()
        
#         if os.name == 'posix':
#             import ctypes
#             libc = ctypes.CDLL("libc.so.6")
#             libc.malloc_trim(0)
    
#     s2 = time.time()
#     print(f"decode time{s2-s1}")        
 
#     npy_stats_list = []
        
#     for video_key in os.listdir(TEMP_DIR):
        
#         video_key_path = os.path.join(TEMP_DIR, video_key)
        
#         for video_file in os.listdir(video_key_path):
#             npy_stats_list.append({})
        
#         break
    
#     s1 = time.time()
    
#     import multiprocessing as mp
    
#     for video_key in os.listdir(TEMP_DIR):
        
#         video_key_path = os.path.join(TEMP_DIR, video_key)
        
#         count = 0
#         for video_file in os.listdir(video_key_path):
            
#             frames = np.load(os.path.join(video_key_path, video_file))

#             frames = np.transpose(frames, (0, 3, 1, 2))  # 替代torch.permute
#             frames = frames.astype(np.float32, copy=False) / 255.0  # inplace转换，减少拷贝
            
#             # 创建队列用于传递结果
#             result_queue = mp.Queue()
#             processes = []
            
#             # 启动3个进程，每个进程把结果放入队列
#             for col_idx in [0,1,2]:
#                 p = mp.Process(
#                     target=process_column_queue,
#                     args=(col_idx, frames, result_queue)
#                 )
#                 processes.append(p)
#                 p.start()
            
#             # 等待所有进程结束
#             for p in processes:
#                 p.join()
            
#             # ========== 从队列中取出所有结果 ==========
#             final_result = {}
#             while not result_queue.empty():
#                 col_idx, res = result_queue.get()
#                 final_result[col_idx] = res
            
#             col_results = list(final_result.items())

#             merged_result = merge_results(col_results)
            
#             npy_stats_list[count][video_key] = merged_result
#             count+=1

#     #         print(count, video_key)
#     # print(npy_stats_list)
#     s2 = time.time()
#     print(s2-s1)
    
#     shutil.rmtree(TEMP_DIR)
    
    max_workers = min(dataset.num_episodes, 32)
      
    spawn_context = multiprocessing.get_context("spawn")

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers, mp_context=spawn_context) as executor:
        ## use seperate dataset for thread safety
        future_to_episode = {
            executor.submit(process_single_episode, LeRobotDataset(root=root, with_video_key=False), episode_idx): episode_idx
            for episode_idx in range(dataset.num_episodes)
        }
        # future_to_episode = {
        #     executor.submit(process_single_episode, dataset, episode_idx): episode_idx
        #     for episode_idx in range(dataset.num_episodes)
        # }

        episode_results = {}
        with tqdm(total=dataset.num_episodes, desc="Processing episodes") as pbar:
            for future in concurrent.futures.as_completed(future_to_episode):
                episode_idx = future_to_episode[future]
                ep_stats = future.result()
                episode_results[episode_idx] = ep_stats
                pbar.update(1)

    for episode_idx in range(dataset.num_episodes):
        if episode_idx in episode_results:
            episode_stats_list.append(episode_results[episode_idx])

    if not episode_stats_list:
        raise ValueError("No episode data found for computing statistics")

    print(f"Aggregating statistics from {len(episode_stats_list)} episodes")
    #return (aggregate_stats(episode_stats_list) | aggregate_stats(npy_stats_list))
    return aggregate_stats(episode_stats_list)


def augment_dataset_with_quantile_stats(
    root: str | Path | None = None,
    overwrite: bool = False,
) -> None:
    """Augment a dataset with quantile statistics if they are missing.

    Args:
        repo_id: Repository ID of the dataset
        root: Local root directory for the dataset
        overwrite: Overwrite existing quantile statistics if they already exist
    """
    print(f"Loading dataset: {root}")
    dataset = LeRobotDataset(
        root=root,
    )

    if not overwrite and has_quantile_stats(dataset.meta.stats):
        print("Dataset already contains quantile statistics. No action needed.")
        return

    print("Dataset does not contain quantile statistics. Computing them now...")

    new_stats = compute_quantile_stats_for_dataset(dataset, root)

    print("Updating dataset metadata with new quantile statistics")
    dataset.meta.stats = new_stats

    write_stats(new_stats, dataset.meta.root)

    print("Successfully updated dataset with quantile statistics")



def main():
    
    import os
    
    dataset_source = "/data/share/1919650160032350208/foundation_model/datasets/lerobot_pick_and_place"

    for dataset_name in os.listdir(dataset_source):
        root = os.path.join(dataset_source, dataset_name)
        
        #try:
        
            
        root = Path(root) 

        augment_dataset_with_quantile_stats(
            root=root,
            overwrite=False,
        )
        # except:
        #     continue


if __name__ == "__main__":
    main()
