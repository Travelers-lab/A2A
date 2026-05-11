import torch
from data_utils.lerobot_dataset import LeRobotDatasetMetadata, LeRobotDataset, MultiLeRobotDataset, NoiseDataset
from data_utils.transforms import ImageTransforms

IMAGENET_STATS = {
    "mean": [[[0.485]], [[0.456]], [[0.406]]],  # (c,1,1)
    "std": [[[0.229]], [[0.224]], [[0.225]]],  # (c,1,1)
}

OBS_STR = "observation"
OBS_PREFIX = OBS_STR + "."
ACTION = "action"
REWARD = "next.reward"

def resolve_delta_timestamps(
    cfg, ds_meta: LeRobotDatasetMetadata
) -> dict[str, list] | None:
    """Resolves delta_timestamps by reading from the 'delta_indices' properties of the PreTrainedConfig.

    Args:
        cfg (PreTrainedConfig): The PreTrainedConfig to read delta_indices from.
        ds_meta (LeRobotDatasetMetadata): The dataset from which features and fps are used to build
            delta_timestamps against.

    Returns:
        dict[str, list] | None: A dictionary of delta_timestamps, e.g.:
            {
                "observation.state": [-0.04, -0.02, 0]
                "observation.action": [-0.02, 0, 0.02]
            }
            returns `None` if the resulting dict is empty.
    """
    # action_delta_indices = None
    # if cfg["type"] == "pi0" or cfg["type"] == "act":
    
    action_delta_indices = list(range(cfg["chunk_size"]))
    
    delta_timestamps = {}
    for key in ds_meta.features:
    #     if key == REWARD and cfg["reward_delta_indices"] is not None:
    #         delta_timestamps[key] = [i / ds_meta.fps for i in cfg["reward_delta_indices"]]
         if key == ACTION and action_delta_indices is not None:
             delta_timestamps[key] = [i / ds_meta.fps for i in action_delta_indices]
        # if key.startswith(OBS_PREFIX) and cfg["observation_delta_indices"] is not None:
        #     delta_timestamps[key] = [i / ds_meta.fps for i in cfg["observation_delta_indices"]]

    if len(delta_timestamps) == 0:
        delta_timestamps = None

    return delta_timestamps

def make_dataset(cfg) -> LeRobotDataset | MultiLeRobotDataset | NoiseDataset:
    """Handles the logic of setting up delta timestamps and image transforms before creating a dataset.

    Args:
        cfg (TrainPipelineConfig): A TrainPipelineConfig config which contains a DatasetConfig and a PreTrainedConfig.

    Raises:
        NotImplementedError: The MultiLeRobotDataset is currently deactivated.

    Returns:
        LeRobotDataset | MultiLeRobotDataset | NoiseDataset
    """
    if cfg.get("dataset", {}).get("dataset_type") == "noise":
        return make_noise_dataset(cfg)

    if not isinstance(cfg["dataset"]["root"], list):

        ds_meta = LeRobotDatasetMetadata(root=cfg["dataset"]["root"])
        delta_timestamps = resolve_delta_timestamps(cfg["policy"], ds_meta)

        dataset = LeRobotDataset(
            root=cfg["dataset"]["root"],
            episodes=cfg["dataset"]["episodes"],
            delta_timestamps=delta_timestamps,
            image_transforms=None,
            revision=None,
            video_backend=cfg["dataset"]["video_backend"],
        )
    else:

        delta_timestamps = {}
        for i in range(len(cfg["dataset"]["root"])):

            ds_meta = LeRobotDatasetMetadata(root=cfg["dataset"]["root"][i])
            delta_timestamps[cfg["dataset"]["root"][i]] = resolve_delta_timestamps(cfg["policy"], ds_meta)

        dataset = MultiLeRobotDataset(
                                      root=cfg["dataset"]["root"],
                                      episodes=cfg["dataset"]["episodes"],
                                      delta_timestamps=delta_timestamps,
                                      image_transforms=None,
                                      video_backend=cfg["dataset"]["video_backend"],
                                      training_stage=cfg["dataset"]["training_stage"]
                                      )

    return dataset


def make_noise_dataset(cfg) -> NoiseDataset:
    """Create a NoiseDataset for training the multi-hypothesis noise network.

    Args:
        cfg: Configuration dict with dataset_type="noise" and noise_data settings

    Returns:
        NoiseDataset
    """
    noise_cfg = cfg.get("noise_data", {})

    data_path = noise_cfg.get("data_path") or noise_cfg.get("data_dir")
    target_timestep = noise_cfg.get("target_timestep", 4)
    embed_dim = noise_cfg.get("embed_dim", 1024)
    noise_dim = noise_cfg.get("noise_dim", 14)
    split = noise_cfg.get("split")
    max_samples = noise_cfg.get("max_samples")
    flatten_noise = noise_cfg.get("flatten_noise", False)
    return_denoised_action = noise_cfg.get("return_denoised_action", False)

    return NoiseDataset(
        data_path=data_path,
        target_timestep=target_timestep,
        embed_dim=embed_dim,
        noise_dim=noise_dim,
        split=split,
        max_samples=max_samples,
        flatten_noise=flatten_noise,
        return_denoised_action=return_denoised_action,
    )