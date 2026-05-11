"""
Training Pipeline for Multi-Hypothesis Noise Network

This script trains the noise_net component of MIRROFlowMatching to predict
multi-modal noise distributions from embeddings.

Usage:
    python train_noise.py --config config.yaml
"""

import os
import argparse
import logging
import yaml
import torch
from pathlib import Path

from transformers import AutoModel, AutoTokenizer

from models.noise_trainer import NoiseNetTrainer
from data_utils.lerobot_dataset import NoiseDataset
from models.mirro.modeling_mirro import MultiHypothesisNoiseNet

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_noise_dataset(config: dict) -> tuple:
    """
    Create train and validation datasets for noise training.

    Args:
        config: Configuration dict

    Returns:
        tuple: (train_dataset, val_dataset)
    """
    train_dataset = NoiseDataset(
        data_path=config['data']['train_path'],
        target_timestep=config['data'].get('target_timestep', 4),
        embed_dim=config['data'].get('embed_dim', 2048),
        noise_dim=config['data'].get('noise_dim', 32),
        max_samples=config['data'].get('max_samples'),
        flatten_noise=config['data'].get('flatten_noise', False),
        return_denoised_action=config['data'].get('return_denoised_action', True),
    )

    val_dataset = None
    if 'val_path' in config['data'] and config['data']['val_path']:
        val_dataset = NoiseDataset(
            data_path=config['data']['val_path'],
            target_timestep=config['data'].get('target_timestep', 4),
            embed_dim=config['data'].get('embed_dim', 2048),
            noise_dim=config['data'].get('noise_dim', 32),
            max_samples=config['data'].get('max_samples'),
            flatten_noise=config['data'].get('flatten_noise', False),
            return_denoised_action=config['data'].get('return_denoised_action', True),
        )

    return train_dataset, val_dataset


def load_model(config: dict, device: str):
    """
    Load MIRROPolicy model and configure for noise training.

    Args:
        config: Configuration dict
        device: Device to load model to

    Returns:
        Configured model with frozen params except noise_net
    """
    logger.info("Loading model...")

    policy = AutoModel.from_pretrained(
        config['model']['path'],
        ignore_mismatched_sizes=True
    )

    if 'tokenizer_path' in config['model']:
        policy.language_tokenizer = AutoTokenizer.from_pretrained(
            config['model']['tokenizer_path']
        )

    embed_dim = config['data'].get('embed_dim', 2048)
    noise_dim = config['data'].get('noise_dim', 32)
    chunk_size = config['data'].get('chunk_size', 50)
    num_noise_modes = config['model'].get('num_noise_modes', 4)

    logger.info(f"Freezing all model parameters...")
    for p in policy.parameters():
        p.requires_grad = False

    logger.info(f"Replacing noise_net with input_dim={embed_dim}, output_dim={noise_dim}, chunk_size={chunk_size}...")
    policy.model.noise_net = MultiHypothesisNoiseNet(
        input_dim=embed_dim,
        output_dim=noise_dim,
        num_modes=num_noise_modes,
        hidden_dim=2048,
        chunk_size=chunk_size,
    )

    logger.info("Unfreezing noise_net parameters...")
    for p in policy.model.noise_net.parameters():
        p.requires_grad = True

    policy.eval()
    policy.model.noise_net.train()

    total_params = sum(p.numel() for p in policy.parameters())
    trainable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    noise_net_params = sum(p.numel() for p in policy.model.noise_net.parameters())

    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    logger.info(f"Noise net parameters: {noise_net_params:,}")

    policy.to(device)

    return policy


def main():
    parser = argparse.ArgumentParser(description="Train Multi-Hypothesis Noise Network")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config file (if not provided, use command line args)"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )

    parser.add_argument("--model_path", type=str, required=True, help="Path to MIRRO model checkpoint")
    parser.add_argument("--pretrain_vlm_path", type=str, default=None, help="Path to tokenizer")
    parser.add_argument("--noise_data_dir", type=str, required=True, help="Directory containing noise HDF5 files")
    parser.add_argument("--val_data_dir", type=str, default=None, help="Directory containing validation noise HDF5 files")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for checkpoints")
    parser.add_argument("--target_timestep", type=int, default=4, help="Target timestep to filter, e.g., 4")
    parser.add_argument("--embed_dim", type=int, default=2048, help="Embedding dimension")
    parser.add_argument("--noise_dim", type=int, default=32, help="Noise dimension per step")
    parser.add_argument("--chunk_size", type=int, default=50, help="Action chunk size")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--num_train_epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_cls", type=float, default=0.1, help="Classification loss weight")
    parser.add_argument("--save_steps", type=int, default=1, help="Save checkpoint every N epochs")
    parser.add_argument("--logging_steps", type=int, default=10, help="Log every N steps")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader num workers")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--max_samples", type=int, default=None, help="Max samples to load (for debugging)")
    parser.add_argument("--flatten_noise", action="store_true", help="Flatten noise to 1D")
    parser.add_argument("--return_denoised_action", action="store_true", help="Return denoised action")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")

    args = parser.parse_args()

    if args.config is not None:
        config = load_config(args.config)
    else:
        train_cfg = {
            "data": {
                "train_path": args.noise_data_dir,
                "val_path": args.val_data_dir,
                "target_timestep": args.target_timestep,
                "embed_dim": args.embed_dim,
                "noise_dim": args.noise_dim,
                "chunk_size": args.chunk_size,
                "max_samples": args.max_samples,
                "flatten_noise": args.flatten_noise,
                "return_denoised_action": args.return_denoised_action,
            },
            "model": {
                "path": args.model_path,
                "tokenizer_path": args.pretrain_vlm_path,
            },
            "training": {
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "num_epochs": args.num_train_epochs,
                "output_dir": args.output_dir,
                "log_interval": args.logging_steps,
                "save_interval": args.save_steps,
                "weight_cls": args.weight_cls,
                "num_workers": args.num_workers,
                "gradient_accumulation_steps": args.gradient_accumulation_steps,
            },
            "device": args.device,
        }
        config = train_cfg

    device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    logger.info("Creating datasets...")
    train_dataset, val_dataset = create_noise_dataset(config)

    logger.info(f"Train dataset size: {len(train_dataset)}")
    if val_dataset:
        logger.info(f"Validation dataset size: {len(val_dataset)}")

    logger.info("Loading model...")
    model = load_model(config, device)

    trainer = NoiseNetTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        batch_size=config['training']['batch_size'],
        learning_rate=config['training']['learning_rate'],
        num_epochs=config['training']['num_epochs'],
        output_dir=config['training']['output_dir'],
        log_interval=config['training'].get('log_interval', 10),
        save_interval=config['training']['save_interval'],
        device=device,
        weight_cls=config['training'].get('weight_cls', 0.1),
        num_workers=config['training'].get('num_workers', 4),
        gradient_accumulation_steps=config['training'].get('gradient_accumulation_steps', 1),
    )

    if args.resume:
        trainer.load_checkpoint(args.resume)

    logger.info("Starting training...")
    trainer.train()

    logger.info("Training complete!")


if __name__ == "__main__":
    main()