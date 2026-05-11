"""
Noise Net Trainer Module

This module learns a multi-hypothesis conditional initialization distribution over noisy action trajectories,
and selects the highest-confidence mode for flow initialization.

It trains only the noise_net component of MIRROFlowMatching while freezing all other model parameters.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
from tqdm import tqdm
import logging
import json
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class NoiseNetTrainer:
    """
    Trainer for Multi-Hypothesis Noise Network.

    Trains the noise_net to predict multi-modal noise distributions from embeddings,
    using a winner-takes-all loss strategy.
    """

    def __init__(
        self,
        model,
        train_dataset,
        eval_dataset=None,
        batch_size: int = 32,
        learning_rate: float = 1e-4,
        num_epochs: int = 10,
        output_dir: str = "./noise_net_output",
        log_interval: int = 10,
        save_interval: int = 1,
        device: str = "cuda",
        weight_cls: float = 0.1,
        num_workers: int = 4,
        gradient_accumulation_steps: int = 1,
    ):
        """
        Args:
            model: The MIRROPolicy model with noise_net
            train_dataset: Dataset with 'embeds' and 'noise' keys
            eval_dataset: Optional evaluation dataset
            batch_size: Training batch size
            learning_rate: Learning rate for optimizer
            num_epochs: Number of training epochs
            output_dir: Directory to save checkpoints
            log_interval: Steps between logging
            save_interval: Epochs between saving checkpoints
            device: Training device
            weight_cls: Weight for classification loss
            num_workers: Number of DataLoader workers
            gradient_accumulation_steps: Gradient accumulation steps
        """
        self.model = model
        self.noise_net = model.model.noise_net
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.output_dir = output_dir
        self.log_interval = log_interval
        self.save_interval = save_interval
        self.device = device
        self.weight_cls = weight_cls
        self.num_workers = num_workers
        self.gradient_accumulation_steps = gradient_accumulation_steps

        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tb_log_dir = os.path.join(output_dir, "logs", f"{timestamp}_noise_net")
        os.makedirs(tb_log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=tb_log_dir)
        logger.info(f"TensorBoard logs will be saved to: {tb_log_dir}")

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

        if eval_dataset is not None:
            self.eval_loader = DataLoader(
                eval_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
            )

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate)

        self.global_step = 0
        self.epoch = 0
        self.accumulation_step = 0

        self._print_param_info()

    def _print_param_info(self):
        """Print parameter statistics."""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        noise_net_params = sum(p.numel() for p in self.noise_net.parameters())

        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,}")
        logger.info(f"Noise net parameters: {noise_net_params:,}")

    def _compute_loss(self, embeds: torch.Tensor, noise_target: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Compute the multi-hypothesis noise loss over chunked action trajectories.

        Uses winner-takes-all strategy:
        - Find the best mode based on MSE to target
        - Use MSE loss on best mode + classification loss

        Args:
            embeds: Input embeddings [B, D]
            noise_target: Target noise [B, chunk_size, noise_dim]

        Returns:
            Dict with total_loss, loss_reg, loss_cls
        """
        output = self.noise_net(embeds)
        means = output["means"]    # [B, K, chunk_size, noise_dim] or [B, K, noise_dim]
        logvars = output["logvars"]
        logits = output["logits"]  # [B, K]

        if torch.isnan(embeds).any():
            logger.error("NaN detected in embeds!")
        if torch.isnan(means).any():
            logger.error(f"NaN detected in means! shape: {means.shape}")
        if torch.isnan(noise_target).any():
            logger.error("NaN detected in noise_target!")

        num_modes = means.shape[1]

        if means.dim() == 4:
            noise_target_unsq = noise_target.unsqueeze(1)
            mse_per_mode = torch.sum((means - noise_target_unsq) ** 2, dim=(-1, -2))
        else:
            noise_target_unsq = noise_target.unsqueeze(1)
            mse_per_mode = torch.sum((means - noise_target_unsq) ** 2, dim=-1)

        best_mode_gt = torch.argmin(mse_per_mode, dim=-1)  # [B]

        loss_reg = mse_per_mode.gather(1, best_mode_gt.unsqueeze(1)).mean()
        loss_cls = F.cross_entropy(logits, best_mode_gt)

        loss = loss_reg + self.weight_cls * loss_cls

        with torch.no_grad():
            probs = F.softmax(logits, dim=-1)
            mode_distribution = probs.argmax(dim=-1)
            mode_counts = F.one_hot(mode_distribution, num_modes).sum(dim=0).float()
            mode_distribution_normalized = mode_counts / mode_counts.sum()

            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean()

        return {
            "loss": loss,
            "loss_reg": loss_reg,
            "loss_cls": loss_cls,
            "entropy": entropy,
            "mode_distribution": mode_distribution_normalized,
            "_debug": {
                "means": means.detach().cpu(),
                "logvars": logvars.detach().cpu(),
                "logits": logits.detach().cpu(),
                "noise_target": noise_target.detach().cpu(),
                "num_modes": num_modes,
                "max_confidence": probs.max(dim=-1).values.mean(),
            },
        }

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Single training step with gradient accumulation support."""
        embeds = batch["embeds"].to(self.device)
        noise_target = batch["noise"].to(self.device)

        loss_dict = self._compute_loss(embeds, noise_target)
        self._last_debug = loss_dict.get("_debug")
        loss = loss_dict["loss"] / self.gradient_accumulation_steps

        loss.backward()

        self.accumulation_step += 1

        if self.accumulation_step % self.gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(self.noise_net.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.optimizer.zero_grad()

        result = {
            "loss": loss_dict["loss"].item(),
            "loss_reg": loss_dict["loss_reg"].item(),
            "loss_cls": loss_dict["loss_cls"].item(),
            "entropy": loss_dict["entropy"].item(),
        }

        mode_dist = loss_dict["mode_distribution"].cpu().numpy()
        for i, dist in enumerate(mode_dist):
            result[f"mode_{i}_pct"] = dist.item() * 100

        return result

    def evaluate(self) -> Dict[str, float]:
        """Evaluate on validation set."""
        self.model.eval()
        eval_results = {
            "loss": 0.0,
            "loss_reg": 0.0,
            "loss_cls": 0.0,
            "entropy": 0.0,
        }
        num_batches = 0

        with torch.no_grad():
            for batch in self.eval_loader:
                embeds = batch["embeds"].to(self.device)
                noise_target = batch["noise"].to(self.device)

                loss_dict = self._compute_loss(embeds, noise_target)

                eval_results["loss"] += loss_dict["loss"].item()
                eval_results["loss_reg"] += loss_dict["loss_reg"].item()
                eval_results["loss_cls"] += loss_dict["loss_cls"].item()
                eval_results["entropy"] += loss_dict["entropy"].item()
                num_batches += 1

        for key in eval_results:
            eval_results[key] /= num_batches

        return eval_results

    def train(self):
        """Main training loop."""
        self.model.to(self.device)
        writer = self.writer

        try:
            for epoch in range(self.num_epochs):
                self.epoch = epoch
                self.noise_net.train()

                epoch_loss = 0.0
                epoch_loss_reg = 0.0
                epoch_loss_cls = 0.0

                pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.num_epochs}")

                for batch_idx, batch in enumerate(pbar):
                    result = self.train_step(batch)

                    epoch_loss += result["loss"]
                    epoch_loss_reg += result["loss_reg"]
                    epoch_loss_cls += result["loss_cls"]

                    if self.global_step % self.log_interval == 0:
                        pbar.set_postfix({
                            "loss": f"{result['loss']:.4f}",
                            "reg": f"{result['loss_reg']:.4f}",
                            "cls": f"{result['loss_cls']:.4f}",
                        })

                        log_str = f"Step {self.global_step} | Loss: {result['loss']:.4f} | "
                        log_str += f"Reg: {result['loss_reg']:.4f} | Cls: {result['loss_cls']:.4f} | "
                        log_str += f"Entr: {result['entropy']:.4f}"

                        for i in range(len(result) - 4):
                            key = f"mode_{i}_pct"
                            if key in result:
                                log_str += f" | M{i}: {result[key]:.1f}%"

                        logger.info(log_str)

                        if torch.isnan(torch.tensor(result["loss"])):
                            logger.error("NaN detected in loss! Stopping training.")
                            return

                        if writer is not None:
                            writer.add_scalar("train/loss_total", result["loss"], self.global_step)
                            writer.add_scalar("train/loss_reg", result["loss_reg"], self.global_step)
                            writer.add_scalar("train/loss_cls", result["loss_cls"], self.global_step)
                            writer.add_scalar("train/logits_entropy", result["entropy"], self.global_step)
                            writer.add_scalar("train/lr", self.optimizer.param_groups[0]["lr"], self.global_step)

                            debug = self._last_debug
                            if debug is not None:
                                writer.add_scalar(
                                    "train/max_confidence",
                                    debug["max_confidence"],
                                    self.global_step,
                                )
                                num_modes = debug["num_modes"]
                                for k in range(num_modes):
                                    mode_key = f"mode_{k}_pct"
                                    mode_val = result.get(mode_key, 0.0) / 100.0
                                    writer.add_scalar(f"mode_ratio/mode_{k}", mode_val, self.global_step)

                                writer.add_histogram("dist/means", debug["means"], self.global_step)
                                writer.add_histogram("dist/logvars", debug["logvars"], self.global_step)
                                writer.add_histogram("dist/logits", debug["logits"], self.global_step)
                                writer.add_histogram("dist/noise_target", debug["noise_target"], self.global_step)

                            nan_val = 1.0 if torch.isnan(torch.tensor(result["loss"])) else 0.0
                            writer.add_scalar("debug/has_nan_loss", nan_val, self.global_step)

                    self.global_step += 1

                avg_loss = epoch_loss / len(self.train_loader)
                avg_loss_reg = epoch_loss_reg / len(self.train_loader)
                avg_loss_cls = epoch_loss_cls / len(self.train_loader)

                logger.info(f"Epoch {epoch+1} Summary: Loss={avg_loss:.4f}, Reg={avg_loss_reg:.4f}, Cls={avg_loss_cls:.4f}")

                if writer is not None:
                    writer.add_scalar("epoch/loss_total", avg_loss, self.epoch)
                    writer.add_scalar("epoch/loss_reg", avg_loss_reg, self.epoch)
                    writer.add_scalar("epoch/loss_cls", avg_loss_cls, self.epoch)

                if (epoch + 1) % self.save_interval == 0:
                    self.save_checkpoint(epoch + 1)
                    if writer is not None:
                        checkpoint_dir = os.path.join(self.output_dir, f"checkpoint-{epoch+1}")
                        writer.add_text(
                            "checkpoint/latest_checkpoint_dir",
                            checkpoint_dir,
                            self.global_step,
                        )

            if writer is not None:
                writer.add_text("checkpoint/latest_output_dir", self.output_dir, self.global_step)
            logger.info("Training completed!")
        finally:
            if writer is not None:
                writer.flush()
                writer.close()

    def save_checkpoint(self, epoch: int):
        """Save model checkpoint."""
        checkpoint_dir = os.path.join(self.output_dir, f"checkpoint-{epoch}")
        os.makedirs(checkpoint_dir, exist_ok=True)

        logger.info(f"Saving checkpoint to {checkpoint_dir}")

        self.model.save_pretrained(checkpoint_dir)

        state = {
            "epoch": epoch,
            "global_step": self.global_step,
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        torch.save(state, os.path.join(checkpoint_dir, "trainer_state.pt"))

        logger.info(f"Checkpoint saved successfully.")

    def load_checkpoint(self, checkpoint_path: str):
        """Load checkpoint."""
        logger.info(f"Loading checkpoint from {checkpoint_path}")
        self.model = self.model.from_pretrained(checkpoint_path)
        self.noise_net = self.model.model.noise_net

        state = torch.load(os.path.join(checkpoint_path, "trainer_state.pt"), map_location=self.device)
        self.epoch = state["epoch"]
        self.global_step = state["global_step"]
        self.optimizer.load_state_dict(state["optimizer_state_dict"])

        logger.info(f"Checkpoint loaded successfully.")