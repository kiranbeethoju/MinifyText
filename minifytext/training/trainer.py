"""
Training loop for MinifyText.

Fully device-agnostic: works on MPS (M3 Pro), CUDA (A100/H100), and CPU.
MPS-specific quirks are handled automatically via device utils.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from minifytext.model.architecture import MinifyTextModel
from minifytext.utils.device import get_dataloader_workers

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    # Paths
    output_dir: str = "outputs/minifytext"
    data_paths: list[str] = field(default_factory=list)

    # Training duration
    num_epochs: int = 5
    max_steps: int | None = None       # Overrides num_epochs if set (useful for local testing)

    # Batch settings
    per_device_batch_size: int = 4
    gradient_accumulation_steps: int = 8   # effective batch = 4 * 8 = 32

    # Optimizer
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # LR schedule
    warmup_steps: int = 200
    min_lr_ratio: float = 0.1

    # Precision: "bf16" | "fp32"
    # bf16 works on both M3 Pro (MPS) and A100/H100 (CUDA)
    precision: str = "bf16"

    # Sequence length (reduce for local testing)
    max_length: int = 512

    # Save and log every N steps
    save_steps: int = 500
    log_steps: int = 50

    # Validation
    eval_steps: int = 500
    eval_data_paths: list[str] = field(default_factory=list)

    # Curriculum learning: if True, sorts batches from shorter to longer sequences
    curriculum: bool = True

    # Gradient checkpointing: recomputes activations during backward pass
    # instead of storing them. Saves ~40% memory at ~20% speed cost.
    # Essential on MPS (Apple Silicon) where unified memory is shared with OS.
    gradient_checkpointing: bool = False


class MinifyTextTrainer:
    def __init__(
        self,
        model: MinifyTextModel,
        tokenizer,
        cfg: TrainingConfig,
        device: torch.device,
    ):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.device = device

        self.use_bf16 = cfg.precision == "bf16" and device.type in ("cuda", "mps")
        self.autocast_ctx = (
            torch.autocast(device_type=device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type=device.type, enabled=False)
        )

        if cfg.gradient_checkpointing:
            self.model.encoder.gradient_checkpointing_enable()
            logger.info("Gradient checkpointing enabled (~40% memory saving, ~20% slower)")

        os.makedirs(cfg.output_dir, exist_ok=True)

    def _build_dataloader(self, paths: list[str], shuffle: bool = True) -> DataLoader:
        from minifytext.data.collator import CompressionDataset, CompressionDataCollator

        dataset = CompressionDataset(paths)

        if self.cfg.curriculum and shuffle:
            # Sort by text length ascending (curriculum: easy short texts first)
            dataset.samples.sort(key=lambda x: len(x["text"].split()))

        collator = CompressionDataCollator(self.tokenizer, max_length=self.cfg.max_length)

        return DataLoader(
            dataset,
            batch_size=self.cfg.per_device_batch_size,
            shuffle=shuffle and not self.cfg.curriculum,
            collate_fn=collator,
            num_workers=get_dataloader_workers(self.device),
            pin_memory=(self.device.type == "cuda"),
        )

    def _build_optimizer_and_scheduler(self, total_steps: int):
        # Weight decay skips bias and LayerNorm params
        decay_params = [
            p for n, p in self.model.named_parameters()
            if p.requires_grad and not any(nd in n for nd in ["bias", "LayerNorm", "layer_norm"])
        ]
        no_decay_params = [
            p for n, p in self.model.named_parameters()
            if p.requires_grad and any(nd in n for nd in ["bias", "LayerNorm", "layer_norm"])
        ]

        optimizer = AdamW(
            [
                {"params": decay_params, "weight_decay": self.cfg.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=self.cfg.learning_rate,
        )

        warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=self.cfg.warmup_steps)
        cosine = CosineAnnealingLR(
            optimizer,
            T_max=max(total_steps - self.cfg.warmup_steps, 1),
            eta_min=self.cfg.learning_rate * self.cfg.min_lr_ratio,
        )
        scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[self.cfg.warmup_steps])

        return optimizer, scheduler

    def train(self) -> None:
        train_loader = self._build_dataloader(self.cfg.data_paths, shuffle=True)
        eval_loader = (
            self._build_dataloader(self.cfg.eval_data_paths, shuffle=False)
            if self.cfg.eval_data_paths
            else None
        )

        steps_per_epoch = len(train_loader) // self.cfg.gradient_accumulation_steps
        total_steps = (
            self.cfg.max_steps
            if self.cfg.max_steps
            else steps_per_epoch * self.cfg.num_epochs
        )

        optimizer, scheduler = self._build_optimizer_and_scheduler(total_steps)

        logger.info(f"Device: {self.device}")
        logger.info(f"Precision: {'BF16' if self.use_bf16 else 'FP32'}")
        logger.info(f"Total steps: {total_steps}")
        logger.info(f"Effective batch size: {self.cfg.per_device_batch_size * self.cfg.gradient_accumulation_steps}")

        global_step = 0
        accum_loss = 0.0
        accum_loss_steps = 0   # counts micro-steps for correct loss averaging
        self.model.train()

        for epoch in range(self.cfg.num_epochs):
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.cfg.num_epochs}")
            optimizer.zero_grad()

            for micro_step, batch in enumerate(pbar):
                batch = {k: v.to(self.device) for k, v in batch.items()}

                with self.autocast_ctx:
                    out = self.model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        token_labels=batch["token_labels"],
                        entity_labels=batch["entity_labels"],
                    )
                    loss = out["loss"] / self.cfg.gradient_accumulation_steps

                loss.backward()
                # Accumulate un-scaled loss for logging
                accum_loss += loss.item() * self.cfg.gradient_accumulation_steps
                accum_loss_steps += 1

                # Release MPS memory fragments after each backward.
                # Without this, fragmented allocations accumulate and trigger OOM
                # even when total used memory is well within limits.
                if self.device.type == "mps":
                    try:
                        torch.mps.empty_cache()
                    except AttributeError:
                        pass  # older PyTorch versions

                if (micro_step + 1) % self.cfg.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    if global_step % self.cfg.log_steps == 0:
                        lr = scheduler.get_last_lr()[0]
                        avg_loss = accum_loss / max(accum_loss_steps, 1)
                        pbar.set_postfix({"loss": f"{avg_loss:.4f}", "lr": f"{lr:.2e}", "step": global_step})
                        accum_loss = 0.0
                        accum_loss_steps = 0

                    if eval_loader and global_step % self.cfg.eval_steps == 0:
                        eval_loss = self._evaluate(eval_loader)
                        logger.info(f"Step {global_step} | eval_loss={eval_loss:.4f}")
                        self.model.train()

                    if global_step % self.cfg.save_steps == 0:
                        ckpt_path = os.path.join(self.cfg.output_dir, f"checkpoint-{global_step}")
                        self.model.save_pretrained(ckpt_path, tokenizer=self.tokenizer)
                        logger.info(f"Saved checkpoint to {ckpt_path}")

                    if self.cfg.max_steps and global_step >= self.cfg.max_steps:
                        break

            if self.cfg.max_steps and global_step >= self.cfg.max_steps:
                break

        final_path = os.path.join(self.cfg.output_dir, "final")
        self.model.save_pretrained(final_path, tokenizer=self.tokenizer)
        logger.info(f"Training complete. Model saved to {final_path}")

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader) -> float:
        self.model.eval()
        total_loss, count = 0.0, 0
        for batch in loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with self.autocast_ctx:
                out = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    token_labels=batch["token_labels"],
                    entity_labels=batch["entity_labels"],
                )
            total_loss += out["loss"].item()
            count += 1
        return total_loss / max(count, 1)
