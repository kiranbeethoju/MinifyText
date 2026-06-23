#!/usr/bin/env python3
"""
Main training script for MinifyText.

Local (M3 Pro) — prototype run on 500 steps:
    python scripts/train.py --config configs/train_local.yaml

Cloud GPU (A100 / H100) — full training run:
    python scripts/train.py --config configs/train_gpu.yaml

Override any config value from CLI:
    python scripts/train.py --config configs/train_local.yaml --max_steps 200
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def load_yaml(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def parse_args():
    p = argparse.ArgumentParser(description="Train MinifyText")
    p.add_argument("--config", required=True, help="Path to YAML config file")
    # Allow any key=value override
    p.add_argument("--output_dir", default=None)
    p.add_argument("--data_paths", nargs="+", default=None)
    p.add_argument("--eval_data_paths", nargs="+", default=None)
    p.add_argument("--num_epochs", type=int, default=None)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--per_device_batch_size", type=int, default=None)
    p.add_argument("--learning_rate", type=float, default=None)
    p.add_argument("--max_length", type=int, default=None)
    p.add_argument("--backbone_model", default=None)
    return p.parse_args()


def main():
    args = parse_args()

    from minifytext.model.config import MinifyTextConfig
    from minifytext.model.architecture import MinifyTextModel
    from minifytext.training.trainer import MinifyTextTrainer, TrainingConfig
    from minifytext.utils.device import get_device, device_info
    from transformers import AutoTokenizer

    # Load YAML config
    cfg_dict = load_yaml(args.config)

    # Apply CLI overrides
    for key in ["output_dir", "data_paths", "eval_data_paths", "num_epochs",
                "max_steps", "per_device_batch_size", "learning_rate", "max_length"]:
        val = getattr(args, key, None)
        if val is not None:
            cfg_dict[key] = val

    # Split model vs training config keys
    model_keys = {"backbone_model", "token_head_hidden", "span_cnn_hidden",
                  "span_kernel_sizes", "entity_head_classes", "span_weight",
                  "default_threshold", "max_length", "label_smoothing"}

    model_cfg_dict = {k: v for k, v in cfg_dict.items() if k in model_keys}
    train_cfg_dict = {k: v for k, v in cfg_dict.items() if k not in model_keys}

    if args.backbone_model:
        model_cfg_dict["backbone_model"] = args.backbone_model

    model_cfg = MinifyTextConfig(**model_cfg_dict)

    # max_length belongs to both model config (backbone position limit) and
    # training config (DataCollator truncation). Pass it to both.
    if "max_length" in model_cfg_dict:
        train_cfg_dict.setdefault("max_length", model_cfg_dict["max_length"])

    train_cfg = TrainingConfig(**train_cfg_dict)

    # Device setup
    device = get_device()
    info = device_info(device)
    logger.info("Device info:")
    for k, v in info.items():
        logger.info(f"  {k}: {v}")

    # Validate data paths exist
    if not train_cfg.data_paths:
        logger.error(
            "No data_paths set. Run scripts/label_data.py first to generate labeled data, "
            "then scripts/prepare_data.py to create train/eval splits."
        )
        sys.exit(1)

    for p in train_cfg.data_paths:
        if not os.path.exists(p):
            logger.error(f"Data file not found: {p}")
            sys.exit(1)

    # Load tokenizer and model
    logger.info(f"Loading backbone: {model_cfg.backbone_model}")
    tokenizer = AutoTokenizer.from_pretrained(model_cfg.backbone_model)

    model = MinifyTextModel(model_cfg, device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {param_count/1e6:.1f}M")

    # Train
    trainer = MinifyTextTrainer(model, tokenizer, train_cfg, device)
    trainer.train()

    logger.info("Training complete.")


if __name__ == "__main__":
    main()
