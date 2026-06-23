"""
Custom losses for soft-label token compression training.

kompress-base used standard cross-entropy on binary labels.
We use soft BCE on float labels [0.0, 1.0] with optional label smoothing,
which gives the model gradient signal even on borderline tokens.
"""

import torch
import torch.nn.functional as F


def soft_bce_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    smoothing: float = 0.05,
) -> torch.Tensor:
    """
    Binary cross-entropy loss supporting soft labels in [0, 1].

    Args:
        scores:    Float tensor [B, T] of predicted scores from Sigmoid.
        labels:    Float tensor [B, T] of soft labels in [0.0, 1.0].
        mask:      Bool tensor [B, T] — True for real tokens, False for padding.
        smoothing: Label smoothing. 0.05 means 1.0 → 0.95, 0.0 → 0.05.

    Returns:
        Scalar loss value (mean over unmasked positions).
    """
    if smoothing > 0.0:
        labels = labels * (1 - smoothing) + 0.5 * smoothing

    # Clamp scores away from 0/1 to avoid log(0)
    scores = scores.clamp(1e-6, 1 - 1e-6)

    loss = -(labels * torch.log(scores) + (1 - labels) * torch.log(1 - scores))

    # Only count unmasked tokens
    loss = loss * mask.float()
    return loss.sum() / mask.float().sum().clamp(min=1.0)


def entity_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    Cross-entropy loss for entity/code classification head.

    Args:
        logits: Float tensor [B, T, num_classes].
        labels: Long tensor [B, T] with class indices.
        mask:   Bool tensor [B, T].

    Returns:
        Scalar loss value.
    """
    B, T, C = logits.shape
    logits_flat = logits.view(B * T, C)
    labels_flat = labels.view(B * T)
    mask_flat = mask.view(B * T)

    loss = F.cross_entropy(logits_flat, labels_flat, reduction="none")
    loss = loss * mask_flat.float()
    return loss.sum() / mask_flat.float().sum().clamp(min=1.0)


def focal_bce_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    gamma: float = 2.0,
) -> torch.Tensor:
    """
    Focal variant of soft BCE. Focuses on hard examples (borderline tokens).
    Use this when training on a dataset with very unbalanced keep ratios.
    """
    scores = scores.clamp(1e-6, 1 - 1e-6)
    bce = -(labels * torch.log(scores) + (1 - labels) * torch.log(1 - scores))

    pt = torch.where(labels > 0.5, scores, 1 - scores)
    focal_weight = (1 - pt) ** gamma

    loss = focal_weight * bce * mask.float()
    return loss.sum() / mask.float().sum().clamp(min=1.0)
