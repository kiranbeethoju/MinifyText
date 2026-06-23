from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig

from minifytext.model.config import MinifyTextConfig
from minifytext.utils.device import get_attn_implementation


class TokenHead(nn.Module):
    """Soft relevance scorer: outputs a float [0,1] per token."""

    def __init__(self, hidden_size: int, intermediate: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, intermediate),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(intermediate, 1),
            nn.Sigmoid(),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # hidden: [B, T, H] → scores: [B, T]
        return self.net(hidden).squeeze(-1)


class SpanHead(nn.Module):
    """1D CNN that boosts tokens inside important contiguous regions."""

    def __init__(self, hidden_size: int, cnn_hidden: int = 256, kernel_sizes: list[int] = None):
        super().__init__()
        if kernel_sizes is None:
            kernel_sizes = [5, 3]
        k1, k2 = kernel_sizes
        self.cnn = nn.Sequential(
            nn.Conv1d(hidden_size, cnn_hidden, kernel_size=k1, padding=k1 // 2),
            nn.GELU(),
            nn.Conv1d(cnn_hidden, 1, kernel_size=k2, padding=k2 // 2),
            nn.Sigmoid(),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # hidden: [B, T, H] → transpose for Conv1d → [B, H, T]
        x = hidden.transpose(1, 2)
        return self.cnn(x).squeeze(1)  # [B, T]


class EntityHead(nn.Module):
    """
    Classifies tokens as: generic | entity/number | code/identifier.
    Entity and code tokens receive a score boost so they are always preserved.
    """

    def __init__(self, hidden_size: int, num_classes: int = 3):
        super().__init__()
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # Returns class logits [B, T, num_classes]
        return self.classifier(hidden)


class MinifyTextModel(nn.Module):
    """
    Dual-head token compressor with an additional entity/structure head.

    Improvements over kompress-base:
      - Soft float scores instead of binary keep/discard
      - Intermediate dense layer in token head for richer representations
      - Entity/structure head preserves code identifiers and numbers
      - Configurable backbone for multilingual variants
    """

    def __init__(self, cfg: MinifyTextConfig, device: torch.device | None = None):
        super().__init__()
        self.cfg = cfg
        self.device = device or torch.device("cpu")

        attn_impl = get_attn_implementation(self.device)

        import os
        backbone = cfg.backbone_model
        local_config = os.path.isdir(backbone) and os.path.exists(os.path.join(backbone, "config.json"))

        encoder_cfg = AutoConfig.from_pretrained(backbone)
        if local_config:
            # Local directory has a saved backbone config — build the architecture
            # from config only (no weight download). Weights come from model.pt.
            self.encoder = AutoModel.from_config(
                encoder_cfg,
                attn_implementation=attn_impl,
            )
        else:
            self.encoder = AutoModel.from_pretrained(
                backbone,
                attn_implementation=attn_impl,
                ignore_mismatched_sizes=True,
            )
        hidden_size = encoder_cfg.hidden_size

        self.token_head = TokenHead(hidden_size, cfg.token_head_hidden)
        self.span_head = SpanHead(hidden_size, cfg.span_cnn_hidden, cfg.span_kernel_sizes)
        self.entity_head = EntityHead(hidden_size, cfg.entity_head_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_labels: torch.Tensor | None = None,
        entity_labels: torch.Tensor | None = None,
    ) -> dict:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state  # [B, T, H]

        token_scores = self.token_head(hidden)   # [B, T]
        span_scores = self.span_head(hidden)     # [B, T]
        entity_logits = self.entity_head(hidden) # [B, T, C]

        # Weighted combination of token and span scores
        w = self.cfg.span_weight
        combined = (1 - w) * token_scores + w * span_scores  # [B, T]

        # Boost scores for entity/code tokens so they are always kept
        entity_probs = torch.softmax(entity_logits, dim=-1)
        entity_boost = entity_probs[..., 1] + entity_probs[..., 2]  # entity + code classes
        combined = torch.clamp(combined + 0.3 * entity_boost, 0.0, 1.0)

        result = {
            "scores": combined,
            "token_scores": token_scores,
            "span_scores": span_scores,
            "entity_logits": entity_logits,
        }

        if token_labels is not None:
            result["loss"] = self._compute_loss(
                combined, token_scores, entity_logits,
                token_labels, entity_labels, attention_mask
            )

        return result

    def _compute_loss(
        self,
        combined: torch.Tensor,
        token_scores: torch.Tensor,
        entity_logits: torch.Tensor,
        token_labels: torch.Tensor,
        entity_labels: torch.Tensor | None,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        from minifytext.training.losses import soft_bce_loss, entity_loss

        mask = attention_mask.bool()

        # Primary: soft BCE on combined scores vs float labels [0.0, 1.0]
        primary_loss = soft_bce_loss(combined, token_labels, mask, self.cfg.label_smoothing)

        # Auxiliary: raw token head loss (helps token head not become lazy)
        aux_loss = soft_bce_loss(token_scores, token_labels, mask, self.cfg.label_smoothing)

        total = primary_loss + 0.3 * aux_loss

        if entity_labels is not None:
            ent_loss = entity_loss(entity_logits, entity_labels, mask)
            total = total + 0.2 * ent_loss

        return total

    def compress(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        threshold: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (kept_input_ids, scores) for inference."""
        thresh = threshold if threshold is not None else self.cfg.default_threshold
        with torch.no_grad():
            out = self.forward(input_ids, attention_mask)
        scores = out["scores"]
        keep_mask = scores >= thresh
        return keep_mask, scores

    @classmethod
    def from_pretrained(
        cls, path: str, cfg: MinifyTextConfig | None = None, device: torch.device | None = None
    ) -> "MinifyTextModel":
        import os
        import json

        if cfg is None and os.path.exists(os.path.join(path, "minifytext_config.json")):
            with open(os.path.join(path, "minifytext_config.json")) as f:
                cfg_dict = json.load(f)
            cfg = MinifyTextConfig(**cfg_dict)
        elif cfg is None:
            cfg = MinifyTextConfig()

        # If the local directory has a saved backbone config.json, point the
        # backbone_model at the local path so __init__ builds from config only
        # (no HuggingFace download needed).
        if os.path.exists(os.path.join(path, "config.json")):
            cfg = MinifyTextConfig(**{**cfg.__dict__, "backbone_model": path})

        model = cls(cfg, device)
        # Always load weights to CPU first — loading directly to MPS triggers
        # "Placeholder storage has not been allocated on MPS device!" in PyTorch.
        state = torch.load(os.path.join(path, "model.pt"), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        if device is not None:
            model = model.to(device)
        return model

    def save_pretrained(self, path: str, tokenizer=None) -> None:
        import os
        import json
        from dataclasses import asdict

        os.makedirs(path, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(path, "model.pt"))
        with open(os.path.join(path, "minifytext_config.json"), "w") as f:
            json.dump(asdict(self.cfg), f, indent=2)

        # Save backbone architecture config so future loads work fully offline
        # (no HuggingFace download required).
        self.encoder.config.save_pretrained(path)

        # Save tokenizer alongside model so the runner can load it
        # without needing the original backbone model name.
        if tokenizer is not None:
            tokenizer.save_pretrained(path)
