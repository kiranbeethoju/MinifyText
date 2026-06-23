"""
Inference runner for MinifyText.

3-line usage:
    from minifytext import MinifyTextRunner
    runner = MinifyTextRunner()
    result = runner.compress("Your long text here...")
    print(result.compressed)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoTokenizer

from minifytext.model.architecture import MinifyTextModel
from minifytext.model.config import MinifyTextConfig
from minifytext.utils.device import get_device, get_dtype, get_attn_implementation


@dataclass
class CompressionResult:
    compressed: str
    original_token_count: int
    compressed_token_count: int
    compression_ratio: float      # fraction of tokens kept (lower = more compressed)
    tokens_saved: int
    scores: list[float]           # per-token relevance scores


class MinifyTextRunner:
    """
    Load a trained MinifyText model and compress text.

    Args:
        model_path: Path to local saved model, or HuggingFace repo ID.
                    Defaults to the reference kompress-base model for testing
                    before your own model is trained.
        threshold:  Tokens with score >= threshold are kept.
                    Lower = more aggressive compression.
        device:     Defaults to best available (CUDA > MPS > CPU).
    """

    def __init__(
        self,
        model_path: str = "kompress-base",
        threshold: float = 0.5,
        device: torch.device | None = None,
    ):
        self.threshold = threshold
        self.device = device or get_device()
        self.dtype = get_dtype(self.device)

        self.tokenizer = self._load_tokenizer(model_path)
        self.model = self._load_model(model_path)
        self.model.eval()

    def _load_tokenizer(self, path: str):
        import os
        # Try the checkpoint directory first (tokenizer saved alongside model).
        # Fall back to loading from the backbone name stored in the model config.
        kwargs = {"clean_up_tokenization_spaces": False}
        try:
            return AutoTokenizer.from_pretrained(path, **kwargs)
        except Exception:
            pass

        # Fallback: read the backbone name from the saved config
        cfg_file = os.path.join(path, "minifytext_config.json")
        if os.path.exists(cfg_file):
            import json
            backbone = json.load(open(cfg_file)).get("backbone_model", "answerdotai/ModernBERT-base")
            return AutoTokenizer.from_pretrained(backbone, **kwargs)

        # Last resort: use the default backbone
        return AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base", **kwargs)

    def _load_model(self, path: str) -> MinifyTextModel:
        import os

        if os.path.exists(os.path.join(path, "model.pt")):
            return MinifyTextModel.from_pretrained(path, device=self.device).to(self.dtype)

        # Fallback: initialise from config for testing the architecture
        cfg = MinifyTextConfig(backbone_model=path)
        return MinifyTextModel(cfg, self.device).to(self.dtype)

    def _group_tokens_into_words(
        self, token_strs: list[str]
    ) -> list[tuple[int, int]]:
        """
        Return (start, end) index ranges grouping BPE subword tokens into words.

        BPE tokenizers (RoBERTa / ModernBERT) mark word starts with a 'Ġ' prefix
        (U+0120). Special tokens (<s>, </s>, <pad>) are each treated as their own
        single-token word.
        """
        groups: list[tuple[int, int]] = []
        i = 0
        while i < len(token_strs):
            tok = token_strs[i]
            # Special tokens are their own group
            if tok.startswith("<") or tok in ("[CLS]", "[SEP]", "[PAD]"):
                groups.append((i, i + 1))
                i += 1
                continue
            # Ġ-prefix marks the start of a new surface word
            if tok.startswith("Ġ") or i == 0:
                start = i
                i += 1
                # Consume all continuation pieces (no Ġ prefix)
                while i < len(token_strs) and not token_strs[i].startswith("Ġ") and \
                      not token_strs[i].startswith("<"):
                    i += 1
                groups.append((start, i))
            else:
                # Orphan continuation token — treat as its own group
                groups.append((i, i + 1))
                i += 1
        return groups

    @torch.no_grad()
    def compress(
        self,
        text: str,
        threshold: float | None = None,
    ) -> CompressionResult:
        """
        Compress a single text string.

        Operates at **word level**: all BPE subword tokens belonging to a word are
        scored together (average), and the whole word is either kept or dropped.
        This prevents the corruption that occurs when only a token suffix is kept
        (e.g. 'connection' from 're|connection' merging with the previous word).
        """
        thresh = threshold if threshold is not None else self.threshold

        encoding = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.model.cfg.max_length,
        )
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.autocast(device_type=self.device.type, dtype=self.dtype):
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)

        scores = out["scores"][0].float().cpu()  # [T]

        real_mask = attention_mask[0].bool().cpu()
        real_scores = scores[real_mask]
        real_ids = input_ids[0][real_mask].tolist()

        # Get string tokens for word-boundary detection
        token_strs = self.tokenizer.convert_ids_to_tokens(real_ids)
        word_groups = self._group_tokens_into_words(token_strs)

        # Score each word as the mean of its constituent token scores,
        # then keep the full word or drop it — no partial words ever kept.
        keep_token = [False] * len(real_ids)
        for start, end in word_groups:
            word_score = float(real_scores[start:end].mean())
            tok = token_strs[start]
            # Always keep special tokens (CLS / SEP)
            if tok.startswith("<") or tok in ("[CLS]", "[SEP]"):
                for k in range(start, end):
                    keep_token[k] = True
            elif word_score >= thresh:
                for k in range(start, end):
                    keep_token[k] = True

        import torch as _torch
        keep = _torch.tensor(keep_token, dtype=_torch.bool)
        kept_ids = _torch.tensor(real_ids)[keep]
        compressed = self.tokenizer.decode(kept_ids.tolist(), skip_special_tokens=True)
        compressed = compressed.strip()

        original_count = int(real_mask.sum().item())
        compressed_count = int(keep.sum().item())

        return CompressionResult(
            compressed=compressed,
            original_token_count=original_count,
            compressed_token_count=compressed_count,
            compression_ratio=round(compressed_count / max(original_count, 1), 3),
            tokens_saved=original_count - compressed_count,
            scores=real_scores.tolist(),
        )

    def compress_batch(
        self,
        texts: list[str],
        threshold: float | None = None,
    ) -> list[CompressionResult]:
        """Compress a list of texts. Processes individually for simplicity."""
        return [self.compress(t, threshold) for t in texts]
