"""
PyTorch Dataset and DataCollator for training MinifyText.

Reads labeled JSONL files produced by scripts/label_data.py and converts
word-level float labels to token-level labels using the tokenizer.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from minifytext.data.labeler import expand_word_labels_to_tokens


class CompressionDataset(Dataset):
    """
    Loads labeled JSONL files.

    Each line in the JSONL must have:
        {
            "text": "original text...",
            "word_labels": [0.0, 1.0, 1.0, 0.0, ...],
            "domain": "nl" | "code" | "structured"
        }
    """

    def __init__(self, jsonl_paths: list[str | Path]):
        self.samples: list[dict] = []
        for path in jsonl_paths:
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            self.samples.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


class CompressionDataCollator:
    """
    Tokenizes texts and aligns word-level labels to token-level labels.

    Returned batch keys:
        input_ids        [B, T]
        attention_mask   [B, T]
        token_labels     [B, T]  — float [0, 1] soft labels
        entity_labels    [B, T]  — long, class index (0=generic, 1=entity, 2=code)
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 512,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        texts = [ex["text"] for ex in batch]
        word_labels_batch = [ex["word_labels"] for ex in batch]
        domains = [ex.get("domain", "nl") for ex in batch]

        encodings = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            return_offsets_mapping=False,
        )

        token_labels_list = []
        entity_labels_list = []

        for i, (enc_item, word_labels, domain) in enumerate(
            zip(self._iter_encodings(encodings, len(batch)), word_labels_batch, domains)
        ):
            word_ids = enc_item
            tl = expand_word_labels_to_tokens(word_labels, word_ids)

            # Pad/truncate token labels to match sequence length
            seq_len = encodings["input_ids"].shape[1]
            if len(tl) < seq_len:
                tl = tl + [0.0] * (seq_len - len(tl))
            else:
                tl = tl[:seq_len]

            token_labels_list.append(tl)

            # Entity labels: mark code tokens as class 2, rest as 0
            entity_labels_list.append(
                self._build_entity_labels(tl, domain, seq_len)
            )

        return {
            "input_ids": encodings["input_ids"],
            "attention_mask": encodings["attention_mask"],
            "token_labels": torch.tensor(token_labels_list, dtype=torch.float32),
            "entity_labels": torch.tensor(entity_labels_list, dtype=torch.long),
        }

    def _iter_encodings(self, encodings, batch_size: int):
        """Yield per-sample word_ids lists."""
        for i in range(batch_size):
            try:
                yield encodings.word_ids(batch_index=i)
            except Exception:
                # Fallback: treat each token as its own word
                seq_len = encodings["input_ids"].shape[1]
                yield list(range(seq_len))

    def _build_entity_labels(
        self, token_labels: list[float], domain: str, seq_len: int
    ) -> list[int]:
        """
        Simple heuristic entity labels.
        For code domain, tokens with label=1 are marked as class 2 (code/identifier).
        Entity class detection is improved during full training with NER tagging.
        """
        if domain == "code":
            return [2 if tl > 0.5 else 0 for tl in token_labels[:seq_len]]
        return [0] * seq_len
