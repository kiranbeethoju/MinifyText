"""
Dataset loading and text extraction for labeling pipeline.

Each dataset entry is normalized to a plain string ready to be sent to the LLM labeler.
"""

from __future__ import annotations

import logging
from typing import Iterator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------

SUPPORTED_DATASETS: dict[str, dict] = {
    # --- Existing (same as kompress-base) ---
    "samsum": {
        "hf_name": "knkarthick/samsum",
        "split": "train",
        "text_fn": lambda ex: ex["dialogue"],
        "domain": "dialogue",
        "target_count": 14_000,
    },
    "xsum": {
        "hf_name": "EdinburghNLP/xsum",
        "split": "train",
        "text_fn": lambda ex: ex["document"],
        "domain": "news",
        "target_count": 47_000,
    },
    "cnn_dailymail": {
        "hf_name": "abisee/cnn_dailymail",
        "split": "train",
        "config": "3.0.0",
        "text_fn": lambda ex: ex["article"],
        "domain": "news",
        "target_count": 50_000,
    },
    "govreport": {
        "hf_name": "ccdv/govreport-summarization",
        "split": "train",
        "text_fn": lambda ex: ex["report"][:3000],  # truncate very long docs
        "domain": "government",
        "target_count": 25_000,
    },
    "arxiv": {
        "hf_name": "ccdv/arxiv-summarization",
        "split": "train",
        "text_fn": lambda ex: ex["article"][:3000],
        "domain": "academic",
        "target_count": 25_000,
    },
    "lmsys_chat": {
        "hf_name": "lmsys/lmsys-chat-1m",
        "split": "train",
        "text_fn": lambda ex: "\n".join(
            m["content"] for m in ex["conversation"] if m["role"] == "user"
        ),
        "domain": "llm_conversation",
        "target_count": 57_000,
    },
    # --- New datasets ---
    "ultrachat": {
        "hf_name": "HuggingFaceH4/ultrachat_200k",
        "split": "train_sft",
        "text_fn": lambda ex: ex["prompt"],
        "domain": "instruction",
        "target_count": 50_000,
    },
    "openassistant": {
        "hf_name": "OpenAssistant/oasst2",
        "split": "train",
        "text_fn": lambda ex: ex["text"],
        "domain": "dialogue",
        "target_count": 30_000,
    },
    "ms_marco": {
        "hf_name": "ms_marco",
        "split": "train",
        "config": "v1.1",
        "text_fn": lambda ex: " ".join(ex["passages"]["passage_text"][:3]),
        "domain": "rag_context",
        "target_count": 60_000,
    },
    "pubmed": {
        "hf_name": "pubmed_summarization",
        "split": "train",
        "text_fn": lambda ex: ex["article"][:3000],
        "domain": "biomedical",
        "target_count": 30_000,
    },
    "the_stack_python": {
        "hf_name": "bigcode/the-stack-smol",
        "split": "train",
        "config": "data/python",
        "text_fn": lambda ex: ex["content"][:2000],
        "domain": "code",
        "target_count": 40_000,
    },
    "the_stack_javascript": {
        "hf_name": "bigcode/the-stack-smol",
        "split": "train",
        "config": "data/javascript",
        "text_fn": lambda ex: ex["content"][:2000],
        "domain": "code",
        "target_count": 20_000,
    },
    "commitpack": {
        "hf_name": "bigcode/commitpackft",
        "split": "train",
        "config": "python",
        "text_fn": lambda ex: f"Commit: {ex['message']}\n\n{ex['old_contents'][:1500]}",
        "domain": "code",
        "target_count": 20_000,
    },
}


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_dataset_for_labeling(
    dataset_name: str,
    max_samples: int | None = None,
    min_length: int = 50,
    max_length: int = 3000,
) -> Iterator[str]:
    """
    Yields plain text strings from a registered dataset, ready for LLM labeling.

    Args:
        dataset_name: Key from SUPPORTED_DATASETS.
        max_samples: Cap on number of samples (uses dataset's target_count if None).
        min_length: Skip texts shorter than this (too short to meaningfully compress).
        max_length: Truncate/skip texts longer than this to control API costs.
    """
    from datasets import load_dataset

    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unknown dataset: {dataset_name!r}. "
            f"Available: {list(SUPPORTED_DATASETS.keys())}"
        )

    spec = SUPPORTED_DATASETS[dataset_name]
    limit = max_samples or spec["target_count"]

    logger.info(f"Loading {dataset_name} (up to {limit} samples)...")

    load_kwargs: dict = {"split": spec["split"], "streaming": True, "trust_remote_code": True}
    if "config" in spec:
        load_kwargs["name"] = spec["config"]

    ds = load_dataset(spec["hf_name"], **load_kwargs)

    text_fn = spec["text_fn"]
    count = 0

    for example in ds:
        if count >= limit:
            break
        try:
            text = text_fn(example)
        except (KeyError, TypeError, IndexError):
            continue

        if not text or not isinstance(text, str):
            continue
        text = text.strip()
        if len(text) < min_length:
            continue
        if len(text) > max_length:
            text = text[:max_length]

        yield text
        count += 1

    logger.info(f"Loaded {count} samples from {dataset_name}.")
