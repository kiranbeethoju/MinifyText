#!/usr/bin/env python3
"""
Label raw text with extractive compression labels using an LLM API.

Usage:
    # --- Local Ollama (free, no API key needed) ---
    python scripts/label_data.py \
        --dataset samsum \
        --output data/labeled/ \
        --provider ollama \
        --model qwen2.5:1.5b \
        --max_samples 500

    # --- Parallel Ollama (4x faster — recommended for >5K samples) ---
    python scripts/label_data.py \
        --dataset samsum xsum cnn_dailymail \
        --output data/labeled/ \
        --provider ollama \
        --model qwen2.5:1.5b \
        --workers 4 \
        --max_samples 10000

    # --- OpenAI (fastest at scale, ~$25 per 50K samples) ---
    python scripts/label_data.py \
        --dataset samsum xsum \
        --output data/labeled/ \
        --provider openai \
        --model gpt-4o-mini \
        --workers 20

    # --- Custom Ollama URL ---
    python scripts/label_data.py \
        --dataset samsum \
        --output data/labeled/ \
        --provider ollama \
        --model llama3.2 \
        --base_url http://localhost:11435/v1
"""

import argparse
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Label datasets for MinifyText training")
    p.add_argument("--dataset", nargs="+", required=True, help="Dataset name(s) from SUPPORTED_DATASETS")
    p.add_argument("--output", required=True, help="Output JSONL file or directory")
    p.add_argument(
        "--provider",
        choices=["ollama", "openai", "anthropic"],
        default="ollama",
        help="LLM provider. Use 'ollama' for local free inference (default).",
    )
    p.add_argument(
        "--model",
        default="qwen2.5:1.5b",
        help="Model name. For Ollama: any pulled model (e.g. qwen2.5:1.5b, llama3.2). "
             "For OpenAI: gpt-4o-mini, gpt-4o, etc.",
    )
    p.add_argument(
        "--base_url",
        default=None,
        help="Custom API base URL. Ollama default: http://localhost:11434/v1. "
             "Override if Ollama runs on a different port.",
    )
    p.add_argument("--api_key", default=None, help="API key for OpenAI/Anthropic (not needed for Ollama)")
    p.add_argument(
        "--thinking",
        action="store_true",
        default=False,
        help="Enable reasoning/thinking mode in the model (slower but sometimes higher quality). "
             "Off by default — not needed for word selection.",
    )
    p.add_argument("--max_samples", type=int, default=None, help="Max samples per dataset")
    p.add_argument("--min_length", type=int, default=50)
    p.add_argument("--max_length", type=int, default=2000)
    p.add_argument("--resume", action="store_true", help="Skip already-labeled samples (append mode)")
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Parallel labeling workers. "
            "Ollama on M3 Pro: use 4 (free 4x speedup). "
            "OpenAI/Anthropic API: use 10-20 (respects rate limits via retries). "
            "Default: 1 (sequential)."
        ),
    )
    return p.parse_args()


def count_existing(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def main():
    args = parse_args()

    from minifytext.data.labeler import LLMLabeler
    from minifytext.data.loader import load_dataset_for_labeling, SUPPORTED_DATASETS

    # Validate dataset names
    for ds in args.dataset:
        if ds not in SUPPORTED_DATASETS:
            logger.error(f"Unknown dataset: {ds!r}. Available: {list(SUPPORTED_DATASETS.keys())}")
            sys.exit(1)

    workers = max(1, args.workers)

    # Each worker needs its own LLMLabeler instance (not thread-safe to share one client).
    def make_labeler():
        return LLMLabeler(
            provider=args.provider,
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
            thinking=args.thinking,
        )

    if workers > 1:
        logger.info(f"Parallel mode: {workers} workers")
    else:
        logger.info("Sequential mode (use --workers N to parallelize)")

    for dataset_name in args.dataset:
        # Determine output path
        if os.path.isdir(args.output) or args.output.endswith("/"):
            os.makedirs(args.output, exist_ok=True)
            out_path = os.path.join(args.output, f"{dataset_name}.jsonl")
        else:
            out_path = args.output

        existing = count_existing(out_path) if args.resume else 0
        if existing > 0:
            logger.info(f"Resuming {dataset_name}: skipping first {existing} samples")

        logger.info(f"Labeling {dataset_name} → {out_path}")

        texts = list(
            load_dataset_for_labeling(
                dataset_name,
                max_samples=args.max_samples,
                min_length=args.min_length,
                max_length=args.max_length,
            )
        )

        texts_to_label = texts[existing:]
        total = len(texts_to_label)
        logger.info(f"Texts to label: {total}")

        mode = "a" if args.resume else "w"
        labeled_count = 0
        skipped_count = 0
        write_lock = threading.Lock()

        def label_one(idx_text):
            idx, text = idx_text
            labeler = make_labeler()
            return idx, labeler.label(text)

        with open(out_path, mode) as f:
            if workers == 1:
                # Sequential path — cleaner for small runs and debugging
                labeler = make_labeler()
                for i, text in enumerate(texts_to_label):
                    try:
                        result = labeler.label(text)
                        if result.keep_ratio < 0.15 or result.keep_ratio > 0.92:
                            skipped_count += 1
                            continue
                        record = {
                            "text": result.original_text,
                            "compressed": result.compressed_text,
                            "word_labels": result.word_labels,
                            "keep_ratio": round(result.keep_ratio, 3),
                            "domain": result.domain,
                            "dataset": dataset_name,
                        }
                        f.write(json.dumps(record) + "\n")
                        f.flush()
                        labeled_count += 1
                        if (i + 1) % 100 == 0:
                            logger.info(f"  {i+1}/{total} | labeled={labeled_count} skipped={skipped_count}")
                    except KeyboardInterrupt:
                        logger.info("Interrupted. Progress saved.")
                        break
                    except Exception as e:
                        logger.warning(f"  Sample {i} failed: {e}")
                        skipped_count += 1
            else:
                # Parallel path — each future gets its own labeler instance
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {
                        pool.submit(label_one, (i, text)): i
                        for i, text in enumerate(texts_to_label)
                    }
                    try:
                        for done in as_completed(futures):
                            idx = futures[done]
                            try:
                                _, result = done.result()
                                if result.keep_ratio < 0.15 or result.keep_ratio > 0.92:
                                    with write_lock:
                                        skipped_count += 1
                                    continue
                                record = {
                                    "text": result.original_text,
                                    "compressed": result.compressed_text,
                                    "word_labels": result.word_labels,
                                    "keep_ratio": round(result.keep_ratio, 3),
                                    "domain": result.domain,
                                    "dataset": dataset_name,
                                }
                                with write_lock:
                                    f.write(json.dumps(record) + "\n")
                                    f.flush()
                                    labeled_count += 1
                                    completed = labeled_count + skipped_count
                                    if completed % 100 == 0:
                                        logger.info(
                                            f"  {completed}/{total} | labeled={labeled_count} skipped={skipped_count}"
                                        )
                            except Exception as e:
                                logger.warning(f"  Sample {idx} failed: {e}")
                                with write_lock:
                                    skipped_count += 1
                    except KeyboardInterrupt:
                        logger.info("Interrupted. Progress saved.")
                        pool.shutdown(wait=False, cancel_futures=True)

        logger.info(f"Done {dataset_name}: {labeled_count} labeled, {skipped_count} skipped → {out_path}")


if __name__ == "__main__":
    main()
