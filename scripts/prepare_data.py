#!/usr/bin/env python3
"""
Inspect, validate, and split labeled JSONL data into train/eval sets.

Usage:
    python scripts/prepare_data.py \
        --input data/labeled/ \
        --output data/splits/ \
        --eval_ratio 0.05
"""

import argparse
import json
import logging
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def validate_record(record: dict) -> tuple[bool, str]:
    if "text" not in record or not record["text"].strip():
        return False, "missing text"
    if "word_labels" not in record or not record["word_labels"]:
        return False, "missing word_labels"
    if len(record["word_labels"]) != len(record["text"].split()):
        return False, f"label/word count mismatch ({len(record['word_labels'])} vs {len(record['text'].split())})"
    kr = record.get("keep_ratio", sum(record["word_labels"]) / len(record["word_labels"]))
    if kr < 0.15 or kr > 0.92:
        return False, f"suspicious keep_ratio {kr:.2f}"
    return True, "ok"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Directory with labeled JSONL files, or single file")
    p.add_argument("--output", default="data/splits", help="Output directory")
    p.add_argument("--eval_ratio", type=float, default=0.05, help="Fraction for eval split")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    os.makedirs(args.output, exist_ok=True)

    # Collect all JSONL files
    input_path = Path(args.input)
    if input_path.is_file():
        jsonl_files = [input_path]
    else:
        jsonl_files = sorted(input_path.glob("*.jsonl"))

    if not jsonl_files:
        logger.error(f"No JSONL files found in {args.input}")
        sys.exit(1)

    all_records = []
    domain_counts: dict[str, int] = defaultdict(int)
    dataset_counts: dict[str, int] = defaultdict(int)
    skipped = 0

    for f in jsonl_files:
        raw = load_jsonl(str(f))
        logger.info(f"  {f.name}: {len(raw)} records")
        for rec in raw:
            valid, reason = validate_record(rec)
            if not valid:
                skipped += 1
                continue
            all_records.append(rec)
            domain_counts[rec.get("domain", "unknown")] += 1
            dataset_counts[rec.get("dataset", f.stem)] += 1

    logger.info(f"\nTotal valid records: {len(all_records)} | Skipped: {skipped}")
    logger.info("\nDomain distribution:")
    for domain, count in sorted(domain_counts.items(), key=lambda x: -x[1]):
        pct = count / max(len(all_records), 1) * 100
        logger.info(f"  {domain:<20} {count:>6}  ({pct:.1f}%)")

    logger.info("\nDataset distribution:")
    for ds, count in sorted(dataset_counts.items(), key=lambda x: -x[1]):
        logger.info(f"  {ds:<30} {count:>6}")

    # Keep ratio stats
    ratios = [r.get("keep_ratio", 0.5) for r in all_records]
    logger.info(f"\nKeep ratio: min={min(ratios):.2f} avg={sum(ratios)/len(ratios):.2f} max={max(ratios):.2f}")

    # Shuffle and split
    random.shuffle(all_records)
    eval_n = max(1, int(len(all_records) * args.eval_ratio))
    eval_records = all_records[:eval_n]
    train_records = all_records[eval_n:]

    train_path = os.path.join(args.output, "train.jsonl")
    eval_path = os.path.join(args.output, "eval.jsonl")

    with open(train_path, "w") as f:
        for rec in train_records:
            f.write(json.dumps(rec) + "\n")

    with open(eval_path, "w") as f:
        for rec in eval_records:
            f.write(json.dumps(rec) + "\n")

    logger.info(f"\nSaved:")
    logger.info(f"  Train: {len(train_records)} samples → {train_path}")
    logger.info(f"  Eval:  {len(eval_records)} samples → {eval_path}")


if __name__ == "__main__":
    main()
