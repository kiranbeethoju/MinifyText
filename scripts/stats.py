#!/usr/bin/env python3
"""Print labeled data and training output statistics."""

import json
import os
import statistics
import sys

DATA_DIR = "data/labeled"
SPLITS_DIR = "data/splits"
OUTPUT_LOCAL = "outputs/minifytext-local/final"
OUTPUT_GPU = "outputs/minifytext-v1/final"

def fmt(n, total):
    return f"{n:>6}  ({n/total*100:.0f}%)" if total else f"{n:>6}"


def main():
    print()

    # ── Labeled files ──────────────────────────────────────────────────────────
    if os.path.exists(DATA_DIR):
        files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".jsonl"))
        if files:
            print("  Labeled data:")
            grand_total = 0
            for fname in files:
                path = os.path.join(DATA_DIR, fname)
                records = [json.loads(l) for l in open(path) if l.strip()]
                if not records:
                    continue
                ratios = [r.get("keep_ratio", 0.5) for r in records]
                grand_total += len(records)
                print(
                    f"    {fname:<32} {len(records):>5} samples  "
                    f"keep_avg={statistics.mean(ratios):.0%}  "
                    f"keep_range=[{min(ratios):.0%}–{max(ratios):.0%}]"
                )
            print(f"    {'TOTAL':<32} {grand_total:>5} samples")
        else:
            print("  No labeled data yet.  Run: make label")
    else:
        print("  No labeled data yet.  Run: make label")

    print()

    # ── Splits ────────────────────────────────────────────────────────────────
    if os.path.exists(SPLITS_DIR):
        for fname in ("train.jsonl", "eval.jsonl"):
            path = os.path.join(SPLITS_DIR, fname)
            if os.path.exists(path):
                n = sum(1 for l in open(path) if l.strip())
                print(f"  {fname:<20} {n} samples")
    else:
        print("  No splits yet.  Run: make prepare")

    print()

    # ── Saved models ──────────────────────────────────────────────────────────
    for label, path in [("Local model", OUTPUT_LOCAL), ("GPU model", OUTPUT_GPU)]:
        if os.path.exists(path):
            size = sum(
                os.path.getsize(os.path.join(dp, f))
                for dp, _, fns in os.walk(path)
                for f in fns
            )
            print(f"  {label:<20} {path}  ({size/1e6:.0f} MB)")
        else:
            print(f"  {label:<20} not trained yet")

    print()


if __name__ == "__main__":
    main()
