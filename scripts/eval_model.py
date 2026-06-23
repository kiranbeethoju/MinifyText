"""
Evaluate a trained MinifyText model on the eval split.
Reports ROUGE-L, BERTScore, and per-sample compression stats.
Called by: make eval
"""
import argparse
import json
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="outputs/minifytext-local/final")
    parser.add_argument("--eval_data", default="data/splits/eval.jsonl")
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Limit eval to N samples (faster for quick checks)",
    )
    parser.add_argument(
        "--no-bertscore",
        action="store_true",
        default=False,
        help="Skip BERTScore (saves ~400 MB model download). Use for quick local checks.",
    )
    args = parser.parse_args()

    from minifytext.inference.runner import MinifyTextRunner
    from minifytext.eval.metrics import evaluate_compression

    logger.info(f"Loading model: {args.model_path}")
    runner = MinifyTextRunner(model_path=args.model_path, threshold=args.threshold)

    logger.info(f"Loading eval data: {args.eval_data}")
    records = [json.loads(l) for l in open(args.eval_data)]
    if args.max_samples:
        records = records[: args.max_samples]
    originals = [r["text"] for r in records]

    logger.info(f"Running inference on {len(originals)} samples...")
    results = runner.compress_batch(originals)

    # Summary stats
    ratios = [r.compression_ratio for r in results]
    avg_ratio = sum(ratios) / len(ratios)
    avg_saved = sum(r.tokens_saved for r in results) / len(results)
    logger.info(f"Average compression ratio : {avg_ratio:.2%} kept")
    logger.info(f"Average tokens saved      : {avg_saved:.1f}")

    if getattr(args, "no_bertscore", False):
        logger.info("BERTScore skipped (--no-bertscore). Run without flag to compute it.")
        from minifytext.eval.metrics import compute_rouge_l, CompressionEvalResult
        compressed_texts = [r.compressed for r in results]
        rouge_l = compute_rouge_l(originals, compressed_texts)
        logger.info("=" * 50)
        logger.info(f"  Samples evaluated : {len(originals)}")
        logger.info(f"  Avg compression   : {avg_ratio:.1%} kept ({(1-avg_ratio)*100:.1f}% tokens saved)")
        logger.info(f"  ROUGE-L           : {rouge_l:.4f}")
        logger.info(f"  BERTScore F1      : skipped")
        logger.info("=" * 50)
    else:
        logger.info("Computing BERTScore (downloads ~400 MB deberta model on first run)...")
        evaluate_compression(originals, results)


if __name__ == "__main__":
    main()
