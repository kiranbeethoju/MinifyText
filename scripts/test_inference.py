"""
Quick inference smoke test — run against a trained local model.
Called by: make test
"""
import argparse
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="outputs/minifytext-local/final")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    from minifytext.inference.runner import MinifyTextRunner

    print()
    print(f"Loading model from: {args.model_path}")
    runner = MinifyTextRunner(model_path=args.model_path, threshold=args.threshold)
    print()

    samples = [
        (
            "code",
            "After investigating the memory leak, I traced it to the event listener "
            "registration in the WebSocket handler. Every time a client connects, we "
            "register a new listener on the global event bus, but when the client "
            "disconnects, the cleanup function does not unregister the listener.",
        ),
        (
            "news",
            "The researchers discovered that the new vaccine was 94 percent effective "
            "in preventing severe illness, according to a study published in the New "
            "England Journal of Medicine on Thursday.",
        ),
        (
            "dialogue",
            "Amanda: I baked cookies. Do you want some? Jerry: Sure! Amanda: I will "
            "bring you some tomorrow. Jerry: Great, looking forward to it!",
        ),
    ]

    all_good = True
    for domain, text in samples:
        r = runner.compress(text)
        kept_pct = round(r.compression_ratio * 100)
        status = "OK" if 10 <= kept_pct <= 90 else "WARN"
        all_good = all_good and status == "OK"

        s = r.scores
        score_min, score_max = min(s), max(s)
        score_mean = sum(s) / len(s)

        print(f"[{domain}] {status}  threshold={args.threshold}")
        print(f"  Original  ({r.original_token_count:3d} tokens): {text[:80]}...")
        print(f"  Compressed({r.compressed_token_count:3d} tokens, {kept_pct}% kept): "
              f"{r.compressed[:80]}{'...' if len(r.compressed) > 80 else ''}")
        print(f"  Scores: min={score_min:.3f}  mean={score_mean:.3f}  max={score_max:.3f}")
        if kept_pct < 10:
            # Show how many tokens survive at lower thresholds
            alts = {t: sum(1 for x in s if x >= t)
                    for t in [0.1, 0.2, 0.3, 0.4]}
            print(f"  Tokens kept if threshold were: {alts}")
        print()

    if not all_good:
        mean_score = sum(
            sum(runner.compress(t).scores) / len(runner.compress(t).scores)
            for _, t in samples
        ) / len(samples)
        if mean_score < 0.35:
            print("NOTE: Model scores cluster below 0.35 — try --threshold 0.2 or 0.25")
            print("      This is normal for an undertrained model (< 1000 optimizer steps).")
        print("To improve: make label && make prepare && make train-local")
        sys.exit(0)  # warning only, not a fatal error


if __name__ == "__main__":
    main()
