"""
MinifyText demo — compress real-world texts and print side-by-side results.

Usage:
    python3.11 examples/demo.py
    python3.11 examples/demo.py --threshold 0.25   # more aggressive
    python3.11 examples/demo.py --threshold 0.40   # more conservative
"""

import argparse
import sys
import os

# Allow running from the project root without installing
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SAMPLES = [
    {
        "domain": "📰 News Article",
        "text": (
            "Scientists at NASA have confirmed that the James Webb Space Telescope has captured "
            "the most detailed images of a distant galaxy cluster ever taken, revealing structures "
            "that formed just 600 million years after the Big Bang. The images show hundreds of "
            "individual galaxies with unprecedented clarity, allowing astronomers to study star "
            "formation in the early universe. The discovery is expected to fundamentally reshape "
            "our understanding of how galaxies formed and evolved over the past 13 billion years. "
            "Researchers from over 20 countries collaborated on the analysis, which was published "
            "in the journal Nature Astronomy on Wednesday."
        ),
    },
    {
        "domain": "💬 Dialogue / Chat",
        "text": (
            "Alice: Hey, did you manage to finish the quarterly report?\n"
            "Bob: Almost done. I still need the sales numbers from the APAC region.\n"
            "Alice: I sent those over yesterday morning. Check your email from 9:15 AM.\n"
            "Bob: Oh found it, thanks! One more thing — should I include the forecast for Q3?\n"
            "Alice: Yes please. Also add a note that the projections assume no further rate hikes.\n"
            "Bob: Got it. I will have the final version to you by 5 PM today.\n"
            "Alice: Perfect. Send it to the CFO as well when you're done."
        ),
    },
    {
        "domain": "💻 Code Documentation",
        "text": (
            "The WebSocketManager class handles all real-time communication between the server "
            "and connected clients. It maintains an internal registry of active connections, "
            "indexed by session ID, and provides thread-safe methods for broadcasting messages "
            "to individual users or all connected clients simultaneously. When a client connects, "
            "the on_connect handler registers the session and initialises a message queue. When "
            "a client disconnects unexpectedly, the on_disconnect handler performs cleanup by "
            "removing the session from the registry, flushing any pending messages to a "
            "persistent store, and notifying other clients in the same room. The class also "
            "implements exponential backoff for reconnection attempts and a heartbeat mechanism "
            "that sends a ping every 30 seconds to detect stale connections."
        ),
    },
    {
        "domain": "📄 Long Document / RAG Context",
        "text": (
            "The General Data Protection Regulation (GDPR) is a comprehensive data privacy law "
            "enacted by the European Union that came into force on May 25, 2018. It applies to "
            "all organisations that process personal data of individuals located in the EU, "
            "regardless of where the organisation itself is based. Under GDPR, personal data "
            "includes any information that can directly or indirectly identify a natural person, "
            "such as names, email addresses, IP addresses, and even cookie identifiers. "
            "Organisations must have a lawful basis for processing such data, which can include "
            "consent, contract performance, legal obligation, or legitimate interest. Data "
            "subjects have the right to access their data, correct inaccuracies, request deletion "
            "(the right to be forgotten), and object to automated decision-making. Violations of "
            "GDPR can result in fines of up to 4 percent of global annual turnover or 20 million "
            "euros, whichever is higher. As of 2024, the regulation has led to over 1.7 billion "
            "euros in fines across EU member states."
        ),
    },
    {
        "domain": "🔬 Academic / Research Abstract",
        "text": (
            "Large language models (LLMs) have demonstrated remarkable performance across a wide "
            "range of natural language understanding and generation tasks. However, their "
            "deployment in production systems is constrained by the quadratic scaling of "
            "attention mechanisms with respect to sequence length, leading to significant "
            "computational and memory costs when processing long contexts. In this paper, we "
            "propose MinifyText, a token-level compression model that reduces input sequence "
            "length by selectively retaining the most semantically relevant tokens while "
            "discarding redundant content. MinifyText employs a triple-head ModernBERT encoder "
            "trained on soft labels generated by an LLM in an extractive compression setting. "
            "Our model achieves up to 45 percent token reduction with less than 3 percent "
            "degradation in downstream task performance, as measured by ROUGE-L and BERTScore "
            "on standard summarisation and question-answering benchmarks."
        ),
    },
]


def print_separator(char="─", width=70):
    print(char * width)


def print_result(domain, original, result, threshold):
    kept_pct = round(result.compression_ratio * 100)
    saved = result.tokens_saved

    print_separator()
    print(f"  {domain}")
    print_separator()
    print(f"  ORIGINAL  ({result.original_token_count} tokens)")
    print()
    # Wrap original text at 68 chars
    words = original.split()
    line, lines = [], []
    for w in words:
        if sum(len(x) + 1 for x in line) + len(w) > 68:
            lines.append(" ".join(line))
            line = [w]
        else:
            line.append(w)
    if line:
        lines.append(" ".join(line))
    for l in lines:
        print(f"  {l}")

    print()
    print(f"  COMPRESSED  ({result.compressed_token_count} tokens kept, "
          f"{kept_pct}% of original, {saved} tokens saved)  "
          f"[threshold={threshold}]")
    print()
    comp = result.compressed.strip()
    words = comp.split()
    line, lines = [], []
    for w in words:
        if sum(len(x) + 1 for x in line) + len(w) > 68:
            lines.append(" ".join(line))
            line = [w]
        else:
            line.append(w)
    if line:
        lines.append(" ".join(line))
    for l in lines:
        print(f"  {l}")
    print()


def main():
    parser = argparse.ArgumentParser(description="MinifyText demo")
    parser.add_argument(
        "--model_path",
        default="outputs/minifytext-local/final",
        help="Path to trained model (default: outputs/minifytext-local/final)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="Keep tokens with score >= threshold (default: 0.3)",
    )
    args = parser.parse_args()

    print()
    print("=" * 70)
    print("  MinifyText Demo — Token Compression for LLM Context Windows")
    print("=" * 70)
    print(f"  Model   : {args.model_path}")
    print(f"  Threshold: {args.threshold}  (lower = more aggressive compression)")
    print("=" * 70)
    print()

    print("  Loading model...", flush=True)
    try:
        from minifytext.inference.runner import MinifyTextRunner
        runner = MinifyTextRunner(model_path=args.model_path, threshold=args.threshold)
    except Exception as e:
        print(f"\n  ERROR loading model: {e}")
        print("  Make sure you have run: make train-local")
        sys.exit(1)

    print("  Model loaded. Running compression on 5 samples...\n")

    total_original = 0
    total_compressed = 0

    for sample in SAMPLES:
        result = runner.compress(sample["text"], threshold=args.threshold)
        total_original += result.original_token_count
        total_compressed += result.compressed_token_count
        print_result(sample["domain"], sample["text"], result, args.threshold)

    print_separator("═")
    overall_ratio = total_compressed / max(total_original, 1)
    overall_saved = total_original - total_compressed
    print(f"  TOTAL ACROSS ALL SAMPLES")
    print(f"  Original tokens  : {total_original}")
    print(f"  Compressed tokens: {total_compressed}  ({overall_ratio:.1%} kept)")
    print(f"  Tokens saved     : {overall_saved}  ({1-overall_ratio:.1%} reduction)")
    print_separator("═")
    print()


if __name__ == "__main__":
    main()
