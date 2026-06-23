"""
Evaluation metrics for MinifyText.

Goes beyond a single LLM quality score — measures multiple axes:
  1. Compression ratio (tokens saved)
  2. Semantic preservation (BERTScore)
  3. ROUGE-L (surface-level content retention)
  4. LLM quality judge (0-10, same as kompress benchmark)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class CompressionEvalResult:
    compression_ratio: float       # average fraction of tokens kept
    tokens_saved_pct: float        # average % tokens saved
    bertscore_f1: float            # semantic preservation (higher = better)
    rouge_l: float                 # surface content retention
    llm_quality_score: float | None  # 0-10 LLM judge score (optional, costs API $)
    num_samples: int


def compute_rouge_l(originals: list[str], compressed: list[str]) -> float:
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = [scorer.score(o, c)["rougeL"].fmeasure for o, c in zip(originals, compressed)]
    return round(sum(scores) / max(len(scores), 1), 4)


def compute_bertscore(originals: list[str], compressed: list[str]) -> float:
    """
    Compute BERTScore F1.

    Uses deberta-base-mnli instead of the default roberta-large because
    newer transformers returns a fast tokenizer for roberta which triggers
    an AttributeError inside bert_score (build_inputs_with_special_tokens
    is only available on slow tokenizers).
    """
    try:
        from bert_score import score as bert_score

        # Filter out empty compressed strings — BERTScore crashes on them
        pairs = [(o, c) for o, c in zip(originals, compressed) if c.strip()]
        if not pairs:
            logger.warning("All compressed texts are empty — BERTScore skipped.")
            return -1.0
        origs, comps = zip(*pairs)

        P, R, F = bert_score(
            list(comps),
            list(origs),
            model_type="bert-base-uncased",  # compatible tokenizer; small (440 MB)
            verbose=False,
            device=None,
        )
        return round(float(F.mean().item()), 4)
    except ImportError:
        logger.warning("bert-score not installed — skipping. Run: pip install bert-score")
        return -1.0
    except AttributeError as e:
        # Fast tokenizer compatibility issue in bert_score with newer transformers.
        logger.warning(f"BERTScore failed (tokenizer compatibility): {e}")
        logger.warning("Skipping BERTScore. ROUGE-L is still reported above.")
        return -1.0
    except Exception as e:
        logger.warning(f"BERTScore failed unexpectedly: {e}")
        return -1.0


def compute_llm_quality(
    originals: list[str],
    compressed: list[str],
    api_client,
    model: str = "gpt-4o-mini",
    sample_size: int = 50,
) -> float:
    """
    LLM judge: "Can an LLM fully understand and act on the compressed version?" (1-10).
    Samples up to `sample_size` pairs to control API cost.
    """
    import random

    pairs = list(zip(originals, compressed))
    if len(pairs) > sample_size:
        pairs = random.sample(pairs, sample_size)

    prompt_template = """\
Rate how well the compressed text preserves the essential information from the original.

Original:
{original}

Compressed:
{compressed}

Question: Can an LLM fully understand and act on the compressed version?
Score from 1 (terrible) to 10 (perfect). Reply with ONLY the number."""

    scores = []
    for orig, comp in pairs:
        try:
            prompt = prompt_template.format(original=orig[:1000], compressed=comp[:1000])
            resp = api_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=5,
            )
            text = resp.choices[0].message.content.strip()
            score = float(text.split()[0])
            if 1.0 <= score <= 10.0:
                scores.append(score)
        except Exception as e:
            logger.debug(f"LLM judge call failed: {e}")

    return round(sum(scores) / max(len(scores), 1), 2) if scores else -1.0


def evaluate_compression(
    originals: list[str],
    compressed_results,
    llm_client=None,
    llm_model: str = "gpt-4o-mini",
    llm_sample_size: int = 50,
) -> CompressionEvalResult:
    """
    Full evaluation of a set of compression results.

    Args:
        originals:         List of original texts.
        compressed_results: List of CompressionResult from MinifyTextRunner.
        llm_client:        Optional OpenAI client for quality scoring (set None to skip).
        llm_model:         Which model to use for LLM judging.
        llm_sample_size:   How many pairs to judge (controls cost).
    """
    compressed_texts = [r.compressed for r in compressed_results]
    ratios = [r.compression_ratio for r in compressed_results]

    avg_ratio = round(sum(ratios) / max(len(ratios), 1), 3)
    avg_saved_pct = round((1 - avg_ratio) * 100, 1)

    logger.info("Computing ROUGE-L...")
    rouge_l = compute_rouge_l(originals, compressed_texts)

    logger.info("Computing BERTScore...")
    bertscore = compute_bertscore(originals, compressed_texts)

    llm_score = None
    if llm_client is not None:
        logger.info(f"Running LLM quality judge on {llm_sample_size} samples...")
        llm_score = compute_llm_quality(
            originals, compressed_texts, llm_client, llm_model, llm_sample_size
        )

    result = CompressionEvalResult(
        compression_ratio=avg_ratio,
        tokens_saved_pct=avg_saved_pct,
        bertscore_f1=bertscore,
        rouge_l=rouge_l,
        llm_quality_score=llm_score,
        num_samples=len(originals),
    )

    logger.info("=" * 50)
    logger.info(f"  Samples evaluated : {result.num_samples}")
    logger.info(f"  Avg compression   : {avg_ratio:.1%} kept ({avg_saved_pct:.1f}% tokens saved)")
    logger.info(f"  ROUGE-L           : {rouge_l:.4f}")
    if bertscore >= 0:
        logger.info(f"  BERTScore F1      : {bertscore:.4f}")
    else:
        logger.info("  BERTScore F1      : unavailable (see warning above)")
    if llm_score is not None:
        logger.info(f"  LLM quality score : {llm_score:.1f}/10")
    logger.info("=" * 50)

    return result
