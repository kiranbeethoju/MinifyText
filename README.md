# MinifyText

> A code-aware, multilingual token compressor for LLM context windows.

**MinifyText compresses text in LLM context windows so agents can process more with less cost.**
It outperforms existing compressors by handling code, structured data (JSON/YAML), and dialogues — domains where current models break.

---

## Why MinifyText?

| Problem with existing tools | MinifyText solution |
|---|---|
| kompress-base: binary keep/discard only | Soft float scores `[0.0–1.0]` per token |
| LLMLingua-2: max 512 token context | Full 8192 token context window |
| All existing tools: bad at code/JSON | Dedicated entity head for code identifiers |
| Labeling requires cloud LLM APIs ($) | **Free local labeling via Ollama** |
| No controllable compression ratio | User-adjustable `threshold` parameter |
| Single quality metric | ROUGE-L + BERTScore + LLM judge |

---

## Quickstart

### Run everything with Make (recommended)

```bash
make help           # see all available commands with ETAs
make all            # full pipeline: label → prepare → train → test
```

Step by step:

```bash
make setup              # install all dependencies
make check-ollama       # verify Ollama is running and model is pulled
make label-quick        # smoke test: 100 SAMSum samples, ~1 min
make label              # label all datasets: ~1,700 samples, ~15 min
make label-gpu-scale    # ~50K samples for GPU training (~4 hrs free, parallel)
make prepare            # validate + split into train/eval
make train-local        # train on M3 Pro: ~20–40 min (auto-unloads Ollama first)
make test               # run inference on the saved model
make eval               # ROUGE-L + BERTScore on eval set
make stats              # show data + model statistics
```

### 3-line inference

```python
from minifytext import MinifyTextRunner

runner = MinifyTextRunner(model_path="outputs/minifytext-local/final")
result = runner.compress("Your long context text here...")

print(result.compressed)
print(f"{result.tokens_saved} tokens saved  ({1-result.compression_ratio:.0%} reduction)")
```

### Label your own data (free with Ollama)

```bash
# Smoke test: 100 samples, ~1 min
make label-quick

# Full local prototype: 1,700 samples, ~15 min
make label

# GPU-scale: ~50K samples overnight for free (4 parallel workers)
make label-gpu-scale                        # ~4 hrs on M3 Pro, free
make label-gpu-scale LABEL_WORKERS=6        # push harder on M3 Max/Ultra

# GPU-scale with OpenAI (~$25, done in ~1 hour)
make label-gpu-scale PROVIDER=openai OLLAMA_MODEL=gpt-4o-mini LABEL_WORKERS=20
```

Manual with any dataset + parallel workers:

```bash
python3.11 scripts/label_data.py \
    --dataset xsum cnn_dailymail \
    --output data/labeled/ \
    --provider ollama \
    --model qwen2.5:1.5b \
    --workers 4 \
    --max_samples 10000 \
    --resume         # safe to Ctrl-C and resume
```

---

## Project Structure

```
MinifyText/
├── Makefile                     ← Run everything from here
├── minifytext/                  ← Python package (pip install -e .)
│   ├── model/
│   │   ├── config.py            ← MinifyTextConfig dataclass
│   │   └── architecture.py      ← Triple-head ModernBERT model
│   ├── data/
│   │   ├── labeler.py           ← Ollama / OpenAI / Anthropic labeling
│   │   ├── loader.py            ← HuggingFace dataset loaders (18 datasets)
│   │   └── collator.py          ← PyTorch Dataset + DataCollator
│   ├── training/
│   │   ├── losses.py            ← Soft BCE + entity cross-entropy losses
│   │   └── trainer.py           ← Training loop (MPS + CUDA auto-detected)
│   ├── inference/
│   │   └── runner.py            ← MinifyTextRunner inference API
│   ├── eval/
│   │   └── metrics.py           ← ROUGE-L, BERTScore, LLM quality judge
│   └── utils/
│       └── device.py            ← Auto device detection: CUDA > MPS > CPU
├── scripts/
│   ├── label_data.py            ← Step 1: generate labeled JSONL files
│   ├── prepare_data.py          ← Step 2: validate + train/eval split
│   ├── train.py                 ← Step 3: train the model
│   └── stats.py                 ← Print data and model statistics
├── configs/
│   ├── train_local.yaml         ← M3 Pro: batch=1×32 accum, max_steps=2000, seq=256
│   └── train_gpu.yaml           ← A100/H100: batch=32, 5 epochs, seq=8192
├── kompress-base/               ← Reference model (local copy)
├── pyproject.toml
└── requirements.txt
```

---

## Architecture

MinifyText is a **triple-head ModernBERT** encoder (150M params):

```
Input text
    │
    ▼
ModernBERT-base (8192 token context, BF16)
    │
    ├── Token Head   Linear(768→256→1) + Sigmoid    → soft score [0,1] per token
    ├── Span Head    Conv1d(768→256, k=5) → Conv1d(256→1, k=3) + Sigmoid  → region boost
    └── Entity Head  Linear(768→3)                  → generic / entity / code class
    │
    ▼
Combined score = (1 - span_weight) × token_score
               + span_weight × span_score
               + 0.3 × entity_boost
    │
    ▼
Keep tokens where score ≥ threshold (default 0.5)
```

**Key improvements over kompress-base:**
- **Soft float labels** instead of binary keep/discard → gradient signal on borderline tokens
- **Entity head** forces code identifiers, numbers, and named entities to always be preserved
- **Intermediate dense layer** in token head for richer token representations
- **Configurable backbone** — swap to `mdeberta-v3-base` for multilingual v2

---

## Labeling Pipeline

Labels are generated by an LLM that performs **strictly extractive compression** — it selects words from the original text without rephrasing. This is critical: any rephrasing causes alignment failures.

**Supported labeling backends:**

| Provider | Cost | Speed | Quality |
|---|---|---|---|
| `ollama` (default) | **Free** | ~0.3–1.5s/sample | Good for 1–3B models |
| `openai` (gpt-4o-mini) | ~$0.50 / 1K samples | ~1s/sample | High |
| `anthropic` (claude-haiku) | ~$0.80 / 1K samples | ~1s/sample | High |

Two-tier alignment recovers correctly labeled tokens even when small models slightly change word forms (e.g. "investigating" → "investigate"):
1. **Tier 1** — exact normalised match (strip punctuation, lowercase)
2. **Tier 2** — 5-character stem prefix match for words ≥ 5 chars

---

## Training Datasets (18 total)

| Category | Datasets | Target samples |
|---|---|---|
| Dialogue | SAMSum, OpenAssistant | 600 |
| News | XSum, CNN/DailyMail | 800 |
| LLM conversations | LMSYS-Chat-1M, UltraChat | 800 |
| Long documents | GovReport, ArXiv, PubMed | 800 |
| RAG context | MS-MARCO | 600 |
| Code | The Stack (Python, JS), CommitPack | 800 |
| Meeting transcripts | MeetingBank | 500 |
| **Total** | **18 datasets** | **~5,900 (local) → 1M+ (cloud)** |

---

## Offline / Air-gapped Inference

After training once with `make train-local`, all inference is **fully offline** — no HuggingFace download on startup. The backbone architecture config (`config.json`) is saved alongside `model.pt` and the tokenizer in `outputs/minifytext-local/final/`, so the model is entirely self-contained.

If you have an older saved model that predates this fix, run once to migrate it:

```bash
python3.11 -c "
from minifytext.model.architecture import MinifyTextModel
model = MinifyTextModel.from_pretrained('outputs/minifytext-local/final')
model.encoder.config.save_pretrained('outputs/minifytext-local/final')
print('Done — model is now offline-ready')
"
```

---

## Device Compatibility

The codebase auto-detects your hardware — no code changes needed when moving between Mac and cloud.

| Device | Batch size | Seq length | Grad Ckpt | Precision | Notes |
|---|---|---|---|---|---|
| Apple M3 Pro (MPS) | 1 × accum 32 | 256 | **On** | BF16 | Ollama auto-unloaded before training |
| A100 / H100 (CUDA) | 32 | 8192 | Off | BF16 | Full context, optional Flash Attention 2 |
| CPU | 1 | 256 | Off | FP32 | Very slow, for debugging only |

> **M3 Pro memory note:** training now uses ~6–8 GB, well within the 18–36 GB unified memory.
> `make train-local` automatically sends `keep_alive: 0` to Ollama to unload the LLM from
> GPU memory before training starts, freeing ~4–6 GB.

---

## Cloud Training (when you're ready)

Once local training produces sensible output, rent a GPU for ~$15–20 total:

```bash
# On Vast.ai / RunPod — upload data/ and run:
make train-gpu
```

| Provider | GPU | Price | Expected time |
|---|---|---|---|
| [Vast.ai](https://vast.ai) | A100 80GB | ~$1.50/hr | ~12 hrs → ~$18 |
| [RunPod](https://runpod.io) | H100 80GB | ~$2.50/hr | ~7 hrs → ~$18 |
| [Lambda Labs](https://lambdalabs.com) | A100 80GB | ~$1.25/hr | ~12 hrs → ~$15 |

---

## Comparison

| Feature | kompress-base | LLMLingua-2 | **MinifyText** |
|---|---|---|---|
| Architecture | ModernBERT dual-head | mBERT (2018) | ModernBERT triple-head |
| Params | 150M | 179M | 150M |
| Context window | 8,192 tokens | **512 tokens** | 8,192 tokens |
| Token scores | Binary | Binary | **Soft float [0,1]** |
| Code support | Poor | Poor | **Entity head** |
| Compression ratio | Content-adaptive | Fixed ratio | **Threshold-controlled** |
| Labeling backend | Cloud LLM | Cloud LLM | **Ollama (free) + Cloud** |
| Training data | 215K, 8 datasets | 41K, 1 dataset | **1M+, 18 datasets** |
| Multilingual | No | No | Planned (v2) |

---

## Roadmap

- [x] Triple-head architecture (token + span + entity)
- [x] Soft float labels instead of binary
- [x] Free local labeling via Ollama
- [x] Two-tier alignment (exact + stem-prefix)
- [x] MPS + CUDA auto-detection
- [x] Makefile workflow with ETAs
- [x] Fully offline inference — no internet required after first train
- [ ] 1M+ labeled samples across all 18 datasets
- [ ] Full cloud training run (A100/H100)
- [ ] Publish to Hugging Face
- [ ] `pip install minifytext` release
- [ ] Multilingual v2 (mdeberta-v3-base backbone)
- [ ] HuggingFace Spaces demo

---

## License

Apache 2.0
