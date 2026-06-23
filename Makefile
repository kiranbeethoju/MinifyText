# ==============================================================================
# MinifyText — Development Makefile
# Usage:  make <target>
#         make all          → full pipeline (label → prepare → train)
#         make label        → label all datasets with local Ollama
#         make train-local  → prototype training on M3 Pro
#         make train-gpu    → full training (run on A100/H100)
#         make test         → run inference on saved model
# ==============================================================================

PYTHON       := /opt/homebrew/opt/python@3.11/bin/python3.11
OLLAMA_MODEL := qwen2.5:1.5b
PROVIDER     := ollama
DATA_DIR     := data/labeled
SPLITS_DIR   := data/splits
OUTPUT_LOCAL := outputs/minifytext-local/final
OUTPUT_GPU   := outputs/minifytext-v1/final

# ── Colours ───────────────────────────────────────────────────────────────────
BOLD   := \033[1m
GREEN  := \033[0;32m
YELLOW := \033[1;33m
CYAN   := \033[0;36m
RED    := \033[0;31m
RESET  := \033[0m
CHECK  := ✓
ARROW  := ▶

# ── Logging helpers ───────────────────────────────────────────────────────────
define log
	@printf "$(CYAN)[%s]$(RESET) $(BOLD)$(ARROW) %s$(RESET)\n" "$$(date '+%H:%M:%S')" "$(1)"
endef

define log_ok
	@printf "$(GREEN)[%s]$(RESET) $(BOLD)$(CHECK) %s$(RESET)\n" "$$(date '+%H:%M:%S')" "$(1)"
endef

define log_eta
	@printf "$(YELLOW)[%s]$(RESET) ⏱  ETA: %s\n" "$$(date '+%H:%M:%S')" "$(1)"
endef

define log_sep
	@printf "$(CYAN)%s$(RESET)\n" "──────────────────────────────────────────────────────"
endef

# ==============================================================================
# DEFAULT
# ==============================================================================

.DEFAULT_GOAL := help

help:
	$(call log_sep)
	@printf "$(BOLD)  MinifyText — Available Targets$(RESET)\n"
	$(call log_sep)
	@printf "  $(GREEN)%-22s$(RESET) %s\n" "make setup"         "Install all Python dependencies"
	@printf "  $(GREEN)%-22s$(RESET) %s\n" "make check-ollama"  "Verify Ollama is running and model is available"
	@printf "  $(GREEN)%-22s$(RESET) %s\n" "make label-quick"     "Label 100 SAMSum samples (smoke test, ~1 min)"
	@printf "  $(GREEN)%-22s$(RESET) %s\n" "make label"           "Label all datasets (1,700 samples, ~15 min)"
	@printf "  $(GREEN)%-22s$(RESET) %s\n" "make label-gpu-scale" "Label ~50K samples for GPU training (parallel, ~4 hrs free)"
	@printf "  $(GREEN)%-22s$(RESET) %s\n" "make prepare"       "Validate + split labeled data into train/eval"
	@printf "  $(GREEN)%-22s$(RESET) %s\n" "make train-local"   "Prototype training on M3 Pro (2000 steps, ~15 min)"
	@printf "  $(GREEN)%-22s$(RESET) %s\n" "make train-gpu"     "Full training config (run on A100/H100)"
	@printf "  $(GREEN)%-22s$(RESET) %s\n" "make test"          "Run inference on the trained model"
	@printf "  $(GREEN)%-22s$(RESET) %s\n" "make eval"          "Evaluate compression quality (ROUGE-L + BERTScore)"
	@printf "  $(GREEN)%-22s$(RESET) %s\n" "make all"           "Full pipeline: label → prepare → train-local → test"
	@printf "  $(GREEN)%-22s$(RESET) %s\n" "make clean"         "Remove labeled data and training outputs"
	$(call log_sep)

# ==============================================================================
# SETUP
# ==============================================================================

setup:
	$(call log_sep)
	$(call log,Installing Python dependencies...)
	$(call log_eta,~2 minutes)
	$(call log_sep)
	$(PYTHON) -m pip install -e . --quiet
	$(PYTHON) -m pip install -r requirements.txt --quiet
	$(call log_ok,Setup complete — package installed in editable mode)

# ==============================================================================
# OLLAMA HEALTH CHECK
# ==============================================================================

check-ollama:
	$(call log_sep)
	$(call log,Checking Ollama server and model availability...)
	$(call log_sep)
	@curl -sf http://localhost:11434/api/tags > /dev/null || \
		(printf "$(RED)[ERROR]$(RESET) Ollama is not running. Start it with: ollama serve\n" && exit 1)
	@$(PYTHON) -c "\
import urllib.request, json; \
models = [m['name'] for m in json.loads(urllib.request.urlopen('http://localhost:11434/api/tags').read())['models']]; \
print('  Available models: ' + ', '.join(models)); \
assert '$(OLLAMA_MODEL)' in models, 'Model $(OLLAMA_MODEL) not found. Run: ollama pull $(OLLAMA_MODEL)'"
	$(call log_ok,Ollama is running — model $(OLLAMA_MODEL) is available)

# ==============================================================================
# LABELING
# ==============================================================================

$(DATA_DIR):
	@mkdir -p $(DATA_DIR)

label-quick: check-ollama $(DATA_DIR)
	$(call log_sep)
	$(call log,Quick label — SAMSum 100 samples (smoke test))
	$(call log_eta,~1 minute)
	$(call log_sep)
	$(PYTHON) scripts/label_data.py \
		--dataset samsum \
		--output $(DATA_DIR)/ \
		--provider $(PROVIDER) \
		--model $(OLLAMA_MODEL) \
		--max_samples 100
	$(call log_ok,Quick label complete — check $(DATA_DIR)/samsum.jsonl)

label: check-ollama $(DATA_DIR)
	$(call log_sep)
	$(call log,Labeling all datasets — 1700 samples across 5 domains)
	$(call log_eta,~15 min sequential · ~4 min with --workers 4)
	$(call log_sep)
	@printf "$(YELLOW)  Datasets: samsum · xsum · cnn_dailymail · ultrachat · openassistant$(RESET)\n\n"

	$(call log,[1/5] Labeling samsum — 300 dialogue samples...)
	$(call log_eta,~2 min)
	$(PYTHON) scripts/label_data.py \
		--dataset samsum \
		--output $(DATA_DIR)/ \
		--provider $(PROVIDER) \
		--model $(OLLAMA_MODEL) \
		--max_samples 300

	$(call log,[2/5] Labeling xsum — 400 news article samples...)
	$(call log_eta,~3 min)
	$(PYTHON) scripts/label_data.py \
		--dataset xsum \
		--output $(DATA_DIR)/ \
		--provider $(PROVIDER) \
		--model $(OLLAMA_MODEL) \
		--max_samples 400

	$(call log,[3/5] Labeling cnn_dailymail — 400 news article samples...)
	$(call log_eta,~3 min)
	$(PYTHON) scripts/label_data.py \
		--dataset cnn_dailymail \
		--output $(DATA_DIR)/ \
		--provider $(PROVIDER) \
		--model $(OLLAMA_MODEL) \
		--max_samples 400

	$(call log,[4/5] Labeling ultrachat — 300 instruction samples...)
	$(call log_eta,~2 min)
	$(PYTHON) scripts/label_data.py \
		--dataset ultrachat \
		--output $(DATA_DIR)/ \
		--provider $(PROVIDER) \
		--model $(OLLAMA_MODEL) \
		--max_samples 300

	$(call log,[5/5] Labeling openassistant — 300 dialogue samples...)
	$(call log_eta,~2 min)
	$(PYTHON) scripts/label_data.py \
		--dataset openassistant \
		--output $(DATA_DIR)/ \
		--provider $(PROVIDER) \
		--model $(OLLAMA_MODEL) \
		--max_samples 300

	$(call log_sep)
	$(call log_ok,All datasets labeled — files saved to $(DATA_DIR)/)
	@$(PYTHON) -c "\
import os, json; \
files = [f for f in os.listdir('$(DATA_DIR)') if f.endswith('.jsonl')]; \
total = sum(sum(1 for _ in open(os.path.join('$(DATA_DIR)', f))) for f in files); \
print(f'  Total labeled samples: {total}')"

# ------------------------------------------------------------------------------
# GPU-scale labeling: ~50K samples using parallel Ollama (free, overnight run)
# or gpt-4o-mini (fast, ~$25).
#
# Ollama parallel:  make label-gpu-scale                      (~4 hrs, free)
# OpenAI mini:      make label-gpu-scale PROVIDER=openai \
#                     OLLAMA_MODEL=gpt-4o-mini LABEL_WORKERS=20  (~1 hr, ~$25)
# ------------------------------------------------------------------------------
LABEL_WORKERS ?= 4

label-gpu-scale: check-ollama $(DATA_DIR)
	$(call log_sep)
	$(call log,GPU-scale labeling — ~50K samples · $(LABEL_WORKERS) workers)
	$(call log_eta,~3-5 hrs with $(LABEL_WORKERS) parallel Ollama workers on M3 Pro)
	$(call log_sep)
	@printf "$(YELLOW)  Tip: run overnight. Resumable with --resume if interrupted.$(RESET)\n\n"

	$(call log,[1/6] samsum — 5000 dialogue samples)
	$(PYTHON) scripts/label_data.py \
		--dataset samsum \
		--output $(DATA_DIR)/ \
		--provider $(PROVIDER) \
		--model $(OLLAMA_MODEL) \
		--workers $(LABEL_WORKERS) \
		--max_samples 5000 \
		--resume

	$(call log,[2/6] xsum — 10000 news article samples)
	$(PYTHON) scripts/label_data.py \
		--dataset xsum \
		--output $(DATA_DIR)/ \
		--provider $(PROVIDER) \
		--model $(OLLAMA_MODEL) \
		--workers $(LABEL_WORKERS) \
		--max_samples 10000 \
		--resume

	$(call log,[3/6] cnn_dailymail — 10000 news article samples)
	$(PYTHON) scripts/label_data.py \
		--dataset cnn_dailymail \
		--output $(DATA_DIR)/ \
		--provider $(PROVIDER) \
		--model $(OLLAMA_MODEL) \
		--workers $(LABEL_WORKERS) \
		--max_samples 10000 \
		--resume

	$(call log,[4/6] ultrachat — 10000 instruction samples)
	$(PYTHON) scripts/label_data.py \
		--dataset ultrachat \
		--output $(DATA_DIR)/ \
		--provider $(PROVIDER) \
		--model $(OLLAMA_MODEL) \
		--workers $(LABEL_WORKERS) \
		--max_samples 10000 \
		--resume

	$(call log,[5/6] openassistant — 5000 dialogue samples)
	$(PYTHON) scripts/label_data.py \
		--dataset openassistant \
		--output $(DATA_DIR)/ \
		--provider $(PROVIDER) \
		--model $(OLLAMA_MODEL) \
		--workers $(LABEL_WORKERS) \
		--max_samples 5000 \
		--resume

	$(call log,[6/6] samsum — 10000 meeting/long-form samples)
	$(PYTHON) scripts/label_data.py \
		--dataset samsum \
		--output $(DATA_DIR)/samsum_large.jsonl \
		--provider $(PROVIDER) \
		--model $(OLLAMA_MODEL) \
		--workers $(LABEL_WORKERS) \
		--max_samples 10000 \
		--resume

	$(call log_sep)
	$(call log_ok,GPU-scale labeling complete!)
	@$(PYTHON) -c "\
import os; \
files = [f for f in os.listdir('$(DATA_DIR)') if f.endswith('.jsonl')]; \
total = sum(sum(1 for _ in open(os.path.join('$(DATA_DIR)', f))) for f in files); \
print(f'  Total labeled samples: {total}')"

# ==============================================================================
# DATA PREPARATION
# ==============================================================================

$(SPLITS_DIR):
	@mkdir -p $(SPLITS_DIR)

prepare: $(SPLITS_DIR)
	$(call log_sep)
	$(call log,Validating and splitting labeled data...)
	$(call log_eta,< 30 seconds)
	$(call log_sep)
	@[ -d "$(DATA_DIR)" ] || (printf "$(RED)[ERROR]$(RESET) No labeled data found. Run: make label\n" && exit 1)
	$(PYTHON) scripts/prepare_data.py \
		--input $(DATA_DIR)/ \
		--output $(SPLITS_DIR)/ \
		--eval_ratio 0.1
	$(call log_ok,Data splits ready — $(SPLITS_DIR)/train.jsonl and eval.jsonl)

# ==============================================================================
# TRAINING
# ==============================================================================

train-local: $(SPLITS_DIR)/train.jsonl
	$(call log_sep)
	$(call log,Starting prototype training on Apple M3 Pro)
	@printf "$(YELLOW)  Device: MPS (Apple Silicon)  |  Precision: BF16  |  Steps: 2000$(RESET)\n"
	@printf "$(YELLOW)  Batch: 1 × accum 32 = eff. 32  |  MaxLen: 256  |  GradCkpt: ON$(RESET)\n"
	$(call log_eta,~20–40 min depending on dataset size)
	$(call log_sep)
	@printf "$(YELLOW)  Freeing Ollama model from unified memory...$(RESET)\n"
	@curl -sf -X POST http://localhost:11434/api/generate \
		-d '{"model":"$(OLLAMA_MODEL)","keep_alive":0}' > /dev/null 2>&1 || true
	@printf "$(GREEN)  Ollama model unloaded (frees ~4–6 GB)$(RESET)\n"
	$(call log,Training — watch loss decrease in the progress bar...)
	PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 $(PYTHON) scripts/train.py \
		--config configs/train_local.yaml \
		--max_steps 2000
	$(call log_sep)
	$(call log_ok,Training complete — model saved to $(OUTPUT_LOCAL))
	@du -sh $(OUTPUT_LOCAL) 2>/dev/null || true

train-gpu:
	$(call log_sep)
	$(call log,Full GPU training config — intended for A100 / H100)
	@printf "$(YELLOW)  Device: CUDA  |  Precision: BF16  |  Batch: 32  |  Max length: 8192$(RESET)\n"
	@printf "$(YELLOW)  Estimated cost: ~$$15–20 on Vast.ai / RunPod A100$(RESET)\n"
	$(call log_eta,6–14 hours on A100/H100 with 1M+ samples)
	$(call log_sep)
	@[ -f "$(SPLITS_DIR)/train.jsonl" ] || \
		(printf "$(RED)[ERROR]$(RESET) No training data found. Run: make label && make prepare first.\n" && exit 1)
	$(PYTHON) scripts/train.py --config configs/train_gpu.yaml
	$(call log_ok,GPU training complete — model saved to $(OUTPUT_GPU))

# ==============================================================================
# INFERENCE TEST
# ==============================================================================

$(SPLITS_DIR)/train.jsonl: prepare

tests: test  ## alias — both 'make test' and 'make tests' work

test:
	$(call log_sep)
	$(call log,Running inference test on trained model...)
	$(call log_sep)
	@[ -d "$(OUTPUT_LOCAL)" ] || \
		(printf "$(RED)[ERROR]$(RESET) No trained model found at $(OUTPUT_LOCAL). Run: make train-local\n" && exit 1)
	$(PYTHON) scripts/test_inference.py --model_path $(OUTPUT_LOCAL) --threshold 0.3
	$(call log_ok,Inference test complete)

# ==============================================================================
# EVALUATION
# ==============================================================================

eval:
	$(call log_sep)
	$(call log,Evaluating compression quality...)
	$(call log_eta,~3–5 min for ROUGE-L + BERTScore on eval set)
	$(call log_sep)
	@[ -d "$(OUTPUT_LOCAL)" ] || \
		(printf "$(RED)[ERROR]$(RESET) No trained model found. Run: make train-local\n" && exit 1)
	@[ -f "$(SPLITS_DIR)/eval.jsonl" ] || \
		(printf "$(RED)[ERROR]$(RESET) No eval split. Run: make prepare\n" && exit 1)
	$(PYTHON) scripts/eval_model.py \
		--model_path $(OUTPUT_LOCAL) \
		--eval_data $(SPLITS_DIR)/eval.jsonl \
		--threshold 0.3 \
		--no-bertscore
	$(call log_ok,Evaluation complete — run 'make eval-full' to also compute BERTScore)

eval-full:
	$(call log_sep)
	$(call log,Full evaluation with BERTScore \(downloads ~400MB deberta model\)...)
	$(call log_eta,~5–10 min including model download)
	$(call log_sep)
	@[ -d "$(OUTPUT_LOCAL)" ] || \
		(printf "$(RED)[ERROR]$(RESET) No trained model found. Run: make train-local\n" && exit 1)
	@[ -f "$(SPLITS_DIR)/eval.jsonl" ] || \
		(printf "$(RED)[ERROR]$(RESET) No eval split. Run: make prepare\n" && exit 1)
	$(PYTHON) scripts/eval_model.py \
		--model_path $(OUTPUT_LOCAL) \
		--eval_data $(SPLITS_DIR)/eval.jsonl \
		--threshold 0.3
	$(call log_ok,Full evaluation complete)

# ==============================================================================
# FULL PIPELINE
# ==============================================================================

all: setup check-ollama label prepare train-local test
	$(call log_sep)
	$(call log_ok,Full pipeline complete!)
	@printf "$(GREEN)$(BOLD)  Model is trained and ready at: $(OUTPUT_LOCAL)$(RESET)\n"
	@printf "$(GREEN)$(BOLD)  Next: scale up data and run make train-gpu on a cloud machine.$(RESET)\n"
	$(call log_sep)

# ==============================================================================
# UTILITIES
# ==============================================================================

stats:
	$(call log_sep)
	$(call log,Dataset and training statistics)
	$(call log_sep)
	@$(PYTHON) scripts/stats.py

clean-data:
	$(call log,Removing labeled data and splits...)
	@rm -rf $(DATA_DIR) $(SPLITS_DIR)
	$(call log_ok,Data cleared)

clean-outputs:
	$(call log,Removing training outputs...)
	@rm -rf outputs/
	$(call log_ok,Outputs cleared)

clean: clean-data clean-outputs
	$(call log_ok,Workspace cleaned)

.PHONY: help setup check-ollama label-quick label label-gpu-scale prepare \
        train-local train-gpu test eval all stats \
        clean clean-data clean-outputs
