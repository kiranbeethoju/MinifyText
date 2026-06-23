"""
LLM labeling pipeline.

Takes raw text → calls an LLM API to get extractive compression → aligns
the compressed words back to the original tokens → returns float labels [0, 1].

Key insight from kompress-base: labels must be strictly extractive.
Prompt the LLM to "highlight with a marker", never to rephrase.

Supported providers:
  - "ollama"    — local Ollama (http://localhost:11434). Free, no API key needed.
  - "openai"    — OpenAI API (GPT-4o, gpt-4o-mini, etc.)
  - "anthropic" — Anthropic API (Claude models)

Ollama is the recommended default for local development on M3 Pro.
"""

from __future__ import annotations

import re
import time
import logging
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_NL_PROMPT = """\
Task: copy the most important words from the text. Skip only filler words ("that", "a", "the", "it", "would", "be"). Keep 50-65% of words. For dialogue, keep what was said, not just speaker names.

Example 1 (news):
INPUT: The company announced that it would be launching a new product next month in several major cities across the country.
OUTPUT: company announced launching new product next month several major cities country

Example 2 (dialogue):
INPUT: Alice: I can meet you at the coffee shop at noon. Bob: Sounds good, I will bring the documents. Alice: Perfect, see you then.
OUTPUT: Alice meet coffee shop noon Bob bring documents Alice see then

Now do the same. Copy words CHARACTER-FOR-CHARACTER from the INPUT. Output ONLY those words, space-separated.

INPUT: {text}
OUTPUT:"""

_TECH_DOC_PROMPT = """\
Task: compress technical documentation aggressively. Target 40-55% of original words. Keep: class/method names, action verbs, technical identifiers, numbers, specific behaviors. Drop: transition phrases, verbose elaborations, "This class", "It also", "In order to", "which can include", "regardless of".

Example 1 (API doc):
INPUT: The AuthManager class handles all authentication operations for the application. It validates user credentials against the database and issues JWT tokens upon successful login. It also manages token refresh and expiry. The class provides thread-safe access to the session store.
OUTPUT: AuthManager handles authentication validates credentials database issues JWT tokens login manages token refresh expiry thread-safe session store

Example 2 (method doc):
INPUT: The cleanup function performs cleanup by removing the session from the active registry, flushing any pending messages to a persistent store, and notifying other clients that the user has disconnected from the room.
OUTPUT: cleanup removes session registry flushes pending messages persistent store notifies clients disconnected

Now do the same. Copy words CHARACTER-FOR-CHARACTER from the INPUT. Output ONLY those words, space-separated.

INPUT: {text}
OUTPUT:"""

_CODE_PROMPT = """\
Task: copy only the ESSENTIAL tokens from the code. Keep identifiers, keywords, numbers, operators. Skip redundant comments and boilerplate. Keep 50-80%.

Example:
INPUT: # This function adds two numbers together and returns the result
def add(a, b):
    return a + b
OUTPUT: def add a b return a b

Now do the same. Copy tokens CHARACTER-FOR-CHARACTER from the INPUT. Output ONLY those tokens, space-separated.

INPUT: {text}
OUTPUT:"""

_STRUCTURED_PROMPT = """\
Task: copy only the ESSENTIAL tokens from the data. Always keep all keys and values. Skip redundant punctuation and whitespace tokens. Keep 60-85%.

Example:
INPUT: {{ "name": "Alice", "age": 30, "active": true, "notes": "" }}
OUTPUT: name Alice age 30 active true

Now do the same. Copy tokens CHARACTER-FOR-CHARACTER from the INPUT. Output ONLY those tokens, space-separated.

INPUT: {text}
OUTPUT:"""


def _detect_domain(text: str) -> Literal["code", "structured", "tech_doc", "nl"]:
    """
    Heuristic domain detection to pick the right labeling prompt.

    Domains:
      code      — actual source code (Python/JS/etc.)
      structured — JSON / YAML / config data
      tech_doc  — API documentation, technical prose about software systems
      nl        — plain natural language (news, dialogue, essays)
    """
    # "class Foo" / "def foo" = class/function definitions, not prose use of those words
    code_signals = re.findall(r"def \w|class [A-Z]|import \w|function \w|=>|\{\s*\n|return ", text)
    json_signals = re.findall(r'"\w+":\s*["\d\[{]', text)
    if len(code_signals) >= 2:
        return "code"
    if len(json_signals) >= 3:
        return "structured"

    # Tech doc detection — count independent signal types separately to avoid
    # capture-group issues with re.findall and alternation.
    tech_score = 0
    # CamelCase identifiers (WebSocketManager, AuthService, on_connect)
    tech_score += len(re.findall(r'\b[A-Z][a-z]+[A-Z]\w*', text))
    # Words ending in common OOP / system suffixes (case-insensitive)
    tech_score += len(re.findall(
        r'\b\w+(?:Manager|Handler|Controller|Service|Registry|Provider|Runner|Builder)\b',
        text, re.IGNORECASE,
    ))
    # Technical action verbs specific to software documentation
    tech_score += len(re.findall(
        r'\b(?:initializes?|instantiates?|implements?|broadcasts?|registers?'
        r'|flushes?|notifies?|authenticates?|validates?|dispatches?|invokes?)\b',
        text, re.IGNORECASE,
    ))
    if tech_score >= 2:
        return "tech_doc"
    return "nl"


# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------

def preprocess_text(text: str) -> str:
    """
    Normalise text before sending to the LLM labeler.

    - Expands literal \\r\\n / \\n escape sequences (common in SAMSum dialogues
      where newlines are stored as the two-character string backslash-n rather
      than a real newline character).
    - Collapses all whitespace runs to a single space.
    This ensures `.split()` never produces tokens like "some?\\r\\nJerry:" that
    can never be found in the LLM's output.
    """
    # Replace both literal escape sequences and real newline/carriage-return chars
    text = text.replace("\\r\\n", " ").replace("\\r", " ").replace("\\n", " ")
    text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------

def _norm(word: str) -> str:
    """Lowercase and strip all non-alphanumeric chars for matching."""
    return re.sub(r"[^a-z0-9]", "", word.lower())


def align_word_labels(
    original_words: list[str],
    selected_words: list[str],
) -> list[float]:
    """
    Greedy left-to-right alignment with two-tier matching:

    Tier 1 — exact normalised match: strip punctuation + lowercase.
    Tier 2 — stem-prefix match (length 5): handles lemmatisation by small
              models, e.g. "investigate" aligns to "investigating" because
              both share the prefix "inves".

    Returns float labels per original word: 1.0 = keep, 0.0 = discard.
    """
    labels = [0.0] * len(original_words)
    orig_norm = [_norm(w) for w in original_words]
    orig_idx = 0

    for sel_word in selected_words:
        sel_n = _norm(sel_word)
        if not sel_n:
            continue

        matched = False
        # --- Tier 1: exact normalised match ---
        for i in range(orig_idx, len(orig_norm)):
            if orig_norm[i] == sel_n:
                labels[i] = 1.0
                orig_idx = i + 1
                matched = True
                break

        if matched:
            continue

        # --- Tier 2: stem-prefix match (only for words >= 5 chars) ---
        if len(sel_n) >= 5:
            prefix = sel_n[:5]
            for i in range(orig_idx, len(orig_norm)):
                if len(orig_norm[i]) >= 5 and orig_norm[i][:5] == prefix:
                    labels[i] = 1.0
                    orig_idx = i + 1
                    break

    keep_ratio = sum(labels) / max(len(labels), 1)
    if keep_ratio < 0.08 or keep_ratio > 0.95:
        logger.warning(
            f"Suspicious alignment: {keep_ratio:.1%} kept. "
            f"Original={len(original_words)} words, Selected={len(selected_words)} words."
        )

    return labels


def expand_word_labels_to_tokens(
    word_labels: list[float],
    word_ids: list[int | None],
) -> list[float]:
    """
    Expands word-level labels to subword token-level labels using the tokenizer's
    word_ids() mapping (from HuggingFace fast tokenizers).

    Special tokens (word_id=None) get label 0.0.
    All subword pieces of a word inherit the word's label.
    """
    token_labels = []
    for wid in word_ids:
        if wid is None:
            token_labels.append(0.0)
        else:
            token_labels.append(word_labels[wid] if wid < len(word_labels) else 0.0)
    return token_labels


# ---------------------------------------------------------------------------
# LLM clients
# ---------------------------------------------------------------------------

@dataclass
class LabelResult:
    original_text: str
    compressed_text: str
    word_labels: list[float]
    keep_ratio: float
    domain: str


class LLMLabeler:
    """
    Calls an LLM API to produce extractive compression labels.

    Provider options:
      "ollama"    — Local Ollama server (free, no API key needed).
                    Default base_url: http://localhost:11434/v1
                    Default model:    gemma4:e4b (or any model you have pulled)
      "openai"    — OpenAI API. Also works with Groq, Together, etc. via base_url.
      "anthropic" — Anthropic Claude API.

    Examples:
        # Local Ollama — zero cost
        labeler = LLMLabeler(provider="ollama", model="gemma4:e4b")

        # OpenAI
        labeler = LLMLabeler(provider="openai", model="gpt-4o-mini", api_key="sk-...")

        # Custom Ollama URL (e.g. running on a different port)
        labeler = LLMLabeler(provider="ollama", model="llama3.2", base_url="http://localhost:11435/v1")
    """

    OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"

    def __init__(
        self,
        provider: Literal["ollama", "openai", "anthropic"] = "ollama",
        model: str = "qwen2.5:1.5b",
        api_key: str | None = None,
        base_url: str | None = None,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        thinking: bool = False,
    ):
        self.provider = provider
        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.thinking = thinking
        self._base_url = base_url
        self._client = self._build_client(api_key, base_url)

    def _build_client(self, api_key: str | None, base_url: str | None):
        if self.provider == "ollama":
            # Use native Ollama API directly — more reliable than the OpenAI-compat
            # endpoint for models that default to thinking mode (e.g. gemma4).
            return None   # we call urllib directly in _call_api
        elif self.provider == "openai":
            from openai import OpenAI
            kwargs: dict = {}
            if api_key:
                kwargs["api_key"] = api_key
            if base_url:
                kwargs["base_url"] = base_url
            return OpenAI(**kwargs)
        elif self.provider == "anthropic":
            import anthropic
            return anthropic.Anthropic(api_key=api_key)
        else:
            raise ValueError(
                f"Unknown provider: {self.provider!r}. "
                "Choose from: 'ollama', 'openai', 'anthropic'."
            )

    @staticmethod
    def _parse_content(raw: str) -> str:
        """
        Strip <think>...</think> blocks that some Ollama reasoning models emit.
        If stripping leaves nothing, falls back to text after the last </think>.
        """
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        if not cleaned and "</think>" in raw:
            cleaned = raw.split("</think>")[-1].strip()
        return cleaned

    def _call_ollama(self, prompt: str, input_word_count: int = 0) -> str:
        """
        Calls the native Ollama /api/chat endpoint directly.

        num_predict is capped at 80% of the input word count so the model
        cannot generate more words than the source text — eliminating the
        "Selected=512 on Original=163" hallucination problem.
        """
        import urllib.request as _urllib
        import json as _json

        # Target output: 65% of input words. Each word ≈ 1.4 tokens.
        # Floor of 80 tokens prevents over-compression of short texts (< 60 words).
        # Ceiling of 600 prevents runaway generation on very long texts.
        if input_word_count > 0:
            num_predict = min(600, max(80, int(input_word_count * 0.65 * 1.4)))
        else:
            num_predict = 200

        url = self._base_url or self.OLLAMA_CHAT_URL
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": self.thinking,
            "options": {"temperature": 0, "num_predict": num_predict},
        }
        req = _urllib.Request(
            url,
            data=_json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _urllib.urlopen(req, timeout=120) as resp:
            data = _json.loads(resp.read())
        return data.get("message", {}).get("content", "").strip()

    def _call_api(self, prompt: str, input_word_count: int = 0) -> str:
        for attempt in range(self.max_retries):
            try:
                if self.provider == "ollama":
                    return self._parse_content(self._call_ollama(prompt, input_word_count))

                elif self.provider == "openai":
                    resp = self._client.chat.completions.create(
                        model=self.model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.0,
                        max_tokens=512,
                    )
                    return resp.choices[0].message.content.strip()

                elif self.provider == "anthropic":
                    resp = self._client.messages.create(
                        model=self.model,
                        max_tokens=512,
                        temperature=0.0,
                        messages=[{"role": "user", "content": prompt}],
                    )
                    return resp.content[0].text.strip()

            except Exception as e:
                if attempt < self.max_retries - 1:
                    logger.warning(f"API call failed (attempt {attempt+1}): {e}. Retrying...")
                    time.sleep(self.retry_delay * (attempt + 1))
                else:
                    raise

    def label(self, text: str) -> LabelResult:
        """Label a single text. Returns word-level float labels."""
        # Normalise whitespace / embedded newline escape sequences before
        # anything else — fixes SAMSum and similar dialogue datasets where
        # \r\n is stored as a literal two-char string inside the text field.
        clean_text = preprocess_text(text)
        domain = _detect_domain(clean_text)

        prompt_template = {
            "nl": _NL_PROMPT,
            "code": _CODE_PROMPT,
            "structured": _STRUCTURED_PROMPT,
            "tech_doc": _TECH_DOC_PROMPT,
        }[domain]
        prompt = prompt_template.format(text=clean_text)

        original_words = clean_text.split()
        compressed = self._call_api(prompt, input_word_count=len(original_words))

        selected_words = compressed.split()
        word_labels = align_word_labels(original_words, selected_words)
        keep_ratio = sum(word_labels) / max(len(word_labels), 1)

        return LabelResult(
            original_text=clean_text,
            compressed_text=compressed,
            word_labels=word_labels,
            keep_ratio=keep_ratio,
            domain=domain,
        )

    def label_batch(self, texts: list[str], verbose: bool = True) -> list[LabelResult]:
        """Label a list of texts. Logs progress."""
        results = []
        for i, text in enumerate(texts):
            if verbose and i % 50 == 0:
                logger.info(f"Labeling {i}/{len(texts)}...")
            try:
                results.append(self.label(text))
            except Exception as e:
                logger.error(f"Failed to label sample {i}: {e}")
                results.append(None)
        return results
