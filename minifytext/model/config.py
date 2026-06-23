from dataclasses import dataclass, field


@dataclass
class MinifyTextConfig:
    # Backbone encoder — swap to multilingual variant when ready
    backbone_model: str = "answerdotai/ModernBERT-base"

    # Token head: soft relevance score per token (0.0 – 1.0)
    # Improvement over binary keep/discard used in kompress-base
    token_head_hidden: int = 256

    # Span head: 1D CNN for detecting important contiguous regions
    span_cnn_hidden: int = 256
    span_kernel_sizes: list[int] = field(default_factory=lambda: [5, 3])

    # Entity/structure head: flags code tokens, numbers, named entities
    # Forces these to always be preserved regardless of token score
    entity_head_classes: int = 3   # 0=generic, 1=entity/number, 2=code/identifier

    # How much weight to give span scores vs raw token scores
    span_weight: float = 0.4

    # Threshold above which a token is kept at inference time
    # Users can override this for different compression ratios
    default_threshold: float = 0.5

    # Max sequence length (must match backbone)
    max_length: int = 8192

    # Label smoothing for training soft labels
    label_smoothing: float = 0.05
