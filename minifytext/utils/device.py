import torch


def get_device() -> torch.device:
    """Returns the best available device: CUDA > MPS (Apple Silicon) > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_dtype(device: torch.device) -> torch.dtype:
    """
    BF16 is supported on both CUDA (A100/H100) and Apple MPS (M-series).
    Falls back to FP32 on plain CPU.
    """
    if device.type in ("cuda", "mps"):
        return torch.bfloat16
    return torch.float32


def get_attn_implementation(device: torch.device) -> str:
    """
    Flash Attention 2 only works on CUDA (A100 / H100).
    MPS and CPU must use the standard eager implementation.
    """
    if device.type == "cuda":
        # Check if flash-attn package is installed
        try:
            import flash_attn  # noqa: F401
            return "flash_attention_2"
        except ImportError:
            return "sdpa"
    return "eager"


def get_dataloader_workers(device: torch.device) -> int:
    """
    MPS + multiprocessing has known issues in PyTorch.
    Use 0 workers on MPS to avoid crashes.
    """
    if device.type == "mps":
        return 0
    return 4


def device_info(device: torch.device) -> dict:
    info = {
        "device": str(device),
        "dtype": str(get_dtype(device)),
        "attn_implementation": get_attn_implementation(device),
        "dataloader_workers": get_dataloader_workers(device),
    }
    if device.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    elif device.type == "mps":
        info["chip"] = "Apple Silicon (MPS)"
    return info
