"""Version-isolated dispatch. The Qwen 1.8B environment predates Qwen2."""
import onepass_paths as paths
from pathlib import Path

MODEL_ROOT = paths.MODELS / "Qwen"
DIRECTORIES = {"qwen18": MODEL_ROOT / "Qwen-1_8B", "qwen25_7b": MODEL_ROOT / "Qwen2.5-7B"}


def load_tokenizer(backbone):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(DIRECTORIES[backbone], local_files_only=True,
                                         trust_remote_code=(backbone == "qwen18"),
                                         use_fast=(backbone == "qwen25_7b"))


def load_backend(backbone, device):
    if backbone == "qwen18":
        from .qwen18 import load
    elif backbone == "qwen25_7b":
        from .qwen25 import load
    else:
        raise ValueError(f"Unknown backbone {backbone!r}")
    return load(DIRECTORIES[backbone], device)
