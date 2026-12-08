"""Keep interpreter, Hugging Face and temporary caches beneath this experiment."""
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def local_runtime():
    sys.dont_write_bytecode = True
    root = PROJECT / ".runtime"
    for key, location in {"TMPDIR": "tmp", "XDG_CACHE_HOME": "cache", "HF_HOME": "hf",
                          "TORCH_HOME": "torch", "TRITON_CACHE_DIR": "triton",
                          "CUDA_CACHE_PATH": "cuda", "TORCH_EXTENSIONS_DIR": "extensions"}.items():
        path = root / location
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
