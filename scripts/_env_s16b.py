"""Isolate caches and temp directories before importing PyTorch or transformers."""
import os
from pathlib import Path
import sys


def configure():
    sys.dont_write_bytecode=True
    project=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(project))
    out=project/"outputs_stage16b"
    if out.is_symlink():
        raise ValueError("Invalid output root")
    for key in ("TMPDIR","XDG_CACHE_HOME","HF_HOME","TORCH_HOME","TRITON_CACHE_DIR",
                "CUDA_CACHE_PATH","TORCH_EXTENSIONS_DIR","MPLCONFIGDIR"):
        p=(out/".runtime"/key.lower()).resolve()
        if not p.is_relative_to(out):
            raise ValueError(f"Unsafe cache path: {p}")
        p.mkdir(parents=True,exist_ok=True)
        os.environ[key]=str(p)
    os.environ.update(TRANSFORMERS_OFFLINE="1",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
