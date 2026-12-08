"""Place all new runtime caches below the Stage 1.5 output tree."""
import os
from pathlib import Path
import sys


def local_runtime15():
    project = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project))
    sys.dont_write_bytecode = True
    output = project / "outputs_stage15"
    if output.is_symlink():
        raise ValueError("Stage 1.5 output root must not be a symlink")
    for key, name in {"TMPDIR":"tmp", "XDG_CACHE_HOME":"xdg", "HF_HOME":"hf",
                      "TORCH_HOME":"torch", "TRITON_CACHE_DIR":"triton", "CUDA_CACHE_PATH":"cuda",
                      "TORCH_EXTENSIONS_DIR":"extensions"}.items():
        path = (output / ".runtime" / name).resolve()
        if not path.is_relative_to(output):
            raise ValueError("Unsafe runtime cache path")
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
