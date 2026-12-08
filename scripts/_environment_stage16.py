"""Configure an offline Stage 1.6 process before importing torch or transformers."""
import os
from pathlib import Path
import sys

def configure():
    sys.dont_write_bytecode = True
    project = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project))
    root = project / "outputs_stage16"
    if root.is_symlink():
        raise ValueError("Unexpected symlink at outputs_stage16")
    for key in ("TMPDIR","XDG_CACHE_HOME","HF_HOME","TORCH_HOME","TRITON_CACHE_DIR",
                "CUDA_CACHE_PATH","TORCH_EXTENSIONS_DIR","MPLCONFIGDIR"):
        path = (root/".runtime"/key.lower()).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Unsafe runtime directory")
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(TRANSFORMERS_OFFLINE="1",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
