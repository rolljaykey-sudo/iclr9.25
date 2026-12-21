"""Local, read-only archive consumers for the ACL supplement."""
import onepass_paths as paths
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
OUT = paths.OUTPUT / 'outputs_acl_suppl'
cache = OUT / 'cache'
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                  CUBLAS_WORKSPACE_CONFIG=':4096:8')
