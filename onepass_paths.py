"""Paths for a local checkout. All defaults are relative to the extraction."""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent

def root(key, default):
    return Path(os.environ.get('ONEPASS_'+key+'_ROOT', BASE/default)).expanduser().resolve()

MODELS = root('MODEL','models')
DATA = root('DATA','data')
OUTPUT = root('OUTPUT','runs')
REPORTS = root('REPORTS','reports')
