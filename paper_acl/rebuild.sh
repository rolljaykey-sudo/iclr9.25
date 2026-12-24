#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="$(cd ../.. && pwd)"
python_bin="$root/CoMoR/02_llm_diagnostic_experiments/MSE-Router-Qwen2.5-7B/.venv/bin/python"
mkdir -p .cache figures tables
if [[ ! -L .cache/tectonic ]]; then
    ln -sT "$root/.cache/tectonic" .cache/tectonic
fi
[[ "$(readlink -f .cache/tectonic)" == "$root/.cache/tectonic" ]]
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.cache/mpl" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.cache"
"$python_bin" -B build_tables.py
"$python_bin" -B generate_figures.py
"$root/.local/bin/tectonic" --only-cached --keep-logs --keep-intermediates main.tex
"$python_bin" -B audit_paper.py
