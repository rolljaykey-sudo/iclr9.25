#!/usr/bin/env bash
#SBATCH --job-name=comor-pure-a800
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpua800
#SBATCH --qos=1a800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --chdir=/gpfs/work/cpt/jiachenhou23/CoMoR_v2
#SBATCH --output=/gpfs/work/cpt/jiachenhou23/CoMoR_v2/outputs_stage3_pure/logs/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/jiachenhou23/CoMoR_v2/outputs_stage3_pure/logs/%x-%j.err

set -euo pipefail
cd /gpfs/work/cpt/jiachenhou23/CoMoR_v2
mkdir -p outputs_stage3_pure/logs
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py="/gpfs/work/cpt/jiachenhou23/CoMoR/02_llm_diagnostic_experiments/MSE-Router-Qwen2.5-7B/.venv/bin/python"
case "${COMBO:-2}" in
    1) script=scripts/run_s3_pure_combo1.py ;;
    2) script=scripts/run_s3_pure_combo2.py ;;
    *) echo "COMBO must be 1 or 2" >&2; exit 2 ;;
esac
exec "$py" -B "$script" --datasets "${DATASETS:-mosi,sims,simsv2,mosei}"
