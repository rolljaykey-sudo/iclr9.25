#!/bin/bash
#SBATCH --job-name=comor1check
#SBATCH --account=yushanpan_fyp
#SBATCH --partition=gpudebug
#SBATCH --qos=gpudebug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:55:00
#SBATCH --chdir=/gpfs/work/cpt/jiachenhou23/CoMoR_Tier1
#SBATCH --output=/gpfs/work/cpt/jiachenhou23/CoMoR_Tier1/logs/%x-%j.out
#SBATCH --error=/gpfs/work/cpt/jiachenhou23/CoMoR_Tier1/logs/%x-%j.err
set -euo pipefail
cd /gpfs/work/cpt/jiachenhou23/CoMoR_Tier1
exec bash scripts/train.slurm preflight "$@"
