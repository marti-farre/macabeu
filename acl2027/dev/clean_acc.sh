#!/bin/bash
#SBATCH -p high-gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -c 4
#SBATCH --time=06:00:00
#SBATCH -J clean_acc
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
source "$HOME/projects/miniforge3/etc/profile.d/conda.sh"; conda activate bodega
export HF_HOME="$HOME/projects/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export HF_DATASETS_CACHE=/tmp/hfds_$SLURM_JOB_ID
cd "$HOME/BODEGA"; PYTHONPATH=. python ~/projects/acl2027/dev/clean_acc.py
