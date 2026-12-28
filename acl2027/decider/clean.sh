#!/bin/bash
# Clean accuracy of pplx-decider-v1.1-27b on BODEGA (2 x L40S: bf16 weights do not fit one).
#SBATCH -p high-gpu
#SBATCH --gres=gpu:2
#SBATCH --mem=120G
#SBATCH -c 8
#SBATCH --time=10:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
source "$HOME/projects/miniforge3/etc/profile.d/conda.sh"; conda activate decider
export HF_HOME="$HOME/projects/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
cd ~/projects/acl2027/decider
python decider_clean.py --split "${SPLIT:-dev}" --n 400 --prompt ${PROMPTS:-A B}
