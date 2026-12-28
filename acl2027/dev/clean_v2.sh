#!/bin/bash
# usage: sbatch clean_v2.sh TASK VICTIM SEED
#SBATCH -p high-gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -c 4
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
TASK=$1; V=$2; SEED=${3:-0}
source "$HOME/projects/miniforge3/etc/profile.d/conda.sh"; conda activate bodega
export HF_HOME="$HOME/projects/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export HF_DATASETS_CACHE=/tmp/hfds_$SLURM_JOB_ID; trap "rm -rf $HF_DATASETS_CACHE" EXIT
export PYTHONPATH="../BODEGA:."
case $V in BiLSTM) MF=BiLSTM-512.pth;; BERT) MF=BERT-512.pth;; GEMMA) MF=GEMMA-512;; esac
cd "$HOME/macabeu"
python -m runs.eval_clean_v2 $TASK $V ../BODEGA/data/$TASK ../BODEGA/data/$TASK/$MF models_train/${TASK}_${V}.pth $HOME/projects/acl2027/clean_v2 --split attack --seed $SEED
