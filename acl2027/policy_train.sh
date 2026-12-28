#!/bin/bash
# Regenerate MACABEU's offline training data on the TRAIN split and retrain the policy.
# usage: sbatch policy_train.sh TASK VICTIM   -> macabeu/agent_data_train/, macabeu/models_train/
#SBATCH -p high-gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -c 4
#SBATCH --time=7-00:00:00
#SBATCH --requeue
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
TASK=$1; V=$2; N=${N:-1000}
source "$HOME/projects/miniforge3/etc/profile.d/conda.sh"; conda activate bodega
export HF_HOME="$HOME/projects/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export HF_DATASETS_CACHE=/tmp/hfds_$SLURM_JOB_ID; trap "rm -rf $HF_DATASETS_CACHE" EXIT
export PYTHONPATH="../BODEGA:."
case $V in BiLSTM) MF=BiLSTM-512.pth;; BERT) MF=BERT-512.pth;; GEMMA) MF=GEMMA-512;; esac
cd "$HOME/macabeu"; mkdir -p agent_data_train models_train
echo "[policy_train $TASK $V N=$N] $(hostname) $(date)"
[ -f agent_data_train/${TASK}_${V}.npz ] || python runs/generate_defense_data.py $TASK $V ../BODEGA/data/$TASK ../BODEGA/data/$TASK/$MF agent_data_train/ --split train --n_sample $N --max_queries 500
python runs/train_defense_agent.py agent_data_train/${TASK}_${V}.npz models_train/${TASK}_${V}.pth
echo "[policy_train] DONE $(date)"
