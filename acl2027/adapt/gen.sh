#!/bin/bash
# Adaptive policy training, one iteration: attack THROUGH the previous policy, merge, retrain.
# usage: sbatch gen.sh TASK VICTIM ITER   (ITER=1 builds on models_train / agent_data_train)
#SBATCH -p high-gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -c 4
#SBATCH --time=7-00:00:00
#SBATCH --requeue
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
TASK=$1; V=$2; IT=$3; PREV=$((IT-1))
source "$HOME/projects/miniforge3/etc/profile.d/conda.sh"; conda activate bodega
export HF_HOME="$HOME/projects/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export HF_DATASETS_CACHE=/tmp/hfds_$SLURM_JOB_ID; trap "rm -rf $HF_DATASETS_CACHE" EXIT
export PYTHONPATH="../BODEGA:."
case $V in BiLSTM) MF=BiLSTM-512.pth;; BERT) MF=BERT-512.pth;; GEMMA) MF=GEMMA-512;; esac
if [ $IT = 1 ]; then PPOL=models_train; PDATA=agent_data_train/${TASK}_${V}.npz; else PPOL=models_adapt$PREV; PDATA=agent_data_adapt$PREV/${TASK}_${V}_merged.npz; fi
D=agent_data_adapt$IT; P=models_adapt$IT
cd "$HOME/macabeu"; mkdir -p $D $P
echo "[adapt it$IT $TASK $V] through $PPOL $(hostname) $(date)"
[ -f $D/${TASK}_${V}.npz ] || python runs/generate_defense_data.py $TASK $V ../BODEGA/data/$TASK ../BODEGA/data/$TASK/$MF $D/ --split train --n_sample 1000 --max_queries 500 --attack_through_policy $PPOL/${TASK}_${V}.pth --skip_clean
python ~/projects/acl2027/adapt/merge.py $PDATA $D/${TASK}_${V}.npz $D/${TASK}_${V}_merged.npz adapt$IT
python runs/train_defense_agent.py $D/${TASK}_${V}_merged.npz $P/${TASK}_${V}.pth
echo "[adapt] DONE $(date)"
