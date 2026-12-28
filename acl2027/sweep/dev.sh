#!/bin/bash
# Dev evaluation of the sweep policies: MACABEU-off vs one attack (or 'clean').
# usage: sbatch dev.sh TASK VICTIM ATTACK|clean
#SBATCH -p high-gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -c 4
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
TASK=$1; V=$2; ATK=$3
source "$HOME/projects/miniforge3/etc/profile.d/conda.sh"; conda activate bodega
export HF_HOME="$HOME/projects/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export HF_DATASETS_CACHE=/tmp/hfds_${SLURM_JOB_ID}; trap "rm -rf $HF_DATASETS_CACHE" EXIT
export PYTHONPATH="../BODEGA:."
case $V in BiLSTM) MF=BiLSTM-512.pth;; BERT) MF=BERT-512.pth;; GEMMA) MF=GEMMA-512;; esac
D=../BODEGA/data/$TASK; M=$D/$MF; R=$HOME/projects/acl2027/${OUTROOT:-sweep/dev}
cd "$HOME/macabeu"
if [ "$ATK" = clean ]; then python ~/projects/acl2027/sweep/clean_off.py $TASK $V $D $M --out $R/clean --glob "${CGLOB:-models_sweep/*}"; exit; fi
for P in ${PDIRS:-models_sweep/*/}; do pt=$(basename $P)
  [ -f $R/$pt/results_${TASK}_False_${ATK}_${V}_rl_defense.txt ] && continue
  python runs/eval_defense_agent.py $TASK $V $D $M $P/${TASK}_${V}.pth $R/$pt --attackers $ATK --semantic_scorer BLEURT --protocol v2 --max_queries 500 --seed 0 --split dev --limit 400
done
