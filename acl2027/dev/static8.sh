#!/bin/bash
# Complementarity study: every candidate defence, statically, against one attack, with per-example output.
# usage: sbatch static8.sh TASK VICTIM ATTACK [SEED]
#SBATCH -p high-gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -c 4
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
TASK=$1; V=$2; ATK=$3; SEED=${4:-0}; N=${N:-400}
R=$HOME/projects/acl2027/dev/s$SEED/static8
source "$HOME/projects/miniforge3/etc/profile.d/conda.sh"
case $ATK in TextFooler|PSO|Mixed) conda activate bodega_atk;; *) conda activate bodega;; esac
export HF_HOME="$HOME/projects/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export HF_DATASETS_CACHE=/tmp/hfds_${SLURM_JOB_ID:-$$}; trap "rm -rf $HF_DATASETS_CACHE" EXIT
case $V in BiLSTM) MF=BiLSTM-512.pth;; BERT) MF=BERT-512.pth;; GEMMA) MF=GEMMA-512;; esac
cd "$HOME/BODEGA"; export PYTHONPATH="."
B="--semantic_scorer BLEURT --max_queries 500 --seed $SEED --per_example --split dev --limit $N --defense_seed 42"
echo "[static8 $TASK $V $ATK s$SEED] $(hostname) $(date)"
# the 8 MACABEU actions, then two candidates for a larger action space
for D in none:0 spellcheck:0 unicode:0 majority_vote:3 majority_vote:7 discretize:0 spellcheck_mv:3 char_noise:0.10 char_masking:0.10 unicode_mv:3; do
  name=${D%%:*}; p=${D##*:}
  python runs/attack.py $TASK false $ATK $V data/$TASK data/$TASK/$MF $R/${name}_$p --defense $name --defense_param $p $B
done
echo "[static8] DONE $(date)"
