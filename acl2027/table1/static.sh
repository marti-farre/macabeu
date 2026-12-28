#!/bin/bash
# Table 1 (v2 protocol), static rows: the 8 defences of the paper on the ATTACK split.
# usage: sbatch static.sh TASK VICTIM ATTACK SEED
#SBATCH -p high-gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -c 4
#SBATCH --time=7-00:00:00
#SBATCH --requeue
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
TASK=$1; V=$2; ATK=$3; SEED=$4
R=$HOME/projects/acl2027/table1/s$SEED/static
source "$HOME/projects/miniforge3/etc/profile.d/conda.sh"
case $ATK in TextFooler|PSO|Mixed) conda activate bodega_atk;; *) conda activate bodega;; esac
export HF_HOME="$HOME/projects/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export HF_DATASETS_CACHE=/tmp/hfds_${SLURM_JOB_ID}; trap "rm -rf $HF_DATASETS_CACHE" EXIT
case $V in BiLSTM) MF=BiLSTM-512.pth;; BERT) MF=BERT-512.pth;; GEMMA) MF=GEMMA-512;; esac
cd "$HOME/BODEGA"; export PYTHONPATH="."
B="--semantic_scorer BLEURT --max_queries 500 --seed $SEED --per_example --defense_seed $((42+SEED))"
echo "[t1-static $TASK $V $ATK s$SEED] $(hostname) $(date)"
for D in ${DEFS:-none:0 spellcheck:0 unicode:0 discretize:0 majority_vote:3 majority_vote:7 spellcheck_mv:3 char_noise:0.10}; do
  name=${D%%:*}; p=${D##*:}
  python runs/attack.py $TASK false $ATK $V data/$TASK data/$TASK/$MF $R/${name}_$p --defense $name --defense_param $p $B
done
echo "[t1-static] DONE $(date)"
