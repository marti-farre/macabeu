#!/bin/bash
# Table 1 XARELLO column: pretrained XARELLO (its own protocol: targeted, class 1) vs every row.
# usage: sbatch xarello.sh TASK VICTIM SEED [ROWS...]
#SBATCH -p high-gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -c 4
#SBATCH --time=14-00:00:00
#SBATCH --requeue
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
TASK=$1; V=$2; SEED=$3; shift 3
ROWS=${@:-none:0 spellcheck:0 unicode:0 discretize:0 majority_vote:3 majority_vote:7 spellcheck_mv:3 char_noise:0.10 off oracle_g mv7_g oracle_q mv7_q}
R=$HOME/projects/acl2027/table1/s$SEED/xarello
source "$HOME/projects/miniforge3/etc/profile.d/conda.sh"; conda activate bodega
export HF_HOME="$HOME/projects/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export HF_DATASETS_CACHE=/tmp/hfds_${SLURM_JOB_ID}; trap "rm -rf $HF_DATASETS_CACHE" EXIT
export PYTHONPATH="$HOME/BODEGA" BODEGA_PATH="$HOME/BODEGA"
case $V in GEMMA) M=$HOME/BODEGA/data/$TASK/GEMMA-512;; *) M=$HOME/BODEGA/data/$TASK/${V}-512.pth;; esac
POL=$HOME/macabeu/models_train/${TASK}_${V}.pth
DS=$((42+SEED))
cd "$HOME/xarello"
echo "[t1-xarello $TASK $V s$SEED] $(hostname) $(date)"
for row in $ROWS; do
  case $row in
    off) A="--defense macabeu --defense_policy $POL";;
    oracle_g|mv7_g|oracle_q|mv7_q)
      LS=${row%_*}; X=""; [ ${row#*_} = g ] && X="--max_eps 0 --min_eps 0"
      A="--defense macabeu_online --defense_policy $POL --label_source $LS --reward_mode hard $X --online_hook v2";;
    *) A="--defense ${row%%:*} --defense_param ${row##*:}";;
  esac
  d=${row//:/_}; mkdir -p $R/$d
  echo "[row $row] $(date +%H:%M:%S)"
  python -m evaluation.attack $TASK true XARELLO $V $HOME/BODEGA/data/$TASK $M $R/$d $A --defense_seed $DS --semantic_scorer BLEURT
done
echo "[t1-xarello] DONE $(date)"
