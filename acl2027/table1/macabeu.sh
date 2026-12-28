#!/bin/bash
# Table 1 (v2 protocol), MACABEU rows on the ATTACK split, policies trained on the TRAIN split.
# usage: sbatch macabeu.sh TASK VICTIM ATTACK SEED
#SBATCH -p high-gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -c 4
#SBATCH --time=14-00:00:00
#SBATCH --requeue
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
TASK=$1; V=$2; ATK=$3; SEED=$4
R=$HOME/projects/acl2027/table1/s$SEED/macabeu
source "$HOME/projects/miniforge3/etc/profile.d/conda.sh"
case $ATK in TextFooler|PSO|Mixed) conda activate bodega_atk;; *) conda activate bodega;; esac
export HF_HOME="$HOME/projects/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export HF_DATASETS_CACHE=/tmp/hfds_${SLURM_JOB_ID}; trap "rm -rf $HF_DATASETS_CACHE" EXIT
export PYTHONPATH="../BODEGA:."
case $V in BiLSTM) MF=BiLSTM-512.pth;; BERT) MF=BERT-512.pth;; GEMMA) MF=GEMMA-512;; esac
D=../BODEGA/data/$TASK; M=$D/$MF; POL=models_train/${TASK}_${V}.pth
C="--semantic_scorer BLEURT --protocol v2 --max_queries 500 --seed $SEED"
cd "$HOME/macabeu"
echo "[t1-macabeu $TASK $V $ATK s$SEED] $(hostname) $(date)"
[ -f $R/off/results_${TASK}_False_${ATK}_${V}_rl_defense.txt ] || python runs/eval_defense_agent.py $TASK $V $D $M $POL $R/off --attackers $ATK $C
for VAR in ${VARS:-oracle_g mv7_g oracle_q mv7_q}; do
  LS=${VAR%_*}; X=""; [ ${VAR#*_} = g ] && X="--max_eps 0 --min_eps 0"
  [ -f $R/$VAR/results_${TASK}_False_${ATK}_${V}_online_rl.txt ] && continue
  python runs/eval_online.py $TASK $V $D $M $R/$VAR --attackers $ATK --pretrained $POL --label_source $LS --reward_mode hard $X $C --checkpoint_dir $R/ck_$VAR
done
echo "[t1-macabeu] DONE $(date)"
