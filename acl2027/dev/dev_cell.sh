#!/bin/bash
# Dev-split model selection for Estimated (ACL 2027). One job = one (task, victim, attack, group).
# group: mv7 | scmv3 | ens | oracle  -> the 4 exploration variants of that label source
#        refs                         -> none, sc_mv@3 (static) and MACABEU-off
#SBATCH -p high-gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -c 4
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
TASK=$1; V=$2; ATK=$3; GROUP=$4; SEED=${5:-0}; N=${N:-400}
R=$HOME/projects/acl2027/dev${POLTAG}/s$SEED
source "$HOME/projects/miniforge3/etc/profile.d/conda.sh"
case $ATK in TextFooler|PSO|Mixed) conda activate bodega_atk;; *) conda activate bodega;; esac
export HF_HOME="$HOME/projects/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="../BODEGA:." PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
# private datasets cache: concurrent jobs sharing one cache sometimes fail with Cannot find data file
export HF_DATASETS_CACHE=/tmp/hfds_${SLURM_JOB_ID:-$$}; trap "rm -rf $HF_DATASETS_CACHE" EXIT
case $V in BiLSTM) MF=BiLSTM-512.pth;; BERT) MF=BERT-512.pth;; GEMMA) MF=GEMMA-512;; esac
D=../BODEGA/data/$TASK; M=$D/$MF; POL=${POLDIR:-models}/${TASK}_${V}.pth
COMMON="--semantic_scorer BLEURT --protocol v2 --max_queries 500 --seed $SEED --split dev --limit $N"
cd "$HOME/macabeu"
echo "[dev $TASK $V $ATK $GROUP s$SEED] $(hostname) $(date)"
if [ "$GROUP" = off ]; then
  python runs/eval_defense_agent.py $TASK $V $D $M $POL $R/off --attackers $ATK $COMMON
elif [ "$GROUP" = refs ]; then
  python runs/eval_defense_agent.py $TASK $V $D $M $POL $R/off --attackers $ATK $COMMON
  cd "$HOME/BODEGA"; export PYTHONPATH="."
  B="--semantic_scorer BLEURT --max_queries 500 --seed $SEED --per_example --split dev --limit $N"
  python runs/attack.py $TASK false $ATK $V data/$TASK data/$TASK/$MF $R/none --defense none $B
  python runs/attack.py $TASK false $ATK $V data/$TASK data/$TASK/$MF $R/scmv3 --defense spellcheck_mv --defense_param 3 --defense_seed $((42+SEED)) $B
else
  LS="--label_source $GROUP --reward_mode hard"
  for VAR in ${VARS:-q x1 x02 g}; do
    case $VAR in
      q)   X="";;
      x1)  X="--explore_mode example";;
      x02) X="--explore_mode example --max_eps 0.2";;
      g)   X="--max_eps 0 --min_eps 0";;
      cf)  X="--max_eps 0 --min_eps 0 --update_mode all";;
    esac
    python runs/eval_online.py $TASK $V $D $M $R/${GROUP}_$VAR --attackers $ATK --pretrained $POL $LS $X $COMMON
  done
fi
echo "[dev] DONE $(date)"
