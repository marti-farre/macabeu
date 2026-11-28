#!/bin/bash
# One resumable Gemma cell for the EACL camera-ready / resubmission grid.
# CORREFOC version (UPF SCC, new cluster). Identical python commands to
# slurm_eacl_fill.sh; only the SLURM resources and the environment differ.
#
#   MODE=offline   -> MACABEU-off        (results/offline/)          [as slurm_macabeu_fill_gemma.sh]
#   MODE=oracle    -> MACABEU-oracle     (results/online/)           [as slurm_macabeu_fill_gemma.sh]
#   MODE=estimated -> MACABEU-estimated  (results/online_true_hard/) [as slurm_macabeu_online_hard_gemma.sh]
#
# The python commands are those of the original scripts, plus --checkpoint_dir.
# Robustness for multi-week cells:
#   * --requeue          : a NODE_FAIL puts the job back in the queue
#   * --signal=B:USR1@900: 15 min before the time limit the job submits its own continuation
#     (high-gpu has no MaxTime; 30 days is just a safety net)
#   * state is checkpointed at example boundaries, so a restart resumes exactly where it stopped
#   * if the result file already exists the job exits without doing anything
#
# Submit (from ~/macabeu):
#   sbatch -J e_off_HN_BERTattack --export=ALL,MODE=offline,TASK=HN,ATTACK=BERTattack scripts/slurm_eacl_fill_correfoc.sh
#
#SBATCH -p high-gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH -c 4
#SBATCH --time=30-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH --open-mode=append
#SBATCH -o logs/eacl_%x_%j.out
#SBATCH -e logs/eacl_%x_%j.err

set -u
export PATH="/usr/local/slurm/bin:$PATH"   # sbatch for the self-resubmission
MODE="${MODE:?MODE must be offline|oracle|estimated}"
TASK="${TASK:?}"
ATTACK="${ATTACK:?}"
VICTIM=GEMMA
RESUB="${RESUB:-0}"
MAX_RESUB=4
SCRIPT="$HOME/macabeu/scripts/slurm_eacl_fill_correfoc.sh"

cd "$HOME/macabeu"
DATA_PATH="../BODEGA/data/$TASK"
MODEL_PATH="../BODEGA/data/$TASK/${VICTIM}-512"
POLICY_FILE="models/${TASK}_${VICTIM}.pth"
CKPT_DIR="checkpoints/eacl"

case "$MODE" in
  offline)   OUT_DIR=results/offline/;          RES="results/offline/results_${TASK}_False_${ATTACK}_${VICTIM}_rl_defense.txt" ;;
  oracle)    OUT_DIR=results/online/;           RES="results/online/results_${TASK}_False_${ATTACK}_${VICTIM}_online_rl.txt" ;;
  estimated) OUT_DIR=results/online_true_hard;  RES="results/online_true_hard/results_${TASK}_False_${ATTACK}_${VICTIM}_online_rl.txt" ;;
  *) echo "unknown MODE=$MODE"; exit 2 ;;
esac

echo "=== EACL FILL | $MODE | $TASK | $VICTIM | $ATTACK | job=${SLURM_JOB_ID:-?} restart=${SLURM_RESTART_COUNT:-0} resub=$RESUB | $(hostname) | $(date) ==="

if [ -f "$RES" ]; then
  echo "Result already present ($RES) - nothing to do."
  exit 0
fi
[ -f "$POLICY_FILE" ] || { echo "ERROR: policy not found: $POLICY_FILE"; exit 1; }

# Env recreated from the old cluster's pip freeze (same Python 3.10, torch 2.7.1+cu118).
source "$HOME/projects/miniforge3/etc/profile.d/conda.sh"
conda activate bodega || { echo "ERROR: conda activate failed on $(hostname)"; exit 1; }
# Models come from the HF cache copied from the old cluster (gemma-2b is gated: no download).
export HF_HOME="$HOME/projects/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi -L 2>/dev/null | head -1
export PYTHONPATH="../BODEGA:."
# Fixed hash seed: set/dict iteration order (e.g. WordNet synonym sets) is then the
# same across restarts, so a resumed run continues exactly like an uninterrupted one.
export PYTHONHASHSEED=0
export PYTHONUNBUFFERED=1   # live logs
mkdir -p "$OUT_DIR" "$CKPT_DIR" logs

resubmit() {
  if [ "$RESUB" -ge "$MAX_RESUB" ]; then
    echo "[$(date)] time limit approaching, but MAX_RESUB=$MAX_RESUB reached: NOT resubmitting"
    return
  fi
  echo "[$(date)] time limit approaching: submitting continuation (resub $((RESUB+1)))"
  sbatch -J "${SLURM_JOB_NAME}" --dependency=afterany:"$SLURM_JOB_ID" \
         --export=ALL,MODE="$MODE",TASK="$TASK",ATTACK="$ATTACK",RESUB=$((RESUB+1)) "$SCRIPT"
}
trap resubmit USR1

case "$MODE" in
  offline)
    python runs/eval_defense_agent.py \
        "$TASK" "$VICTIM" "$DATA_PATH" "$MODEL_PATH" "$POLICY_FILE" "$OUT_DIR" \
        --attackers "$ATTACK" --semantic_scorer BLEURT \
        --checkpoint_dir "$CKPT_DIR" --chunk_size 2 &
    ;;
  oracle)
    python runs/eval_online.py \
        "$TASK" "$VICTIM" "$DATA_PATH" "$MODEL_PATH" "$OUT_DIR" \
        --pretrained "$POLICY_FILE" --attackers "$ATTACK" --semantic_scorer BLEURT \
        --checkpoint_dir "$CKPT_DIR" &
    ;;
  estimated)
    python runs/eval_online.py \
        "$TASK" "$VICTIM" "$DATA_PATH" "$MODEL_PATH" "$OUT_DIR" \
        --attackers "$ATTACK" --pretrained "$POLICY_FILE" \
        --label_source mv7 --reward_mode hard --semantic_scorer BLEURT \
        --checkpoint_dir "$CKPT_DIR" &
    ;;
esac
PID=$!

# Wait for python; a trapped USR1 interrupts `wait`, so keep waiting while it lives.
while :; do
  wait "$PID"; RC=$?
  kill -0 "$PID" 2>/dev/null && continue
  break
done

if [ -f "$RES" ]; then
  echo "=== DONE: $RES | $(date) ==="
else
  echo "=== python exited rc=$RC without a result file | $(date) ==="
fi
exit $RC
