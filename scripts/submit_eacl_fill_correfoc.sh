#!/bin/bash
# Submit the 6 cells queued on the old cluster (QOS 5-GPU cap there) + offline HN-BERTattack.
cd "$HOME/macabeu" || exit 1
# Correfoc is 1.4-1.9x faster than the old cluster (same PR2 cells, 11/11/2026),
# so offline HN-BERTattack (~20 d there, past the 1/12 shutdown) restarts here too.
CELLS=(
  "offline   HN BERTattack  ~11-14"
  "offline   HN PWWS        ~15-20"
  "offline   HN Genetic     ~10-18"
  "oracle    HN BERTattack  ~7"
  "oracle    HN PWWS        ~7"
  "oracle    HN Genetic     ~6"
  "oracle    HN DeepWordBug ~2"
)
for c in "${CELLS[@]}"; do
  read -r MODE TASK ATTACK EST <<<"$c"
  NAME="e_${MODE:0:3}_${TASK}_${ATTACK}"
  out=$(sbatch -J "$NAME" --export=ALL,MODE="$MODE",TASK="$TASK",ATTACK="$ATTACK" scripts/slurm_eacl_fill_correfoc.sh)
  printf "%-28s %-8s %s\n" "$NAME" "$EST d" "$out"
done
echo; squeue -u "$USER" -o "%.10i %.24j %.3t %.10M %.10N %R"
