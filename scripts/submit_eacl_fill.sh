#!/bin/bash
# Submit the 11 missing Gemma cells (blocks A + B).
# With a 5-GPU QOS cap SLURM starts jobs in submission order.
#
#   B: MACABEU-estimated (mv7/hard) on Gemma -> 4 cells   (Piotr: "crucial")
#   A: HN-Gemma hole in Table 1  -> offline x3 + oracle x4
#
# Order is by priority under the old cluster's official shutdown (2026-12-01),
# not pure longest-first: estimated first so it surely finishes in time; the
# longest offline cell takes the 5th GPU now (it cannot finish otherwise);
# then oracle (short), then the remaining offline cells, which may have to be
# continued from their checkpoints on the new cluster.
# Expected durations (days) from measured sibling cells; wide uncertainty.
cd "$HOME/macabeu" || exit 1
CELLS=(
  "estimated HN PWWS        ~10"
  "estimated RD BERTattack  ~5-8"
  "estimated RD PWWS        ~4-7"
  "estimated RD Genetic     ~4-7"
  "offline   HN BERTattack  ~20"
  "oracle    HN BERTattack  ~7"
  "oracle    HN PWWS        ~7"
  "oracle    HN Genetic     ~6"
  "oracle    HN DeepWordBug ~2"
  "offline   HN PWWS        ~15-20"
  "offline   HN Genetic     ~10-18"
)
for c in "${CELLS[@]}"; do
  read -r MODE TASK ATTACK EST <<<"$c"
  NAME="e_${MODE:0:3}_${TASK}_${ATTACK}"
  out=$(sbatch -J "$NAME" --export=ALL,MODE="$MODE",TASK="$TASK",ATTACK="$ATTACK" scripts/slurm_eacl_fill.sh)
  printf "%-28s %-6s %s\n" "$NAME" "$EST d" "$out"
done
echo
squeue -u "$USER" -o "%.10i %.24j %.3t %.10M %.8N %R"
