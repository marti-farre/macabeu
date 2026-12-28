#!/bin/bash
# Run commands against a pplx-decider server started inside the same job.
# usage: sbatch [-J name] with_server.sh <cmd-file>   (each line of cmd-file is run in BODEGA or macabeu)
#SBATCH -p high-gpu
#SBATCH --gres=gpu:3
#SBATCH --mem=160G
#SBATCH -c 8
#SBATCH --time=7-00:00:00
#SBATCH --requeue
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
CMDS=$1
source "$HOME/projects/miniforge3/etc/profile.d/conda.sh"
export HF_HOME="$HOME/projects/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export HF_DATASETS_CACHE=/tmp/hfds_${SLURM_JOB_ID}
export DECIDER_PORT=$((20000 + SLURM_JOB_ID % 20000))
IFS=, read -ra G <<< "$CUDA_VISIBLE_DEVICES"
SLOG=$HOME/projects/acl2027/decider/logs/server_${SLURM_JOB_ID}.log
conda activate decider
CUDA_VISIBLE_DEVICES=${G[0]},${G[1]} python $HOME/projects/acl2027/decider/decider_server.py --port $DECIDER_PORT --batch_size ${DEC_BS:-8} > $SLOG 2>&1 &
SPID=$!; trap "kill $SPID 2>/dev/null; rm -rf $HF_DATASETS_CACHE" EXIT
for i in $(seq 1 120); do grep -q READY $SLOG && break; kill -0 $SPID 2>/dev/null || { echo "server died"; tail -20 $SLOG; exit 1; }; sleep 10; done
grep READY $SLOG
conda deactivate
export CUDA_VISIBLE_DEVICES=${G[2]}
while IFS= read -r line; do
  [ -z "$line" ] && continue; [[ "$line" == \#* ]] && continue
  env_name=bodega; case "$line" in *TextFooler*|*PSO*|*Mixed*) env_name=bodega_atk;; esac
  conda activate $env_name
  echo "[cmd] $line  ($(date +%H:%M:%S))"
  ( eval "$line" )
  echo "[cmd] exit=$? ($(date +%H:%M:%S)) stats=$(curl -s -X POST -d "{}" http://127.0.0.1:$DECIDER_PORT/stats)"
  conda deactivate
done < "$CMDS"
echo "[with_server] DONE"
