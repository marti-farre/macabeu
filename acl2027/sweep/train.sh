#!/bin/bash
# Trade-off sweep: retrain the offline policy with different clean weights / cost scales (CPU).
# usage: sbatch train.sh TASK VICTIM  -> macabeu/models_sweep/cw<w>_cs<c>/<TASK>_<VICTIM>.pth
#SBATCH -p high-cpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
TASK=$1; V=$2
source "$HOME/projects/miniforge3/etc/profile.d/conda.sh"; conda activate bodega
export PYTHONPATH="../BODEGA:." PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
cd "$HOME/macabeu"
for CW in 0.1 0.25 0.5 1 2 4; do for CS in 0 1; do
  O=models_sweep/cw${CW}_cs${CS}; mkdir -p $O
  [ -f $O/${TASK}_${V}.pth ] || python runs/train_defense_agent.py agent_data_train/${TASK}_${V}.npz $O/${TASK}_${V}.pth --clean_weight $CW --cost_scale $CS > $O/${TASK}_${V}.log 2>&1
  echo "$CW $CS $(grep "Best model" $O/${TASK}_${V}.log)"
done; done
