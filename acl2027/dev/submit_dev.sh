#!/bin/bash
# usage: submit_dev.sh <victim> <seed> [groups...]
export PATH=/usr/local/slurm/bin:$PATH
V=$1; SEED=$2; shift 2; GROUPS_=${@:-refs mv7 scmv3 ens oracle}
mkdir -p ~/projects/acl2027/dev/logs
for T in PR2 FC HN RD; do for A in DeepWordBug BERTattack PWWS Genetic; do for G in $GROUPS_; do
  sbatch -J dev_${T}_${V}_${A}_${G}_s$SEED ~/projects/acl2027/dev/dev_cell.sh $T $V $A $G $SEED | awk '{print $4}' | tr '\n' ' '
done; done; done; echo
