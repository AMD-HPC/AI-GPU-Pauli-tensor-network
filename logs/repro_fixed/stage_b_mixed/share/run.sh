#!/bin/bash
# How much can a second stream still give once both routines are fast? Upper bound without any
# extra work: identical, independent 1GPU runs sharing ONE card (card 2), both mixed-precision
# routines, 14 steps. chi=40: 1, 2, 3 runs. chi=50: 1, 2 runs.
cd /scratch/MPF/CppSim
L=logs/repro_fixed/stage_b_mixed/share
share() {
  local chi=$1 n=$2 t0=$(date +%s)
  for k in $(seq 1 $n); do
    ROCR_VISIBLE_DEVICES=2 ./main_pauli_sweep_rect11x11 $chi 14 1e-3 --center=61 --state=NL --svd=gram64 --qr=cholesky64 > $L/chi${chi}_n${n}_$k.log 2>&1 &
  done
  wait
  echo "share both-mixed chi=$chi streams=$n wall=$(( $(date +%s) - t0 ))s $(date +%F_%T)" >> $L/status
}
for n in 1 2 3; do share 40 $n; done
for n in 1 2; do share 50 $n; done
echo SHARE_DONE >> $L/status
