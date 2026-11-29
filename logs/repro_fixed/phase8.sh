#!/bin/bash
# After phase 7: 31x31 seismic (961 qubits) with the generated 2GPU program.
# Smoke test first (chi=4, 2 steps, one center), then bond 195, J=0.8, chi=30, twice.
cd /scratch/MPF/CppSim
L=logs/repro_fixed
until grep -q PHASE7_DONE $L/phase7.status 2>/dev/null; do sleep 60; done
ROCR_VISIBLE_DEVICES=0,1 ./main_pauli_sweep_2gpu_rect31x31 4 2 1e-3 --center=481 > $L/2gpu_31x31_smoke.log 2>&1
echo "smoke exit=$? $(date +%F_%T)" >> $L/phase8.status
for t in 1 2; do
  LOGDIR=$L/seismic_31x31_2gpu/trial_$t bash scripts/run_seismic_period6_31x31_2gpu.sh 195 0.800 $t \
      > $L/seismic_31x31_2gpu_trial_$t.out 2>&1
  echo "seismic31x31 trial=$t exit=$? $(date +%F_%T)" >> $L/phase8.status
done
echo "PHASE8_DONE $(date +%F_%T)" >> $L/phase8.status
