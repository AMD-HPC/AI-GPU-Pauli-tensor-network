#!/bin/bash
# After phase 3: F3, chi dependence of the seismic ratio on 16x32 (bond 200, J=0.8, 3 steps).
# chi=40 is the standard run (logs/repro_fixed/seismic_16x32/trial_1).
cd /scratch/MPF/CppSim
L=logs/repro_fixed
until grep -q PHASE3_DONE $L/phase23.status 2>/dev/null; do sleep 60; done
for chi in 10 20 30; do
  LOGDIR=$L/seismic_16x32_chi$chi/trial_1 bash scripts/run_seismic_period6_chi_16x32.sh 200 0.800 1 $chi 0.9 \
      > $L/seismic_16x32_chi${chi}_trial_1.out 2>&1
  echo "seismic16x32 chi=$chi exit=$? $(date +%F_%T)" >> $L/phase4.status
done
echo "PHASE4_DONE $(date +%F_%T)" >> $L/phase4.status
