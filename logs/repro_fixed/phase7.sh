#!/bin/bash
# After phases 5 and 6 (needs all three GPUs): seismic 32x32 (1024 qubits, bond 200, J=0.8)
# at chi = 10, 20, 40, to go with the standard chi=30 trials (seismic_32x32/trial_1..3),
# then one more standard chi=30 trial with the final binaries.
cd /scratch/MPF/CppSim
L=logs/repro_fixed
until grep -q PHASE5_DONE $L/phase5.status 2>/dev/null && grep -q PHASE6_DONE $L/phase6.status 2>/dev/null; do sleep 60; done
for chi in 10 20 40; do
  CHI=$chi LOGDIR=$L/seismic_32x32_chi$chi/trial_1 bash scripts/run_seismic_period6_32x32.sh 200 0.800 1 \
      > $L/seismic_32x32_chi${chi}_trial_1.out 2>&1
  echo "seismic32x32 chi=$chi exit=$? $(date +%F_%T)" >> $L/phase7.status
done
LOGDIR=$L/seismic_32x32/trial_4 bash scripts/run_seismic_period6_32x32.sh 200 0.800 4 > $L/seismic_32x32_trial_4.out 2>&1
echo "seismic32x32 chi=30 trial=4 exit=$? $(date +%F_%T)" >> $L/phase7.status
echo "PHASE7_DONE $(date +%F_%T)" >> $L/phase7.status
