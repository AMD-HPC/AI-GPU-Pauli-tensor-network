#!/bin/bash
# Is one MI100 saturated by a single 1GPU run? Run two identical 11x11 chi=40 jobs at the
# same time on the SAME card (GPU2) and compare their step times with the solo run
# (logs/repro_fixed/1gpu_chi40_s40.log). 14 steps each.
cd /scratch/MPF/CppSim
L=logs/repro_fixed/share_test
ROCR_VISIBLE_DEVICES=2 ./main_pauli_sweep_rect11x11 40 14 1e-3 --center=61 --state=NL > $L/shared_a.log 2>&1 &
ROCR_VISIBLE_DEVICES=2 ./main_pauli_sweep_rect11x11 40 14 1e-3 --center=61 --state=NL > $L/shared_b.log 2>&1 &
wait
echo "DONE $(date +%F_%T)" > $L/status
