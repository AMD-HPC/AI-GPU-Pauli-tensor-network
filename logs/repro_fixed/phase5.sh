#!/bin/bash
# After phase 4: rebuild the 2GPU binaries with the cut-row sync fix (2026-11-29) and
# repeat D1 (7x14, chi=60, 5 steps) plus two off-cut centers on 11x11 against 1GPU.
cd /scratch/MPF/CppSim
L=logs/repro_fixed
until grep -q PHASE4_DONE $L/phase4.status 2>/dev/null; do sleep 60; done
make -B PHYS_DIM=4 main_pauli_sweep_2gpu_rect11x11 main_pauli_sweep_2gpu_rect7x14 > $L/phase5_build.out 2>&1
echo "build exit=$? $(date +%F_%T)" >> $L/phase5.status
ROCR_VISIBLE_DEVICES=0,1 ./main_pauli_sweep_2gpu_rect7x14 60 5 1e-3 --center=50 > $L/2gpu_7x14_chi60_s5_syncfix.log 2>&1
echo "7x14 exit=$? $(date +%F_%T)" >> $L/phase5.status
for c in 17 105; do
  ROCR_VISIBLE_DEVICES=2 ./main_pauli_sweep_rect11x11 20 20 1e-3 --center=$c --state=NL > $L/1gpu_chi20_s20_center$c.log 2>&1 &
  ROCR_VISIBLE_DEVICES=0,1 ./main_pauli_sweep_2gpu_rect11x11 20 20 1e-3 --center=$c > $L/2gpu_chi20_s20_center$c.log 2>&1
  wait
  echo "center=$c exit=$? $(date +%F_%T)" >> $L/phase5.status
done
echo "PHASE5_DONE $(date +%F_%T)" >> $L/phase5.status
