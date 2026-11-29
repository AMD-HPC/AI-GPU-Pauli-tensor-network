#!/bin/bash
# Wave reproduction with the fixed code (QR race fix, n_loc, fixed 2GPU C(t)).
# Phase 1: 11x11, center=61, 40 cycles, cutoff 1e-3, chi = 10 20 30 40.
#   GPU2:   1GPU binary        GPU0+1: 2GPU binary
# Run inside the container:  setsid nohup bash logs/repro_fixed/phase1.sh &
cd /scratch/MPF/CppSim
L=logs/repro_fixed
(
  for chi in 10 20 30 40; do
    ROCR_VISIBLE_DEVICES=2 ./main_pauli_sweep_rect11x11 $chi 40 1e-3 --center=61 --state=NL \
        > $L/1gpu_chi${chi}_s40.log 2>&1
    echo "1gpu chi=$chi exit=$? $(date +%F_%T)" >> $L/phase1.status
  done
) &
(
  for chi in 10 20 30 40; do
    ROCR_VISIBLE_DEVICES=0,1 ./main_pauli_sweep_2gpu_rect11x11 $chi 40 1e-3 --center=61 \
        > $L/2gpu_chi${chi}_s40.log 2> $L/2gpu_chi${chi}_s40.err
    echo "2gpu chi=$chi exit=$? $(date +%F_%T)" >> $L/phase1.status
  done
) &
wait
echo "PHASE1_DONE $(date +%F_%T)" >> $L/phase1.status
