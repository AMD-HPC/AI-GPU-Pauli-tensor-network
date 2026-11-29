#!/bin/bash
# After phase 8: the chi=70 2GPU run again with the final binary (cut-row sync fix and the
# TIME line). Purpose: per-phase wall time (gates / diagnostic BP / interleaved BP /
# C(t) BP / measurement) for the showcase case, and a check that the results equal
# 2gpu_chi70_s40.log (run with the binary from before the sync fix).
cd /scratch/MPF/CppSim
L=logs/repro_fixed
until grep -q PHASE8_DONE $L/phase8.status 2>/dev/null; do sleep 60; done
ROCR_VISIBLE_DEVICES=0,1 ./main_pauli_sweep_2gpu_rect11x11 70 40 1e-3 --center=61 \
    > $L/2gpu_chi70_s40_final.log 2> $L/2gpu_chi70_s40_final.err
echo "2gpu chi=70 final exit=$? $(date +%F_%T)" >> $L/phase9.status
echo "PHASE9_DONE $(date +%F_%T)" >> $L/phase9.status
