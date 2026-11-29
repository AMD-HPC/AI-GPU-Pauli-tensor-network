#!/bin/bash
# After phase 5: 7x7 kick model at chi=60, 40 steps (C9: does the |C(t)| plateau near
# step 20 move with the lattice size when chi is large?).
cd /scratch/MPF/CppSim
L=logs/repro_fixed
until grep -q PHASE5_DONE $L/phase5.status 2>/dev/null; do sleep 60; done
ROCR_VISIBLE_DEVICES=2 ./main_pauli_sweep_rect7x7 60 40 1e-3 --center=25 --state=NL > $L/1gpu_7x7_chi60_s40.log 2>&1
echo "7x7 chi=60 exit=$? $(date +%F_%T)" >> $L/phase6.status
echo "PHASE6_DONE $(date +%F_%T)" >> $L/phase6.status
