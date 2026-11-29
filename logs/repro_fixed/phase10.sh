#!/bin/bash
# Timing cross-checks on GPU2 (one MI100), in parallel with phase 9 (GPU0+1):
#  a) the Ising program of the MI355 logs (include/main.cpp, today's headers), same
#     arguments as logs/mi355x_20260519/11x11_chi050.log: 11x11, chi=50, cutoff 1e-11
#  b) same at chi=60 (the MI355 set has chi=50 and 70; 70 does not fit on one MI100)
#  c) our kick-model 1GPU program at chi=50 with cutoff 1e-11 instead of 1e-3, to see
#     how much the cutoff changes the work at the same nominal chi
cd /scratch/MPF/CppSim
L=logs/repro_fixed
until grep -q PHASE8_DONE $L/phase8.status 2>/dev/null; do sleep 60; done
ROCR_VISIBLE_DEVICES=2 ./main_ising_20261129 11 11 50 40 0.1 -1 -1 1e-11 > $L/ising_mi100_11x11_chi50.log 2>&1
echo "ising chi=50 exit=$? $(date +%F_%T)" >> $L/phase10.status
ROCR_VISIBLE_DEVICES=2 ./main_ising_20261129 11 11 60 40 0.1 -1 -1 1e-11 > $L/ising_mi100_11x11_chi60.log 2>&1
echo "ising chi=60 exit=$? $(date +%F_%T)" >> $L/phase10.status
ROCR_VISIBLE_DEVICES=2 ./main_pauli_sweep_rect11x11 50 40 1e-11 --center=61 --state=NL > $L/1gpu_chi50_s40_cutoff1e-11.log 2>&1
echo "kick 1gpu chi=50 cutoff 1e-11 exit=$? $(date +%F_%T)" >> $L/phase10.status
echo "PHASE10_DONE $(date +%F_%T)" >> $L/phase10.status
