#!/bin/bash
# Validation ladder for the k-strip generator (2026-12-04). Default algorithms (gesvd, Householder).
cd /scratch/MPF/CppSim
O=logs/repro_fixed/kstrip
# A  identity with the old two-card program (generated c5 program)
ROCR_VISIBLE_DEVICES=0,1 ./main_split_rect11x11_k2_c5 10 40 1e-3 --center=61 > $O/k2_c5_chi10.log 2>&1 &
ROCR_VISIBLE_DEVICES=2 ./_nv1gpu 10 40 1e-3 --center=61 --state=NL > $O/1gpu_chi10.log 2>&1 &
wait
ROCR_VISIBLE_DEVICES=0,1 ./main_split_rect11x11_k2_c5 20 20 1e-3 --center=61 --perturb-bond=120,0.8 --observables=nvt > $O/k2_c5_chi20_perturb.log 2>&1
echo "A_DONE $(date +%T)" >> $O/status
# B  unequal strips and three strips on 11x11 against one card
ROCR_VISIBLE_DEVICES=0,1 ./main_split_rect11x11_k2_c3 10 40 1e-3 --center=61 > $O/k2_c3_chi10.log 2>&1
ROCR_VISIBLE_DEVICES=0,1 ./main_split_rect11x11_k2_c7 10 40 1e-3 --center=61 > $O/k2_c7_chi10.log 2>&1
ROCR_VISIBLE_DEVICES=0,1,2 ./main_split_rect11x11_k3_c3_7 10 40 1e-3 --center=61 > $O/k3_c3_7_chi10.log 2>&1
ROCR_VISIBLE_DEVICES=2 ./main_split_rect11x11_k3_c3_7 10 40 1e-3 --center=61 --cards=0,0,0 > $O/k3_c3_7_chi10_onecard.log 2>&1
echo "B_DONE $(date +%T)" >> $O/status
# C  Paolo's smoke test: 21x11 at chi=20, three cards against two cards
ROCR_VISIBLE_DEVICES=0,1,2 ./main_split_rect21x11_k3_c7_13 20 40 1e-3 --center=116 > $O/21x11_k3_chi20.log 2>&1
ROCR_VISIBLE_DEVICES=0,1 ./main_split_rect21x11_k2_c11 20 40 1e-3 --center=116 > $O/21x11_k2_chi20.log 2>&1
chown -R 118716:10115 $O
echo "C_DONE $(date +%T)" >> $O/status
