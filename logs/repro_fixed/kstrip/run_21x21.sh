#!/bin/bash
# 21x21 (441 qubits), two mirror-image centres (5,5) and (15,15) = sites 111 and 331 (1-based).
# Mixed-precision SVD and QR, two lanes per card, C(t) and n(v,t) every step, 40 steps.
#   three cards: cuts 7,13 (rows 0-7, 7-13, 13-20);  two cards: cut 11 (rows 0-11, 11-20)
cd /scratch/MPF/CppSim
O=logs/repro_fixed/kstrip
M="--svd=gram64 --qr=cholesky64 --streams=2"
K3=./main_split_rect21x21_k3_c7_13; K2=./main_split_rect21x21_k2_c11
run() { local name=$1; shift; "$@" > $O/$name.log 2>&1; echo "$name exit=$? $(date +%T)" >> $O/status21; }
ROCR_VISIBLE_DEVICES=0,1,2 run 21x21_k3_chi40_ab $K3 40 40 1e-3 $M --center=111,331
ROCR_VISIBLE_DEVICES=0,1   run 21x21_k2_chi40_ab $K2 40 40 1e-3 $M --center=111,331
# single centres, for C_a * C_b against C_ab (C(t) only)
ROCR_VISIBLE_DEVICES=0,1,2 run 21x21_k3_chi40_a  $K3 40 40 1e-3 $M --center=111 --observables=ct
ROCR_VISIBLE_DEVICES=0,1,2 run 21x21_k3_chi40_b  $K3 40 40 1e-3 $M --center=331 --observables=ct
ROCR_VISIBLE_DEVICES=0,1,2 run 21x21_k3_chi50_ab $K3 50 40 1e-3 $M --center=111,331
ROCR_VISIBLE_DEVICES=0,1   run 21x21_k2_chi50_ab $K2 50 40 1e-3 $M --center=111,331
# the chi that fits three cards and not two
ROCR_VISIBLE_DEVICES=0,1,2 run 21x21_k3_chi58_ab $K3 58 40 1e-3 $M --center=111,331
chown -R 118716:10115 $O
echo "ALL_DONE $(date +%T)" >> $O/status21
