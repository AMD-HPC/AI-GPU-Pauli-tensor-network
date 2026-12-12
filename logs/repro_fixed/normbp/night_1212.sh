#!/bin/bash
# Night of 12 Dec: tests asked by CF's note of 12 Dec (wider exact strips, small-chi 11x11, r on 21x21)
cd /scratch/MPF/CppSim; N=logs/repro_fixed/normbp; ST=$N/night_1212.status; date > $ST
O="1e-3 --svd=gram64 --qr=cholesky64"
make PHYS_DIM=4 main_split_rect6x41_k1 main_split_rect7x41_k1 > $N/build_6_7x41.txt 2>&1; echo "make 6x41 7x41: $?" >> $ST
make -B main_split_rect3x41_k1 main_split_rect11x11_k1 > $N/build_night1212.txt 2>&1; echo "make: $?" >> $ST
export ROCR_VISIBLE_DEVICES=0
pair() { # lattice chi center steps : chi BP with kept messages (and tensor dump), then chi x chi BP
  lat=$1; chi=$2; c=$3; T=$4; mkdir -p $N/dump${lat}_chi$chi
  NV_KEEP=1 NV_DUMP_DIR=$N/dump${lat}_chi$chi NV_DUMP_STEPS=1-$T ./main_split_rect${lat}_k1 $chi $T $O --center=$c > $N/strip_${lat}_chi${chi}_chi_keep.log 2>&1; echo "exit=$?" >> $N/strip_${lat}_chi${chi}_chi_keep.log
  NV_FULL=1 ./main_split_rect${lat}_k1 $chi $T $O --center=$c > $N/strip_${lat}_chi${chi}_full.log 2>&1; echo "exit=$?" >> $N/strip_${lat}_chi${chi}_full.log
  echo "$lat chi=$chi both BPs done $(date +%T)" >> $ST; }
# D. going back to the chi BP, now with kept messages (3x41 chi=10, exact reference exists)
for ft in "34 34" "20 30"; do set -- $ft
  NV_KEEP=1 NV_FULL_FROM=$1 NV_FULL_TO=$2 ./main_split_rect3x41_k1 10 80 $O --center=62 > $N/strip_3x41_chi10_keep_full${1}to$2.log 2>&1; echo "exit=$?" >> $N/strip_3x41_chi10_keep_full${1}to$2.log; done
echo "going-back tests done $(date +%T)" >> $ST
# A. wider strips where an exact contraction fits
pair 6x41 4 144 60
pair 7x41 3 144 60
# C. 11x11 at small chi (for a boundary-MPS reference later): do the two BPs separate there?
for chi in 6 8 10; do
  mkdir -p $N/dump11x11_chi$chi
  NV_KEEP=1 NV_DUMP_DIR=$N/dump11x11_chi$chi NV_DUMP_STEPS=1-40 ./main_split_rect11x11_k1 $chi 40 $O --center=61 > $N/11x11_k1_chi${chi}_c5_5_chi_keep.log 2>&1; echo "exit=$?" >> $N/11x11_k1_chi${chi}_c5_5_chi_keep.log
  NV_FULL=1 ./main_split_rect11x11_k1 $chi 40 $O --center=61 > $N/11x11_k1_chi${chi}_c5_5_full.log 2>&1; echo "exit=$?" >> $N/11x11_k1_chi${chi}_c5_5_full.log
  echo "11x11 chi=$chi both BPs done $(date +%T)" >> $ST
done
# B. exact double layer on the wider strips
for c in "6x41 4" "7x41 3"; do set -- $c
  HIP_VISIBLE_DEVICES=0 python3 scripts/exact_strip_nvt.py --dump $N/dump$1_chi$2 --log $N/strip_$1_chi$2_chi_keep.log --steps 1-60 --out $N/exact_$1_chi$2_maps.txt > $N/exact_$1_chi$2_steps1_60.txt 2>&1
  echo "exact $1 chi=$2 done $(date +%T)" >> $ST
done
# E. 21x21 chi=20: the chi BP offline with CF's r, and the chi x chi BP with the per-message off-diagonal share
until grep -q KEEP_DONE $N/keep_1212.status; do sleep 60; done
HIP_VISIBLE_DEVICES=1 python3 scripts/nvt_matrix_bp.py --dump $N/dump21_chi20_all --log $N/21x21_k1_chi20_c10_10_dump.log --steps 1-56 --start warm --tol 1e-7 --max-iter 3000 --chi-bp > $N/trigger_21x21_chi20.txt 2>&1
HIP_VISIBLE_DEVICES=1 python3 scripts/nvt_matrix_bp.py --dump $N/dump21_chi20_all --log $N/21x21_k1_chi20_c10_10_dump.log --steps 1-56 --start warm --tol 1e-7 --max-iter 3000 > $N/offdiag_21x21_chi20.txt 2>&1
HIP_VISIBLE_DEVICES=1 python3 scripts/nvt_matrix_bp.py --dump $N/dump3x41_chi10 --log $N/strip_3x41_chi10_dump.log --steps 1-80 --start warm --tol 1e-8 --max-iter 5000 > $N/offdiag_3x41_chi10.txt 2>&1
echo NIGHT1212_DONE $(date +%T) >> $ST
