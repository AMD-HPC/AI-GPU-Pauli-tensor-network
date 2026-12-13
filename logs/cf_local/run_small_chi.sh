#!/bin/bash
# CF, 13 Dec: do the two BPs separate on 11x11 at chi=2,3,4? (if yes at chi=2, the full lattice is exactly contractible)
cd /workspace/Test/CppSim; N=logs/cf_local; O="1e-3 --svd=gram64 --qr=cholesky64"; export HIP_VISIBLE_DEVICES=0
for chi in 2 3 4; do
  mkdir -p $N/dump11x11_chi$chi
  NV_KEEP=1 NV_DUMP_DIR=$N/dump11x11_chi$chi NV_DUMP_STEPS=1-40 ./main_split_rect11x11_k1 $chi 40 $O --center=61 > $N/11x11_chi${chi}_chi_keep.log 2>&1; echo "exit=$?" >> $N/11x11_chi${chi}_chi_keep.log
  NV_FULL=1 ./main_split_rect11x11_k1 $chi 40 $O --center=61 > $N/11x11_chi${chi}_full.log 2>&1; echo "exit=$?" >> $N/11x11_chi${chi}_full.log
  echo "chi=$chi done $(date +%T)" >> $N/status
done
echo ALL_DONE >> $N/status
