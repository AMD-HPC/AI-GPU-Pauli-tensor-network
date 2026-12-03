#!/bin/bash
# Colour streams (lanes) in the 1GPU program, both mixed-precision routines, 14 steps:
# card 0: --streams=1 at chi=40 then 60;  card 1: --streams=2 at chi=40 then 60, then --streams=3 at chi=40.
cd /scratch/MPF/CppSim
L=logs/repro_fixed/lanes
M="--svd=gram64 --qr=cholesky64"
( for chi in 40 60; do ROCR_VISIBLE_DEVICES=0 ./_lanes1gpu $chi 14 1e-3 --center=61 --state=NL $M --streams=1 > $L/mixed_chi${chi}_streams1.log 2>&1; echo "chi=$chi streams=1 exit=$? $(date +%F_%T)" >> $L/status; done ) &
( for chi in 40 60; do ROCR_VISIBLE_DEVICES=1 ./_lanes1gpu $chi 14 1e-3 --center=61 --state=NL $M --streams=2 > $L/mixed_chi${chi}_streams2.log 2>&1; echo "chi=$chi streams=2 exit=$? $(date +%F_%T)" >> $L/status; done
  ROCR_VISIBLE_DEVICES=1 ./_lanes1gpu 40 14 1e-3 --center=61 --state=NL $M --streams=3 > $L/mixed_chi40_streams3.log 2>&1; echo "chi=40 streams=3 exit=$? $(date +%F_%T)" >> $L/status ) &
wait
echo LANES_TIMING_DONE >> $L/status
