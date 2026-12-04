#!/bin/bash
# Fall-back counters (Paolo: "if we count the number of fall back we can discriminate"):
# 12 two-lane runs, chi=40, 14 steps, gram64+cholesky64, STATE_CKSUM=1 (STATECK + CHOLFB lines),
# two at a time on card 2 (shared with the double-precision runs; not a timing run).
cd /scratch/MPF/CppSim
L=logs/repro_fixed/lanes
until grep -q A_DONE $L/status; do sleep 20; done
for k in 0 1; do
  ( for r in 1 2 3 4 5 6; do
      STATE_CKSUM=1 ROCR_VISIBLE_DEVICES=2 ./_lanes1gpu_fb 40 14 1e-3 --center=61 --state=NL --svd=gram64 --qr=cholesky64 --streams=2 > $L/fb_mixed_chi40_streams2_k${k}_rep$r.log 2>&1
    done ) &
done
wait
chown -R 118716:10115 $L
echo "FB_DONE $(date +%F_%T)" >> $L/status
