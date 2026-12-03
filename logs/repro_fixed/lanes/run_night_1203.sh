#!/bin/bash
# Night queue 2026-12-03 (replaces run_cksum_f64.sh; Paolo: speed of the colour streams first, rounding second).
# Waits for the Householder runs. chi=40 unless said, two lanes everywhere.
#   A  all cards: single precision gram64+cholesky64, 1GPU program, STATE_CKSUM=1, 4 reps per card, 14 steps
#   B  cards 0+1: TWO CARDS x TWO LANES, both mixed routines, C(t) only, 40 steps, chi = 40 60 70
#      (one-lane baselines: logs/repro_fixed/stage_b_mixed/twocards_ct_chi*.log)
#   C  card 2 (during B), then cards 0 and 1 (after B): double-precision build, 1GPU program,
#      STATE_CKSUM=1, 4 reps per card, 14 steps
cd /scratch/MPF/CppSim
L=logs/repro_fixed/lanes
while pgrep -x _lanes1gpu > /dev/null; do sleep 20; done
echo "CK_START $(date +%F_%T)" >> $L/status
for c in 0 1 2; do
  ( for r in 1 2 3 4; do
      STATE_CKSUM=1 ROCR_VISIBLE_DEVICES=$c ./_lanes1gpu_ck 40 14 1e-3 --center=61 --state=NL --svd=gram64 --qr=cholesky64 --streams=2 > $L/ck_mixed_chi40_streams2_card${c}_rep$r.log 2>&1
    done ) &
done
wait
echo "A_DONE $(date +%F_%T)" >> $L/status
f64() { for r in 1 2 3 4; do
    STATE_CKSUM=1 ROCR_VISIBLE_DEVICES=$1 ./_lanes1gpu_ck_f64 40 14 1e-3 --center=61 --state=NL --streams=2 > $L/ck_f64_chi40_streams2_card$1_rep$r.log 2>&1
    echo "ck f64 card $1 rep $r exit=$? $(date +%F_%T)" >> $L/status
  done; }
f64 2 &
for chi in 40 60 70; do
  CPPSIM_STREAMS=2 ROCR_VISIBLE_DEVICES=0,1 ./_lanes2gpu $chi 40 1e-3 --center=61 --svd=gram64 --qr=cholesky64 --observables=ct > $L/twocards_lanes2_ct_chi$chi.log 2>&1
  echo "two cards two lanes chi=$chi exit=$? $(date +%F_%T)" >> $L/status
done
echo "B_DONE $(date +%F_%T)" >> $L/status
f64 0 & f64 1 &
wait
chown -R 118716:10115 $L
echo "CK_DONE $(date +%F_%T)" >> $L/status
