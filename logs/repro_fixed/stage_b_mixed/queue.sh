#!/bin/bash
# Both mixed-precision routines (--svd=gram64 --qr=cholesky64) on the split layouts.
# Approved by Paolo 2026-12-03 ("one card, two streams mixed precision and 2 cards and mixed precision").
#   cards 0+1 : two cards, C(t) only, chi = 40 50 60 70, 40 steps
#   card 2    : one card with two streams, C(t) only, chi = 60, 40 steps (40 and 50 exist in stage_a5)
#   then      : chi = 70 showcase on two cards, validation mode (cards 0+1)
#               31x31 seismic, bond 194, n(v,t) only (cards 0+1)
#               16x32 seismic, bond 200, 1GPU program, CPPSIM_SVD/CPPSIM_QR set (cards 0 and 1)
cd /scratch/MPF/CppSim
L=logs/repro_fixed/stage_b_mixed; S=$L/status
TWO=./main_pauli_sweep_2gpu_rect11x11
M="--svd=gram64 --qr=cholesky64"
say() { echo "$1 $(date +%F_%T)" >> $S; }
say START
(
  ROCR_VISIBLE_DEVICES=2 $TWO 60 40 1e-3 --center=61 --one-card $M --observables=ct > $L/onecard_ct_chi60.log 2>&1
  say "one card 2 streams chi=60 exit=$?"
) &
(
  for chi in 40 50 60 70; do
    ROCR_VISIBLE_DEVICES=0,1 $TWO $chi 40 1e-3 --center=61 $M --observables=ct > $L/twocards_ct_chi$chi.log 2>&1
    say "two cards ct chi=$chi exit=$?"
  done
  ROCR_VISIBLE_DEVICES=0,1 $TWO 70 40 1e-3 --center=61 $M > $L/twocards_both_chi70.log 2>&1
  say "two cards validation chi=70 exit=$?"
  sed 's/--bp-max=\$BP_MAX /--bp-max=$BP_MAX --observables=nvt --svd=gram64 --qr=cholesky64 /' scripts/run_seismic_period6_31x31_2gpu.sh > $L/run_seismic_31x31.sh
  LOGDIR=$L/seismic_31x31/trial_1 bash $L/run_seismic_31x31.sh 194 0.800 1 > $L/seismic_31x31.out 2>&1
  say "seismic 31x31 exit=$?"
  CPPSIM_SVD=gram64 CPPSIM_QR=cholesky64 LOGDIR=$L/seismic_16x32/trial_1 bash scripts/run_seismic_period6_16x32.sh 200 0.800 1 > $L/seismic_16x32.out 2>&1
  say "seismic 16x32 exit=$?"
) &
wait
say STAGE_B_MIXED_DONE
