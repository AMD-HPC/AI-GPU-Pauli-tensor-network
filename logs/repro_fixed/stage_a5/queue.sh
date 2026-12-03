#!/bin/bash
# Stage A5 (both mixed-precision routines: --svd=gram64 --qr=cholesky64), on the two cards that
# are idle while the double-precision chi=40 reference runs on card 1.
#   card 2 : 1GPU, validation mode, chi = 40 50 60, 40 steps
#   card 0 : one card with two streams, C(t) only, chi = 40 50 (short: card 0 is needed
#            by the chi=70 showcase when the reference finishes)
cd /scratch/MPF/CppSim
L=logs/repro_fixed/stage_a5; S=$L/status
say() { echo "$1 $(date +%F_%T)" >> $S; }
say START
(
  for chi in 40 50 60; do
    ROCR_VISIBLE_DEVICES=2 ./main_pauli_sweep_rect11x11 $chi 40 1e-3 --center=61 --state=NL --svd=gram64 --qr=cholesky64 > $L/1gpu_gram64_chol64_chi$chi.log 2>&1
    say "1gpu gram64+cholesky64 chi=$chi exit=$?"
  done
) &
(
  for chi in 40 50; do
    ROCR_VISIBLE_DEVICES=0 ./main_pauli_sweep_2gpu_rect11x11 $chi 40 1e-3 --center=61 --one-card --svd=gram64 --qr=cholesky64 --observables=ct > $L/onecard_gram64_chol64_ct_chi$chi.log 2>&1
    say "one card 2 streams gram64+cholesky64 ct chi=$chi exit=$?"
  done
) &
wait
say STAGE_A5_DONE
