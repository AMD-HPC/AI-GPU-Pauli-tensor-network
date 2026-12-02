#!/bin/bash
# Stages A and B of NOTES/NOTES_20261202_experiment_list.md that need no new code.
# Started 2026-12-02 when the three MI100 were free. One job per card whenever a time is taken.
#   card 2      A1  1GPU, --svd=gram64, validation mode, chi = 40 50 60, 40 steps
#   cards 0+1   B1  2GPU on two cards, --svd=gram64, C(t) only, chi = 40 50 60 70, 40 steps
#   then card 0 B2  2GPU on one card with two streams, gram64, C(t) only, chi = 40 50 60
#        card 1 A2  1GPU double-precision build (gesvd), validation mode, chi = 20 then 40: gold reference
#   then 0+1    B4  showcase: 2GPU, chi = 70, gram64, validation mode, 40 steps
#               B5  seismic 31x31, bond 194, gram64, n(v,t) only
#        card 2 B3  1, 2, 3 identical 1GPU gram64 runs sharing the card, chi = 40, 14 steps
cd /scratch/MPF/CppSim
L=logs/repro_fixed/stage_ab; S=$L/status
ONE=./main_pauli_sweep_rect11x11; TWO=./main_pauli_sweep_2gpu_rect11x11; F64=./main_pauli_sweep_rect11x11_f64
say() { echo "$1 $(date +%F_%T)" >> $S; }
say START
(
  for chi in 40 50 60; do
    ROCR_VISIBLE_DEVICES=2 $ONE $chi 40 1e-3 --center=61 --state=NL --svd=gram64 > $L/A1_1gpu_gram64_chi$chi.log 2>&1
    say "A1 1gpu gram64 chi=$chi exit=$?"
  done
  for n in 1 2 3; do
    t0=$(date +%s)
    for k in $(seq 1 $n); do
      ROCR_VISIBLE_DEVICES=2 $ONE 40 14 1e-3 --center=61 --state=NL --svd=gram64 > $L/B3_share_chi40_n${n}_$k.log 2>&1 &
    done
    wait
    say "B3 share gram64 chi=40 streams=$n wall=$(( $(date +%s) - t0 ))s"
  done
) &
(
  for chi in 40 50 60 70; do
    ROCR_VISIBLE_DEVICES=0,1 $TWO $chi 40 1e-3 --center=61 --svd=gram64 --observables=ct > $L/B1_twocards_gram64_ct_chi$chi.log 2>&1
    say "B1 two cards gram64 ct chi=$chi exit=$?"
  done
  (
    for chi in 40 50 60; do
      ROCR_VISIBLE_DEVICES=0 $TWO $chi 40 1e-3 --center=61 --one-card --svd=gram64 --observables=ct > $L/B2_onecard_gram64_ct_chi$chi.log 2>&1
      say "B2 one card 2 streams gram64 ct chi=$chi exit=$?"
    done
  ) &
  (
    for chi in 20 40; do
      ROCR_VISIBLE_DEVICES=1 $F64 $chi 40 1e-3 --center=61 --state=NL > $L/A2_1gpu_f64_gesvd_chi$chi.log 2>&1
      say "A2 1gpu f64 gesvd chi=$chi exit=$?"
    done
  ) &
  wait
  ROCR_VISIBLE_DEVICES=0,1 $TWO 70 40 1e-3 --center=61 --svd=gram64 > $L/B4_twocards_gram64_both_chi70.log 2>&1
  say "B4 two cards gram64 both chi=70 exit=$?"
  sed 's/--bp-max=\$BP_MAX /--bp-max=$BP_MAX --observables=nvt --svd=gram64 /' scripts/run_seismic_period6_31x31_2gpu.sh > $L/run_seismic_31x31_nvt_gram64.sh
  LOGDIR=$L/B5_seismic_31x31_nvt_gram64/trial_1 bash $L/run_seismic_31x31_nvt_gram64.sh 194 0.800 1 > $L/B5_seismic_31x31_nvt_gram64.out 2>&1
  say "B5 seismic 31x31 gram64 nvt exit=$?"
) &
wait
say STAGE_AB_DONE
