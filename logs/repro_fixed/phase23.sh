#!/bin/bash
# Reproduction with the fixed code, after phase 1 (see NOTES/NOTES_20261129_repro_checklist.md).
# Phase 2: seismic 16x32 (F) and 32x32 (G), binaries rebuilt with `make -B` on 2026-11-29
#          (old binaries kept in bin_prefix_20261128/). New logs go under logs/repro_fixed/;
#          the earlier seismic logs are not touched.
# Phase 3: short runs first (repeats, 7x14, 7x7 size test), then chi = 50, 60 (1GPU and
#          2GPU) and chi = 70 (2GPU).
# Run inside the container:  setsid nohup bash logs/repro_fixed/phase23.sh > logs/repro_fixed/phase23.out 2>&1 &
cd /scratch/MPF/CppSim
L=logs/repro_fixed
S=$L/phase23.status

until grep -q PHASE1_DONE $L/phase1.status 2>/dev/null; do sleep 30; done
echo "PHASE2_START $(date +%F_%T)" >> $S

# ---- Phase 2: seismic ------------------------------------------------------------
LOGDIR=$L/seismic_16x32/trial_1 bash scripts/run_seismic_period6_16x32.sh 200 0.800 1 \
    > $L/seismic_16x32_trial_1.out 2>&1
echo "seismic16x32 trial=1 exit=$? $(date +%F_%T)" >> $S

for t in 1 2 3; do
  LOGDIR=$L/seismic_32x32/trial_$t bash scripts/run_seismic_period6_32x32.sh 200 0.800 $t \
      > $L/seismic_32x32_trial_$t.out 2>&1
  echo "seismic32x32 trial=$t exit=$? $(date +%F_%T)" >> $S
done
echo "PHASE2_DONE $(date +%F_%T)" >> $S

# ---- Phase 3 ---------------------------------------------------------------------
run1() {  # name, binary, args...   (1GPU, GPU2)
  local name=$1; shift
  ROCR_VISIBLE_DEVICES=2 "$@" > $L/$name.log 2>&1
  echo "$name exit=$? $(date +%F_%T)" >> $S
}
run2() {  # name, binary, args...   (2GPU, GPU0+1)
  local name=$1; shift
  ROCR_VISIBLE_DEVICES=0,1 "$@" > $L/$name.log 2> $L/$name.err
  echo "$name exit=$? $(date +%F_%T)" >> $S
}
(
  run1 1gpu_chi10_s40_rep2 ./main_pauli_sweep_rect11x11 10 40 1e-3 --center=61 --state=NL
  run1 1gpu_chi20_s40_rep2 ./main_pauli_sweep_rect11x11 20 40 1e-3 --center=61 --state=NL
  run1 1gpu_7x7_chi20_s40  ./main_pauli_sweep_rect7x7   20 40 1e-3 --center=25 --state=NL
  run1 1gpu_7x7_chi40_s40  ./main_pauli_sweep_rect7x7   40 40 1e-3 --center=25 --state=NL
  run1 1gpu_chi50_s40      ./main_pauli_sweep_rect11x11 50 40 1e-3 --center=61 --state=NL
  run1 1gpu_chi60_s40      ./main_pauli_sweep_rect11x11 60 40 1e-3 --center=61 --state=NL
  run1 1gpu_chi40_s40_rep2 ./main_pauli_sweep_rect11x11 40 40 1e-3 --center=61 --state=NL
) &
(
  run2 2gpu_chi10_s40_rep2 ./main_pauli_sweep_2gpu_rect11x11 10 40 1e-3 --center=61
  run2 2gpu_7x14_chi60_s5  ./main_pauli_sweep_2gpu_rect7x14  60 5  1e-3 --center=50
  run2 2gpu_chi50_s40      ./main_pauli_sweep_2gpu_rect11x11 50 40 1e-3 --center=61
  run2 2gpu_chi60_s40      ./main_pauli_sweep_2gpu_rect11x11 60 40 1e-3 --center=61
  run2 2gpu_chi70_s40      ./main_pauli_sweep_2gpu_rect11x11 70 40 1e-3 --center=61
) &
wait
echo "PHASE3_DONE $(date +%F_%T)" >> $S
