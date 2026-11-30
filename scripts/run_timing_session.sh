#!/bin/bash
# run_timing_session.sh — timing session on another node (written for a return to the
# MI355X, 2026-11-30). Runs the same programs and arguments as the MI100 runs of
# logs/repro_fixed/, so the logs can be set side by side. All 11x11, center 61.
#
# Usage (from the repo root, inside the container):
#   TAG=mi355x GPU_A=0 GPU_B=1 bash scripts/run_timing_session.sh [phases]
#   phases: any of  build A B C D E   (default: "build A B C D")
#     build  full rebuild of the binaries used here; records ROCm, card and commit
#     A      Ising program (include/main.cpp), cutoff 1e-11, chi = 50 60 70, 40 layers   [GPU_A]
#     B      kick model, 1GPU program, cutoff 1e-3, chi = 50 60 70, 40 steps             [GPU_A]
#     C      concurrency: 1, 2, 4, 8 identical 1GPU runs sharing ONE card, chi = 40 and 60,
#            14 steps (on one MI100: 2 runs at chi=40 gave 1.63x the throughput)          [GPU_A]
#     D      2GPU split on two cards, chi = 70, 40 steps                                  [GPU_A,GPU_B]
#     E      2GPU split on two cards, chi = 100, 40 steps (long; not in the default)      [GPU_A,GPU_B]
#   CHI_LIST / STEPS can be overridden for a short lease, e.g. CHI_LIST="50 70" STEPS=37.
#
# Logs: logs/timing_<TAG>/ ; one status line per finished job in status.txt.
# The kick-model logs carry TIME (wall time by phase) and CHISTAT (bond dimension carried)
# lines; the Ising log has its own columns (chi_min, chi_max, total, trotter, bp, Cfn).
cd "$(dirname "$0")/.." || exit 1
TAG=${TAG:-session}; GPU_A=${GPU_A:-0}; GPU_B=${GPU_B:-1}
CHI_LIST=${CHI_LIST:-"50 60 70"}; STEPS=${STEPS:-40}
L=logs/timing_$TAG; mkdir -p $L; S=$L/status.txt
PH=${*:-"build A B C D"}
has() { [[ " $PH " == *" $1 "* ]]; }
done_line() { echo "$1 exit=$2 $(date +%F_%T)" >> $S; }

if has build; then
  { echo "commit: $(git rev-parse --short HEAD)"; date; hipcc --version 2>&1 | head -3
    /opt/rocm/bin/rocm-smi --showproductname 2>&1 | head -40; /opt/rocm/bin/rocm-smi 2>&1 | head -30; } > $L/environment.txt
  make -B PHYS_DIM=4 main_ising main_pauli_sweep_rect11x11 main_pauli_sweep_2gpu_rect11x11 > $L/build.out 2>&1
  done_line build $?
fi

if has A; then
  for chi in $CHI_LIST; do
    ROCR_VISIBLE_DEVICES=$GPU_A ./main_ising 11 11 $chi $STEPS 0.1 -1 -1 1e-11 > $L/ising_11x11_chi$chi.log 2>&1
    done_line "A ising chi=$chi" $?
  done
fi

if has B; then
  for chi in $CHI_LIST; do
    ROCR_VISIBLE_DEVICES=$GPU_A ./main_pauli_sweep_rect11x11 $chi $STEPS 1e-3 --center=61 --state=NL > $L/1gpu_chi${chi}_s$STEPS.log 2>&1
    done_line "B kick 1gpu chi=$chi" $?
  done
fi

if has C; then
  for chi in 40 60; do
    for n in 1 2 4 8; do
      t0=$(date +%s)
      for k in $(seq 1 $n); do
        ROCR_VISIBLE_DEVICES=$GPU_A ./main_pauli_sweep_rect11x11 $chi 14 1e-3 --center=61 --state=NL \
            > $L/share_chi${chi}_n${n}_$k.log 2>&1 &
      done
      wait
      echo "C share chi=$chi streams=$n wall=$(( $(date +%s) - t0 ))s $(date +%F_%T)" >> $S
    done
  done
fi

if has D; then
  ROCR_VISIBLE_DEVICES=$GPU_A,$GPU_B ./main_pauli_sweep_2gpu_rect11x11 70 $STEPS 1e-3 --center=61 \
      > $L/2gpu_chi70_s$STEPS.log 2> $L/2gpu_chi70_s$STEPS.err
  done_line "D 2gpu chi=70" $?
fi

if has E; then
  ROCR_VISIBLE_DEVICES=$GPU_A,$GPU_B ./main_pauli_sweep_2gpu_rect11x11 100 $STEPS 1e-3 --center=61 \
      > $L/2gpu_chi100_s$STEPS.log 2> $L/2gpu_chi100_s$STEPS.err
  done_line "E 2gpu chi=100" $?
fi
echo "SESSION_DONE phases='$PH' $(date +%F_%T)" >> $S
