#!/bin/bash
# chi=50, 14 steps, lean step (no per-half BP), production binary of 2026-12-01:
#   card 2      : both halves on one card, two streams   (--one-card)
#   cards 0 + 1 : one half per card (waits for the chi=10 mode check to leave card 0)
cd /scratch/MPF/CppSim
L=logs/repro_fixed/onecard_lean
( ROCR_VISIBLE_DEVICES=2 ./main_pauli_sweep_2gpu_rect11x11 50 14 1e-3 --center=61 --one-card > $L/onecard_2streams_chi50.log 2>&1; echo "onecard chi50 exit=$? $(date +%F_%T)" >> $L/status ) &
( while pgrep -f "[m]ain_pauli_sweep_2gpu_rect11x11 10 40" > /dev/null; do sleep 10; done
  ROCR_VISIBLE_DEVICES=0,1 ./main_pauli_sweep_2gpu_rect11x11 50 14 1e-3 --center=61 > $L/twocards_chi50.log 2>&1; echo "twocards chi50 exit=$? $(date +%F_%T)" >> $L/status ) &
wait
echo "ALL_DONE $(date +%F_%T)" >> $L/status
