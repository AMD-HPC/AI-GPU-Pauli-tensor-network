#!/bin/bash
# Per-stage checksums of the gate on bond 171 (1GPU, chi=20, 5 steps), 4 repeats on GPU0.
# Waits for the 2GPU 40-cycle run to finish first (run inside the container).
cd /scratch/MPF/CppSim
L=logs/chi20
until grep -q '^C_NL 40 ' logs/long40/2gpu_chi40_s40.log 2>/dev/null; do sleep 20; done
sleep 10
for i in 1 2 3 4; do
  GATE_CKSUM_BONDS=171 SVD_DEBUG_BONDS=171 ROCR_VISIBLE_DEVICES=0 ./main_pauli_sweep_rect11x11_dbg 20 5 1e-3 --center=61 --state=NL \
      > $L/cks_$i.log 2> $L/cks_$i.err
done
echo done > $L/cks.done
