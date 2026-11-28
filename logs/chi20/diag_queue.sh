#!/bin/bash
# Diagnostic queue for NOTES_20261128_chi20_defect.md (run inside the container).
cd /scratch/MPF/CppSim
L=logs/chi20
# 1GPU chi=20, 6 steps, SVD dump of cut bonds col 5,6,7 (rows 5-6): run twice
for k in a b; do
  SVD_DEBUG_BONDS=170,171,172 ROCR_VISIBLE_DEVICES=0 ./main_pauli_sweep_rect11x11_dbg 20 6 1e-3 --center=61 --state=NL \
      > $L/svd_1gpu_chi20_$k.log 2> $L/svd_1gpu_chi20_$k.err
done
# 1GPU chi=10 repeat (self-reproducibility floor)
ROCR_VISIBLE_DEVICES=0 ./main_pauli_sweep_rect11x11 10 12 1e-3 --center=61 --state=NL > $L/1gpu_chi10_repeat.log 2>&1
# 2GPU chi=20, 6 steps, SVD dump (GPU1 local cut bonds 65,66,67)
SVD_DEBUG_BONDS=65,66,67 ROCR_VISIBLE_DEVICES=0,1 ./main_pauli_sweep_2gpu_rect11x11 20 6 1e-3 --center=61 \
    > $L/svd_2gpu_chi20.log 2> $L/svd_2gpu_chi20.err
# 2GPU chi=10 and chi=40, 12 cycles: PLOGCT + FMEAN gpu1_all
for chi in 10 40; do
  ROCR_VISIBLE_DEVICES=0,1 ./main_pauli_sweep_2gpu_rect11x11 $chi 12 1e-3 --center=61 > $L/plogct_2gpu_chi${chi}_s12.log 2>&1
done
echo done > $L/diag_queue.done
