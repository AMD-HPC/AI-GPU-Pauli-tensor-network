#!/bin/bash
# Validation reruns after the fix_qr_sign_R race fix (run inside the container).
# GPU2: 1GPU chi=40, 40 cycles.  GPU0(+1): chi=20 pair (12 cycles), then 2GPU chi=40, 40 cycles.
cd /scratch/MPF/CppSim
L=logs/long40
mkdir -p $L/fixed
(ROCR_VISIBLE_DEVICES=2 ./main_pauli_sweep_rect11x11 40 40 1e-3 --center=61 --state=NL > $L/fixed/1gpu_chi40_s40.log 2>&1; echo done > $L/fixed/1gpu40.done) &
ROCR_VISIBLE_DEVICES=0 ./main_pauli_sweep_rect11x11 20 12 1e-3 --center=61 --state=NL > $L/fixed/1gpu_chi20_s12.log 2>&1
ROCR_VISIBLE_DEVICES=0,1 ./main_pauli_sweep_2gpu_rect11x11 20 12 1e-3 --center=61 > $L/fixed/2gpu_chi20_s12.log 2> $L/fixed/2gpu_chi20_s12.err
echo done > $L/fixed/chi20.done
ROCR_VISIBLE_DEVICES=0,1 ./main_pauli_sweep_2gpu_rect11x11 40 40 1e-3 --center=61 > $L/fixed/2gpu_chi40_s40.log 2> $L/fixed/2gpu_chi40_s40.err
echo done > $L/fixed/2gpu40.done
wait
