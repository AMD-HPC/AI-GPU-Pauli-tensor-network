#!/bin/bash
# Reproducibility test for the 1GPU chi=20 run (run inside the container).
#   $1 = GPU index, $2 = tag (normal|blocking)
# Dumps the SVD spectrum of every bond; 5 steps; 5 repeats.
cd /scratch/MPF/CppSim
L=logs/chi20
ALL=$(seq -s, 0 219)
for i in 1 2 3 4 5; do
  if [ "$2" = blocking ]; then
    HIP_LAUNCH_BLOCKING=1 SVD_DEBUG_BONDS=$ALL ROCR_VISIBLE_DEVICES=$1 ./main_pauli_sweep_rect11x11_dbg 20 5 1e-3 --center=61 --state=NL \
        > $L/det_$2_$i.log 2> $L/det_$2_$i.err
  else
    SVD_DEBUG_BONDS=$ALL ROCR_VISIBLE_DEVICES=$1 ./main_pauli_sweep_rect11x11_dbg 20 5 1e-3 --center=61 --state=NL \
        > $L/det_$2_$i.log 2> $L/det_$2_$i.err
  fi
done
echo done > $L/det_$2.done
