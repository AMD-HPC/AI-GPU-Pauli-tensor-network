#!/bin/bash
# 16x32, chi=20, 3 steps, scan 1 of the period-6 scan: base and 1, 2, 4, 8 modified bonds (J=0.8).
# Each bond is the horizontal bond 2-3 sites to the right of a centre, like bond 200 for centre (6,12).
cd /scratch/MPF/CppSim
D=logs/repro_fixed/map_distance/seismic_16x32_chi20_nbonds
C="1,7,13,19,25,31,193,199,205,211,217,223,385,391,397,403,409,415"
B=./main_pauli_sweep_rect16x32
ROCR_VISIBLE_DEVICES=0 $B 20 3 1e-3 --center=$C --state=NL --v_hop=0.9 > $D/base.log 2>&1
ROCR_VISIBLE_DEVICES=0 $B 20 3 1e-3 --center=$C --state=NL --v_hop=0.9 "--perturb-bond=200,0.800" > $D/bonds1.log 2>&1
ROCR_VISIBLE_DEVICES=0 $B 20 3 1e-3 --center=$C --state=NL --v_hop=0.9 "--perturb-bond=200;392,0.800" > $D/bonds2.log 2>&1
ROCR_VISIBLE_DEVICES=0 $B 20 3 1e-3 --center=$C --state=NL --v_hop=0.9 "--perturb-bond=200;392;20;194,0.800" > $D/bonds4.log 2>&1
ROCR_VISIBLE_DEVICES=0 $B 20 3 1e-3 --center=$C --state=NL --v_hop=0.9 "--perturb-bond=200;392;20;194;212;386;14;206,0.800" > $D/bonds8.log 2>&1
echo DONE
