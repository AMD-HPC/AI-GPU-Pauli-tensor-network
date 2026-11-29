#!/bin/bash
# After phase 10, on GPU2: 16x32 seismic (bond 200, J=0.8, chi=30, 3 steps) WITHOUT --v_hop,
# to compare with the standard run with --v_hop=0.9 (seismic_16x32_chi30, score 5.845).
# Question: is the lower detection score of the generated 2GPU program on 31x31 (1.32)
# due to the missing lightcone allocation?
cd /scratch/MPF/CppSim
L=logs/repro_fixed; D=$L/seismic_16x32_chi30_novhop/trial_1; mkdir -p $D
until grep -q PHASE10_DONE $L/phase10.status 2>/dev/null; do sleep 60; done
SCAN1="1,7,13,19,25,31,193,199,205,211,217,223,385,391,397,403,409,415"
SCAN2="100,106,112,118,124,292,298,304,310,316,484,490,496,502,508"
for s in 1 2; do
  eval C=\$SCAN$s
  ROCR_VISIBLE_DEVICES=2 ./main_pauli_sweep_rect16x32 30 3 1e-3 --center=$C --state=NL > $D/scan${s}_base.log 2>&1
  ROCR_VISIBLE_DEVICES=2 ./main_pauli_sweep_rect16x32 30 3 1e-3 --center=$C --state=NL --perturb-bond=200,0.800 > $D/scan${s}_pert.log 2>&1
done
python3 scripts/detect_delta_logT.py --logdir $D --graph data/graphs/rect_16x32.json \
    --broken logs/mawgm_16x32/trial_1/broken.json --top_k 1 --thr 0.01 > $L/seismic_16x32_chi30_novhop_dlnT.txt 2>&1
echo "PHASE11_DONE $(date +%F_%T)" >> $L/phase11.status
