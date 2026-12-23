#!/bin/bash
# run_gatefull2.sh CHI STEPS TAG: the same, outputs tagged (cut6 = gate.hpp with PSEUDO_SQRT_CUT in full_sqrt, 23 Dec)
# CF, 23 Dec 2026: the gates' environment (NOTES/NOTES_20261223_cf_bp_gauge.md §6).
# off  : simple update (bond weights), as before — must reproduce 11x11_chi4_chi_keep.log
# full : NV_GATE_FULL with NV_FULL  -> gates use the chi x chi BP of the norm
# diag : NV_GATE_FULL with NV_KEEP  -> gates use the chi BP (diagonal) of the norm
cd /workspace/Test/CppSim; N=logs/cf_local/gatefull; O="1e-3 --svd=gram64 --qr=cholesky64"; export HIP_VISIBLE_DEVICES=0
chi=${1:-4}; T=${2:-30}; TAG=${3:-}
mkdir -p $N/dump_full${TAG}_chi$chi $N/dump_diag${TAG}_chi$chi
NV_FULL=1 NV_GATE_FULL=1 NV_DUMP_DIR=$N/dump_full${TAG}_chi$chi NV_DUMP_STEPS=1-$T ./main_split_rect11x11_k1 $chi $T $O --center=61 > $N/11x11_chi${chi}_gatefull${TAG}.log 2>&1; echo "exit=$?" >> $N/11x11_chi${chi}_gatefull${TAG}.log
NV_KEEP=1 NV_GATE_FULL=1 NV_DUMP_DIR=$N/dump_diag${TAG}_chi$chi NV_DUMP_STEPS=1-$T ./main_split_rect11x11_k1 $chi $T $O --center=61 > $N/11x11_chi${chi}_gatediag${TAG}.log 2>&1; echo "exit=$?" >> $N/11x11_chi${chi}_gatediag${TAG}.log
chown -R 1000:1000 $N
