#!/bin/bash
# CF, 23 Dec 2026 — crash test, part 1: the HIP simulation ALONE (MI60). No Python.
# Run INSIDE the container:   cd /workspace/Test/CppSim && bash logs/cf_local/gatefull/test_hip.sh
# Reruns the chi-BP-environment variant (NV_KEEP + NV_GATE_FULL, new cut), 11x11, chi=4, 30 steps (~1 min).
cd /workspace/Test/CppSim || { echo "run inside the container (fast_rocm_env)"; exit 1; }
N=logs/cf_local/gatefull; export HIP_VISIBLE_DEVICES=0
rm -rf $N/dump_diag_cut6_chi4 $N/11x11_chi4_gatediag_cut6.log; mkdir -p $N/dump_diag_cut6_chi4
echo "HIP start $(date +%T)"
NV_KEEP=1 NV_GATE_FULL=1 NV_DUMP_DIR=$N/dump_diag_cut6_chi4 NV_DUMP_STEPS=1-30 \
  ./main_split_rect11x11_k1 4 30 1e-3 --svd=gram64 --qr=cholesky64 --center=61 > $N/11x11_chi4_gatediag_cut6.log 2>&1
echo "exit=$?" >> $N/11x11_chi4_gatediag_cut6.log
chown -R 1000:1000 $N
echo "HIP done $(date +%T): $(grep -c ^PAULI_NLOC $N/11x11_chi4_gatediag_cut6.log) steps, $(tail -n1 $N/11x11_chi4_gatediag_cut6.log)"
