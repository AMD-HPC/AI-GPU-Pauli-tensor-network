#!/bin/bash
# CF, 23 Dec 2026 — run from the host, in the repo root:  bash logs/cf_local/gatefull/run_cut6_all.sh [THREADS]
# One job at a time, CPU limited to THREADS (default 4; the machine powered off twice with all 32 cores busy,
# once together with the GPU). Log of progress: logs/cf_local/gatefull/run_cut6_all.status
set -u
# HOST ONLY: it calls docker itself, and the references need the host's PyTorch (not in the container).
if ! command -v docker >/dev/null || [ ! -d /home/paolo/Test/CppSim ]; then
  echo "run this on the host (paolo@fastmmw), not inside the container: type 'exit' first"; exit 1; fi
python3 -c "import torch" 2>/dev/null || { echo "python3 has no torch here: run on the host"; exit 1; }
cd /home/paolo/Test/CppSim
G=logs/cf_local/gatefull; ST=$G/run_cut6_all.status
T=${1:-4}   # CPU threads (default 4; the machine powered off under 32)
export OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T
echo "start $(date +%T)" > $ST

# 1. GPU (MI60, container): rerun the chi-BP-environment variant, unless it is already done
if [ "$(tail -n1 $G/11x11_chi4_gatediag_cut6.log 2>/dev/null | tr -d '\0')" != "exit=0" ]; then
docker start fast_rocm_env >/dev/null
docker exec fast_rocm_env bash -lc 'cd /workspace/Test/CppSim && export HIP_VISIBLE_DEVICES=0 && N=logs/cf_local/gatefull && rm -rf $N/dump_diag_cut6_chi4 $N/11x11_chi4_gatediag_cut6.log && mkdir -p $N/dump_diag_cut6_chi4 && NV_KEEP=1 NV_GATE_FULL=1 NV_DUMP_DIR=$N/dump_diag_cut6_chi4 NV_DUMP_STEPS=1-30 ./main_split_rect11x11_k1 4 30 1e-3 --svd=gram64 --qr=cholesky64 --center=61 > $N/11x11_chi4_gatediag_cut6.log 2>&1; echo "exit=$?" >> $N/11x11_chi4_gatediag_cut6.log; chown -R 1000:1000 $N'
last=$(tail -n1 $G/11x11_chi4_gatediag_cut6.log 2>/dev/null | tr -d '\0')
echo "gpu done $(date +%T): $last" >> $ST
[ "$last" = "exit=0" ] || { echo "GPU run failed ($last), stopping" | tee -a $ST; exit 1; }

else echo "gpu run already done, skipped" >> $ST; fi

# 2. CPU, $T threads: boundary-MPS reference (D=64,128) and gauge test for each tensor set
for v in full_cut6 diag_cut6 full; do
  case $v in full*) L=$G/11x11_chi4_gatefull${v#full}.log ;; diag*) L=$G/11x11_chi4_gatediag${v#diag}.log ;; esac
  python3 scripts/boundary_mps_nvt.py --dump $G/dump_${v}_chi4 --log $L --steps 10,20,30 --D 64,128 --threads $T \
      --out $G/bmps_gate${v}_chi4_maps.txt > $G/bmps_gate${v}_chi4.txt 2>&1
  echo "bmps $v done $(date +%T)" >> $ST
  python3 scripts/bp_gauge_test.py --dump $G/dump_${v}_chi4 --steps 10,20,30 \
      --ref $G/bmps_gate${v}_chi4_maps.txt --D 128 > $G/bp_gauge_gate${v}_chi4.txt 2>&1
  echo "gauge $v done $(date +%T)" >> $ST
done
echo "ALL DONE $(date +%T)" >> $ST
