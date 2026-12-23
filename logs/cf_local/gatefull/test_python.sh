#!/bin/bash
# CF, 23 Dec 2026 — crash test, part 2: the Python reference ALONE (CPU). No GPU.
# Run on the HOST:   cd /home/paolo/Test/CppSim && bash logs/cf_local/gatefull/test_python.sh [THREADS]
# THREADS defaults to 4. One small case first: step 10 at D=64 (about 20 s at full speed), then D=128.
if ! command -v docker >/dev/null || [ ! -d /home/paolo/Test/CppSim ]; then
  echo "run on the host (paolo@fastmmw), not inside the container"; exit 1; fi
cd /home/paolo/Test/CppSim; G=logs/cf_local/gatefull; T=${1:-4}
export OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T
for D in 64 128; do
  echo "Python start D=$D threads=$T $(date +%T)"
  python3 scripts/boundary_mps_nvt.py --dump $G/dump_full_cut6_chi4 --log $G/11x11_chi4_gatefull_cut6.log \
      --steps 10 --D $D --threads $T --out $G/test_python_D$D.txt > $G/test_python_D$D.log 2>&1
  echo "Python done  D=$D $(date +%T):"; tail -n1 $G/test_python_D$D.log
done
