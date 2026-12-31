#!/bin/bash
# C(1) of the 1-GPU program on 5x5x9 for several source positions (chi=4 suffices at step 1).
# Exact value for every 6-bond source: -0.895581
# Build (MI60 container): make PHYS_DIM=4 CXXFLAGS="-O3 -std=c++17 -I./include --offload-arch=gfx906 -pthread" main_pauli_sweep_cubic5x5x9
# Run inside the container: bash logs/cf_local/c1_positions/run_c1_positions.sh
cd "$(dirname "$0")/../../.." || exit 1
for p in "1 1 1" "3 3 7" "2 2 1" "2 2 7" "1 2 4" "1 1 4" "2 2 4" "2 2 3" "1 1 3" "3 3 4"; do
  set -- $p; id=$(( $3*25 + $2*5 + $1 + 1 ))
  out=logs/cf_local/c1_positions/c_$1_$2_$3.log
  NV_KEEP=1 timeout 60 ./main_pauli_sweep_cubic5x5x9 4 2 1e-10 --state=NL --center=$id > "$out" 2>&1
  rc=$?
  echo "($1,$2,$3) id=$((id-1)) exit=$rc $(grep '^STEP' "$out" | cut -c1-70 | tr '\n' '|')"
done
