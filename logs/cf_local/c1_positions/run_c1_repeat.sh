#!/bin/bash
# Is the wrong C(1) repeatable? Vary chi, cutoff and SVD at two sources. Run inside the container.
cd "$(dirname "$0")/../../.." || exit 1
D=logs/cf_local/c1_positions
r() { # name center chi cutoff extra
  NV_KEEP=1 timeout 60 ./main_pauli_sweep_cubic5x5x9 $3 1 $4 --state=NL --center=$2 $5 $6 > $D/r_$1.log 2>&1
  echo "$1 exit=$? $(grep '^STEP' $D/r_$1.log | cut -c1-24) | $(grep -m1 '^CHISTAT' $D/r_$1.log) | $(grep -i 'ct_bp\|bp ' $D/r_$1.log | tail -1 | cut -c1-90)"
}
for k in a b c; do r 124_chi4_$k 112 4 1e-10; done
r 124_chi4_cut1e-6 112 4 1e-6
r 124_chi4_cut1e-3 112 4 1e-3
r 124_chi8 112 8 1e-10
r 124_chi4_gram 112 4 1e-10 --svd=gram64 --qr=cholesky64
for k in a b; do r 111_chi8_$k 32 8 1e-10; done
r 111_chi8_cut1e-3 32 8 1e-3
r 111_chi8_gram 32 8 1e-10 --svd=gram64 --qr=cholesky64
