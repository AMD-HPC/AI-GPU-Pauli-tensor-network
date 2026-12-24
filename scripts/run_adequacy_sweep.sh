#!/bin/bash
# Chi adequacy sweep: 21x21, chi BP, 20 steps, gram64+cholesky64.
# Produces logs/adequacy_sweep/21x21_chi{N}_chi_keep.log for chi in 4 8 12 40 50 60.
# chi=20 and chi=30 already exist in logs/repro_fixed/normbp/.
#
# Usage (repo root, inside container or with hipcc on PATH):
#   bash scripts/run_adequacy_sweep.sh [steps]        # default 20 steps
#
# Parallelism: 3 cards. Round 1: chi=4,8,12. Round 2: chi=40,50,60.
# chi=60 on one MI100 (gram64): ~97 s/step => ~32 min for 20 steps.
# NOTES: NOTES_20261224_adequacy_sweep_plan.md

set -e
cd /scratch/MPF/CppSim

T=${1:-20}
OUT=logs/adequacy_sweep
OPT="1e-3 --svd=gram64 --qr=cholesky64"
mkdir -p $OUT

run_one() {
    local chi=$1 card=$2
    local log=$OUT/21x21_chi${chi}_chi_keep.log
    if [ -f "$log" ] && grep -q "^exit=0" "$log"; then
        echo "chi=$chi: already done, skipping"
        return
    fi
    echo "chi=$chi on card $card -> $log"
    HIP_VISIBLE_DEVICES=$card NV_KEEP=1 ./main_split_rect21x21_k1 $chi $T $OPT --center=221 \
        > $log 2>&1
    echo "exit=$?" >> $log
}

echo "=== Round 1: chi=4, 8, 12 (cards 0, 1, 2) ==="
run_one 4  0 &
run_one 8  1 &
run_one 12 2 &
wait
echo "Round 1 done"

echo "=== Round 2: chi=40, 50, 60 (cards 0, 1, 2) ==="
run_one 40 0 &
run_one 50 1 &
run_one 60 2 &
wait
echo "Round 2 done"

echo ""
echo "Exit codes:"
for chi in 4 8 12 40 50 60; do
    code=$(grep "^exit=" $OUT/21x21_chi${chi}_chi_keep.log 2>/dev/null | tail -1)
    echo "  chi=$chi: $code"
done
echo "Logs in $OUT/"
echo "Next: update scripts/plot_chi_adequacy.py PAIRS_21 and regenerate figure."
echo "See NOTES/NOTES_20261224_adequacy_sweep_plan.md for the full plan."
