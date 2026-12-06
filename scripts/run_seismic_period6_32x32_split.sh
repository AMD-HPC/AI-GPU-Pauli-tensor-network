#!/bin/bash
# run_seismic_period6_32x32_split.sh — period-6 quincunx seismic on the 32x32 lattice
# (1024 qubits) with the GENERATED strip program (gen_rect_split.py --nx 32 --ny 32 --cuts ...).
#
# Same experiment as run_seismic_period6_32x32.sh (older hand-written program):
# Scan 1: 36 centers, rows and cols 0,6,...,30.  Scan 2: 25 centers, rows and cols 3,9,...,27.
# Each scan is run twice, base and with one perturbed bond. n(v,t) only (C(t) is not used),
# lightcone allocation --v_hop (cones cross the cuts).
# Bond ids are lattice ids: H bond (r,c)-(r,c+1) = r*31+c ; V bond (r,c)-(r+1,c) = 992+r*32+c.
# Bond 200 = (6,14)-(6,15), two hops from the center at (6,12).
#
# Usage:
#   bash scripts/run_seismic_period6_32x32_split.sh <bond> <J_pert> [trial_id]
#   CUTS=15 bash scripts/run_seismic_period6_32x32_split.sh 200 0.800 1        # two strips
#   CUTS=11_21 bash scripts/run_seismic_period6_32x32_split.sh 200 0.800 1     # three strips (default)
#   CHI=20 VHOP=0 EXTRA="--svd=gram64 --qr=cholesky64" LOGDIR=... bash ...     # VHOP=0: no lightcone

BOND=${1:-200}
J_PERT=${2:-0.800}
TRIAL=${3:-1}

cd /scratch/MPF/CppSim

CUTS=${CUTS:-11_21}
K=$(( $(echo "$CUTS" | tr -cd '_' | wc -c) + 2 ))
BINARY="./main_split_rect32x32_k${K}_c${CUTS}"
CARDS=$(seq -s, 0 $((K-1)))
GRAPH="data/graphs/rect_32x32.json"
CHI=${CHI:-30}; STEPS=${STEPS:-3}; CUTOFF=1e-3; VHOP=${VHOP:-0.9}
LOGDIR=${LOGDIR:-"logs/repro_fixed/seismic_32x32_split/k${K}_c${CUTS}/trial_${TRIAL}"}
mkdir -p $LOGDIR

OPTS="--observables=nvt ${EXTRA}"
if [ "$VHOP" != "0" ]; then OPTS="$OPTS --v_hop=$VHOP"; fi

SCAN1="1,7,13,19,25,31,193,199,205,211,217,223,385,391,397,403,409,415,577,583,589,595,601,607,769,775,781,787,793,799,961,967,973,979,985,991"
SCAN2="100,106,112,118,124,292,298,304,310,316,484,490,496,502,508,676,682,688,694,700,868,874,880,886,892"

echo "=== Period-6 32x32 seismic, strip program $BINARY  Trial=$TRIAL  Bond=$BOND  J=$J_PERT  chi=$CHI  steps=$STEPS  v_hop=$VHOP ==="

run_scan() {
    local SID=$1; local CENTERS=$2
    local T0=$(date +%s)
    ROCR_VISIBLE_DEVICES=$CARDS $BINARY $CHI $STEPS $CUTOFF --center=$CENTERS $OPTS \
        > $LOGDIR/scan${SID}_base.log 2> $LOGDIR/scan${SID}_base.err
    echo "  scan $SID base exit=$?  $(( $(date +%s) - T0 )) s"
    T0=$(date +%s)
    ROCR_VISIBLE_DEVICES=$CARDS $BINARY $CHI $STEPS $CUTOFF --center=$CENTERS $OPTS \
        --perturb-bond=${BOND},${J_PERT} \
        > $LOGDIR/scan${SID}_pert.log 2> $LOGDIR/scan${SID}_pert.err
    echo "  scan $SID pert exit=$?  $(( $(date +%s) - T0 )) s"
    grep "^CHISTAT" $LOGDIR/scan${SID}_base.log | tail -1
}

run_scan 1 "$SCAN1"
run_scan 2 "$SCAN2"

echo "--- Detection: dlnT ---"
python3 scripts/detect_delta_logT.py --logdir $LOGDIR --graph $GRAPH --top_k 1 --thr 0.01
echo "Done. Logs: $LOGDIR"
