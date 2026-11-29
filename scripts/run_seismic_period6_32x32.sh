#!/bin/bash
# run_seismic_period6_32x32.sh — Period-6 quincunx seismic on 3-GPU 32x32.
#
# Two scans, each run as base+pert on 3 GPUs (GPU0:rows 0-16, GPU1:rows 17-31, GPU2:slice BP).
# Scan 1: 36 centers, rows [0,6,12,18,24,30] x cols [0,6,12,18,24,30]
# Scan 2: 25 centers, rows [3,9,15,21,27]    x cols [3,9,15,21,27]
#
# Usage:
#   bash scripts/run_seismic_period6_32x32.sh <bond> <J_pert> [trial_id]
#   bash scripts/run_seismic_period6_32x32.sh 200 0.800 1

BOND=${1:-200}
J_PERT=${2:-0.800}
TRIAL=${3:-1}

cd /scratch/MPF/CppSim

BINARY="./main_pauli_sweep_2gpu_rect32x32"
GRAPH="data/graphs/rect_32x32.json"
CHI=${CHI:-30}; STEPS=3; CUTOFF=1e-3; VHOP=0.9; BP_MAX=300   # override with CHI=...
LOGDIR=${LOGDIR:-"logs/seismic_32x32/trial_${TRIAL}"}   # override with LOGDIR=... to keep older logs
mkdir -p $LOGDIR

SCAN1="1,7,13,19,25,31,193,199,205,211,217,223,385,391,397,403,409,415,577,583,589,595,601,607,769,775,781,787,793,799,961,967,973,979,985,991"
SCAN2="100,106,112,118,124,292,298,304,310,316,484,490,496,502,508,676,682,688,694,700,868,874,880,886,892"

PERTURB="${BOND},${J_PERT}"

echo "================================================================"
echo "=== Period-6 3-GPU 32x32 Seismic  Trial=$TRIAL  Bond=$BOND  J=$J_PERT ==="
echo "================================================================"
echo "Chi=$CHI  Steps=$STEPS  v_hop=$VHOP  bp_max=$BP_MAX  Scan1=36c  Scan2=25c"
echo ""

run_scan() {
    local SID=$1; local CENTERS=$2
    echo "--- Scan $SID ---"
    $BINARY $CHI $STEPS $CUTOFF \
        --center=$CENTERS \
        --v_hop=$VHOP \
        --bp-max=$BP_MAX \
        > $LOGDIR/scan${SID}_base.log 2>&1
    echo "  base done"
    $BINARY $CHI $STEPS $CUTOFF \
        --center=$CENTERS \
        --v_hop=$VHOP \
        --bp-max=$BP_MAX \
        --perturb-bond=$PERTURB \
        > $LOGDIR/scan${SID}_pert.log 2>&1
    echo "  pert done"
    grep "^STEP" $LOGDIR/scan${SID}_base.log | tail -1
}

run_scan 1 "$SCAN1"
run_scan 2 "$SCAN2"

echo ""
echo "Logs: $LOGDIR"
echo "Done."
