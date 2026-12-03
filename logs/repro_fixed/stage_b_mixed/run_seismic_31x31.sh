#!/bin/bash
# run_seismic_period6_31x31_2gpu.sh — period-6 quincunx seismic on the 31x31 lattice
# (961 qubits) with the GENERATED 2GPU program (gen_rect_2gpu_split.py --nx 31 --ny 31;
# GPU0 rows 0-15, GPU1 rows 15-30). No --v_hop in the generated program: every bond is
# allocated at chi (about 14 GB per GPU at chi=30).
#
# Scan 1: 36 centers, rows and cols 0,6,...,30.  Scan 2: 25 centers, rows and cols 3,9,...,27.
# Bond ids are full-lattice ids: H bond (r,c)-(r,c+1) = r*30+c ; V bond (r,c)-(r+1,c) = 930+r*31+c.
# Default bond 194 = (6,14)-(6,15), the counterpart of bond 200 on 16x32/32x32 (two hops from
# the center at (6,12)). Bond 195 = (6,15)-(6,16) is midway between two centers: weakest signal.
#
# Usage:
#   bash scripts/run_seismic_period6_31x31_2gpu.sh <bond> <J_pert> [trial_id]
#   CHI=20 LOGDIR=... bash scripts/run_seismic_period6_31x31_2gpu.sh 194 0.800 1

BOND=${1:-194}
J_PERT=${2:-0.800}
TRIAL=${3:-1}

cd /scratch/MPF/CppSim

BINARY="./main_pauli_sweep_2gpu_rect31x31"
GRAPH="data/graphs/rect_31x31.json"
CHI=${CHI:-30}; STEPS=${STEPS:-3}; CUTOFF=1e-3; BP_MAX=300
LOGDIR=${LOGDIR:-"logs/seismic_31x31_2gpu/trial_${TRIAL}"}
mkdir -p $LOGDIR

SCAN1="1,7,13,19,25,31,187,193,199,205,211,217,373,379,385,391,397,403,559,565,571,577,583,589,745,751,757,763,769,775,931,937,943,949,955,961"
SCAN2="97,103,109,115,121,283,289,295,301,307,469,475,481,487,493,655,661,667,673,679,841,847,853,859,865"

echo "=== Period-6 2GPU (generated) 31x31 seismic  Trial=$TRIAL  Bond=$BOND  J=$J_PERT  chi=$CHI  steps=$STEPS ==="

run_scan() {
    local SID=$1; local CENTERS=$2
    ROCR_VISIBLE_DEVICES=0,1 $BINARY $CHI $STEPS $CUTOFF --center=$CENTERS --bp-max=$BP_MAX --observables=nvt --svd=gram64 --qr=cholesky64 \
        > $LOGDIR/scan${SID}_base.log 2> $LOGDIR/scan${SID}_base.err
    echo "  scan $SID base exit=$?"
    ROCR_VISIBLE_DEVICES=0,1 $BINARY $CHI $STEPS $CUTOFF --center=$CENTERS --bp-max=$BP_MAX --observables=nvt --svd=gram64 --qr=cholesky64 \
        --perturb-bond=${BOND},${J_PERT} \
        > $LOGDIR/scan${SID}_pert.log 2> $LOGDIR/scan${SID}_pert.err
    echo "  scan $SID pert exit=$?"
    grep "^STEP" $LOGDIR/scan${SID}_base.log | tail -1
}

run_scan 1 "$SCAN1"
run_scan 2 "$SCAN2"

echo "--- Detection: dlnT ---"
python3 scripts/detect_delta_logT.py --logdir $LOGDIR --graph $GRAPH --top_k 1 --thr 0.01
echo "Done. Logs: $LOGDIR"
