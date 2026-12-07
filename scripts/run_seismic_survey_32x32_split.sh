#!/bin/bash
# run_seismic_survey_32x32_split.sh — success rate of the period-6 seismic detection on the
# 32x32 lattice (1024 qubits), strip program, one perturbed bond at a time.
#
# The base scans do not depend on the bond: they are taken from an existing trial
# (BASE, default the three-strip trial 1). For every bond only the two perturbed scans run.
# Bonds: N random lattice bonds (seed SEED) out of 1984 (H: r*31+c ; V: 992+r*32+c).
#
# Usage:  N=64 SEED=20261206 J=0.800 bash scripts/run_seismic_survey_32x32_split.sh
# Output: $OUT/summary.txt  (bond, declared bond, score, runner-up bond, runner-up score, hit)

cd /scratch/MPF/CppSim

N=${N:-64}; SEED=${SEED:-20261206}; J=${J:-0.800}
CUTS=${CUTS:-11_21}
K=$(( $(echo "$CUTS" | tr -cd '_' | wc -c) + 2 ))
BINARY="./main_split_rect32x32_k${K}_c${CUTS}"
CARDS=$(seq -s, 0 $((K-1)))
CHI=${CHI:-30}; STEPS=3; CUTOFF=1e-3; VHOP=${VHOP:-0.9}
BASE=${BASE:-"logs/repro_fixed/seismic_32x32_split/k${K}_c${CUTS}/trial_1"}
OUT=${OUT:-"logs/repro_fixed/seismic_32x32_split/survey_k${K}_chi${CHI}"}
GRAPH="data/graphs/rect_32x32.json"
mkdir -p $OUT

SCAN1="1,7,13,19,25,31,193,199,205,211,217,223,385,391,397,403,409,415,577,583,589,595,601,607,769,775,781,787,793,799,961,967,973,979,985,991"
SCAN2="100,106,112,118,124,292,298,304,310,316,484,490,496,502,508,676,682,688,694,700,868,874,880,886,892"

BONDS=$(python3 -c "import random; print(' '.join(str(b) for b in sorted(random.Random($SEED).sample(range(1984), $N))))")
echo "# 32x32 seismic survey: $N bonds, seed $SEED, J=$J, chi=$CHI, v_hop=$VHOP, $BINARY, base $BASE" > $OUT/summary.txt
echo "# bond declared score runner_up runner_up_score hit" >> $OUT/summary.txt

for B in $BONDS; do
    D=$OUT/bond_$B; mkdir -p $D
    cp $BASE/scan1_base.log $BASE/scan2_base.log $D/
    ROCR_VISIBLE_DEVICES=$CARDS $BINARY $CHI $STEPS $CUTOFF --center=$SCAN1 --observables=nvt --v_hop=$VHOP \
        --perturb-bond=${B},${J} > $D/scan1_pert.log 2> $D/scan1_pert.err
    ROCR_VISIBLE_DEVICES=$CARDS $BINARY $CHI $STEPS $CUTOFF --center=$SCAN2 --observables=nvt --v_hop=$VHOP \
        --perturb-bond=${B},${J} > $D/scan2_pert.log 2> $D/scan2_pert.err
    python3 scripts/detect_delta_logT.py --logdir $D --graph $GRAPH --top_k 1 --thr 0.01 > $D/detect.txt 2>&1
    awk -v b=$B '$1==1 && NF>=4 {d=$2; s=$4} $1==2 && NF>=4 {r=$2; rs=$4} END {print b, d, s, r, rs, (d==b ? "hit" : "MISS")}' \
        $D/detect.txt >> $OUT/summary.txt
    # keep only the lines the detection reads
    for f in $D/scan1_pert.log $D/scan2_pert.log; do grep "^PAULI_NL \|^\[split\] perturb\|^CHISTAT" $f > $f.tmp && mv $f.tmp $f; done
    rm -f $D/scan1_base.log $D/scan2_base.log
done
echo "# done $(date)" >> $OUT/summary.txt
grep -c " hit$" $OUT/summary.txt
