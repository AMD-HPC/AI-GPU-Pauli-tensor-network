#!/bin/bash
# Per-chi analysis of a finished 1GPU/2GPU pair:  bash logs/repro_fixed/analyze_pair.sh <chi>
cd /scratch/MPF/CppSim; R=logs/repro_fixed; c=$1
python3 -I scripts/analyze_2gpu_bias.py --state NLOC --floor 1e-6 --log1 $R/1gpu_chi${c}_s40.log \
    --log2 $R/2gpu_chi${c}_s40.log --cycles 1 40 --csv $R/nloc_chi$c.csv > $R/nloc_chi$c.txt 2>&1
mkdir -p $R/chi$c
ln -sf ../1gpu_chi${c}_s40.log $R/chi$c/1gpu_chi40_s40.log
ln -sf ../2gpu_chi${c}_s40.log $R/chi$c/2gpu_chi40_s40.log
ln -sf ../nloc_chi$c.csv $R/chi$c/nloc_1gpu_vs_2gpu.csv
python3 -I logs/long40/summarize_long40.py $R/chi$c > $R/summary_chi$c.txt 2>&1
tail -3 $R/summary_chi$c.txt
