#!/bin/bash
# CF, 23 Dec 2026: references and gauge test for the two NV_GATE_FULL tensor sets (chi=4, 11x11)
cd /home/paolo/Test/CppSim; G=logs/cf_local/gatefull
for v in full diag; do
  L=$G/11x11_chi4_gate$v.log
  python3 scripts/boundary_mps_nvt.py --dump $G/dump_${v}_chi4 --log $L --steps 10,20,30 --D 64,128 --out $G/bmps_gate${v}_chi4_maps.txt > $G/bmps_gate${v}_chi4.txt 2>&1
  python3 scripts/bp_gauge_test.py --dump $G/dump_${v}_chi4 --steps 10,20,30 --ref $G/bmps_gate${v}_chi4_maps.txt --D 128 > $G/bp_gauge_gate${v}_chi4.txt 2>&1
done
echo done
