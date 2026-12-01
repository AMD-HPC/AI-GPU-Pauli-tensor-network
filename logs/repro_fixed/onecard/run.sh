#!/bin/bash
# One card, two streams (first experiment of NOTES_20261130_next_session_plan.md).
# Test binary _onecard_11x11 = 2GPU 11x11 program + --one-card / --one-card-serial.
cd /scratch/MPF/CppSim
L=logs/repro_fixed/onecard
( ROCR_VISIBLE_DEVICES=2 ./_onecard_11x11 50 14 1e-3 --center=61 --one-card        > $L/onecard_2streams_chi50.log 2>&1; echo "2streams chi50 exit=$? $(date +%F_%T)" >> $L/status ) &
( ROCR_VISIBLE_DEVICES=0 ./_onecard_11x11 50 14 1e-3 --center=61 --one-card-serial > $L/onecard_serial_chi50.log   2>&1; echo "serial chi50 exit=$? $(date +%F_%T)" >> $L/status ) &
( ROCR_VISIBLE_DEVICES=1 ./_onecard_11x11 10 40 1e-3 --center=61 --one-card        > $L/onecard_2streams_chi10_s40.log 2>&1; echo "2streams chi10 exit=$? $(date +%F_%T)" >> $L/status ) &
wait
echo "ALL_DONE $(date +%F_%T)" >> $L/status
