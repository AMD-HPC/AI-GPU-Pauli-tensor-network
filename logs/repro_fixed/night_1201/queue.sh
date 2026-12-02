#!/bin/bash
# Night queue, 2026-12-01 (all three MI100 free). Starts when the chi=50 lean reruns end.
#   0  rebuild the 2GPU programs (one-card option, --observables)
#   1  --observables check: both / ct / nvt at chi=10, 40 steps, against the reference log.
#      The timing series below uses --observables=ct and is skipped if this check fails.
#   2  memory probes: both halves on ONE card at chi = 62 64 65 66 (2 steps; memory is
#      allocated in full at start)                                              [card 2]
#   3  timing, C(t) only, 40 steps, 11x11, lean step:
#        two cards               chi = 40 50 60                                 [cards 0+1]
#        one card, two streams   chi = 40 50 60, then serial control at chi=40  [card 2]
#   4  how many streams fill a card: 1, 2, 3, 4, 6 identical 1GPU runs sharing card 0 at
#      chi=30, and 1, 2, 3 at chi=40 (14 steps)                                 [card 0]
#   5  31x31 seismic, bond 194, n(v,t) only (compare time with the both-mode trial) [cards 0+1]
cd /scratch/MPF/CppSim
R=logs/repro_fixed; L=$R/night_1201; S=$L/status
G=./main_pauli_sweep_2gpu_rect11x11
until grep -q ALL_DONE $R/onecard_lean/status 2>/dev/null; do sleep 30; done
echo "START $(date +%F_%T)" >> $S

# 0 ── rebuild
make -B PHYS_DIM=4 main_pauli_sweep_2gpu_rect11x11 main_pauli_sweep_2gpu_rect7x14 main_pauli_sweep_2gpu_rect31x31 > $L/build.out 2>&1
echo "build exit=$? $(date +%F_%T)" >> $S

# 2 ── memory probes on card 2 (in the background of step 1)
(
  for chi in 62 64 65 66; do
    ROCR_VISIBLE_DEVICES=2 $G $chi 2 1e-3 --center=61 --one-card --observables=ct > $L/probe_onecard_chi$chi.log 2>&1 &
    pid=$!
    peak=0
    while kill -0 $pid 2>/dev/null; do
      u=$(/opt/rocm/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep "GPU\[2\].*Used" | awk '{print $NF}')
      [ -n "$u" ] && [ "$u" -gt "$peak" ] && peak=$u
      sleep 2
    done
    wait $pid
    echo "probe one-card chi=$chi exit=$? peak_vram_bytes=$peak steps=$(grep -c '^STEP' $L/probe_onecard_chi$chi.log) $(date +%F_%T)" >> $S
  done
  echo "PROBES_DONE $(date +%F_%T)" >> $S
) &
PROBES=$!

# 1 ── observables check on cards 0+1
key() { grep "$1" "$2" | md5sum | cut -c1-12; }
REF=$R/2gpu_chi10_s40.log
for m in both ct nvt; do
  ROCR_VISIBLE_DEVICES=0,1 $G 10 40 1e-3 --center=61 --observables=$m > $L/obs_chi10_s40_$m.log 2>&1
done
ok=1
[ "$(key '^PAULI\|^C_NL\|^FMEAN' $L/obs_chi10_s40_both.log)" = "$(key '^PAULI\|^C_NL\|^FMEAN' $REF)" ] || ok=0
[ "$(key '^C_NL' $L/obs_chi10_s40_ct.log)" = "$(key '^C_NL' $REF)" ] || ok=0
[ "$(key '^PAULI\|^FMEAN' $L/obs_chi10_s40_nvt.log)" = "$(key '^PAULI\|^FMEAN' $REF)" ] || ok=0
[ "$(grep -c '^PAULI' $L/obs_chi10_s40_ct.log)" = "0" ] || ok=0
[ "$(grep -c '^C_NL' $L/obs_chi10_s40_nvt.log)" = "0" ] || ok=0
echo "observables check ok=$ok $(date +%F_%T)" >> $S
wait $PROBES

# 3 ── timing series, C(t) only
if [ $ok = 1 ]; then
  (
    for chi in 40 50 60; do
      ROCR_VISIBLE_DEVICES=0,1 $G $chi 40 1e-3 --center=61 --observables=ct > $L/twocards_ct_chi$chi.log 2>&1
      echo "two cards ct chi=$chi exit=$? $(date +%F_%T)" >> $S
    done
  ) &
  (
    for chi in 40 50 60; do
      ROCR_VISIBLE_DEVICES=2 $G $chi 40 1e-3 --center=61 --one-card --observables=ct > $L/onecard_ct_chi$chi.log 2>&1
      echo "one card 2 streams ct chi=$chi exit=$? $(date +%F_%T)" >> $S
    done
    ROCR_VISIBLE_DEVICES=2 $G 40 40 1e-3 --center=61 --one-card-serial --observables=ct > $L/onecard_serial_ct_chi40.log 2>&1
    echo "one card serial ct chi=40 exit=$? $(date +%F_%T)" >> $S
  ) &
  wait
else
  echo "timing series SKIPPED (observables check failed)" >> $S
fi

# 4 ── streams per card (1GPU program, identical runs sharing card 0)
share() {  # chi, n
  local chi=$1 n=$2 t0=$(date +%s)
  for k in $(seq 1 $n); do
    ROCR_VISIBLE_DEVICES=0 ./main_pauli_sweep_rect11x11 $chi 14 1e-3 --center=61 --state=NL > $L/share_chi${chi}_n${n}_$k.log 2>&1 &
  done
  wait
  echo "share chi=$chi streams=$n wall=$(( $(date +%s) - t0 ))s $(date +%F_%T)" >> $S
}
for n in 1 2 3 4 6; do share 30 $n; done
for n in 1 2 3; do share 40 $n; done

# 5 ── 31x31 seismic, n(v,t) only
if [ $ok = 1 ]; then
  sed 's/--bp-max=\$BP_MAX /--bp-max=$BP_MAX --observables=nvt /' scripts/run_seismic_period6_31x31_2gpu.sh > $L/run_seismic_31x31_nvt.sh
  LOGDIR=$L/seismic_31x31_nvt/trial_1 bash $L/run_seismic_31x31_nvt.sh 194 0.800 1 > $L/seismic_31x31_nvt_trial_1.out 2>&1
  echo "seismic 31x31 nvt exit=$? $(date +%F_%T)" >> $S
fi
echo "NIGHT_DONE $(date +%F_%T)" >> $S
