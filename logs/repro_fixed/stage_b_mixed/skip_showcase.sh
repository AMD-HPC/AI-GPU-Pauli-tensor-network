#!/bin/bash
# Paolo, 2026-12-03: the chi=70 validation-mode run with both routines is not needed.
# The queue is already running, so this watcher stops that one run as soon as it starts;
# the queue then goes on to the two seismic runs.
cd /scratch/MPF/CppSim
S=logs/repro_fixed/stage_b_mixed/status
while ! grep -q "two cards validation chi=70" $S; do
  pid=$(pgrep -f 'rect11x11 70 40 1e-3 --center=61 --svd=gram64 --qr=cholesky64$')
  if [ -n "$pid" ]; then
    kill $pid
    echo "showcase chi=70 validation run SKIPPED at the user's request (pid $pid stopped) $(date +%F_%T)" >> $S
    break
  fi
  sleep 5
done
