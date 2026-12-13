#!/bin/bash
# box-e: one production chain per library commit for two cases (e77 (-2,-4), e33 (0,0)), 8 at a time, then the
# bit-for-bit comparison of consecutive commits.  Trees: <scratch>/dbg_census/trees/<hash>/lumenairy.
# usage: _box_e_census.sh   (waits for the task-D chains to finish first)
R=<scratch>/dbg_census
P=<repo>/validation/probe_fastpath_field_curvature
for i in $(seq 1 720); do [ -f <scratch>/dbg_corr/logs/CHAINS_DONE ] && break; sleep 20; done
for i in $(seq 1 60); do grep -q "LUMENAIRY_ROOT" $P/d_larch_commit_census.py 2>/dev/null && break; sleep 10; done
rm -f $R/logs/*.log $R/logs/DONE
cd $P || exit 1
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=cp1252:replace MPLBACKEND=Agg NUMBA_CACHE_DIR=<scratch>/numba_cache_census
export OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3
mkdir -p $R/logs
C=$(cat $R/commits.txt)
n=0
for h in $C; do
  for cs in "7 7 -2 -4" "3 3 0 0"; do set -- $cs
    mkdir -p $R/out/$h/cache
    cp <repo>/validation/repro_traced_carrier_larch/_dammann_larch_9x5sym_128_L8_s42_i3000_p113726pm.npy $R/out/$h/cache/ 2>/dev/null
    python -u d_larch_commit_census.py run <scratch>/dbg_census/trees/$h <scratch>/dbg_census/out/$h $1 $2 $3 $4 > $R/logs/${h}_e$1$2_m$3$4.log 2>&1 &
    n=$((n+1))
    if [ $((n % 8)) -eq 0 ]; then wait; fi
  done
done
wait
H=$(echo $C | tr ' ' ',')
python -u d_larch_commit_census.py compare <scratch>/dbg_census/out $H t_e77_m2_m4 > $R/logs/compare_e77.log 2>&1
python -u d_larch_commit_census.py compare <scratch>/dbg_census/out $H t_e33_p0_p0 > $R/logs/compare_e33.log 2>&1
date > $R/logs/DONE
# ---- the six acceptance cases at the head library (this worktree): main runner vs the setup COPY at its
# defaults (fold, W0 4), production settings; compared bit for bit with each other (and, on box A, with study83d)
T=<scratch>/dbg_census/trees/b5411554
mkdir -p $R/acc_main/cache $R/acc_copy/cache
cp <repo>/validation/repro_traced_carrier_larch/_dammann_larch_9x5sym_128_L8_s42_i3000_p113726pm.npy $R/acc_main/cache/
cp $R/acc_main/cache/*.npy $R/acc_copy/cache/
for mode in run runcopy; do
  [ $mode = run ] && O=acc_main || O=acc_copy
  for cs in "-1 -1 0 0" "-1 -1 -2 -4" "3 3 0 0" "7 7 0 0" "7 7 -2 -4" "0 0 -2 -4"; do set -- $cs
    python -u d_larch_commit_census.py $mode $T <scratch>/dbg_census/$O $1 $2 $3 $4 > $R/logs/${O}_e$1$2_m$3$4.log 2>&1 &
  done
  wait
done
date > $R/logs/ACC_DONE
