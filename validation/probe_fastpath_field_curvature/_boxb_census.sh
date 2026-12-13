#!/bin/bash
# box B: the second half of the commit census (commits from index FIRST of commits.txt to the end, in order;
# box-e does the first half -- consecutive commits are compared on ONE box only), then the six acceptance cases
# at the head library through the main runner and through the setup copy at its defaults (fold, W0 4,
# stop at the DOE), compared bit for bit with each other and with study83d's own tiles (also box B).
# usage: _boxb_census.sh <first_index>     (trees: <scratch>/dbg_census/trees/<hash>/lumenairy)
FIRST=$1
R=<scratch>/dbg_census
P=<repo>/validation/probe_fastpath_field_curvature
PY="${PY:-python}"
for i in $(seq 1 720); do [ -f <scratch>/dbg_step1/logs/DONE ] && break; sleep 20; done
cd $P || exit 1
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=cp1252:replace MPLBACKEND=Agg NUMBA_CACHE_DIR=<scratch>/numba_cache_census
export OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2
mkdir -p $R/logs
DAM=<repo>/validation/repro_traced_carrier_larch/_dammann_larch_9x5sym_128_L8_s42_i3000_p113726pm.npy
C=$(cat $R/commits.txt | tr ' ' '\n' | tail -n +$((FIRST + 1)))
n=0
for h in $C; do
  for cs in "7 7 -2 -4" "3 3 0 0"; do set -- $cs
    mkdir -p $R/out/$h/cache; cp $DAM $R/out/$h/cache/ 2>/dev/null
    $PY -u d_larch_commit_census.py run <scratch>/dbg_census/trees/$h <scratch>/dbg_census/out/$h $1 $2 $3 $4 > $R/logs/${h}_e$1$2_m$3$4.log 2>&1 &
    n=$((n+1))
    if [ $((n % 10)) -eq 0 ]; then wait; fi
  done
done
wait
H=$(echo $C | tr ' ' ',')
$PY -u d_larch_commit_census.py compare <scratch>/dbg_census/out $H t_e77_m2_m4 > $R/logs/compare_e77.log 2>&1
$PY -u d_larch_commit_census.py compare <scratch>/dbg_census/out $H t_e33_p0_p0 > $R/logs/compare_e33.log 2>&1
date > $R/logs/CENSUS_DONE
T=<scratch>/dbg_census/trees/b5411554
mkdir -p $R/acc_main/cache $R/acc_copy/cache
cp $DAM $R/acc_main/cache/; cp $DAM $R/acc_copy/cache/
for mode in run runcopy; do
  [ $mode = run ] && O=acc_main || O=acc_copy
  for cs in "-1 -1 0 0" "-1 -1 -2 -4" "3 3 0 0" "7 7 0 0" "7 7 -2 -4" "0 0 -2 -4"; do set -- $cs
    $PY -u d_larch_commit_census.py $mode $T <scratch>/dbg_census/$O $1 $2 $3 $4 > $R/logs/${O}_e$1$2_m$3$4.log 2>&1 &
  done
done
wait
date > $R/logs/ACC_DONE
