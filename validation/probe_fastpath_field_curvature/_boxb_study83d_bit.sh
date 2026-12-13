#!/bin/bash
# box B: the six acceptance cases with the STUDY83D LIBRARY (6752ebae) through the main runner and through the
# setup copy at its defaults (fold, W0 4, stop at the DOE) -- for the bit-for-bit comparison with study83d's own
# tiles (also computed on box B).  usage: _boxb_study83d_bit.sh
R=<scratch>/dbg_census
P=<repo>/validation/probe_fastpath_field_curvature
PY="${PY:-python}"
cd $P || exit 1
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=cp1252:replace MPLBACKEND=Agg NUMBA_CACHE_DIR=<scratch>/numba_cache_census
export OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2
DAM=<repo>/validation/repro_traced_carrier_larch/_dammann_larch_9x5sym_128_L8_s42_i3000_p113726pm.npy
T=<scratch>/dbg_census/trees/6752ebae
mkdir -p $R/x37d_main/cache $R/x37d_copy/cache $R/logs
cp $DAM $R/x37d_main/cache/; cp $DAM $R/x37d_copy/cache/
for mode in run runcopy; do
  [ $mode = run ] && O=x37d_main || O=x37d_copy
  for cs in "-1 -1 0 0" "-1 -1 -2 -4" "3 3 0 0" "7 7 0 0" "7 7 -2 -4" "0 0 -2 -4"; do set -- $cs
    $PY -u d_larch_commit_census.py $mode $T <scratch>/dbg_census/$O $1 $2 $3 $4 > $R/logs/${O}_e$1$2_m$3$4.log 2>&1 &
  done
done
wait
date > $R/logs/X37D_DONE
