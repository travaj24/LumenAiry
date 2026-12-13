#!/bin/bash
# box-e: rank causes (a) / (b) of the design-larch wing deficit.  usage: _box_e_rank.sh <out_root>
OUT=$1
cd <repo>/validation/probe_fastpath_field_curvature || exit 1
for i in $(seq 1 60); do [ -f d_larch_rank_ab.py ] && break; sleep 10; done
sleep 15
export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONIOENCODING=cp1252:replace
for arm in base a b ab; do mkdir -p $OUT/$arm; done
for arm in base a b ab; do python -u d_larch_rank_ab.py $OUT/$arm $arm > $OUT/$arm/run.log 2>&1 & done
wait
echo DONE > $OUT/DONE
