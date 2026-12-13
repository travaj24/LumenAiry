#!/bin/bash
# box-e: find the S4-S5 branch.  usage: _box_e_branch.sh <out_root>
OUT=$1
cd <repo>/validation/probe_fastpath_field_curvature || exit 1
for i in $(seq 1 60); do [ -f d_larch_s4s5_branch.py ] && break; sleep 10; done
sleep 15
export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONIOENCODING=cp1252:replace D_LARCHWALK_TREE=dbg_fastpath_acc4
for m in bisect toggles1 toggles2; do mkdir -p $OUT/$m; python -u d_larch_s4s5_branch.py $OUT/$m $m > $OUT/$m/run.log 2>&1 & done
wait
echo DONE > $OUT/DONE
