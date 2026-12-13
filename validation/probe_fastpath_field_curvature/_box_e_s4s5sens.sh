#!/bin/bash
# box-e: S4-S5 sensitivity + Z1 variants.  usage: _box_e_s4s5sens.sh <out_root>
OUT=$1
cd <repo>/validation/probe_fastpath_field_curvature || exit 1
for i in $(seq 1 60); do [ -f d_larch_s4s5_sens.py ] && break; sleep 10; done
sleep 20
export OMP_NUM_THREADS=6 NUMBA_NUM_THREADS=6 PYTHONUNBUFFERED=1 PYTHONIOENCODING=cp1252:replace
mkdir -p $OUT/sens $OUT/z5 $OUT/z20
python -u d_larch_s4s5_sens.py $OUT/sens sens > $OUT/sens/run.log 2>&1 &
python -u d_larch_s4s5_sens.py $OUT/z5 z1 5 > $OUT/z5/run.log 2>&1 &
python -u d_larch_s4s5_sens.py $OUT/z20 z1 20 > $OUT/z20/run.log 2>&1 &
wait
echo DONE > $OUT/DONE
