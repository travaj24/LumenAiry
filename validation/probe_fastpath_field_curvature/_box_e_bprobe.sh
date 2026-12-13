#!/bin/bash
# box-e: root cause of cause (b) + the zero-excluded walk.  usage: _box_e_bprobe.sh <out_root>
OUT=$1
cd <repo>/validation/probe_fastpath_field_curvature || exit 1
for i in $(seq 1 90); do [ -f d_larch_group_b_probe.py ] && grep -q zero_power_frac d_larch_group_oracle_walk.py && break; sleep 10; done
sleep 15
export OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONIOENCODING=cp1252:replace D_LARCHWALK_TREE=dbg_fastpath_acc4
mkdir -p $OUT/walk $OUT/s24 $OUT/s26 $OUT/s22
python -u d_larch_group_oracle_walk.py $OUT/walk > $OUT/walk/run.log 2>&1 &
python -u d_larch_group_b_probe.py $OUT/s24 "Lens S24-S25" > $OUT/s24/run.log 2>&1 &
python -u d_larch_group_b_probe.py $OUT/s26 "Lens S26-S28" > $OUT/s26/run.log 2>&1 &
python -u d_larch_group_b_probe.py $OUT/s22 "Lens S22-S23" > $OUT/s22/run.log 2>&1 &
wait
echo DONE > $OUT/DONE
