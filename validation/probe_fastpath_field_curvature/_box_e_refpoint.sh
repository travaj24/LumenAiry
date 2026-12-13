#!/bin/bash
# box-e: point-source-start exact references (stop 19.444 mm), five cases.  usage: _box_e_refpoint.sh <out>
OUT=$1; mkdir -p "$OUT"
cd <repo>/validation/probe_fastpath_field_curvature || exit 1
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONIOENCODING=cp1252:replace D_LARCH_Z1_MM=10 D_LARCH_STOP_MM=19.444 D_LARCH_REF_START=point
python -u make_exact_ref_d_larch.py "$OUT" 8192 1.5 "3,3;7,7" "0,0;-2,-4" > "$OUT/run1.log" 2>&1
python -u make_exact_ref_d_larch.py "$OUT" 8192 1.5 "0,0" "-2,-4" > "$OUT/run2.log" 2>&1
echo DONE > "$OUT/DONE"
