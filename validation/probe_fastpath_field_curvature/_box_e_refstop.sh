#!/bin/bash
# box-e: test 1 -- the exact-eikonal reference for e33 (0,0) rebuilt with
# a hard / area-weighted stop at 1x / 2x ray density.  usage: _box_e_refstop.sh <root>
ROOT=$1
cd <repo>/validation/probe_fastpath_field_curvature || exit 1
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONIOENCODING=cp1252:replace D_LARCH_Z1_MM=10 D_LARCH_STOP_MM=19.444
for MODE in hard area; do
  for NR in 1201 2401; do
    OUT="$ROOT/${MODE}_${NR}"
    mkdir -p "$OUT"
    D_LARCH_STOP_MODE=$MODE D_LARCH_REF_NRAY=$NR python -u make_exact_ref_d_larch.py "$OUT" 8192 1.5 "3,3" "0,0" > "$OUT/run.log" 2>&1
  done
done
echo DONE > "$ROOT/DONE"
