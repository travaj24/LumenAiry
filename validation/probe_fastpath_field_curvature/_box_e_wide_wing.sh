#!/bin/bash
# box-e: the five wide spot-centred single-emitter chains, 3 at a time,
# then the score.  usage: _box_e_wide_wing.sh <root>
ROOT=$1
cd <repo>/validation/probe_fastpath_field_curvature || exit 1
mkdir -p "$ROOT"
export OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3 PYTHONUNBUFFERED=1 PYTHONIOENCODING=cp1252:replace
run() { python -u d_larch_wide_wing.py run $1 $2 $3 $4 "$ROOT" > "$ROOT/log_e$1$2_$3_$4.log" 2>&1; }
run 3 3 0 0 & run 3 3 -2 -4 & run 7 7 0 0 & wait
run 7 7 -2 -4 & run 0 0 -2 -4 & wait
python -u d_larch_wide_wing.py score "$ROOT" > "$ROOT/score.log" 2>&1
echo DONE > "$ROOT/DONE"
