#!/bin/bash
# box-e: per-group split of the e33 (0,0) acceptance chain, then the
# diffraction-inclusive (wave-element) chain.  usage: _box_e_split.sh <root> <cap>
ROOT=$1; CAP=$2
cd <repo> || exit 1
mkdir -p "$ROOT"
export OMP_NUM_THREADS=6 NUMBA_NUM_THREADS=6 PYTHONUNBUFFERED=1 PYTHONIOENCODING=cp1252:replace
python -u validation/probe_fastpath_field_curvature/d_larch_group_split.py split "$ROOT" "$CAP" > "$ROOT/run_split.log" 2>&1
python -u validation/probe_fastpath_field_curvature/d_larch_group_split.py tfchain "$ROOT" "$CAP" > "$ROOT/run_tfchain.log" 2>&1
echo DONE > "$ROOT/DONE"
