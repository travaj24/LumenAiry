#!/bin/bash
# box-e: the reviewer's D3 sets through this tree.  usage: _box_e_rev.sh <outdir>
OUT=$1; mkdir -p "$OUT"
T=<repo>
cd <repo>/validation/probe_fastpath_field_curvature/review_d3 || exit 1
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONIOENCODING=cp1252:replace MPLBACKEND=Agg
for g in miss single aberr misc; do python -u -W ignore d3_review.py "$T" $g > "$OUT/d3_$g.log" 2>&1 & done
wait
echo DONE > "$OUT/DONE"
