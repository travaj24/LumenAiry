#!/bin/bash
# box-e: six extra corrected references for the study83e accuracy sample (W0 3.90, substrate as glass, stop in the
# exit pupil, tan-Gaussian source, wide crop): e70 (+2,-4), e07 (-2,+4), e73 (+1,+2), e04 (-1,+3), e52 (0,0),
# e47 (+2,+4); three at a time.  usage: _box_e_extra_refs.sh   (out <scratch>/dbg_extra/refs)
OUT=<scratch>/dbg_extra/refs; mkdir -p <scratch>/dbg_extra/refs <scratch>/dbg_extra/logs
cd <repo>/validation/probe_fastpath_field_curvature || exit 1
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=cp1252:replace MPLBACKEND=Agg OMP_NUM_THREADS=6 \
  D_LARCH_Z1_MM=10 D_LARCH_STOP_MM=19.444 D_LARCH_REF_START=point D_LARCH_REF_NRAY=2401 D_LARCH_REF_APOD=tan \
  D_LARCH_W0_UM=3.90 D_LARCH_SUBSTRATE=plate D_LARCH_REF_STOP_PLANE=pupil D_LARCH_REF_WIDE_HALF=768
run() { python -u make_exact_ref_d_larch.py $OUT 8192 1.5 "$1" "$2" > <scratch>/dbg_extra/logs/ref_$3.log 2>&1; }
run "7,0" "2,-4" e70 & run "0,7" "-2,4" e07 & run "7,3" "1,2" e73 & wait
run "0,4" "-1,3" e04 & run "5,2" "0,0" e52 & run "4,7" "2,4" e47 & wait
date > <scratch>/dbg_extra/logs/REFS_DONE
