#!/bin/bash
# box-e: S4-S5 maps + Z1 variants.  usage: _box_e_s4s5maps.sh <out_root>
OUT=$1
cd <repo>/validation/probe_fastpath_field_curvature || exit 1
for i in $(seq 1 60); do [ -f d_larch_s4s5_maps.py ] && grep -q D_LARCHWALK_Z1_MM d_larch_group_oracle_walk.py && break; sleep 10; done
export OMP_NUM_THREADS=6 NUMBA_NUM_THREADS=6 PYTHONUNBUFFERED=1 PYTHONIOENCODING=cp1252:replace
mkdir -p $OUT/z10 $OUT/z5 $OUT/z20
D_LARCHWALK_Z1_MM=10 python -u d_larch_s4s5_maps.py $OUT/z10 full > $OUT/z10/run.log 2>&1 &
D_LARCHWALK_Z1_MM=5 python -u d_larch_s4s5_maps.py $OUT/z5 chain_only > $OUT/z5/run.log 2>&1 &
D_LARCHWALK_Z1_MM=20 python -u d_larch_s4s5_maps.py $OUT/z20 chain_only > $OUT/z20/run.log 2>&1 &
wait
echo DONE > $OUT/DONE
