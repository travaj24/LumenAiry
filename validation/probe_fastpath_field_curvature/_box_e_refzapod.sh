#!/bin/bash
# box-e: point-source references with the Zemax file's apodization (G 2.3 in sine, NA 0.16 hard), 2401 rays,
# plus the Gaussian-weight reference on axis for comparison.  usage: _box_e_refzapod.sh <out>
OUT=$1; mkdir -p "$OUT"
cd <repo>/validation/probe_fastpath_field_curvature || exit 1
for i in $(seq 1 90); do grep -q "D_LARCH_REF_APOD" make_exact_ref_d_larch.py && break; sleep 10; done
sleep 15
export OMP_NUM_THREADS=6 PYTHONUNBUFFERED=1 PYTHONIOENCODING=cp1252:replace D_LARCH_Z1_MM=10 D_LARCH_STOP_MM=19.444 D_LARCH_REF_START=point D_LARCH_REF_NRAY=2401
D_LARCH_REF_APOD=zemax python -u make_exact_ref_d_larch.py "$OUT" 8192 1.5 "3,3;-1,-1" "0,0" > "$OUT/run_z00.log" 2>&1 &
D_LARCH_REF_APOD=zemax python -u make_exact_ref_d_larch.py "$OUT" 8192 1.5 "7,7" "-2,-4" > "$OUT/run_z24.log" 2>&1 &
D_LARCH_REF_APOD=gauss python -u make_exact_ref_d_larch.py "$OUT" 8192 1.5 "-1,-1" "0,0" > "$OUT/run_g00.log" 2>&1 &
wait
echo DONE > "$OUT/DONE"
