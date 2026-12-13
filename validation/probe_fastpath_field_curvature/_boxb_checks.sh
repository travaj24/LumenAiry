#!/bin/bash
# box B: coordinator checks (b) taper sensitivity of the v2 reference and (d) aperture-map degree 8 / 12 on the
# worst order (e77 (-2,-4)), W0 3.90.  usage: _boxb_checks.sh   (root <scratch>/dbg_step1)
P=<repo>/validation/probe_fastpath_field_curvature
S=<repo>/validation/repro_traced_carrier_larch_plate
PY="${PY:-python}"
ROOT=<scratch>/dbg_step1
for i in $(seq 1 90); do grep -q "D_LARCH_REF_TAPER" $P/make_exact_ref_d_larch.py && grep -q "MAP_FIT_TOL_Q" $S/superpose_larch.py && break; sleep 10; done
sleep 10
cd $P || exit 1
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=cp1252:replace MPLBACKEND=Agg NUMBA_CACHE_DIR=<scratch>/numba_cache_dbgstep1
export D_LARCH_CACHE_DIR=$ROOT/cache D_LARCH_FORCE_SCIPY_FFT=1
mkdir -p $ROOT/refs_taper $ROOT/logs
for T in "1.10,1.15" "1.05,1.15"; do
  for c in "-1,-1 0,0" "7,7 -2,-4"; do set -- $c
    OMP_NUM_THREADS=4 D_LARCH_Z1_MM=10 D_LARCH_STOP_MM=19.444 D_LARCH_REF_START=point D_LARCH_REF_NRAY=2401 D_LARCH_REF_APOD=tan \
    D_LARCH_W0_UM=3.90 D_LARCH_SUBSTRATE=plate D_LARCH_REF_STOP_PLANE=pupil D_LARCH_REF_TAPER=$T \
      $PY -u make_exact_ref_d_larch.py $ROOT/refs_taper 8192 1.5 "$1" "$2" > $ROOT/logs/reftaper_${T}_$1.log 2>&1 &
  done
done
for D in 8 12; do
  OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3 D_LARCH_W0_UM=3.90 D_LARCH_SUBSTRATE=plate D_LARCH_SE_STOP_PLANE=pupil D_LARCH_SE_TAPER=none \
  D_LARCHCC_TAG=_deg$D D_LARCHCC_OVERRIDES="{\"D_LARCH_SE_MAP_DEG\": \"$D\"}" \
    $PY -u d_larch_corrected_chain.py run 7 7 -2 -4 $ROOT > $ROOT/logs/chain_deg$D.log 2>&1 &
done
wait
SE=$ROOT/se_w3p90; RT=$ROOT/refs_taper/exact_eikonal_ref_d_larch_em; RV=$ROOT/refs/exact_eikonal_ref_d_larch_em
B=_stop19p444mm_pointsrc_apodtan_w3p90_plate_pupilstop
$PY -u d_larch_score_corrected.py $ROOT/checks_b_d.json \
  "taper v2 1.075-1.15 onaxis|$SE/tiles_spot_plate_pupilstop/t_e-1-1_p0_p0.npz|${RV}-1-1_m+0+0$B.npz" \
  "taper 1.10-1.15 onaxis|$SE/tiles_spot_plate_pupilstop/t_e-1-1_p0_p0.npz|${RT}-1-1_m+0+0${B}_taper1p10-1p15.npz" \
  "taper 1.05-1.15 onaxis|$SE/tiles_spot_plate_pupilstop/t_e-1-1_p0_p0.npz|${RT}-1-1_m+0+0${B}_taper1p05-1p15.npz" \
  "taper v2 1.075-1.15 e77(-2,-4)|$SE/tiles_spot_plate_pupilstop/t_e77_m2_m4.npz|${RV}77_m-2-4$B.npz" \
  "taper 1.10-1.15 e77(-2,-4)|$SE/tiles_spot_plate_pupilstop/t_e77_m2_m4.npz|${RT}77_m-2-4${B}_taper1p10-1p15.npz" \
  "taper 1.05-1.15 e77(-2,-4)|$SE/tiles_spot_plate_pupilstop/t_e77_m2_m4.npz|${RT}77_m-2-4${B}_taper1p05-1p15.npz" \
  "map deg 8 e77(-2,-4)|$SE/tiles_spot_plate_pupilstop_deg8/t_e77_m2_m4.npz|${RV}77_m-2-4$B.npz" \
  "map deg 12 e77(-2,-4)|$SE/tiles_spot_plate_pupilstop_deg12/t_e77_m2_m4.npz|${RV}77_m-2-4$B.npz" \
  > $ROOT/logs/checks_b_d.log 2>&1
echo CHECKS_DONE > $ROOT/logs/CHECKS_DONE
