#!/bin/bash
# box B: coordinator step 1 -- chain run UNSTOPPED with the stop applied in the exit pupil at the read-out,
# against corrected references (reference v2: first rim loss from launch directions, wide crop).
#   phase refs:   8 references (W0 3.90 / 4.00), 4 at a time
#   phase chains: 12 chains (six acceptance cases x W0 3.90 / 4.00, pupil-plane stop) + 2 taper variants
#   phase score:  scores, pupil comparisons, Zemax-style rows
# usage: _boxb_step1.sh <root> [refs|chains|score|all]
ROOT=$1; PH=${2:-all}
P=<repo>/validation/probe_fastpath_field_curvature
S=<repo>/validation/repro_traced_carrier_larch_plate
PY="${PY:-python}"
mkdir -p "$ROOT/logs" "$ROOT/refs" "$ROOT/cache"
for i in $(seq 1 120); do
  if grep -q "D_LARCH_FORCE_SCIPY_FFT" $P/make_exact_ref_d_larch.py 2>/dev/null && grep -q "_QL0" $P/make_exact_ref_d_larch.py \
     && grep -q "def aperture_map" $S/superpose_larch.py 2>/dev/null && grep -q "launch tan-radius" $S/superpose_larch.py \
     && grep -q "_pupilstop" $P/d_larch_corrected_chain.py 2>/dev/null; then break; fi
  sleep 10
done
sleep 20
cd $P || exit 1
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=cp1252:replace MPLBACKEND=Agg NUMBA_CACHE_DIR=<scratch>/numba_cache_dbgstep1
export D_LARCH_CACHE_DIR=$ROOT/cache D_LARCH_FORCE_SCIPY_FFT=1
cp $S/_dammann_larch_9x5sym_128_L8_s42_i3000_p113726pm.npy "$ROOT/cache/"
date > "$ROOT/logs/START_$PH"
if [ "$PH" = all ] || [ "$PH" = refs ]; then
ref() {  # w0 emitter orders tag
  OMP_NUM_THREADS=4 D_LARCH_Z1_MM=10 D_LARCH_STOP_MM=19.444 D_LARCH_REF_START=point D_LARCH_REF_NRAY=2401 D_LARCH_REF_APOD=tan \
  D_LARCH_W0_UM=$1 D_LARCH_SUBSTRATE=plate D_LARCH_REF_STOP_PLANE=pupil D_LARCH_REF_WIDE_HALF=768 \
    $PY -u make_exact_ref_d_larch.py "$ROOT/refs" 8192 1.5 "$2" "$3" > "$ROOT/logs/ref_$4_w$1.log" 2>&1
}
for W in 3.90 4.00; do
  ref $W "-1,-1" "0,0;-2,-4" onaxis &
  ref $W "7,7" "0,0;-2,-4" e77 &
  ref $W "0,0" "-2,-4" e00 &
  ref $W "3,3" "0,0" e33 &
  wait
done
date > "$ROOT/logs/REFS_DONE"
fi
if [ "$PH" = all ] || [ "$PH" = chains ]; then
chain() {  # w0 taper ix iy mx my
  OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 D_LARCH_W0_UM=$1 D_LARCH_SUBSTRATE=plate D_LARCH_SE_STOP_PLANE=pupil D_LARCH_SE_TAPER=$2 \
    $PY -u d_larch_corrected_chain.py run $3 $4 $5 $6 "$ROOT" > "$ROOT/logs/chain_w$1_$2_e$3$4_m$5$6.log" 2>&1
}
for W in 3.90 4.00; do
  chain $W none -1 -1 0 0 &
  chain $W none 3 3 0 0 &
  chain $W none 7 7 0 0 &
  chain $W none 0 0 -2 -4 &
done
wait
for W in 3.90 4.00; do
  chain $W none -1 -1 -2 -4 &
  chain $W none 7 7 -2 -4 &
done
chain 3.90 doe -1 -1 0 0 &
chain 3.90 doe 7 7 -2 -4 &
wait
date > "$ROOT/logs/CHAINS_DONE"
fi
if [ "$PH" = all ] || [ "$PH" = score ]; then
Z=$ROOT/zemax
for W in 3.90 4.00; do
  WT=$(echo $W | sed 's/\./p/'); SE=$ROOT/se_w$WT/tiles_spot_plate_pupilstop
  RS="_stop19p444mm_pointsrc_apodtan"; [ "$W" != "4.00" ] && RS="${RS}_w$WT"; RS="${RS}_plate_pupilstop"
  RF=$ROOT/refs/exact_eikonal_ref_d_larch_em
  $PY -u d_larch_score_corrected.py "$ROOT/score_w$WT.json" \
    "onaxis (0,0) W0 $W|$SE/t_e-1-1_p0_p0.npz|${RF}-1-1_m+0+0$RS.npz|$Z/zos_huygens_cfg1_f1.npz" \
    "onaxis (-2,-4) W0 $W|$SE/t_e-1-1_m2_m4.npz|${RF}-1-1_m-2-4$RS.npz|$Z/zos_huygens_cfg2_f1.npz" \
    "e33 (0,0) W0 $W|$SE/t_e33_p0_p0.npz|${RF}33_m+0+0$RS.npz" \
    "e77 (0,0) W0 $W|$SE/t_e77_p0_p0.npz|${RF}77_m+0+0$RS.npz|$Z/zos_huygens_cfg1_f4.npz" \
    "e77 (-2,-4) W0 $W|$SE/t_e77_m2_m4.npz|${RF}77_m-2-4$RS.npz|$Z/zos_huygens_cfg2_f4.npz" \
    "e00 (-2,-4) W0 $W|$SE/t_e00_m2_m4.npz|${RF}00_m-2-4$RS.npz" > "$ROOT/logs/score_w$WT.log" 2>&1
  CPC_COARSE=1 $PY -u chain_pupil_compare.py "$ROOT/pupil_w$WT.json" \
    "onaxis (0,0)|$SE/t_e-1-1_p0_p0.npz|${RF}-1-1_m+0+0$RS.npz" "onaxis (-2,-4)|$SE/t_e-1-1_m2_m4.npz|${RF}-1-1_m-2-4$RS.npz" \
    "e33 (0,0)|$SE/t_e33_p0_p0.npz|${RF}33_m+0+0$RS.npz" "e77 (0,0)|$SE/t_e77_p0_p0.npz|${RF}77_m+0+0$RS.npz" \
    "e77 (-2,-4)|$SE/t_e77_m2_m4.npz|${RF}77_m-2-4$RS.npz" "e00 (-2,-4)|$SE/t_e00_m2_m4.npz|${RF}00_m-2-4$RS.npz" \
    > "$ROOT/logs/pupil_w$WT.log" 2>&1
done
SE=$ROOT/se_w3p90/tiles_spot_plate_pupilstop_taper; RS=_stop19p444mm_pointsrc_apodtan_w3p90_plate_pupilstop; RF=$ROOT/refs/exact_eikonal_ref_d_larch_em
$PY -u d_larch_score_corrected.py "$ROOT/score_taper.json" \
  "taper onaxis (0,0)|$SE/t_e-1-1_p0_p0.npz|${RF}-1-1_m+0+0$RS.npz" "taper e77 (-2,-4)|$SE/t_e77_m2_m4.npz|${RF}77_m-2-4$RS.npz" \
  > "$ROOT/logs/score_taper.log" 2>&1
J=$ROOT/zemax; RS=_stop19p444mm_pointsrc_apodtan_w3p90_plate_pupilstop
( $PY -u zemaxstyle_ref.py ${RF}-1-1_m+0+0$RS.npz $J/zos_pupil_cfg1_f1.npz $Z/zos_huygens_cfg1_f1.npz "onaxis (0,0) W0 3.90"
  $PY -u zemaxstyle_ref.py ${RF}-1-1_m-2-4$RS.npz $J/zos_pupil_cfg1_f1.npz $Z/zos_huygens_cfg2_f1.npz "onaxis (-2,-4) W0 3.90 [J cfg1 f1]"
  $PY -u zemaxstyle_ref.py ${RF}77_m+0+0$RS.npz $J/zos_pupil_cfg1_f1.npz $Z/zos_huygens_cfg1_f4.npz "e77 (0,0) W0 3.90 [J cfg1 f1]"
  $PY -u zemaxstyle_ref.py ${RF}77_m-2-4$RS.npz $J/zos_pupil_cfg2_f4.npz $Z/zos_huygens_cfg2_f4.npz "e77 (-2,-4) W0 3.90" ) > "$ROOT/logs/zemaxstyle.log" 2>&1
date > "$ROOT/logs/DONE"
fi
