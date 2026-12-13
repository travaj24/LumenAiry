#!/bin/bash
# box-e: task D -- corrected references (substrate as a slab, stop in the exit pupil, tan-Gaussian source at W0)
# and the six acceptance chains (spot-centred tiles, substrate as a slab) at W0 = 3.90 and 4.00 um, then the
# scores.  usage: _box_e_corr.sh <root> [refs|chains|score|all]   (outputs under <root> on box-e; Zemax files in <root>/zemax)
ROOT=$1; PH=${2:-all}; mkdir -p "$ROOT/logs" "$ROOT/refs"
P=<repo>/validation/probe_fastpath_field_curvature
S=<repo>/validation/repro_traced_carrier_larch_plate
for i in $(seq 1 180); do
  if grep -q "D_LARCH_REF_STOP_PLANE" $P/make_exact_ref_d_larch.py 2>/dev/null && grep -q "_slab_mft" $S/superpose_larch.py 2>/dev/null \
     && grep -q "def substrate_leg" $S/_d_larch_common.py 2>/dev/null && [ -f $S/_dammann_larch_9x5sym_128_L8_s42_i3000_p113726pm.npy ] \
     && grep -q "best_plane_ref" $P/d_larch_score_corrected.py 2>/dev/null && grep -q "spot_' + sub" $P/d_larch_corrected_chain.py 2>/dev/null; then break; fi
  sleep 10
done
sleep 30
cd $P || exit 1
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=cp1252:replace MPLBACKEND=Agg NUMBA_CACHE_DIR=<scratch>/numba_cache_dbgcorr
export D_LARCH_CACHE_DIR=$ROOT/cache; mkdir -p "$D_LARCH_CACHE_DIR"
cp $S/_dammann_larch_9x5sym_128_L8_s42_i3000_p113726pm.npy "$D_LARCH_CACHE_DIR/"
date > "$ROOT/logs/START_$PH"
if [ "$PH" = all ] || [ "$PH" = refs ]; then
# ---- references: 4 at a time (~6 GB each)
ref() {  # w0 emitter orders tag
  OMP_NUM_THREADS=5 D_LARCH_Z1_MM=10 D_LARCH_STOP_MM=19.444 D_LARCH_REF_START=point D_LARCH_REF_NRAY=2401 D_LARCH_REF_APOD=tan \
  D_LARCH_W0_UM=$1 D_LARCH_SUBSTRATE=plate D_LARCH_REF_STOP_PLANE=pupil \
    python -u make_exact_ref_d_larch.py "$ROOT/refs" 8192 1.5 "$2" "$3" > "$ROOT/logs/ref_$4_w$1.log" 2>&1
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
# ---- chains: wave 1 = one case per emitter (computes chain A), wave 2 = the second case of two emitters
chain() {  # w0 ix iy mx my
  OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3 D_LARCH_W0_UM=$1 D_LARCH_SUBSTRATE=plate \
    python -u d_larch_corrected_chain.py run $2 $3 $4 $5 "$ROOT" > "$ROOT/logs/chain_w$1_e$2$3_m$4$5.log" 2>&1
}
for W in 3.90 4.00; do
  chain $W -1 -1 0 0 &
  chain $W 3 3 0 0 &
  chain $W 7 7 0 0 &
  chain $W 0 0 -2 -4 &
done
wait
for W in 3.90 4.00; do
  chain $W -1 -1 -2 -4 &
  chain $W 7 7 -2 -4 &
done
wait
date > "$ROOT/logs/CHAINS_DONE"
fi
if [ "$PH" = all ] || [ "$PH" = score ]; then
# ---- scores (one JSON per W0)
Z=$ROOT/zemax
for W in 3.90 4.00; do
  WT=$(echo $W | sed 's/\./p/'); SE=$ROOT/se_w$WT/tiles_spot_plate
  RS="_stop19p444mm_pointsrc_apodtan"; [ "$W" != "4.00" ] && RS="${RS}_w$WT"; RS="${RS}_plate_pupilstop"
  python -u d_larch_score_corrected.py "$ROOT/score_w$WT.json" \
    "onaxis (0,0) W0 $W|$SE/t_e-1-1_p0_p0.npz|$ROOT/refs/exact_eikonal_ref_d_larch_em-1-1_m+0+0$RS.npz|$Z/zos_huygens_cfg1_f1.npz" \
    "onaxis (-2,-4) W0 $W|$SE/t_e-1-1_m2_m4.npz|$ROOT/refs/exact_eikonal_ref_d_larch_em-1-1_m-2-4$RS.npz|$Z/zos_huygens_cfg2_f1.npz" \
    "e33 (0,0) W0 $W|$SE/t_e33_p0_p0.npz|$ROOT/refs/exact_eikonal_ref_d_larch_em33_m+0+0$RS.npz" \
    "e77 (0,0) W0 $W|$SE/t_e77_p0_p0.npz|$ROOT/refs/exact_eikonal_ref_d_larch_em77_m+0+0$RS.npz|$Z/zos_huygens_cfg1_f4.npz" \
    "e77 (-2,-4) W0 $W|$SE/t_e77_m2_m4.npz|$ROOT/refs/exact_eikonal_ref_d_larch_em77_m-2-4$RS.npz|$Z/zos_huygens_cfg2_f4.npz" \
    "e00 (-2,-4) W0 $W|$SE/t_e00_m2_m4.npz|$ROOT/refs/exact_eikonal_ref_d_larch_em00_m-2-4$RS.npz" \
    > "$ROOT/logs/score_w$WT.log" 2>&1
done
date > "$ROOT/logs/DONE"
fi
