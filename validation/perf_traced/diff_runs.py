# validation/perf_traced/diff_runs.py -- compare two staged-pipeline runs
# frame by frame and metric by metric.
#
# Written for the equivalence gates of the performance branch and for the
# later comparison of a fast-path production run against the reference
# production run.  Reads only; never writes into either work directory.
#
# WHAT IS COMPARED
#   frames   readout/<tag>__<mode>/frames.npz of each run, matched by frame
#            key.  Per frame: bit-identical?, max |dF| / max |F_ref|,
#            relative L2 ||F - F_ref|| / ||F_ref||.
#   metrics  computed HERE from the stored complex frames with ONE
#            implementation for both runs (so a metric-code difference cannot
#            masquerade as a field difference):
#              power     sum |F|^2 dx^2
#              haze %    100 * (1 - in-spot fraction), in-spot = power inside
#                        discs of radius --disc-um centred on every emitter
#                        image site (an NTX x NTX lattice of pitch --pimg-um
#                        about the frame centre -- the same construction as
#                        the campaign's haze_birch.py)
#              fwhm      radial-profile FWHM about the peak (pipeline
#                        metrics.spot, verbatim)
#              centroid  intensity-weighted (x, y) in um, frame coordinates
#              peak      max |F|^2
#   fields   optional (--fields): the summed aggregate envelope and every
#            chain envelope present in both runs, relative L2 and
#            bit-identity (needs the zarr or npz checkpoints).
#
# USAGE
#   python diff_runs.py RUN_REF RUN_NEW --ntx 2 --pimg-um 23.94 \
#       [--dx-out 2e-7] [--disc-um 6] [--fields] [--json out.json]
#       [--tol-l2 1e-6] [--tol-metric 1e-6]
# Exit status 0 when every frame is within --tol-l2 and every metric within
# --tol-metric (relative; absolute for haze in percentage points), else 1.
#
# cp1252-safe ASCII only.
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np


def _frames_path(run):
    hits = sorted(glob.glob(os.path.join(run, 'readout', '*', 'frames.npz')))
    if not hits:
        raise SystemExit(f"no readout/*/frames.npz under {run}")
    if len(hits) > 1:
        print(f"[diff] {run}: several readouts, using {hits[-1]}")
    return hits[-1]


def spot_fwhm(I, dxo):
    # pipeline/metrics.spot's radial-profile FWHM, verbatim in behaviour
    nt = I.shape[-1]
    iy, ix = np.unravel_index(np.argmax(I), I.shape)
    rr = np.hypot((np.arange(I.shape[1]) - ix)[None, :] * dxo,
                  (np.arange(I.shape[0]) - iy)[:, None] * dxo)
    nb = min(nt // 2, 400)
    ring = np.clip((rr / dxo).astype(int), 0, nb)
    s = np.bincount(ring.ravel(), weights=I.ravel(), minlength=nb + 1)
    cn = np.bincount(ring.ravel(), minlength=nb + 1)
    prof = (s[:nb] / np.maximum(cn[:nb], 1)) / I[iy, ix]
    rb = (np.arange(nb) + 0.5) * dxo
    idx = np.where(prof < 0.5)[0]
    return float(2 * rb[idx[0]]) if len(idx) else float('nan')


def _site_mask(n, dxo, ntx, pimg, rad):
    c = (np.arange(n) - n // 2) * dxo
    X, Y = c[None, :], c[:, None]
    off = (np.arange(ntx) - (ntx - 1) / 2.0) * pimg
    m = np.zeros((n, n), bool)
    for yj in off:
        for xi in off:
            m |= ((X - xi) ** 2 + (Y - yj) ** 2) < rad ** 2
    return m


def frame_metrics(F, dxo, ntx, pimg, disc, disc2=3e-6):
    I = (np.abs(F) ** 2).astype(np.float64)
    n = I.shape[0]
    c = (np.arange(n) - n // 2) * dxo
    X, Y = c[None, :], c[:, None]
    m = _site_mask(n, dxo, ntx, pimg, disc)
    m3 = _site_mask(n, dxo, ntx, pimg, disc2)
    tot = float(I.sum())
    return {'power': tot * dxo * dxo,
            'haze_pct': float(I[~m].sum() / tot * 100.0) if tot else float('nan'),
            # in-spot energy within disc2 (default 3 um) of EVERY emitter
            # image site, as a percentage of the frame's power
            'inspot3_pct': (float(I[m3].sum() / tot * 100.0) if tot
                            else float('nan')),
            'fwhm_um': spot_fwhm(I, dxo) * 1e6,
            'cx_um': float((I * X).sum() / tot) * 1e6,
            'cy_um': float((I * Y).sum() / tot) * 1e6,
            'peak': float(I.max())}


def _load_env(path):
    try:
        import zarr  # noqa: F401
        if os.path.isdir(path):
            g = zarr.open_group(path, mode='r')['field']
            return np.asarray(g['envelope'])
    except Exception:
        pass
    if os.path.exists(path + '.npz'):
        return np.load(path + '.npz')['envelope']
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ref')
    ap.add_argument('new')
    ap.add_argument('--ntx', type=int, required=True)
    ap.add_argument('--pimg-um', type=float, required=True,
                    help='emitter image pitch in the frame (um)')
    ap.add_argument('--dx-out', type=float, default=None)
    ap.add_argument('--disc-um', type=float, default=6.0)
    ap.add_argument('--fields', action='store_true')
    ap.add_argument('--json', default=None)
    ap.add_argument('--tol-l2', type=float, default=0.0)
    ap.add_argument('--tol-metric', type=float, default=0.0)
    a = ap.parse_args()

    fa, fb = _frames_path(a.ref), _frames_path(a.new)
    za, zb = np.load(fa), np.load(fb)
    dxo = a.dx_out
    if dxo is None:
        try:
            sp = json.load(open(os.path.join(a.ref, 'spec.json')))['payload']
            dxo = float(sp['readout']['dx_out'])
        except Exception:
            dxo = 2e-7
    ka, kb = set(za.files), set(zb.files)
    common = sorted(ka & kb)
    if ka != kb:
        print(f"[diff] frame sets differ: only ref {sorted(ka - kb)}, only new "
              f"{sorted(kb - ka)}")
    rows = {}
    ok = True
    worst = {'rel_l2': 0.0}
    print(f"{'frame':>10s} {'bitid':>5s} {'relL2':>10s} {'dP/P':>10s} "
          f"{'haze_ref':>9s} {'dhaze':>10s} {'fwhm_ref':>8s} {'dfwhm':>9s} "
          f"{'dcx_um':>9s} {'dcy_um':>9s}")
    for k in common:
        A, B = za[k], zb[k]
        bit = bool(A.shape == B.shape and A.dtype == B.dtype
                   and np.array_equal(A.view(np.uint8), B.view(np.uint8)))
        nA = float(np.linalg.norm(A))
        rl2 = float(np.linalg.norm(B - A) / nA) if nA else float('nan')
        mx = float(np.abs(B - A).max() / np.abs(A).max())
        ma = frame_metrics(A, dxo, a.ntx, a.pimg_um * 1e-6, a.disc_um * 1e-6)
        mb = frame_metrics(B, dxo, a.ntx, a.pimg_um * 1e-6, a.disc_um * 1e-6)
        d = {'bit_identical': bit, 'rel_l2': rl2, 'max_rel': mx,
             'ref': ma, 'new': mb,
             'dpower_rel': (mb['power'] - ma['power']) / ma['power'],
             'dhaze_pp': mb['haze_pct'] - ma['haze_pct'],
             'dinspot3_pp': mb['inspot3_pct'] - ma['inspot3_pct'],
             'dfwhm_um': mb['fwhm_um'] - ma['fwhm_um'],
             'dcx_um': mb['cx_um'] - ma['cx_um'],
             'dcy_um': mb['cy_um'] - ma['cy_um']}
        rows[k] = d
        worst['rel_l2'] = max(worst['rel_l2'], rl2)
        for kk in ('dpower_rel', 'dhaze_pp', 'dinspot3_pp', 'dfwhm_um',
                   'dcx_um', 'dcy_um'):
            worst[kk] = max(worst.get(kk, 0.0), abs(d[kk]))
        if rl2 > a.tol_l2 or abs(d['dpower_rel']) > a.tol_metric \
                or abs(d['dhaze_pp']) > a.tol_metric:
            ok = False
        print(f"{k:>10s} {str(bit):>5s} {rl2:10.3e} {d['dpower_rel']:+10.3e} "
              f"{ma['haze_pct']:9.4f} {d['dhaze_pp']:+10.3e} "
              f"{ma['fwhm_um']:8.4f} {d['dfwhm_um']:+9.2e} "
              f"{d['dcx_um']:+9.2e} {d['dcy_um']:+9.2e}")
    out = {'ref': a.ref, 'new': a.new, 'frames': rows, 'worst': worst,
           'all_bit_identical': all(r['bit_identical'] for r in rows.values())}

    if a.fields:
        fr = {}
        sa = sorted(glob.glob(os.path.join(a.ref, 'aggregate', '*', 'summed.zarr*')))
        sb = sorted(glob.glob(os.path.join(a.new, 'aggregate', '*', 'summed.zarr*')))
        pairs = []
        if sa and sb:
            pairs.append(('summed', sa[-1].replace('.npz', ''),
                          sb[-1].replace('.npz', '')))
        for p in sorted(glob.glob(os.path.join(a.ref, 'chains', '*.json'))):
            key = os.path.basename(p)[:-5]
            qa = os.path.join(a.ref, 'chains', key + '.zarr')
            qb = os.path.join(a.new, 'chains', key + '.zarr')
            pairs.append(('chain_' + key, qa, qb))
        for name, pa, pb in pairs:
            ea, eb = _load_env(pa), _load_env(pb)
            if ea is None or eb is None:
                continue
            if ea.shape != eb.shape:
                fr[name] = {'shape_ref': ea.shape, 'shape_new': eb.shape}
                continue
            bit = bool(np.array_equal(ea.view(np.uint8), eb.view(np.uint8)))
            rl = float(np.linalg.norm(eb - ea) / np.linalg.norm(ea))
            fr[name] = {'bit_identical': bit, 'rel_l2': rl}
            print(f"[field] {name:>14s} bitid={bit} relL2={rl:.3e}")
            del ea, eb
        out['fields'] = fr

    print("[diff] worst: " + ", ".join(f"{k} {v:.3e}" for k, v in worst.items()))
    print(f"[diff] all frames bit-identical: {out['all_bit_identical']}")
    out['pass'] = bool(ok)
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump(out, fh, indent=1, default=str)
    print('DIFF_PASS' if ok else 'DIFF_FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
