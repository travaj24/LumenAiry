"""Loss of the Maslov element's INPUT read (the bilinear sample of the input
field at the traced ray entrance points), per integrator, against the input's
tilt and curvature.

The read is a closure inside ``apply_real_lens_maslov``.  To measure it in
place, this script copies the ``lumenairy`` package to a temporary folder,
inserts one hook at the top of that closure (``_PROBE_INPUT_READ``), and
imports the copy.  The hook sees the query points and the (masked) input
grid, and returns one of:

  exact      the analytic input evaluated at the query points (reference);
  bilinear   the former bilinear read of the input grid (the element before
             its input read went through the shared resampler);
  library    no override: the element's own read (on a tree whose element
             has ``_maslov_input_reader``, the shared resampler, wrapped here
             to score its values against the exact input at the same points;
             on an older tree, the bilinear read).

For every call it also records the read's own relative L2 error against the
exact values at the same query points.  Element output: relative L2 and power
ratio of each read against the 'exact' run; central-row cuts of |E| are kept
in the JSON for profile plots.

Usage:  python measure_maslov_input_read.py METHOD [OUT_JSON]
"""
import json
import math
import os
import shutil
import sys
import tempfile
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))

LAM = 1.0e-6
K0 = 2.0 * np.pi / LAM
N = 96
DX = 6.0e-6
W = 0.12 * N * DX
R_LENS = 0.03

_ANCHOR = ("    def sample_E_bilinear(s1x_q: np.ndarray, s1y_q: np.ndarray) "
           "-> np.ndarray:\n")
_HOOK = ("        if _PROBE_INPUT_READ is not None:\n"
         "            _v = _PROBE_INPUT_READ(s1x_q, s1y_q, E_in, dx, dy, N)\n"
         "            if _v is not None:\n"
         "                return _v\n")


def _patched_package():
    tmp = tempfile.mkdtemp(prefix='probe_maslov_read_')
    dst = os.path.join(tmp, 'lumenairy')
    shutil.copytree(os.path.join(ROOT, 'lumenairy'), dst,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    p = os.path.join(dst, 'elements', 'lenses_maslov.py')
    with open(p, 'r', encoding='utf-8') as f:
        src = f.read()
    if src.count(_ANCHOR) != 1:
        raise SystemExit('anchor not found exactly once; the closure moved')
    src = src.replace(_ANCHOR, _ANCHOR + _HOOK)
    src += "\n_PROBE_INPUT_READ = None\n"
    with open(p, 'w', encoding='utf-8') as f:
        f.write(src)
    sys.path.insert(0, tmp)
    return tmp


def _phase(x, y, tilt, curv):
    # tilt in rad/px along x; curvature as the phase step per pixel at r = 2 W
    ph = tilt * x / DX
    if curv:
        inv_r = curv / (K0 * 2.0 * W * DX)
        ph = ph + 0.5 * K0 * inv_r * (x * x + y * y)
    return ph


def _field(x, y, tilt, curv):
    return (np.exp(-(x * x + y * y) / (W * W))
            * np.exp(1j * _phase(x, y, tilt, curv)))


def main():
    method = sys.argv[1]
    out_json = (sys.argv[2] if len(sys.argv) > 2 else
                os.path.join(HERE, f'results_maslov_input_read_{method}.json'))
    tmp = _patched_package()
    try:
        import lumenairy as la
        import lumenairy.elements.lenses_maslov as lm
        assert os.path.dirname(os.path.dirname(la.__file__)) == tmp

        x = (np.arange(N) - N / 2) * DX
        X, Y = np.meshgrid(x, x)
        presc = la.make_singlet(R1=R_LENS, R2=-R_LENS, d=2e-3, glass='N-BK7',
                                aperture=0.8 * N * DX)
        cases = ([('tilt', t, 0.0) for t in (0.0, 0.5, 1.0, 1.25)]
                 + [('curv', 0.0, 1.0), ('both', 0.5, 0.5)])
        rows = []
        for kind, tilt, curv in cases:
            E = _field(X, Y, tilt, curv)
            res = {}
            read_err = {}
            read_time = {}
            for read in ('exact', 'bilinear', 'library'):
                acc = {'num': 0.0, 'den': 0.0}

                def hook(sx, sy, Ein, dx, dy, n, read=read, acc=acc):
                    # the beam sits well inside the element's entrance stop
                    # (|E|^2 < 1e-9 at its rim), so the analytic field is
                    # the masked one the element reads
                    ex = _field(sx, sy, tilt, curv).astype(Ein.dtype)
                    if read == 'exact':
                        return ex
                    if read == 'library':
                        return None
                    v = _bilinear(Ein, n, dx, dy, sx, sy)
                    acc['num'] += float(np.sum(np.abs(v - ex) ** 2))
                    acc['den'] += float(np.sum(np.abs(ex) ** 2))
                    return v

                lm._PROBE_INPUT_READ = hook
                orig = getattr(lm, '_maslov_input_reader', None)
                if read == 'library' and orig is not None:
                    def wrapped(*a, acc=acc, orig=orig, **k):
                        rd = orig(*a, **k)

                        def rd2(sx, sy):
                            v = rd(sx, sy)
                            ex = _field(sx, sy, tilt, curv)
                            acc['num'] += float(np.sum(np.abs(v - ex) ** 2))
                            acc['den'] += float(np.sum(np.abs(ex) ** 2))
                            return v
                        return rd2
                    lm._maslov_input_reader = wrapped
                t0 = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    out = la.apply_real_lens_maslov(
                        E, prescription=presc, wavelength=LAM, dx=DX,
                        integration_method=method, on_power_gain='ignore',
                        **({'on_resample': 'warn'} if orig is not None
                           else {}))
                dt = time.perf_counter() - t0
                lm._PROBE_INPUT_READ = None
                if orig is not None:
                    lm._maslov_input_reader = orig
                res[read] = out
                read_time[read] = dt
                read_err[read] = (math.sqrt(acc['num'] / acc['den'])
                                  if acc['den'] > 0 else 0.0)
                print(f'{method} {kind} tilt={tilt} curv={curv} {read}: '
                      f'{dt:.1f}s read relL2 {read_err[read]:.3e}', flush=True)
            ref_out = res['exact']
            nrm = float(np.linalg.norm(ref_out))
            p0 = float(np.sum(np.abs(ref_out) ** 2))
            row = {'kind': kind, 'tilt_rad_per_px': tilt,
                   'curv_step_at_2w': curv,
                   'cut_exact': np.abs(ref_out[N // 2]).tolist(),
                   'time_exact_s': read_time['exact']}
            for read in ('bilinear', 'library'):
                o = res[read]
                row[read] = {
                    'read_rel_l2': read_err[read],
                    'out_rel_l2': float(np.linalg.norm(o - ref_out)) / nrm,
                    'out_power_ratio': float(np.sum(np.abs(o) ** 2)) / p0,
                    'cut': np.abs(o[N // 2]).tolist(),
                    'time_s': read_time[read],
                }
            rows.append(row)
        with open(out_json, 'w', encoding='ascii') as f:
            json.dump({'method': method, 'n': N, 'dx': DX, 'w': W,
                       'wavelength': LAM, 'rows': rows}, f, indent=1)
        print('read: relL2 of the read itself at the query points; out: the '
              'element output against the exact-read run')
        print(f'{"case":>22} | {"bilinear read/out/power/s":>36} | '
              f'{"library read/out/power/s":>36}')
        for r in rows:
            b, a = r['bilinear'], r['library']
            print(f"{r['kind']:>5} t={r['tilt_rad_per_px']:<4} "
                  f"c={r['curv_step_at_2w']:<4} | "
                  f"{b['read_rel_l2']:.2e} {b['out_rel_l2']:.2e} "
                  f"{b['out_power_ratio']:.4f} {b['time_s']:.1f} | "
                  f"{a['read_rel_l2']:.2e} {a['out_rel_l2']:.2e} "
                  f"{a['out_power_ratio']:.4f} {a['time_s']:.1f}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _bilinear(E_in, N_, dx, dy, s1x_q, s1y_q):
    # a verbatim copy of the element's read (see sample_E_bilinear)
    fx = (s1x_q + (N_ / 2) * dx) / dx
    fy = (s1y_q + (N_ / 2) * dy) / dy
    ix = np.floor(fx).astype(np.int64)
    iy = np.floor(fy).astype(np.int64)
    wx = fx - ix
    wy = fy - iy
    ok = (ix >= 0) & (ix < N_ - 1) & (iy >= 0) & (iy < N_ - 1)
    ix_c = np.clip(ix, 0, N_ - 2)
    iy_c = np.clip(iy, 0, N_ - 2)
    val = ((1 - wx) * (1 - wy) * E_in[iy_c, ix_c]
           + wx * (1 - wy) * E_in[iy_c, ix_c + 1]
           + (1 - wx) * wy * E_in[iy_c + 1, ix_c]
           + wx * wy * E_in[iy_c + 1, ix_c + 1])
    return np.where(ok, val, np.zeros((), dtype=val.dtype))


if __name__ == '__main__':
    main()
