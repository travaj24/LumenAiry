"""Design-willow post-DOE relay with the FULL 32-order Dammann fan of ONE on-axis
emitter, propagated as the analytic simulator does (one field, one screen
per surface), then per-frame refocus scans at the MSoP -- a small-grid
reproduction of the 32k diagnostic (in-spot energy vs refocus distance).

For every frame: expected landing and best focus from the exact ray trace of
that order; the wave's best plane by (a) peak intensity and (b) energy within
r = 6 um of the frame's peak, scanned over dz in [-DZMAX, +DZMAX] (bracketed,
the edge flag is printed).

usage: python rung_fan_willow.py N dx_um methods [DZMAX_um] [step_um]
  methods: thin, tf_none, tf_auto, perorder_tfauto (the FIX: each order run
           alone with carrier='auto' and summed coherently at the exit plane)
"""
import os
import sys
import time
import warnings

import numpy as np

import _probe_common as pc
from _probe_common import la
import rung_relay_willow as rr

warnings.filterwarnings('ignore')
LAM = rr.LAM
post = rr.post
TRAIL = rr.TRAIL
d1 = rr.d1


def fan_orders():
    mx, my, A = d1.order_table(rr.PERIOD)
    return list(zip(mx.tolist(), my.tolist(), A.tolist()))


def chain(E, dx, method, carrier_override=None):
    for j, g in enumerate(post):
        E = la.angular_spectrum_propagate(E, float(g['gap_before']), LAM, dx)
        if method == 'thin':
            kw = {}
        else:
            car = {'tf_none': None, 'tf_auto': 'auto'}[method]
            if carrier_override is not None:
                car = carrier_override
            kw = dict(surface_model='tangent_facet')
            if car is not None:
                kw.update(carrier=car, screen_obliquity=False,
                          on_screen_obliquity='silent')
        E = la.apply_real_lens(E, prescription=g['prescription'],
                               wavelength=LAM, dx=dx, **kw)
    return E


def frame_scan(E_img, dx, xc, yc, dzs, half=128, r_in=6e-6):
    N = E_img.shape[0]
    ic = int(round(xc / dx)) + N // 2
    jc = int(round(yc / dx)) + N // 2
    crop = E_img[jc - half:jc + half, ic - half:ic + half].copy()
    x = (np.arange(2 * half) - half) * dx
    X, Y = np.meshgrid(x, x)
    peak, ee = [], []
    P_crop = float(np.sum(np.abs(crop) ** 2))
    for dz in dzs:
        F = la.angular_spectrum_propagate(crop, float(dz), LAM, dx) if dz else crop
        I = np.abs(F) ** 2
        k = np.unravel_index(np.argmax(I), I.shape)
        r2 = (X - X[k]) ** 2 + (Y - Y[k]) ** 2
        peak.append(float(I[k]))
        ee.append(float(I[r2 <= r_in ** 2].sum()) / max(P_crop, 1e-300))
    I0 = np.abs(crop) ** 2
    cx = float((I0 * X).sum() / I0.sum()) + (ic - N // 2) * dx
    cy = float((I0 * Y).sum() / I0.sum()) + (jc - N // 2) * dx
    return np.array(peak), np.array(ee), cx, cy, P_crop


def main():
    N = int(sys.argv[1])
    dx = float(sys.argv[2]) * 1e-6
    methods = sys.argv[3].split(',')
    dzmax = float(sys.argv[4]) * 1e-6 if len(sys.argv) > 4 else 800e-6
    step = float(sys.argv[5]) * 1e-6 if len(sys.argv) > 5 else 10e-6
    dzs = np.arange(-dzmax, dzmax + 0.5 * step, step)
    w = float(os.environ.get('W_DOE_MM', '3.17')) * 1e-3
    orders = fan_orders()
    _sub = os.environ.get('ORDER_SUBSET', '').strip()
    if _sub:
        keep = {tuple(int(v) for v in s.split(',')) for s in _sub.split(';')}
        orders = [o for o in orders if (o[0], o[1]) in keep]
    print(f"fan run N={N} dx={dx*1e6:.3f} um span={N*dx*1e3:.2f} mm, {len(orders)} orders, "
          f"w_doe={w*1e3:.2f} mm, scan +-{dzmax*1e6:.0f} um step {step*1e6:.0f} um", flush=True)
    sf_exit = rr.relay_surfaces()
    ref = {}
    for (mx, my, a) in orders:
        L = mx * LAM / rr.PERIOD
        M = my * LAM / rr.PERIOD
        orc = pc.oracle_rays(None, LAM, w, L, M, n_across=61, extent=2.0,
                             surfaces=sf_exit)
        fo = pc.focus_metrics(orc, 0.0)
        fl = pc.focus_metrics(orc, 0.0, z_land=TRAIL)
        ref[(mx, my)] = (fo['z_rms'] - TRAIL, fl['cx'], fl['cy'], abs(a) ** 2)
    x = pc.grid(N, dx)
    env = (np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2)).astype(np.complex128)
    k = 2 * np.pi / LAM
    for meth in methods:
        t0 = time.perf_counter()
        if meth == 'perorder_tfauto':
            E_exit = np.zeros((N, N), np.complex128)
            for (mx, my, a) in orders:
                L = mx * LAM / rr.PERIOD
                M = my * LAM / rr.PERIOD
                E0 = env * (np.exp(1j * k * M * x)[:, None] * np.exp(1j * k * L * x)[None, :])
                E_exit += a * chain(E0, dx, 'tf_auto')
        else:
            E0 = np.zeros((N, N), np.complex128)
            for (mx, my, a) in orders:
                L = mx * LAM / rr.PERIOD
                M = my * LAM / rr.PERIOD
                E0 += a * (np.exp(1j * k * M * x)[:, None] * np.exp(1j * k * L * x)[None, :])
            E0 *= env
            E_exit = chain(E0, dx, meth)
        t_chain = time.perf_counter() - t0
        E_img = la.angular_spectrum_propagate(E_exit, TRAIL, LAM, dx)
        Ptot = float(np.sum(np.abs(E_img) ** 2))
        print(f"\n### {meth}: chain {t_chain:.0f} s", flush=True)
        print("  order   ref_best_dz  land_err(x,y)um  peak_best_dz  ee6_best_dz  "
              "ee6@ref  ee6@best  ee6@0  focus_err_peak  focus_err_ee  P_frame/P_tot", flush=True)
        rows = []
        for (mx, my, a) in orders:
            zr, lx, ly, pw = ref[(mx, my)]
            pk, ee, cx, cy, Pc = frame_scan(E_img, dx, lx, ly, dzs)
            ipk = int(np.argmax(pk))
            iee = int(np.argmax(ee))
            iref = int(np.argmin(np.abs(dzs - zr)))
            i0 = int(np.argmin(np.abs(dzs)))
            edge = ' EDGE' if ipk in (0, len(dzs) - 1) or iee in (0, len(dzs) - 1) else ''
            rows.append((mx, my, dzs[ipk] - zr, dzs[iee] - zr, ee[iref], ee[iee]))
            print(f"  ({mx:+d},{my:+d})  {zr*1e6:+8.1f}  ({(cx-lx)*1e6:+6.2f},{(cy-ly)*1e6:+6.2f})  "
                  f"{dzs[ipk]*1e6:+7.0f}  {dzs[iee]*1e6:+7.0f}  {ee[iref]:.3f}  {ee[iee]:.3f}  "
                  f"{ee[i0]:.3f}  {(dzs[ipk]-zr)*1e6:+7.0f}  {(dzs[iee]-zr)*1e6:+7.0f}  "
                  f"{Pc/Ptot:.4f}{edge}", flush=True)
        r = np.array([[q[2], q[3], q[4], q[5]] for q in rows])
        print(f"  SUMMARY {meth}: focus_err_peak mean {r[:,0].mean()*1e6:+.1f} um, "
              f"range [{r[:,0].min()*1e6:+.0f},{r[:,0].max()*1e6:+.0f}] um; "
              f"ee6@ref-focus mean {r[:,2].mean():.3f} min {r[:,2].min():.3f}; "
              f"ee6@own-best mean {r[:,3].mean():.3f}", flush=True)


if __name__ == '__main__':
    main()
