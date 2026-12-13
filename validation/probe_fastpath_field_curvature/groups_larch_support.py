"""Traced element, single group, design larch: does the fit-radius / exit
support clip one side of a decentred beam?

Same exact-input construction as groups_larch_traced.py (ray-traced eikonal +
ray-tube amplitude of one emitter x one order at the group's entrance).
Variants of the traced element (chain settings, own TiltedCarrier,
remap_interp='field'):  fit_radius_beam_factor = 2 (chain default), 4, None.
For each: (1) the exit field's support -- along x and y through the TRUE
beam centre (continued rays), the radius on each side where |E|^2 falls
below 1e-6 of peak, in mm and in exit beam radii, and the centre of that
support relative to the true centre; (2) residual modes vs the continued
rays; (3) the field carried EXACTLY to the design plane (ASM, the window as
an exact plate when the test group is g4, the t/n substrate leg) and scored
against the exact-eikonal reference npz: annulus 6-10 um, EE 3/5/8 um,
relative L2 of the field (best complex scalar removed) and of the intensity.

usage: python groups_larch_support.py N dx_um "ix,iy" "mx,my;..." "g,..." REF_DIR [rs]
"""
import os
import sys
import time

import numpy as np
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from scipy.spatial import Delaunay

import rung_d_larch as R
from rung_d_larch import la, pc, LAM, PERIOD, TRAIL, trace, groups
import groups_larch_traced as G

FRB = (2.0, 4.0, None)


def exact_input(j, xe, ye, L, M, w, X, Y, N, dx, k):
    n = 401
    t = np.linspace(-2.4, 2.4, n) * w
    TX, TY = np.meshgrid(t, t)
    xi = (TX + xe).ravel()
    yi = (TY + ye).ravel()
    b = trace(pc._bundle(xi, yi, L, M, LAM), G.to_entrance(j), LAM, output_filter='last').image_rays
    ok = np.asarray(b.alive, bool).reshape(n, n)
    xo, yo = b.x.reshape(n, n), b.y.reshape(n, n)
    S = (b.opd + L * xi + M * yi).reshape(n, n)
    h = t[1] - t[0]
    ax_ = np.gradient(np.where(ok, xo, np.nan), h, h)
    ay_ = np.gradient(np.where(ok, yo, np.nan), h, h)
    det = np.abs(ax_[1] * ay_[0] - ax_[0] * ay_[1])
    Iin = np.exp(-2 * (TX ** 2 + TY ** 2) / w ** 2)
    g = ok & np.isfinite(Iin / det)
    pts = np.column_stack([xo[g], yo[g]])
    tri = Delaunay(pts)
    B = np.column_stack([np.ones(g.sum()), xo[g], yo[g], xo[g] ** 2, xo[g] * yo[g], yo[g] ** 2])
    cf, *_ = np.linalg.lstsq(B, S[g], rcond=None)
    i0 = max(0, int(np.floor(pts[:, 0].min() / dx)) + N // 2 - 2)
    i1 = min(N, int(np.ceil(pts[:, 0].max() / dx)) + N // 2 + 3)
    j0 = max(0, int(np.floor(pts[:, 1].min() / dx)) + N // 2 - 2)
    j1 = min(N, int(np.ceil(pts[:, 1].max() / dx)) + N // 2 + 3)
    Xs, Ys = X[j0:j1, i0:i1], Y[j0:j1, i0:i1]
    Sr = LinearNDInterpolator(tri, S[g] - B @ cf)(Xs, Ys)
    A = LinearNDInterpolator(tri, np.sqrt((Iin / det)[g]))(Xs, Ys)
    Sq = cf[1] * Xs + cf[2] * Ys + cf[3] * Xs * Xs + cf[4] * Xs * Ys + cf[5] * Ys * Ys
    m = np.isfinite(Sr) & np.isfinite(A)
    E = np.zeros((N, N), complex)
    E[j0:j1, i0:i1] = np.where(m, A * np.exp(1j * k * (Sq + np.nan_to_num(Sr))), 0)
    b0 = pc._bundle(xo[g], yo[g], 0.0, 0.0, LAM)
    b0.L = b.L.reshape(n, n)[g].copy()
    b0.M = b.M.reshape(n, n)[g].copy()
    b0.N = b.N.reshape(n, n)[g].copy()
    r = trace(b0, G.through(j), LAM, output_filter='last').image_rays
    okr = np.asarray(r.alive, bool)
    orc = dict(x=r.x[okr], y=r.y[okr], L=r.L[okr], M=r.M[okr], N=r.N[okr], wt=Iin[g][okr])
    Rp = 1.0 / (2 * cf[3]) if abs(cf[3]) > 1e-12 else np.inf
    return E, orc, Rp


def support(E, dx, cx, cy, wexit):
    N = E.shape[0]
    I = np.abs(E) ** 2
    pk = I.max()
    ic = int(round(cx / dx)) + N // 2
    jc = int(round(cy / dx)) + N // 2
    out = {}
    for name, prof in (('x', I[jc, :]), ('y', I[:, ic])):
        c = ic if name == 'x' else jc
        lit = np.nonzero(prof > 1e-6 * pk)[0]
        if lit.size == 0:
            out[name] = (np.nan,) * 5
            continue
        lo = (lit.min() - c) * dx
        hi = (lit.max() - c) * dx
        out[name] = (lo, hi, lo / wexit, hi / wexit, 0.5 * (lo + hi))
    return out


def to_design(E1, j, dx):
    if j == 4:
        g5 = groups[5]
        E1 = la.angular_spectrum_propagate(E1, float(g5['gap_before']), LAM, dx)
        E1 = la.apply_real_lens(E1, prescription=g5['prescription'], wavelength=LAM, dx=dx)
    return la.angular_spectrum_propagate(E1, TRAIL, LAM, dx)


def score(Ed, dx, ref, xl, yl):
    """Compare a design-plane field with the exact-eikonal reference on a
    common fine grid (+-15 um about the chief landing)."""
    N = Ed.shape[0]
    ic = int(round(xl / dx)) + N // 2
    jc = int(round(yl / dx)) + N // 2
    h = 24
    crop = Ed[jc - h:jc + h, ic - h:ic + h]
    up = int(np.ceil(dx / 0.125e-6))
    Fu = R.upsample(crop, up)
    m = Fu.shape[0]
    ax = (ic - N // 2) * dx + (np.arange(m) - m // 2) * dx / up
    ay = (jc - N // 2) * dx + (np.arange(m) - m // 2) * dx / up
    rc = ref['crop_design']
    rdx = float(ref['dx'])
    c = rc.shape[0] // 2
    rsub = rc[c - 32:c + 32, c - 32:c + 32]
    rup = int(np.ceil(rdx / 0.125e-6))
    Ru = R.upsample(rsub, rup)
    mr = Ru.shape[0]
    rax = ref['crop_centre_xy'][0] + (np.arange(mr) - mr // 2) * rdx / rup
    ray = ref['crop_centre_xy'][1] + (np.arange(mr) - mr // 2) * rdx / rup
    x = np.arange(-15e-6, 15e-6 + 1e-12, 0.125e-6)
    X, Y = np.meshgrid(x + xl, x + yl)
    q = np.stack([Y.ravel(), X.ravel()], -1)

    def interp(F, a, b):
        fr = RegularGridInterpolator((b, a), F.real, bounds_error=False, fill_value=0.0)
        fi = RegularGridInterpolator((b, a), F.imag, bounds_error=False, fill_value=0.0)
        return (fr(q) + 1j * fi(q)).reshape(X.shape)

    Et = interp(Fu, ax, ay)
    Er = interp(Ru, rax, ray)
    Et /= np.sqrt(np.sum(np.abs(Et) ** 2))
    Er /= np.sqrt(np.sum(np.abs(Er) ** 2))
    a = np.vdot(Et, Er)                       # best complex scalar Et -> Er
    relf = float(np.linalg.norm(Er - a * Et) / np.linalg.norm(Er))
    It, Ir = np.abs(Et) ** 2, np.abs(Er) ** 2
    reli = float(np.linalg.norm(It - Ir) / np.linalg.norm(Ir))

    def met(I):
        pk = I.max()
        w = np.where(I > 1e-3 * pk, I, 0)
        cx = (w * X).sum() / w.sum()
        cy = (w * Y).sum() / w.sum()
        r = np.hypot(X - cx, Y - cy)
        d = {f'ee{s}': float(I[r <= s * 1e-6].sum() / I.sum()) for s in (3, 5, 8)}
        ann = (r >= 6e-6) & (r <= 10e-6)
        d['ann'] = float(10 * np.log10(I[ann].mean() / pk))
        d['cx'] = float(cx - xl)
        d['cy'] = float(cy - yl)
        return d

    return met(It), met(Ir), relf, reli


def main():
    N = int(sys.argv[1])
    dx = float(sys.argv[2]) * 1e-6
    ix, iy = (int(v) for v in sys.argv[3].split(','))
    orders = [tuple(int(v) for v in s.split(',')) for s in sys.argv[4].split(';')]
    gl = [int(v) for v in sys.argv[5].split(',')]
    ref_dir = sys.argv[6]
    rs = int(sys.argv[7]) if len(sys.argv) > 7 else 4
    k = 2 * np.pi / LAM
    x = pc.grid(N, dx)
    X, Y = np.meshgrid(x, x)
    xe, ye, Le, Me, w = R.emitter_at_doe(ix, iy)
    print(f"support / fit-radius test, emitter ({ix},{iy}), N={N} dx={dx*1e6} um, rs={rs}", flush=True)
    for (mx, my) in orders:
        L = Le + mx * LAM / PERIOD
        M = Me + my * LAM / PERIOD
        ref = np.load(os.path.join(ref_dir, f'exact_eikonal_ref_d_larch_em{ix}{iy}_m{mx:+d}{my:+d}.npz'),
                      allow_pickle=True)
        xl, yl = ref['chief_landing_xy']
        for j in gl:
            E_in, orc, Rp = exact_input(j, xe, ye, L, M, w, X, Y, N, dx, k)
            wt = orc['wt'] / orc['wt'].sum()
            cx = float((wt * orc['x']).sum())
            cy = float((wt * orc['y']).sum())
            wexit = 2 * np.sqrt(float((wt * ((orc['x'] - cx) ** 2 + (orc['y'] - cy) ** 2)).sum()) / 2)
            cb = trace(pc._bundle(np.array([xe]), np.array([ye]), L, M, LAM), G.to_entrance(j), LAM,
                       output_filter='last').image_rays
            car = la.TiltedCarrier(float(Rp), float(cb.L[0]), float(cb.M[0]),
                                   float(cb.x[0]), float(cb.y[0]))
            print(f"\n== order ({mx:+d},{my:+d}) group {j}: true exit beam centre ({cx*1e3:+.4f},"
                  f"{cy*1e3:+.4f}) mm, exit 1/e^2 radius {wexit*1e3:.4f} mm, entrance chief "
                  f"({cb.x[0]*1e3:+.4f},{cb.y[0]*1e3:+.4f}) mm, R {Rp*1e3:+.1f} mm", flush=True)
            for frb in FRB:
                t0 = time.perf_counter()
                kw = dict(G.CHAIN_KW, ray_subsample=rs, carrier=car, remap_interp='field',
                          fit_radius_beam_factor=frb)
                try:
                    E1 = np.asarray(la.apply_real_lens_traced(
                        E_in, prescription=groups[j]['prescription'], wavelength=LAM, dx=dx, **kw))
                except Exception as e:  # noqa: BLE001
                    print(f"  frb={frb}: FAILED {type(e).__name__}: {str(e)[:250]}", flush=True)
                    continue
                nbad = int((~np.isfinite(E1)).sum())
                if nbad:
                    print(f"  frb={frb}: {nbad} NON-FINITE output pixels (set to 0 for scoring)",
                          flush=True)
                    E1 = np.where(np.isfinite(E1), E1, 0)
                if not np.any(np.abs(E1) > 0):
                    print(f"  frb={frb}: output is identically zero", flush=True)
                    continue
                sp = support(E1, dx, cx, cy, wexit)
                md = pc.residual_modes(E1, dx, LAM, orc)
                P = float(np.sum(np.abs(E1) ** 2) / np.sum(np.abs(E_in) ** 2))
                Ed = to_design(E1, j, dx)
                mt, mr, relf, reli = score(Ed, dx, ref, xl, yl)
                print(f"  frb={str(frb):4s} support x [{sp['x'][0]*1e3:+.3f},{sp['x'][1]*1e3:+.3f}] mm "
                      f"= [{sp['x'][2]:+.2f},{sp['x'][3]:+.2f}] w, centre {sp['x'][4]*1e3:+.4f} mm; "
                      f"y [{sp['y'][0]*1e3:+.3f},{sp['y'][1]*1e3:+.3f}] mm = [{sp['y'][2]:+.2f},"
                      f"{sp['y'][3]:+.2f}] w, centre {sp['y'][4]*1e3:+.4f} mm | P/P0 {P:.5f} | "
                      f"W: coma {md['coma_x']:+.4f}/{md['coma_y']:+.4f} ast {md['astig0']:+.4f}/"
                      f"{md['astig45']:+.4f} rms_ptf {md['rms_ptf_waves']:.4f}", flush=True)
                print(f"           design plane vs exact ref: EE3/5/8 {mt['ee3']:.4f}/{mt['ee5']:.4f}/"
                      f"{mt['ee8']:.4f} (ref {mr['ee3']:.4f}/{mr['ee5']:.4f}/{mr['ee8']:.4f}), annulus "
                      f"6-10 um {mt['ann']:+.1f} dB (ref {mr['ann']:+.1f}), relL2 field {relf:.4f}, "
                      f"intensity {reli:.4f}, centroid ({mt['cx']*1e6:+.2f},{mt['cy']*1e6:+.2f}) um "
                      f"(ref ({mr['cx']*1e6:+.2f},{mr['cy']*1e6:+.2f})) | {time.perf_counter()-t0:.0f} s",
                      flush=True)


if __name__ == '__main__':
    main()
