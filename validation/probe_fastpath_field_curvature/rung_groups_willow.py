"""Per-GROUP error budget of the design-willow relay for one diffraction order.

Each group is fed the EXACT incoming field (eikonal and amplitude from the
ray trace DOE -> that group's entrance vertex plane, interpolated onto the
grid), so upstream model errors cannot leak in.  The exit field of each
method is compared with the same rays continued through the group to its
exit vertex plane: residual wavefront modes (tilt = pointing error), and the
converted pointing error in mrad.

Carriers for the tangent-facet screen:
  none   carrier=None
  auto   carrier='auto' (fit of this single-order field)
  exact  TiltedCarrier(R, L, M, x0, y0) of the order's chief ray (paraxial R)
  field  carrier = the EXACT incoming wavefront (ndarray, metres) -- the best
         any single-congruence carrier can be

usage: python rung_groups_willow.py N dx_um orders groups methods
  e.g. 8192 1.5 "4,0;-4,-2" "3,4,5" tf_none,tf_auto,tf_exact,tf_field,thin
"""
import sys
import time
import warnings

import numpy as np
from scipy.interpolate import griddata

import _probe_common as pc
from _probe_common import la
import rung_relay_willow as rr

warnings.filterwarnings('ignore')
LAM = rr.LAM
post = rr.post


def entrance_rays(j, L, M, w, n_across=241, extent=2.4):
    sf = rr.relay_surfaces(upto=j, end_at_entrance=True)
    return pc.oracle_rays(None, LAM, w, L, M, n_across=n_across, extent=extent,
                          surfaces=sf)


def group_surfaces(j):
    import dataclasses
    from lumenairy.raytrace.trace import surfaces_from_prescription
    s = surfaces_from_prescription(post[j]['prescription'])
    s[-1] = dataclasses.replace(s[-1], thickness=0.0)
    return s + [rr.flat('exit', 0.0)]


def main():
    N = int(sys.argv[1])
    dx = float(sys.argv[2]) * 1e-6
    orders = [tuple(int(v) for v in s.split(',')) for s in sys.argv[3].split(';')]
    groups = [int(v) for v in sys.argv[4].split(',')]
    methods = sys.argv[5].split(',')
    w = 3.17e-3
    Rs = rr.paraxial_R_per_group()
    x = pc.grid(N, dx)
    X, Y = np.meshgrid(x, x)
    k = 2 * np.pi / LAM
    print(f"per-group budget N={N} dx={dx*1e6} um span={N*dx*1e3:.2f} mm", flush=True)
    for (mx, my) in orders:
        L = mx * LAM / rr.PERIOD
        M = my * LAM / rr.PERIOD
        chief = rr.chief_per_group(0.0, 0.0, L, M)
        for j in groups:
            ent = entrance_rays(j, L, M, w)
            # exact field on the grid
            pts = np.column_stack([ent['x'], ent['y']])
            i0 = max(0, int(np.floor(ent['x'].min() / dx)) + N // 2)
            i1 = min(N, int(np.ceil(ent['x'].max() / dx)) + N // 2 + 1)
            j0 = max(0, int(np.floor(ent['y'].min() / dx)) + N // 2)
            j1 = min(N, int(np.ceil(ent['y'].max() / dx)) + N // 2 + 1)
            Xs, Ys = X[j0:j1, i0:i1], Y[j0:j1, i0:i1]
            # quadratic LSQ fit of the eikonal on the RAYS; the (small)
            # remainder is interpolated LINEARLY (its curvature is tiny, so
            # the linear error is << lambda/100), and the quadratic is the
            # smooth continuation outside the traced support, so a
            # carrier=ndarray has no jump there.
            ex, ey = ent['x'], ent['y']
            B = np.column_stack([np.ones_like(ex), ex, ey, ex * ex, ex * ey, ey * ey])
            cf, *_ = np.linalg.lstsq(B, ent['S'], rcond=None)
            res = ent['S'] - B @ cf
            from scipy.interpolate import LinearNDInterpolator
            from scipy.spatial import Delaunay
            tri = Delaunay(pts)
            S = np.full((N, N), np.nan)
            A = np.full((N, N), np.nan)
            S[j0:j1, i0:i1] = LinearNDInterpolator(tri, res)(Xs, Ys)
            A[j0:j1, i0:i1] = LinearNDInterpolator(tri, np.sqrt(ent['wt']))(Xs, Ys)
            inside = np.isfinite(S) & np.isfinite(A)
            Sq = (cf[1] * X + cf[2] * Y + cf[3] * X * X + cf[4] * X * Y
                  + cf[5] * Y * Y)
            S0 = Sq + np.where(inside, S, 0.0)
            del Sq, B
            E_in = np.where(inside, A, 0.0) * np.exp(1j * k * S0)
            del S, A
            # continue the SAME rays through the group (exit oracle)
            from lumenairy.raytrace.trace import trace
            b0 = pc._bundle(ent['x'], ent['y'], 0.0, 0.0, LAM)
            b0.L = ent['L'].copy(); b0.M = ent['M'].copy(); b0.N = ent['N'].copy()
            b0.opd = ent['S'].copy()
            r = trace(b0, group_surfaces(j), LAM, output_filter='last').image_rays
            ok = np.asarray(r.alive, bool)
            orc = dict(x=r.x[ok], y=r.y[ok], L=r.L[ok], M=r.M[ok], N=r.N[ok],
                       wt=ent['wt'][ok], S=r.opd[ok])
            c = chief[j]
            print(f"\n== order ({mx},{my}) group {j} (R_in paraxial {Rs[j]*1e3:+.2f} mm, "
                  f"chief at entrance x0={c[0]*1e3:+.3f} y0={c[1]*1e3:+.3f} mm "
                  f"L={c[2]:+.5f} M={c[3]:+.5f}) power on grid {inside.mean():.3f}", flush=True)
            for meth in methods:
                kw = {}
                if meth != 'thin':
                    sm, car = meth.split('_', 1)
                    kw = dict(surface_model={'tf': 'tangent_facet',
                                             'tfr': 'tangent_facet_remap'}[sm])
                    cv = {'none': None, 'auto': 'auto',
                          'exact': la.TiltedCarrier(float(Rs[j]) if np.isfinite(Rs[j]) else np.inf,
                                                    c[2], c[3], c[0], c[1]),
                          'field': S0}[car]
                    if cv is not None:
                        kw.update(carrier=cv, screen_obliquity=False,
                                  on_screen_obliquity='silent')
                t0 = time.perf_counter()
                try:
                    E1 = la.apply_real_lens(E_in, prescription=post[j]['prescription'],
                                            wavelength=LAM, dx=dx, **kw)
                except Exception as e:  # noqa: BLE001
                    print(f"  {meth:9s} FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
                    continue
                dt = time.perf_counter() - t0
                md = pc.residual_modes(E1, dx, LAM, orc)
                r0 = md['r0']
                pt_x = md['tilt_x'] * LAM / r0 * 1e3
                pt_y = md['tilt_y'] * LAM / r0 * 1e3
                print(f"  {meth:9s} W[waves@r0={r0*1e3:.2f}mm] tilt {md['tilt_x']:+.3f}/{md['tilt_y']:+.3f} "
                      f"(pointing {pt_x:+.4f}/{pt_y:+.4f} mrad) foc {md['defocus']:+.3f} "
                      f"ast {md['astig0']:+.3f}/{md['astig45']:+.3f} coma {md['coma_x']:+.3f}/{md['coma_y']:+.3f} "
                      f"sph {md['spher']:+.3f} rms_ptf {md['rms_ptf_waves']:.4f} | {dt:.0f}s", flush=True)


if __name__ == '__main__':
    main()
