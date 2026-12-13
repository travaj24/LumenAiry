"""Single-GROUP test of the TRACED element (chain settings, the beam's own
TiltedCarrier) on design larch, fed the EXACT incoming field of one emitter x
one order (ray-traced eikonal + ray-tube amplitude interpolated onto the
grid).  The exit field is compared with the same rays continued through the
group: residual wavefront modes (waves at r0) and pointing.  Methods:
  traced_field  : chain settings, remap_interp='field' (this branch)
  traced_phasor : chain settings, remap_interp='phasor' (= main arithmetic)
  traced_noC6   : field, REMAP_STATIONARY_PHASE_LAUNCH off
  tf_auto       : analytic tangent-facet, carrier='auto'

usage: python groups_larch_traced.py N dx_um "ix,iy" "mx,my;..." "g,g,..." methods [rs]
"""
import sys
import time
import dataclasses

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay

import rung_d_larch as R
from rung_d_larch import la, pc, LAM, PERIOD, trace, flat, groups
from lumenairy.raytrace.trace import surfaces_from_prescription
import lumenairy.elements._lens_traced as LT

CHAIN_KW = dict(amplitude_model='ray_density', preserve_input_phase='remap',
                remap_sampling='full', on_noncollimated='silent',
                on_undersample='silent', on_aperture_beam='silent')


def to_entrance(j):
    sf = [flat('doe', groups[0]['gap_before'])]
    for q, g in enumerate(groups[:j]):
        s = surfaces_from_prescription(g['prescription'])
        s[-1] = dataclasses.replace(s[-1], thickness=float(groups[q + 1]['gap_before']))
        sf.extend(s)
    sf.append(flat('ent', 0.0))
    return sf


def through(j):
    s = surfaces_from_prescription(groups[j]['prescription'])
    s[-1] = dataclasses.replace(s[-1], thickness=0.0)
    return s + [flat('exit', 0.0)]


def main():
    N = int(sys.argv[1])
    dx = float(sys.argv[2]) * 1e-6
    ix, iy = (int(v) for v in sys.argv[3].split(','))
    orders = [tuple(int(v) for v in s.split(',')) for s in sys.argv[4].split(';')]
    gl = [int(v) for v in sys.argv[5].split(',')]
    methods = sys.argv[6].split(',')
    rs = int(sys.argv[7]) if len(sys.argv) > 7 else 4
    k = 2 * np.pi / LAM
    x = pc.grid(N, dx)
    X, Y = np.meshgrid(x, x)
    xe, ye, Le, Me, w = R.emitter_at_doe(ix, iy)
    print(f"design larch single-group test, emitter ({ix},{iy}), N={N} dx={dx*1e6} um, "
          f"traced ray_subsample={rs}", flush=True)
    for (mx, my) in orders:
        L = Le + mx * LAM / PERIOD
        M = Me + my * LAM / PERIOD
        for j in gl:
            n = 401
            t = np.linspace(-2.4, 2.4, n) * w
            TX, TY = np.meshgrid(t, t)
            xi = (TX + xe).ravel()
            yi = (TY + ye).ravel()
            b = trace(pc._bundle(xi, yi, L, M, LAM), to_entrance(j), LAM,
                      output_filter='last').image_rays
            ok = np.asarray(b.alive, bool).reshape(n, n)
            xo, yo = b.x.reshape(n, n), b.y.reshape(n, n)
            S = (b.opd + L * xi + M * yi).reshape(n, n)
            h = t[1] - t[0]
            ax_ = np.gradient(np.where(ok, xo, np.nan), h, h)
            ay_ = np.gradient(np.where(ok, yo, np.nan), h, h)
            det = np.abs(ax_[1] * ay_[0] - ax_[0] * ay_[1])
            I = np.exp(-2 * (TX ** 2 + TY ** 2) / w ** 2) / det
            g = ok & np.isfinite(I)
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
            A = LinearNDInterpolator(tri, np.sqrt(I[g]))(Xs, Ys)
            Sq = cf[1] * Xs + cf[2] * Ys + cf[3] * Xs * Xs + cf[4] * Xs * Ys + cf[5] * Ys * Ys
            m = np.isfinite(Sr) & np.isfinite(A)
            E_in = np.zeros((N, N), complex)
            E_in[j0:j1, i0:i1] = np.where(m, A * np.exp(1j * k * (Sq + np.nan_to_num(Sr))), 0)
            del Sr, A, Sq, Xs, Ys
            # oracle exit: continue the same (alive) rays
            b0 = pc._bundle(xo[g], yo[g], 0.0, 0.0, LAM)
            b0.L = b.L.reshape(n, n)[g].copy()
            b0.M = b.M.reshape(n, n)[g].copy()
            b0.N = b.N.reshape(n, n)[g].copy()
            r = trace(b0, through(j), LAM, output_filter='last').image_rays
            okr = np.asarray(r.alive, bool)
            orc = dict(x=r.x[okr], y=r.y[okr], L=r.L[okr], M=r.M[okr], N=r.N[okr],
                       wt=np.exp(-2 * (TX ** 2 + TY ** 2) / w ** 2)[g][okr])
            # chief at entrance + paraxial-sphere R from the field's own curvature
            cb = trace(pc._bundle(np.array([xe]), np.array([ye]), L, M, LAM), to_entrance(j),
                       LAM, output_filter='last').image_rays
            x0, y0, Lc, Mc = float(cb.x[0]), float(cb.y[0]), float(cb.L[0]), float(cb.M[0])
            Rp = (-1.0 / (2 * cf[3])) if abs(cf[3]) > 1e-12 else np.inf   # S ~ r^2/(2R)
            car = la.TiltedCarrier(-Rp if np.isfinite(Rp) else np.inf, Lc, Mc, x0, y0)
            print(f"\n== order ({mx:+d},{my:+d}) group {j} ({groups[j].get('name')}): chief at entrance "
                  f"({x0*1e3:+.3f},{y0*1e3:+.3f}) mm L={Lc:+.5f} M={Mc:+.5f}, sphere R~{-Rp*1e3:+.1f} mm",
                  flush=True)
            for meth in methods:
                t0 = time.perf_counter()
                old = LT.REMAP_STATIONARY_PHASE_LAUNCH
                try:
                    if meth.startswith('traced'):
                        kw = dict(CHAIN_KW, ray_subsample=rs, carrier=car)
                        kw['remap_interp'] = 'phasor' if meth == 'traced_phasor' else 'field'
                        if meth == 'traced_noC6':
                            LT.REMAP_STATIONARY_PHASE_LAUNCH = False
                        E1 = np.asarray(la.apply_real_lens_traced(
                            E_in, prescription=groups[j]['prescription'], wavelength=LAM,
                            dx=dx, **kw))
                    else:
                        E1 = la.apply_real_lens(E_in, prescription=groups[j]['prescription'],
                                                wavelength=LAM, dx=dx, surface_model='tangent_facet',
                                                carrier='auto', screen_obliquity=False,
                                                on_screen_obliquity='silent')
                except Exception as e:  # noqa: BLE001
                    print(f"  {meth:13s} FAILED {type(e).__name__}: {str(e)[:250]}", flush=True)
                    continue
                finally:
                    LT.REMAP_STATIONARY_PHASE_LAUNCH = old
                md = pc.residual_modes(E1, dx, LAM, orc)
                r0 = md['r0']
                P = float(np.sum(np.abs(E1) ** 2) / np.sum(np.abs(E_in) ** 2))
                print(f"  {meth:13s} W[waves@r0={r0*1e3:.2f}mm] pointing {md['tilt_x']*LAM/r0*1e3:+.4f}/"
                      f"{md['tilt_y']*LAM/r0*1e3:+.4f} mrad foc {md['defocus']:+.4f} ast "
                      f"{md['astig0']:+.4f}/{md['astig45']:+.4f} coma {md['coma_x']:+.4f}/{md['coma_y']:+.4f} "
                      f"sph {md['spher']:+.4f} rms_ptf {md['rms_ptf_waves']:.4f} | P/P0 {P:.5f} | "
                      f"{time.perf_counter()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
