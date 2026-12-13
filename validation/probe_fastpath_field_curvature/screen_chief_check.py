"""Prototype of the screen-model chief-ray check (decision D2): for a
one-screen-per-surface model (apply_real_lens surface_model 'thin',
'displaced', 'tangent_facet'), a prescription and a TiltedCarrier, trace the
carrier's chief ray EXACTLY (lumenairy.raytrace) and THROUGH THE MODEL (a
narrow tilted beamlet on that chief ray, centroid and mean direction of the
model's exit field), and return the exit position / direction differences and
the landing difference at a given focal distance.

Run on design larch's last group (g4) for the orders (-2,-4), (-1,-2) and the
on-axis order (0,0), all three screen models.

usage: python screen_chief_check.py [N] [dx_um] [w_beamlet_um]
"""
import dataclasses
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, TREE)
import numpy as np  # noqa: E402

import lumenairy as la  # noqa: E402
from lumenairy.raytrace import Surface  # noqa: E402
from lumenairy.raytrace.surface import RayBundle  # noqa: E402
from lumenairy.raytrace.trace import surfaces_from_prescription, trace  # noqa: E402


def exact_chief_exit(presc, x0, y0, L, M, wavelength):
    sf = surfaces_from_prescription(presc)
    sf[-1] = dataclasses.replace(sf[-1], thickness=0.0)
    sf = sf + [Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf, glass_before='air',
                       glass_after='air', is_mirror=False, thickness=0.0, label='exit')]
    b = RayBundle(x=np.array([x0]), y=np.array([y0]), z=np.zeros(1), L=np.array([L]),
                  M=np.array([M]), N=np.sqrt(1 - np.array([L * L + M * M])),
                  wavelength=wavelength, alive=np.ones(1, bool), opd=np.zeros(1))
    r = trace(b, sf, wavelength, output_filter='last').image_rays
    return float(r.x[0]), float(r.y[0]), float(r.L[0]), float(r.M[0])


def screen_chief_exit(presc, carrier, wavelength, surface_model, N, dx, w_b):
    x = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(x, x)
    k = 2 * np.pi / wavelength
    E = (np.exp(-((X - carrier.x0) ** 2 + (Y - carrier.y0) ** 2) / w_b ** 2)
         * np.exp(1j * k * (carrier.L * X + carrier.M * Y))).astype(complex)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        # 'displaced' is angle-aware and takes the conjugate distance, not a
        # carrier (apply_real_lens refuses carrier= there)
        kw = (dict(conjugate=float(carrier.R)) if surface_model == 'displaced'
              else dict(carrier=carrier, on_screen_obliquity='silent'))
        o = np.asarray(la.apply_real_lens(E, prescription=presc, wavelength=wavelength, dx=dx,
                                          surface_model=surface_model, **kw))
    I = np.abs(o) ** 2
    xc, yc = float((I * X).sum() / I.sum()), float((I * Y).sum() / I.sum())
    gx = np.angle(o[:, 1:] * np.conj(o[:, :-1])) / (k * dx)
    gy = np.angle(o[1:, :] * np.conj(o[:-1, :])) / (k * dx)
    wx = np.abs(o[:, 1:]) * np.abs(o[:, :-1])
    wy = np.abs(o[1:, :]) * np.abs(o[:-1, :])
    return xc, yc, float((gx * wx).sum() / wx.sum()), float((gy * wy).sum() / wy.sum())


def screen_model_chief_error(presc, carrier, wavelength, surface_model, N, dx, w_b,
                             z_focus):
    xe, ye, Le, Me = exact_chief_exit(presc, carrier.x0, carrier.y0, carrier.L, carrier.M,
                                      wavelength)
    xs, ys, Ls, Ms = screen_chief_exit(presc, carrier, wavelength, surface_model, N, dx, w_b)
    Ne = np.sqrt(1 - Le * Le - Me * Me)
    Ns = np.sqrt(1 - Ls * Ls - Ms * Ms)
    dpos = (xs - xe, ys - ye)
    ddir = (Ls / Ns - Le / Ne, Ms / Ns - Me / Ne)
    land = (dpos[0] + z_focus * ddir[0], dpos[1] + z_focus * ddir[1])
    return dict(dpos=dpos, ddir=ddir, land=land,
                pointing=float(np.hypot(*land) / abs(z_focus)))


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 3072
    dx = float(sys.argv[2]) * 1e-6 if len(sys.argv) > 2 else 2.67e-6
    wb = float(sys.argv[3]) * 1e-6 if len(sys.argv) > 3 else 60e-6
    sys.path.insert(1, os.path.join(TREE, 'validation', 'repro_traced_carrier_larch'))  # this tree's runner
    sys.path.insert(1, os.path.abspath(os.path.join(TREE, '..', 'audit_methods', 'validation',
                                                    'method_matrix')))
    os.environ.setdefault('MM_TREE', TREE)
    import mm_d_larch as D
    gj = 4
    presc = D.groups[gj]['prescription']
    Rp = D.paraxial_R(gj)
    zf = 7.86e-3
    for (mx, my) in ((0, 0), (-1, -2), (-2, -4)):
        x0, y0, Lc, Mc = D.chief(gj, mx, my)
        car = la.TiltedCarrier(Rp, Lc, Mc, x0, y0)
        for sm in ('thin', 'displaced', 'tangent_facet'):
            t0 = time.time()
            r = screen_model_chief_error(presc, car, D.LAM, sm, N, dx, wb, zf)
            print(f"order ({mx:+d},{my:+d}) entrance angle {np.hypot(Lc, Mc)*1e3:5.1f} mrad | "
                  f"{sm:13s} exit dpos ({r['dpos'][0]*1e6:+7.2f}, {r['dpos'][1]*1e6:+7.2f}) um "
                  f"ddir ({r['ddir'][0]*1e3:+.3f}, {r['ddir'][1]*1e3:+.3f}) mrad | landing at "
                  f"{zf*1e3:.2f} mm ({r['land'][0]*1e6:+7.2f}, {r['land'][1]*1e6:+7.2f}) um, "
                  f"pointing {r['pointing']*1e3:.3f} mrad | {time.time()-t0:.0f} s", flush=True)


if __name__ == '__main__':
    main()
