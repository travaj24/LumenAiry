"""Audit D2: Newton on the default order-6 polynomial forward fit (rs = 1, or
inverse_map=False) puts the focus of an f/8 singlet +30 um off (+194 um with
the aperture larger than the grid).  Does the polynomial-fit residual guard
see it, and does acting on it (POLY_FIT_RESIDUAL_ACTION='spline') give the
exact answer?  Scored on focal PROFILES and focus against the exact oracle.

usage: python d2_forward_fit_guard.py [N ...]   (from the worktree root)
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402
from tests.unit import _exact_ray_oracle as O  # noqa: E402

nb = float(la.get_glass_index('N-BK7', O.LAM))
R = 2 * (nb - 1) * 15e-3
CASES = {'s8': (la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=5.0e-3), 15e-3 / 16, 5.2e-3),
         's8A': (la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=6.0e-3), 15e-3 / 16, 5.2e-3)}


def main():
    Ns = [int(v) for v in sys.argv[1:]] or [1024, 1536]
    for cn, (presc, w, span) in CASES.items():
        lat = O.oracle(presc, w)
        z_ref = O._focus(lat)[0]
        for N in Ns:
            dx = span / N
            E = O.gauss(N, dx, w)
            ref = O.oracle_field(lat, N, dx)
            P = float(np.sum(np.abs(E) ** 2) * dx * dx)
            for lab, kw, act in (('rs=1 default', dict(ray_subsample=1), 'off'),
                                 ('rs=8 inverse_map=False', dict(inverse_map=False), 'off'),
                                 ('rs=1 guard -> spline', dict(ray_subsample=1), 'spline'),
                                 ('rs=8 inverse_map=False guard -> spline', dict(inverse_map=False), 'spline'),
                                 ('rs=1 newton_fit=spline', dict(ray_subsample=1, newton_fit='spline'), 'off')):
                old = LT.POLY_FIT_RESIDUAL_ACTION
                LT.POLY_FIT_RESIDUAL_ACTION = act
                d = {}
                try:
                    with warnings.catch_warnings(record=True) as wl:
                        warnings.simplefilter('always')
                        out = np.asarray(la.apply_real_lens_traced(
                            E, prescription=presc, wavelength=O.LAM, dx=dx,
                            _remap_launch_out=d, **kw))
                finally:
                    LT.POLY_FIT_RESIDUAL_ACTION = old
                s = O.profile_scores(out, ref, dx, lat, P)
                # focus of the method's field: the z where its focal peak is
                # largest, scanned about the oracle focus
                zs = z_ref + np.linspace(-250e-6, 250e-6, 101)
                pk = [float(np.max(np.abs(np.asarray(la.angular_spectrum_propagate_mft(
                    out, float(z), O.LAM, dx, 2e-6, 64, bandlimit=False))))) for z in zs]
                dz = float(zs[int(np.argmax(pk))] - z_ref)
                pf = d.get('poly_fit_residual')
                warned = any('polynomial ray-map fit misses' in str(m.message) for m in wl)
                print(f"{cn:4s} N={N:5d} {lab:40s}: fit residual "
                      f"{('%.4f waves / %.3f px' % (pf['opl_rms_waves'], pf['pos_rms_px'])) if pf else 'n/a':24s}"
                      f" guard {'FIRED' if warned else 'quiet'} | focus {dz*1e6:+7.1f} um  I_err {s['I_err']:.2e}  "
                      f"wing {s['wing_dB']:+.1f} (ref {s['wing_dB_ref']:+.1f}) dB  EE1 {s['EE1']:.4f} "
                      f"(ref {s['EE1_ref']:.4f})", flush=True)


if __name__ == '__main__':
    main()
