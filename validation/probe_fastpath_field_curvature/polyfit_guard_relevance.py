"""Does the polynomial ray-map fit residual the new guard measures REACH the
returned field?  One singlet of the WP-B4 relay fixture (f ~ 60 mm, 14 mm
aperture, 4.5 mm beam), N=256 dx=60 um, chain-style remap with a collimated
carrier, for ray_subsample 16 / 4 and newton_poly_order 6 / 10 / 14, against
newton_fit='spline' at the same settings.  Prints the measured fit residual
and the relative L2 of each polynomial output against the spline output.

usage: python polyfit_guard_relevance.py   (from the worktree root)
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402
from tests.unit.test_audit2609_b4_collins_transport import (  # noqa: E402
    _chain_fixture)

assert 'Lumenairy_wt' in la.__file__.replace('\\', '/'), la.__file__
LAM = 1.31e-6


def T(E, presc, dx, rs, nf, order, extra):
    diag = {}
    old = LT.POLY_FIT_RESIDUAL_ACTION
    LT.POLY_FIT_RESIDUAL_ACTION = 'off'
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = np.asarray(la.apply_real_lens_traced(
                E, prescription=presc, wavelength=LAM, dx=dx, ray_subsample=rs,
                newton_fit=nf, newton_poly_order=order, _remap_launch_out=diag,
                on_undersample='silent', on_noncollimated='silent', **extra))
    finally:
        LT.POLY_FIT_RESIDUAL_ACTION = old
    return out, diag.get('poly_fit_residual')


def rel(a, b):
    """relative L2 after removing the best common piston (a global phase is
    not an error)."""
    c = np.vdot(a, b)
    a = a * (np.conj(c) / abs(c)) if abs(c) > 0 else a
    a = a * np.exp(1j * 0)
    ph = np.angle(np.vdot(a, b))
    return float(np.linalg.norm(a * np.exp(1j * ph) - b) / np.linalg.norm(b))


def main():
    env, dx, r_in, groups = _chain_fixture()
    presc = groups[0]['prescription']
    for label, extra in (('default (no carrier)', {}),
                         ('chain remap, collimated carrier',
                          dict(amplitude_model='ray_density', preserve_input_phase='remap',
                               remap_sampling='full',
                               carrier=la.TiltedCarrier(np.inf, 0.0, 0.0)))):
        for rs in (16, 4):
            try:
                ref, _ = T(env, presc, dx, rs, 'spline', 6, extra)
            except Exception as exc:  # noqa: BLE001
                print(f"{label} rs={rs}: spline failed: {exc!r}"[:300], flush=True)
                continue
            for order in (6, 10, 14):
                out, pf = T(env, presc, dx, rs, 'polynomial', order, extra)
                pfs = (f"{pf['opl_rms_waves']:.4f} waves / {pf['pos_rms_px']:.4f} px (n={pf['n_samples']})"
                       if pf else 'n/a')
                print(f"{label:32s} rs={rs:2d} order={order:2d}: fit residual {pfs}; "
                      f"relL2 vs spline {rel(out, ref):.3e}, P/P_spline {np.sum(abs(out)**2)/np.sum(abs(ref)**2):.6f}",
                      flush=True)


if __name__ == '__main__':
    main()
