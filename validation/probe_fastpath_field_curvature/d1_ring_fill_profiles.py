"""Audit D1: the traced element's output support with a restricted fit
domain.  f/16 singlet (audit case 'fs'), N = 320 / 448 over 2.6 mm, scored on
focal PROFILES against the exact ray-trace oracle, with the ring fill on
(REMAP_RING_FILL = True, the fix) and off (the pre-fix truncation).

usage: python d1_ring_fill_profiles.py   (from the worktree root)
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402
from tests.unit import _exact_ray_oracle as O  # noqa: E402

assert 'Lumenairy_wt' in la.__file__.replace(chr(92), '/'), la.__file__
W, SPAN = 0.47e-3, 2.6e-3


def run(N, L, kw, fill):
    dx = SPAN / N
    E = O.gauss(N, dx, W, L=L)
    old = LT.REMAP_RING_FILL
    LT.REMAP_RING_FILL = fill
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = np.asarray(la.apply_real_lens_traced(
                E, prescription=O.fast_singlet(), wavelength=O.LAM, dx=dx, **kw))
    finally:
        LT.REMAP_RING_FILL = old
    lat = O.oracle(O.fast_singlet(), W, L=L)
    ref = O.oracle_field(lat, N, dx)
    P = float(np.sum(np.abs(E) ** 2) * dx * dx)
    s = O.profile_scores(out, ref, dx, lat, P)
    return s, float(np.sum(np.abs(out) ** 2) * dx * dx) / P


def main():
    cases = [
        ('own carrier, 10 mrad', 0.01, dict(carrier=la.TiltedCarrier(np.inf, 0.01, 0.0))),
        ('own carrier, 30 mrad', 0.03, dict(carrier=la.TiltedCarrier(np.inf, 0.03, 0.0))),
        ('fit_radius_beam_factor=2, on axis', 0.0, dict(fit_radius_beam_factor=2.0)),
        ('chain settings, own carrier, 10 mrad', 0.01, dict(
            carrier=la.TiltedCarrier(np.inf, 0.01, 0.0), amplitude_model='ray_density',
            preserve_input_phase='remap', remap_sampling='full', fit_radius_beam_factor=2.0)),
    ]
    for lab, L, kw in cases:
        for N in (320, 448):
            for fill in (False, True):
                s, p = run(N, L, kw, fill)
                print(f"{lab:38s} N={N} fill={'on ' if fill else 'off'}: P {p:.6f}  I_err {s['I_err']:.2e}  "
                      f"wing {s['wing_dB']:+.1f} dB (ref {s['wing_dB_ref']:+.1f})  EE1/2/3 "
                      f"{s['EE1']:.4f}/{s['EE2']:.4f}/{s['EE3']:.4f} (ref {s['EE1_ref']:.4f}/"
                      f"{s['EE2_ref']:.4f}/{s['EE3_ref']:.4f})  pointing {s['point']:.3f} spot radii",
                      flush=True)


if __name__ == '__main__':
    main()
