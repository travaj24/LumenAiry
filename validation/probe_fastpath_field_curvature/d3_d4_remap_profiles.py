"""Audit D3 / D4: residual transport at large residual tilt.  f/16 singlet
(audit 'fs'), beam tilted 30 / 50 mrad against an ON-AXIS collimated
carrier, N = 320 / 448 over 2.6 mm; scored on focal PROFILES against the
exact ray-trace oracle.

  traced lattice   apply_real_lens_traced, preserve_input_phase='remap',
                   amplitude_model='ray_density', remap_sampling default
                   ('lattice'), carrier TiltedCarrier(inf, 0, 0)
  traced full      the same with remap_sampling='full' (the chain's)
  displaced remap  apply_real_lens(surface_model='displaced',
                   displaced_mode='remap')
each before (legacy switches) and after (the branch default).

usage: python d3_d4_remap_profiles.py   (from the worktree root)
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402
import lumenairy.elements._lens_real as LR  # noqa: E402
from tests.unit import _exact_ray_oracle as O  # noqa: E402

W, SPAN = 0.47e-3, 2.6e-3
import os
LEG = os.environ.get("D3_LEGACY", "1") == "1"


def run(N, L, method, legacy):
    dx = SPAN / N
    E = O.gauss(N, dx, W, L=L)
    presc = O.fast_singlet()
    oldA, oldB = LT.REMAP_LATTICE_AS_FULL, LR.DISPLACED_REMAP_INTERP
    try:
        LT.REMAP_LATTICE_AS_FULL = not legacy
        LR.DISPLACED_REMAP_INTERP = 'bilinear' if legacy else 'spline'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if method.startswith('traced'):
                kw = dict(amplitude_model='ray_density', preserve_input_phase='remap',
                          carrier=la.TiltedCarrier(np.inf, 0.0, 0.0),
                          on_noncollimated='silent')
                if method == 'traced full':
                    kw['remap_sampling'] = 'full'
                    if legacy:
                        kw['remap_interp'] = 'phasor'
                elif legacy:
                    kw['remap_interp'] = 'phasor'
                out = la.apply_real_lens_traced(E, prescription=presc, wavelength=O.LAM,
                                                dx=dx, **kw)
            else:
                out = la.apply_real_lens(E, prescription=presc, wavelength=O.LAM, dx=dx,
                                         surface_model='displaced', displaced_mode='remap')
    finally:
        LT.REMAP_LATTICE_AS_FULL, LR.DISPLACED_REMAP_INTERP = oldA, oldB
    out = np.asarray(out)
    lat = O.oracle(presc, W, L=L)
    ref = O.oracle_field(lat, N, dx)
    P = float(np.sum(np.abs(E) ** 2) * dx * dx)
    return O.profile_scores(out, ref, dx, lat, P), float(np.sum(np.abs(out) ** 2) * dx * dx) / P


def main():
    meths = sys.argv[1].split(',') if len(sys.argv) > 1 else ['traced lattice', 'traced full', 'displaced remap']
    for m in meths:
        for L in (0.03, 0.05):
            for N in (320, 448):
                for legacy in ((True, False) if LEG else (False,)):
                    s, p = run(N, L, m, legacy)
                    print(f"{m:16s} {L*1e3:4.0f} mrad N={N} {'legacy' if legacy else 'branch'}: P {p:.5f}  "
                          f"I_err {s['I_err']:.2e}  wing {s['wing_dB']:+.1f} (ref {s['wing_dB_ref']:+.1f}) dB  "
                          f"EE1/2 {s['EE1']:.4f}/{s['EE2']:.4f} (ref {s['EE1_ref']:.4f}/{s['EE2_ref']:.4f})  "
                          f"pointing {s['point']:.3f}", flush=True)


if __name__ == '__main__':
    main()
