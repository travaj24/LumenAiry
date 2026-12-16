"""Audit D3 / D4 (2026-12-05): the transported residual at large residual
tilt, through every remap site -- ONE complex resampler
(lumenairy._math.complex_resample).

D3: apply_real_lens_traced with preserve_input_phase='remap' and the default
remap_sampling='lattice' resampled the residual off the coarse ray lattice
(bilinear |E| x unit phasor), and the analytic displaced remap resampled it
bilinearly: power 0.54-0.89, EE1 0.40-0.76 against 0.85 at 30-50 mrad.  Now
the lattice path samples the residual at wave-grid resolution and the
displaced remap uses the shared cubic B-spline.

D4: the cubic B-spline itself attenuated a residual sampled near Nyquist
(power 0.916-0.998 at 3.2-7.5 samples per fringe); the shared resampler is
now a QUINTIC B-spline -- a fixed order, so the transport stays exactly linear
(see lumenairy._math.complex_resample for the 3.2 / 4.5 / 6.4 / 9 samples-per-
fringe table).  The displaced remap uses it only when
DISPLACED_REMAP_INTERP='spline' (its default keeps the bilinear resample for an
exact mirror-symmetry contract the global prefilter cannot meet).

f/16 singlet, beam tilted 30 mrad against an ON-AXIS carrier, two pitches
(5.4 / 7.5 samples per residual fringe), scored on focal PROFILES against the
exact ray-trace oracle.  Measured (N = 320 / 448):

    legacy lattice / displaced: P 0.797 / 0.890, I_err 0.21 / 0.11,
                                EE1 0.675 / 0.759 (ref 0.852 / 0.853)
    now (quintic, all paths):   P 0.99968 / 0.99997, I_err 6.4e-3 / 4.7e-3,
                                EE1 0.8497 / 0.8532
    (legacy phasor 'full':      P 0.9999, I_err 6.4e-3 / 4.7e-3)

See validation/probe_fastpath_field_curvature/d3_d4_remap_profiles.py.
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
from tests.unit import _exact_ray_oracle as O

W, SPAN, L = 0.47e-3, 2.6e-3, 0.03


def _run(N, method):
    dx = SPAN / N
    E = O.gauss(N, dx, W, L=L)
    presc = O.fast_singlet()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if method == 'displaced':
            # the shared resampler is OPT-IN on the displaced remap (its
            # default keeps the bilinear resample for the exact mirror
            # contract; see _lens_real.DISPLACED_REMAP_INTERP)
            import lumenairy.elements._lens_real as LR
            old = LR.DISPLACED_REMAP_INTERP
            LR.DISPLACED_REMAP_INTERP = 'spline'
            try:
                out = la.apply_real_lens(E, prescription=presc,
                                         wavelength=O.LAM, dx=dx,
                                         surface_model='displaced',
                                         displaced_mode='remap')
            finally:
                LR.DISPLACED_REMAP_INTERP = old
        else:
            kw = dict(amplitude_model='ray_density', preserve_input_phase='remap',
                      carrier=la.TiltedCarrier(np.inf, 0.0, 0.0),
                      on_noncollimated='silent')
            if method == 'full':
                kw['remap_sampling'] = 'full'
            out = la.apply_real_lens_traced(E, prescription=presc,
                                            wavelength=O.LAM, dx=dx, **kw)
    out = np.asarray(out)
    lat = O.oracle(presc, W, L=L)
    ref = O.oracle_field(lat, N, dx)
    P = float(np.sum(np.abs(E) ** 2) * dx * dx)
    return O.profile_scores(out, ref, dx, lat, P), \
        float(np.sum(np.abs(out) ** 2) * dx * dx) / P


@pytest.mark.parametrize('N', [320, 448])
@pytest.mark.parametrize('method', ['lattice', 'full', 'displaced'])
def test_tilted_residual_profile(N, method):
    s, p = _run(N, method)
    assert p > 0.999, p                                   # legacy 0.797 / 0.890
    assert s['I_err'] < 1.0e-2, s                         # legacy 0.21 / 0.11
    assert abs(s['EE1'] - s['EE1_ref']) < 5e-3, s         # legacy 0.18 / 0.09 off
    assert abs(s['wing_dB'] - s['wing_dB_ref']) < 3.0, s
    assert s['point'] < 0.02, s


def test_one_resampler_is_exact_at_nodes_and_linear():
    from lumenairy._math.complex_resample import complex_resample
    rng = np.random.default_rng(3)
    F = rng.standard_normal((40, 40)) + 1j * rng.standard_normal((40, 40))
    G = rng.standard_normal((40, 40)) + 1j * rng.standard_normal((40, 40))
    r, c = np.meshgrid(np.arange(5, 35), np.arange(5, 35), indexing='ij')
    z = complex_resample(F, r, c)
    assert np.max(np.abs(z - F[5:35, 5:35])) < 1e-10
    rq, cq = rng.uniform(3, 36, 300), rng.uniform(3, 36, 300)
    from lumenairy._math.field_resample import policy_scope
    # white noise is aliased by construction; this test checks linearity
    with policy_scope('warn'), pytest.warns(
            RuntimeWarning, match='in the SAMPLES themselves'):
        a = complex_resample(F + 2j * G, rq, cq)
        b = (complex_resample(F, rq, cq)
             + 2j * complex_resample(G, rq, cq))
    assert np.max(np.abs(a - b)) < 1e-12
