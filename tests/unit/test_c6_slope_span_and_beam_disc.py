"""Two defects of the stationary-phase ("C6") launch (2026-12-05).

1. RESID_SLOPE_SPAN_STRIDE.  The residual-slope samples were one-pixel wrapped
   differences decimated every ``stride`` (= ray_subsample) pixels.  A traced
   element run at ``ray_subsample = s`` leaves a period-``s`` ripple in its
   output; sampled every ``s`` pixels its pixel-scale slope aliases to a
   constant and biases ``a_fit``.  Each sample now spans the whole step (the
   sum of the adjacent wrapped increments across it -- a fixed box filter that
   cancels a period-``s`` ripple).  Measured on the two-group f/5 chain's plate
   fed the chain's own input (validation/probe_fastpath_field_curvature/
   c6_fix_verify_item1.py): against the exact slab of that input, field
   2.47e-2 -> 4.47e-3, intensity 6.5e-3 -> 3.0e-3; the exact input unchanged
   (2.71e-3).  Here: the fit itself on a field carrying a synthetic period-4
   phase ripple, and bit-identity at stride 1.

2. C6_BEAM_FIT_DISC.  With no ``fit_radius_beam_factor`` the ray fit spans the
   whole aperture and the launch's radial-freeze kink (capped at 3 w) lies
   inside it.  The beam-relative disc is now applied when C6 engages.
   Measured on design larch's last group, corner order (c6_item2_corner.py):
   field 2.6e-2 -> 3.3e-4, focal intensity 3.4e-2 -> 8.7e-5, pointing 54 ->
   0.06 urad.  Here: the real-geometry plate at ray_subsample 1, scored on the
   field and intensity against the exact slab.
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
import lumenairy.elements._lens_traced as LT
from lumenairy import _fingerprint as F
from lumenairy.propagators.carrier import _exact_sphere_eikonal

LAM = 1.31e-6
N = 1536
CARRIER = -5.653e-3


@pytest.fixture(scope='module')
def gap():
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 8e-3
    lens = la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=4e-3)
    plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
    dx = 4e-3 / N
    x = (np.arange(N) - N // 2) * dx
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        El = np.asarray(la.apply_real_lens(
            np.exp(-r2 / 0.8e-3 ** 2).astype(complex), prescription=lens,
            wavelength=LAM, dx=dx, surface_model='tangent_facet',
            on_screen_obliquity='silent'))
        Eg = np.asarray(la.angular_spectrum_propagate(El, 2e-3, LAM, dx))
        Es = np.asarray(la.angular_spectrum_propagate(Eg, 3.2e-3, LAM / nb,
                                                      dx))
    return dict(plate=plate, dx=dx, x=x, r2=r2, Eg=Eg, Es=Es,
                w=float(LT._input_beam_amp_radius(Eg, dx, dx)))


def _ripple(n, amp=4e-3):
    i = np.arange(n)
    c = np.cos(0.5 * np.pi * i)
    return np.exp(1j * amp * (c[None, :] + c[:, None]))


def _fit(E, g, stride):
    W = _exact_sphere_eikonal(E.shape, g['dx'], g['dx'], LAM, CARRIER)
    return LT._fit_residual_eikonal(E, W, LAM, g['dx'], g['dx'], (0.0, 0.0),
                                    g['w'], stride=stride,
                                    ray_fit_radius=2.0 * g['w'])


@pytest.mark.parametrize('flag, bound', [(True, 5e-3), (False, None)])
def test_slope_span_removes_the_lattice_ripple_bias(gap, monkeypatch, flag,
                                                    bound):
    """a_fit with and without a period-4 phase ripple (4e-3 rad), stride 4:
    measured max |difference| inside 1.5 w 0.0000 wave with the step-spanning
    samples, 0.279 wave with the one-pixel samples (the fail-before)."""
    monkeypatch.setattr(LT, 'RESID_SLOPE_SPAN_STRIDE', flag)
    a = _fit(gap['Eg'], gap, 4)
    b = _fit(gap['Eg'] * _ripple(N), gap, 4)
    XX, YY = np.meshgrid(gap['x'], gap['x'])
    d = b.value(XX, YY) - a.value(XX, YY)
    d = d - d[N // 2, N // 2]
    dmax = float(np.abs(d[gap['r2'] < (1.5 * gap['w']) ** 2]).max()) / LAM
    if bound is not None:
        assert dmax < bound, dmax
    else:
        assert dmax > 0.1, dmax


def test_slope_span_is_the_historical_reading_at_stride_one(gap, monkeypatch):
    E = gap['Eg'] * _ripple(N)
    monkeypatch.setattr(LT, 'RESID_SLOPE_SPAN_STRIDE', True)
    a = _fit(E, gap, 1)
    monkeypatch.setattr(LT, 'RESID_SLOPE_SPAN_STRIDE', False)
    b = _fit(E, gap, 1)
    assert np.array_equal(a.coef, b.coef)


def _plate_rs1(gap, recs=None, **kw):
    d = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with la.recording_numerics() as r:
            Eo = np.asarray(la.apply_real_lens_traced(
                gap['Eg'], prescription=gap['plate'], wavelength=LAM,
                dx=gap['dx'], carrier=CARRIER, ray_subsample=1, n_workers=1,
                amplitude_model='ray_density', preserve_input_phase='remap',
                remap_sampling='full', _remap_launch_out=d, **kw))
    if recs is not None:
        recs.extend(r)
    ref = gap['Es']
    c = np.vdot(Eo, ref) / np.vdot(Eo, Eo)
    Io, Ir = np.abs(c * Eo) ** 2, np.abs(ref) ** 2
    return (float(np.linalg.norm(c * Eo - ref) / np.linalg.norm(ref)),
            float(np.linalg.norm(Io - Ir) / np.linalg.norm(Ir)), d)


@pytest.mark.parametrize('flag', [True, False])
def test_c6_gets_the_beam_relative_fit_disc(gap, monkeypatch, flag):
    """The element called WITHOUT fit_radius_beam_factor, C6 engaged, rs 1.
    Measured field / intensity against the exact slab: 3.5e-3 / 2.0e-4 with
    the beam disc (ray fit 2 w), 6.2e-2 / 3.7e-3 with the whole-aperture fit
    (the fail-before).

    The fail-before arm states on_poly_fit_residual='ignore', i.e. it keeps
    the polynomial ray map.  The whole-aperture polynomial misses the traced
    rays where the beam is (intensity-weighted OPL residual 0.0107 wave
    against the 0.01 wave limit), so at the default 'auto' the refusing
    guards (refactor 1b) replace it with the spline and the arm no longer
    shows the defect: 2.87e-3 / 1.97e-4 (see the next test).  With 'ignore'
    the arm is bitwise the pre-guard route (6.2246e-2 / 3.6857e-3 on both
    trees).  The beam-disc arm's fit is adequate (5.7e-4 wave), its guard
    stays silent, and it reads 3.4951e-3 / 2.0213e-4 under either policy."""
    monkeypatch.setattr(LT, 'C6_BEAM_FIT_DISC', flag)
    fe, ie, d = _plate_rs1(
        gap, **({} if flag else dict(on_poly_fit_residual='ignore')))
    assert d.get('engaged'), 'the stationary-phase launch did not engage'
    if flag:
        assert abs(d['ray_fit_radius'] / (2.0 * d['w_beam']) - 1.0) < 1e-6
        assert d['r_freeze'] > d['ray_fit_radius']
        assert fe < 7e-3, fe
        assert ie < 5e-4, ie
    else:
        assert fe > 3e-2, fe


@pytest.mark.slow                 # ~290 s: the spline route at 1536^2, rs 1
def test_whole_aperture_fit_is_replaced_by_the_spline_at_the_default(
        gap, monkeypatch):
    """Without the beam disc and at the default on_poly_fit_residual='auto',
    the fit-residual guard reads the whole-aperture polynomial (0.0107 wave
    against 0.01), fires and takes the spline: measured field / intensity
    2.87e-3 / 1.97e-4 against the exact slab (polynomial 6.22e-2 /
    3.69e-3), encircled energy at 1 w 0.996342 vs exact 0.996357
    (polynomial 0.992487).  Same bounds as the beam-disc arm."""
    monkeypatch.setattr(LT, 'C6_BEAM_FIT_DISC', False)
    recs = []
    fe, ie, d = _plate_rs1(gap, recs)
    assert d.get('engaged'), 'the stationary-phase launch did not engage'
    pf = [x for x in F.all_guards(recs[0])
          if x['guard'] == 'traced:poly_fit_residual']
    assert any(x['fired'] and x['disposition'] == 'spline'
               and x['value']['opl_rms_waves'] > x['threshold']['opl_rms_waves']
               for x in pf), pf
    assert fe < 7e-3, fe
    assert ie < 5e-4, ie
