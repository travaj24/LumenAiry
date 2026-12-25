"""Follow-ups on the carrier module's fit, mean direction, landing frame and
numerics record.

* The curvature fit (carrier_referenced_fit_radius) accepted fits far off
  their truth with no sign (a Gaussian on a 3 % pedestal read R 86 % off at
  2.5 um pitch, 680 % at 3.5 um).  It now refits the bright core and warns
  (on_fit_consistency) when the two disagree by more than 2e-2 and the fit
  carries weight on steps near the grid's limit; good fits of several
  families, and well-sampled non-parabolic wavefronts, stay silent.
* The envelope's mean direction (the readouts' beam-landing prediction and
  centre check) was a pair-weighted mean of wrapped phase steps: on two beams
  at +-0.05 rad with a 1e-3 power imbalance it read 1.08e-2 rad for a true
  2.5e-5.  It is now the centroid of the angular power spectrum, exact on
  single tilts, interfering and separated pairs.
* The landing frame declined a beam pointed off its carrier ("focal field
  outside the window") and kept the real-space conversion, 8.1e-2 off at
  5 mrad (NA 0.1, 2 Rayleigh ranges before the focus); the expected focal
  centroid now includes the beam's own direction, and the leg converts
  (1.2e-3).  A leg kept on the real-space conversion inside the focal region
  is announced without an error figure (the estimate quoted there read
  2.6e-4 on a leg 1.4e-2 off).
* Record: nested excluded() blocks took their FFT calls out twice; a leg
  already on the paraxial kernel that declines left the conversion's FFT
  calls in its record.
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy import _fingerprint as F
from lumenairy.propagators import carrier as C

from . import test_chain_y_pitch as Y
from . import test_landing_frame as TL

LAM = 1.31e-6
K = 2 * np.pi / LAM


def _family(name, dx):
    n = int(round(1.2e-3 / dx))
    n += n % 2
    x = (np.arange(n) - n / 2) * dx
    X, Y_ = np.meshgrid(x, x)
    r2 = X * X + Y_ * Y_
    car = np.exp(1j * K * r2 / (2 * -2e-3))
    if name == 'gauss':
        return np.exp(-r2 / 120e-6 ** 2) * car
    if name == 'supergauss':
        return np.exp(-(r2 / 120e-6 ** 2) ** 2) * car
    if name == 'disc':
        return (r2 <= 300e-6 ** 2) * car
    if name == 'twolobe':
        a, w = 200e-6, 60e-6
        return (np.exp(-((X - a) ** 2 + Y_ ** 2) / w ** 2)
                + np.exp(-((X + a) ** 2 + Y_ ** 2) / w ** 2)) * car
    if name == 'noise1e-3':
        rng = np.random.default_rng(1)
        E = np.exp(-r2 / 120e-6 ** 2) * car
        return E + 1e-3 * (rng.standard_normal(E.shape)
                           + 1j * rng.standard_normal(E.shape))
    if name == 'pedestal3%':
        return (np.exp(-r2 / 100e-6 ** 2) + 0.03) * car
    if name == 'sph2':
        w = 120e-6
        return np.exp(-r2 / w ** 2) * car * np.exp(
            1j * 2 * np.pi * 2.0 * (r2 / w ** 2) ** 2 / 4.0)
    raise KeyError(name)


@pytest.mark.parametrize('name', ['gauss', 'supergauss', 'disc', 'twolobe',
                                  'noise1e-3'])
@pytest.mark.parametrize('dx', [0.5e-6, 1.5e-6, 2.5e-6])
def test_good_fits_stay_silent(name, dx):
    """Fit error at most 1.6e-3 (noise) on these; the consistency reading
    at most 1.6e-3: no warning."""
    E = _family(name, dx)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        R = la.carrier_referenced_fit_radius(E, LAM, dx)
    assert not [w for w in wl if 'on_fit_consistency' in str(w.message)]
    assert abs(R / -2e-3 - 1) < 2e-3


@pytest.mark.parametrize('dx', [2.5e-6, 3.5e-6])
def test_a_pedestal_fit_is_flagged(dx):
    """3 % pedestal: the whole-field fit is 86 % / 680 % off (wrapped steps
    in the dim pedestal pull it); the core refit is right, the reading is
    the error itself.  'warn' (default) returns the number and says so;
    'error' refuses.  Released: returned silently."""
    E = _family('pedestal3%', dx)
    with pytest.warns(RuntimeWarning, match='on_fit_consistency') as wl:
        R = la.carrier_referenced_fit_radius(E, LAM, dx)
    assert abs(R / -2e-3 - 1) > 0.5
    assert 'bright core' in str(wl[0].message)
    with pytest.raises(ValueError, match='on_fit_consistency'):
        la.carrier_referenced_fit_radius(E, LAM, dx,
                                         on_fit_consistency='error')
    with warnings.catch_warnings(record=True) as wl2:
        warnings.simplefilter('always')
        la.carrier_referenced_fit_radius(E, LAM, dx,
                                         on_fit_consistency='ignore')
    assert not [w for w in wl2 if 'on_fit_consistency' in str(w.message)]


def test_a_well_sampled_non_parabolic_wavefront_is_not_flagged():
    """Two waves of spherical aberration: no single best parabola, and the
    core and whole-field fits differ by 6.6e-2; but nothing in the field is
    near the grid's step limit, so the check (which needs that cause) stays
    silent -- as on an exact sphere at NA 0.1."""
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        la.carrier_referenced_fit_radius(_family('sph2', 1.5e-6), LAM,
                                         1.5e-6)
    assert not [w for w in wl if 'on_fit_consistency' in str(w.message)]


@pytest.mark.parametrize('imb', [1e-3, 0.1])
def test_the_mean_direction_of_a_beam_pair_is_its_power_mean(imb):
    """+-0.05 rad pair (0.63 rad per pixel), power imbalance imb: true mean
    0.05 imb / (2 - imb) (neglecting the beams' overlap), read by the
    spectral centroid within 2e-4 (released 432x / 4.8x off; the circular
    mean of an earlier form 1.16x)."""
    lam, n, dx = 1e-6, 512, 2e-6
    k = 2 * np.pi / lam
    x = (np.arange(n) - n / 2) * dx
    X, Y_ = np.meshgrid(x, x)
    a2 = 1 - imb
    g = np.exp(-(X ** 2 + Y_ ** 2) / 150e-6 ** 2)
    E = g * (np.exp(1j * k * 0.05 * X) + np.sqrt(a2) * np.exp(-1j * k * 0.05 * X))
    true = 0.05 * (1 - a2) / (1 + a2)
    tx, ty = C._envelope_mean_direction(E, dx, lam, dy=dx)
    assert abs(tx / true - 1) < 5e-4 and abs(ty) < 1e-10


@pytest.mark.parametrize('h', [0.5, 0.9, 1.4, 2.0, 2.8])
def test_the_mean_direction_reads_a_single_tilt_exactly(h):
    """A single tilt of h rad per pixel: exact to 1e-9 (the momentum form
    read sin(h)/h)."""
    lam, n, dx = 1e-6, 256, 2e-6
    k = 2 * np.pi / lam
    x = (np.arange(n) - n / 2) * dx
    X, Y_ = np.meshgrid(x, x)
    t = h / (k * dx)
    E = np.exp(-(X ** 2 + Y_ ** 2) / 60e-6 ** 2) * np.exp(1j * k * t * X)
    assert abs(C._envelope_mean_direction(E, dx, lam, dy=dx)[0] / t - 1) < 1e-9


def test_the_mean_direction_of_a_separated_pair_is_its_power_mean():
    """Two lobes 300 um apart pointed +-0.05 rad, powers 1.3 : 1: they do
    not interfere; the circular mean of an earlier form read their mean
    1.15x.  Exact again."""
    lam, n, dx = 1e-6, 256, 2e-6
    k = 2 * np.pi / lam
    x = (np.arange(n) - n / 2) * dx
    X, Y_ = np.meshgrid(x, x)
    E = (np.exp(-((X - 150e-6) ** 2 + Y_ ** 2) / 30e-6 ** 2)
         * np.exp(1j * k * 0.05 * X) * np.sqrt(1.3)
         + np.exp(-((X + 150e-6) ** 2 + Y_ ** 2) / 30e-6 ** 2)
         * np.exp(-1j * k * 0.05 * X))
    true = 0.05 * 0.3 / 2.3
    assert abs(C._envelope_mean_direction(E, dx, lam, dy=dx)[0] / true
               - 1) < 1e-6


def test_a_zero_phase_pedestal_is_flagged():
    """A Gaussian on a ZERO-PHASE 3 % amplitude pedestal, 2 um pitch: the
    whole-field fit is 209 % off and the core fit right; the relative
    difference (0.67) is above _FIT_CONSISTENCY_LARGE, so it counts with no
    steep step at all (the steep-step gate suppressed it: no warning)."""
    lam, n, dx = 1.31e-6, 512, 2e-6
    k = 2 * np.pi / lam
    x = (np.arange(n) - n / 2) * dx
    X, Y_ = np.meshgrid(x, x)
    r2 = X ** 2 + Y_ ** 2
    E = np.exp(-r2 / 100e-6 ** 2) * np.exp(1j * k * r2 / (2 * -2e-3)) + 0.03
    with pytest.warns(RuntimeWarning, match='on_fit_consistency'):
        R = la.carrier_referenced_fit_radius(E, lam, dx)
    assert abs(R / -2e-3 - 1) > 1.0


def _pointed(theta):
    E0, G, dx, R_in, R_ex, zR = TL._clean(0.1)
    n = E0.shape[-1]
    x = (np.arange(n) - n // 2) * dx
    return (E0 * np.exp(1j * K * theta * x)[None, :], G, dx,
            dict(r_in=R_in, final_distance=abs(R_ex) - 2 * zR,
                 **TL._GUARDS_IGNORE))


@pytest.mark.parametrize('theta, bar', [(0.005, 3e-3), (0.01, 1e-2)])
def test_a_pointed_beam_takes_the_exact_transfer_conversion(monkeypatch,
                                                            theta, bar):
    """NA 0.1, 2 zR before the focus, envelope pointed theta off its carrier:
    converted, 1.2e-3 / 4.3e-3 against the exact reference on the leg's own
    lattice (declined before: 8.1e-2 / 0.49).  Measured with the final-leg
    guards off: the DEFAULT call refuses this leg, through one of them."""
    E0, G, dx, kw = _pointed(theta)
    dflt = {k: v for k, v in kw.items() if k not in TL._GUARDS_IGNORE}
    with pytest.raises((RuntimeError, ValueError),
                       match='on_final_leg_focus|on_gap_spread|on_gap_q_eff'):
        TL._run(E0, G, dx, **dflt)
    spy = TL._LegSpy(monkeypatch)
    res, recs = TL._run(E0, G, dx, **kw)
    assert recs[-1]['landing_frame'] == 'applied: exact transfer', recs[-1]
    env, R, z, dxl = spy.legs[-1]
    F_ = np.asarray(res.field)
    ref, sc = Y._exact_xy(env, float(R), z, dxl, F_.shape[-1],
                          float(res.dx), float(res.dy))
    assert sc < 1e-6
    assert TL._compare(F_, ref)[0] < bar


def test_a_leg_kept_on_the_real_space_conversion_near_focus_is_announced():
    """The Sziklas leg 0.3 zR before a NA 0.01 focus (run with its guards
    off) keeps the real-space conversion; the estimate read 2.6e-4 and the
    leg was 1.4e-2 off, silently.  Inside the focal region it is announced,
    without an error figure."""
    E0, G, R_ex, zR = Y._decentred(0.0)
    with pytest.warns(RuntimeWarning, match='error is not estimated'):
        Y._run(E0, G, Y._DX, r_in=Y._R_IN, final_distance=R_ex - 0.3 * zR,
               transport='sziklas', on_final_leg_focus='ignore',
               on_comoving_window='warn')


def _with_record():
    rec = F._Record('test')
    old = getattr(F._TLS, 'stack', None)
    F._TLS.stack = [rec]
    return rec, old


def test_nested_excluded_blocks_take_their_ffts_out_once():
    from lumenairy.propagators.fft_infra import _fft2
    a = np.ones((16, 16), complex)
    rec, old = _with_record()
    try:
        _fft2(a)
        with F.excluded():
            _fft2(a)
            with F.excluded():
                _fft2(a)
        n = sum(int(v) for v in rec.as_dict()['fft'].values())
    finally:
        F._TLS.stack = old
    assert n == 1, n


def test_a_declining_paraxial_kernel_leg_records_no_conversion_fft():
    """A leg already on the paraxial kernel whose output is not resolved for
    the conversion: the readings that decide it are not in the record."""
    rng = np.random.default_rng(0)
    env = (rng.standard_normal((64, 64))
           + 1j * rng.standard_normal((64, 64)))
    rec_leg = {'landing_frame': C._LANDING_FRAME_PENDING,
               'landing_frame_tilt_L': 0.0, 'landing_frame_tilt_M': 0.0}

    def run(kern):
        return C.CarrierReferencedField(env, -1e-3, 1e-6), 'fresnel', {}
    rec, old = _with_record()
    try:
        out = C._landing_frame_leg(run, rec_leg, 'auto', LAM)
        n = sum(int(v) for v in rec.as_dict()['fft'].values())
    finally:
        F._TLS.stack = old
    assert out[4]['landing_frame'] == 'not applied: output not resolved'
    assert n == 0, n
