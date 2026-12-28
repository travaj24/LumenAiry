"""Every guard policy the beamlet, frozen-Gaussian and traced elements add or
change does what its message says: set to its refusing value it raises the
documented error class, and set to 'warn' it WARNS and RETURNS a finite field.
Each case triggers its guard on a small
fixture; the fixtures are chosen to fire the guard, not to be accurate.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy._passivity import PowerGainError, PowerLossError

LAM = 1e-6
K0 = 2 * np.pi / LAM


def _grid(n, dx):
    x = (np.arange(n) - n / 2) * dx
    return np.meshgrid(x, x)


def _beam(X, Y, w, t=0.0):
    return (np.exp(-(X ** 2 + Y ** 2) / w ** 2)
            * np.exp(1j * K0 * t * X)).astype(complex)


def _low_na():
    return la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7',
                           aperture=0.9e-3)


# --- GBD -----------------------------------------------------------------
def _gbd_pair(pol):
    X, Y = _grid(96, 10e-6)
    two = _beam(X, Y, 150e-6, 0.01) + _beam(X, Y, 150e-6, -0.01)
    return la.apply_real_lens_gbd(two, prescription=_low_na(), wavelength=LAM,
                                  dx=10e-6, output_plane_distance=5e-3,
                                  on_multi_congruence=pol)


# --- FGA -----------------------------------------------------------------
def _fga(w0, pol_width='warn', pol_power='warn'):
    # A narrow frame fires both the width and the power guards; the one a
    # case does not test is on 'warn' (its warning is listed as the case's
    # side warning and its reading bounded in READINGS), so it neither
    # refuses first nor hides.
    X, Y = _grid(128, 8e-6)
    return la.apply_real_lens_fga(_beam(X, Y, 150e-6), prescription=_low_na(),
                                  wavelength=LAM, dx=8e-6,
                                  output_plane_distance=5e-3, w0=w0,
                                  on_beamlet_width=pol_width,
                                  on_power_gain=pol_power)


def _fga_width(pol):
    # w0 20 um: Rayleigh range 0.2 of the 6.3 mm optical path (limit 0.5)
    return _fga(20e-6, pol_width=pol)


def _fga_loss(pol):
    # the same narrow frame loses ~22 % of the power (loss bar 1 %)
    return _fga(20e-6, pol_power=pol)


def _fga_gain(pol):
    # w0 15 um: ~7 % power gain
    return _fga(15e-6, pol_power=pol)


def _fga_clip(pol):
    # a W 150 um beam decentred 150 um toward the 0.9 mm stop; every other
    # guard on its default (power measured 0.9996)
    X, Y = _grid(128, 8e-6)
    E = np.exp(-((X - 150e-6) ** 2 + Y ** 2) / (150e-6) ** 2).astype(complex)
    return la.apply_real_lens_fga(E, prescription=_low_na(), wavelength=LAM,
                                  dx=8e-6, on_aperture_clip=pol)


def _fga_bend(pol):
    # a W 150 um beam 500 um off the axis of the low-NA singlet (3 mm stop)
    X, Y = _grid(512, 4e-6)
    E = np.exp(-((X - 500e-6) ** 2 + Y ** 2) / (150e-6) ** 2).astype(complex)
    p = la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7',
                        aperture=3e-3)
    return la.apply_real_lens_fga(E, prescription=p, wavelength=LAM,
                                  dx=4e-6, output_plane_distance=5e-3,
                                  on_ray_bending=pol)


_WIDTH, _POWER = 'beamlet width', 'the unscaled output carries'

CASES = [
    # id, call(policy), refusing value, error class, text of the warning,
    # side warnings (a guard the case does not test, set to 'warn')
    ('gbd-several-congruences', _gbd_pair, 'error', ValueError,
     'SEVERAL congruences', ()),
    ('fga-beamlet-width', _fga_width, 'error', ValueError, _WIDTH, (_POWER,)),
    ('fga-aperture-clip', _fga_clip, 'error', ValueError, 'cuts the beam', ()),
    ('fga-ray-bending', _fga_bend, 'error', ValueError, 'changes the direction', ()),
    ('fga-power-loss', _fga_loss, 'error', PowerLossError, _POWER, (_WIDTH,)),
    ('fga-power-gain', _fga_gain, 'error', PowerGainError, _POWER, (_WIDTH,)),
]

# The recorded readings of every FGA case under 'warn' (measured on this
# fixture; each at least a factor 2 from its bar): name -> (low, high).
READINGS = {
    'fga-beamlet-width': {'fga_rayleigh_ratio': (0.1, 0.25),      # 0.199; bar 0.5
                          'power_ratio_unscaled': (0.7, 0.9)},     # 0.785
    'fga-power-loss': {'fga_rayleigh_ratio': (0.1, 0.25),
                       'power_ratio_unscaled': (0.7, 0.9)},
    'fga-power-gain': {'fga_rayleigh_ratio': (0.08, 0.2),         # 0.112
                       'power_ratio_unscaled': (1.03, 1.12)},      # 1.067; bar 1.01
    'fga-aperture-clip': {'T': (1e-4, 1e-3),                       # 1.6e-4; bar 4.7e-5
                          'power_ratio_unscaled': (0.995, 1.005)},  # 0.9996
    'fga-ray-bending': {'fga_bend_D': (4e-4, 1.3e-3),              # 6.5e-4; bar 2.2e-4
                        'power_ratio_unscaled': (0.995, 1.005)},    # 0.9997
}


def _runtime_messages(rec):
    return [str(w.message) for w in rec if issubclass(w.category, RuntimeWarning)]


@pytest.mark.parametrize('case', CASES, ids=[c[0] for c in CASES])
def test_the_refusing_value_raises_the_documented_class(case):
    _, call, refuse, cls, _, side = case
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        with pytest.raises(cls) as ei:
            call(refuse)
    assert type(ei.value) is cls or issubclass(type(ei.value), cls)
    # every refusal names its 'warn' option, which the next test exercises
    assert "'warn'" in str(ei.value)
    # the only warnings on the way are the side guards' own
    msgs = _runtime_messages(rec)
    assert all(any(s in m for s in side) for m in msgs), [m[:120] for m in msgs]


@pytest.mark.parametrize('case', CASES, ids=[c[0] for c in CASES])
def test_warn_warns_and_returns_a_field(case):
    name, call, _, cls, text, side = case
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        out = call('warn')
    out = np.asarray(out[0] if isinstance(out, tuple) else out)
    assert np.all(np.isfinite(out)) and np.any(out != 0)
    msgs = _runtime_messages(rec)
    for t in (text,) + side:
        assert any(t in m for m in msgs), (t, [m[:120] for m in msgs])
    assert all(any(t in m for t in (text,) + side) for m in msgs), \
        [m[:120] for m in msgs]
    rec_ = (la.last_numerics_fingerprint() or {}).get('resolved', {})
    for key, (lo, hi) in READINGS.get(name, {}).items():
        v = (max(c['T'] for c in rec_['fga_clip_readings']) if key == 'T'
             else rec_[key])
        assert lo <= v <= hi, (key, v)


def test_the_gbd_warn_band_warns_by_default_and_returns():
    """Impurity in [0.10, 0.20) warns under the default policy: a flat TEM11
    mode reads 0.116 on 128 x 8 um (GBD is accurate on it)."""
    X, Y = _grid(128, 8e-6)
    w = 150e-6
    tem11 = (X / w) * (Y / w) * np.exp(-(X ** 2 + Y ** 2) / w ** 2)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        out = np.asarray(la.apply_real_lens_gbd(
            tem11.astype(complex), prescription=_low_na(), wavelength=LAM,
            dx=8e-6, output_plane_distance=5e-3))
    assert np.all(np.isfinite(out)) and np.any(out != 0)
    assert any(issubclass(m.category, RuntimeWarning)
               and "warning band" in str(m.message) for m in rec), \
        [str(m.message)[:120] for m in rec]


def test_the_traced_reference_fallback_warns_and_returns():
    """A stop within one roll-off of where a steep sphere's sag ends: the
    stop-free plane-wave reference option falls back to the released stopped
    one (the default), with a warning, and the element still returns its
    field."""
    p = dict(la.make_singlet(R1=0.3e-3, R2=-0.3e-3, d=0.4e-3, glass='N-BK7',
                             aperture=0.41e-3))
    p['aperture_diameter'] = 0.58e-3
    X, Y = _grid(64, 10e-6)
    with warnings.catch_warnings(record=True) as rec, \
            la.override(traced_plane_wave_reference='soft_stop_pad'):
        warnings.simplefilter('always')
        # ray_subsample=1: 58 coarse samples across the 0.58 mm stop (the
        # default 8 gives 7, under the traced element's own density bar)
        out = np.asarray(la.apply_real_lens_traced(
            _beam(X, Y, 100e-6), prescription=p, wavelength=LAM, dx=10e-6,
            ray_subsample=1))
    assert np.all(np.isfinite(out)) and np.any(out != 0)
    assert any(issubclass(m.category, RuntimeWarning)
               and 'falls back' in str(m.message) for m in rec), \
        [str(m.message)[:120] for m in rec]
