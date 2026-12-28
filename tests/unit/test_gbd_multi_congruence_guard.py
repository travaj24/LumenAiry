"""apply_real_lens_gbd on several crossing beams (refused by default).

The beamlet launch reads each beamlet's direction from the field's local
wavevector; where two beams overlap that is their MEAN direction, so the
decomposition depends on the field and the element is not linear.  Measured
on the released code (two Gaussian beams w 150 um at +-10 mrad, 96 x 10 um,
1 um, low-NA singlet R +-20 mm, read 5 mm past the lens, against the
thin-element screen plus the exact angular spectrum, which is wave-exact
there): the default call is 0.098 relative L2 off, one call per beam summed
0.0031.  A launch with several directions per position is not implemented,
so the default now REFUSES such an input (``on_multi_congruence='error'``),
read with the library's shipped detectors C / D; one beam per call is
unchanged.  ``apply_real_lens_auto`` routes what C / D catch ON ITS INPUT
to its fga member; gbd judges the field after its entrance aperture (and may
clear a separated-lobes hit, see below), so the two verdicts are not the
same reading and a field auto sends to gbd can still be refused there.

A hit from detector D alone (separated lobes whose mean directions differ)
is cleared only when the lobes share ONE wavefront: the direction jump
between them must be the curvature measured inside them (one diverging beam
whose power sits in lobes).  Two beams 150 um apart at +-10 mrad line up as if
from one sphere of radius 7.5 mm, but each is flat inside: refused, on both
samplings below (the released code returned GBD 0.070 relative L2 from the
wave-exact answer on 128 x 8 um, one call per beam summed 0.0020).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la

LAM = 1e-6
K0 = 2 * np.pi / LAM


def _grid(n, dx):
    x = (np.arange(n) - n / 2) * dx
    return np.meshgrid(x, x)


def _beam(X, Y, w, t, a=1.0):
    return (a * np.exp(-(X ** 2 + Y ** 2) / w ** 2)
            * np.exp(1j * K0 * t * X)).astype(complex)


def _lens():
    return la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7',
                           aperture=0.9e-3)


def _crossing_pair():
    X, Y = _grid(96, 10e-6)
    return _beam(X, Y, 150e-6, 0.01) + _beam(X, Y, 150e-6, -0.01), 10e-6


def test_default_refuses_a_crossing_beam_pair_and_names_the_alternatives():
    two, dx = _crossing_pair()
    with pytest.raises(ValueError) as ei:
        la.apply_real_lens_gbd(two, prescription=_lens(), wavelength=LAM,
                               dx=dx, output_plane_distance=5e-3)
    msg = str(ei.value)
    assert 'SEVERAL congruences' in msg
    assert 'once per beam' in msg
    assert 'angular_spectrum_propagate' in msg
    assert "on_multi_congruence='warn'" in msg


def test_explicit_true_launch_is_judged_too():
    two, dx = _crossing_pair()
    with pytest.raises(ValueError, match='SEVERAL congruences'):
        la.apply_real_lens_gbd(two, prescription=_lens(), wavelength=LAM,
                               dx=dx, output_plane_distance=5e-3,
                               direction_sampling=True)


def test_policy_vocabulary_is_validated():
    two, dx = _crossing_pair()
    with pytest.raises(ValueError, match='on_multi_congruence'):
        la.apply_real_lens_gbd(two, prescription=_lens(), wavelength=LAM,
                               dx=dx, on_multi_congruence='bogus')


def _small_single():
    X, Y = _grid(48, 10e-6)
    return _beam(X, Y, 100e-6, 0.01), 10e-6


def test_a_single_tilted_beam_is_not_refused_and_its_answer_is_unchanged():
    E, dx = _small_single()
    kw = dict(prescription=_lens(), wavelength=LAM, dx=dx,
              output_plane_distance=5e-3)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        a = np.asarray(la.apply_real_lens_gbd(E, **kw))
    b = np.asarray(la.apply_real_lens_gbd(E, on_multi_congruence='ignore',
                                          **kw))
    assert np.array_equal(a, b)          # the guard only reads the field


def test_warn_runs_and_returns_the_unguarded_answer():
    X, Y = _grid(48, 10e-6)
    two = _beam(X, Y, 100e-6, 0.03) + _beam(X, Y, 100e-6, -0.03)
    kw = dict(prescription=_lens(), wavelength=LAM, dx=10e-6,
              output_plane_distance=5e-3)
    with pytest.raises(ValueError, match='SEVERAL congruences'):
        la.apply_real_lens_gbd(two, **kw)
    with pytest.warns(RuntimeWarning, match='SEVERAL congruences'):
        w = np.asarray(la.apply_real_lens_gbd(
            two, on_multi_congruence='warn', **kw))
    i = np.asarray(la.apply_real_lens_gbd(two, on_multi_congruence='ignore',
                                          **kw))
    assert np.array_equal(w, i)


def test_axial_launch_is_not_measured():
    """direction_sampling=False reads no direction from the field (linear);
    the guard does not run."""
    X, Y = _grid(48, 10e-6)
    two = _beam(X, Y, 100e-6, 0.03) + _beam(X, Y, 100e-6, -0.03)
    out = la.apply_real_lens_gbd(two, prescription=_lens(), wavelength=LAM,
                                 dx=10e-6, output_plane_distance=5e-3,
                                 direction_sampling=False)
    assert np.all(np.isfinite(np.asarray(out)))


def test_auto_router_sends_what_the_detectors_catch_to_fga():
    from lumenairy.elements._congruence import (
        is_multi_congruence,
        spectral_impurity,
    )
    from lumenairy.propagators.fga import _auto_route
    two, dx = _crossing_pair()
    imp, info = spectral_impurity(two, dx, dx, LAM)
    assert is_multi_congruence(imp, info)[0]
    assert _auto_route(two, _lens(), LAM, dx, dx, 5e-3, 3.0, None,
                       0.06) == 'fga'


def _offset_pair(n, dx):
    """Two Gaussian beams w 150 um whose centres are 150 um apart, each tilted
    10 mrad away from the other."""
    X, Y = _grid(n, dx)
    w = 150e-6
    return ((np.exp(-((X + 75e-6) ** 2 + Y ** 2) / w ** 2)
             * np.exp(-1j * K0 * 0.01 * X))
            + (np.exp(-((X - 75e-6) ** 2 + Y ** 2) / w ** 2)
               * np.exp(1j * K0 * 0.01 * X))).astype(complex)


def _guard_record(fp):
    g = [q for q in (fp or {}).get('guards', [])
         if q.get('guard') == 'gbd:multi_congruence']
    assert g, 'the guard left no record'
    return g[-1].get('detail') or {}


@pytest.mark.parametrize('n, dx', [(128, 8e-6), (256, 4e-6)])
def test_offset_pair_lined_up_like_one_sphere_is_refused(n, dx):
    """Detector D sees the two lobes; their direction jump (15 mrad) is NOT
    the curvature inside them, so the hit stands (3.7 diffraction angles
    against a tolerance of 1), and the record says so."""
    E = _offset_pair(n, dx)
    with pytest.raises(ValueError, match='do not share one wavefront') as ei:
        la.apply_real_lens_gbd(E, prescription=_lens(), wavelength=LAM,
                               dx=dx, output_plane_distance=5e-3)
    fp = (getattr(ei.value, 'numerics_fingerprint', None)
          or la.last_numerics_fingerprint())
    d = _guard_record(fp)
    assert d['first_reading'] == 'D'
    assert d['cleared'] is None
    assert d['one_wavefront']['worst_residual_diffraction_angles'] > 3.0


@pytest.mark.parametrize('mode', ['TEM10 R+10mm', 'TEM20 R+5mm'])
def test_one_diverging_beam_in_lobes_passes_and_the_record_says_why(mode):
    """One Hermite-Gauss beam diverging from a point: detector D's lobes
    point in different directions, by exactly the curvature inside them
    (residual <= 0.04 diffraction angles measured): cleared, recorded."""
    n, dx = 64, 10e-6
    X, Y = _grid(n, dx)
    w = 150e-6
    R2 = X ** 2 + Y ** 2
    if mode.startswith('TEM10'):
        E = X / w * np.exp(-R2 / w ** 2) * np.exp(1j * K0 * R2 / (2 * 0.01))
    else:
        E = ((4 * (X / w) ** 2 - 2) * np.exp(-R2 / w ** 2)
             * np.exp(1j * K0 * R2 / (2 * 0.005)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        out = la.apply_real_lens_gbd(E.astype(complex), prescription=_lens(),
                                     wavelength=LAM, dx=dx,
                                     output_plane_distance=5e-3)
    assert np.all(np.isfinite(np.asarray(out)))
    d = _guard_record(la.last_numerics_fingerprint())
    assert d['first_reading'] == 'D'
    assert 'share one wavefront' in d['cleared']
    assert d['one_wavefront']['worst_residual_diffraction_angles'] < 0.1


def test_a_weak_second_beam_warns_in_the_band_below_the_refusal():
    """The impurity of two resolved beams is the weaker beam's power share,
    so 10-20 % cannot be told from an aberrated single beam: warned, not
    refused (1:4 power at +-40 mrad on 64 x 10 um reads 0.197; GBD was
    measured 0.604 off on it)."""
    from lumenairy.propagators.gbd import _check_one_congruence
    X, Y = _grid(64, 10e-6)
    E = _beam(X, Y, 150e-6, 0.04) + _beam(X, Y, 150e-6, -0.04, a=0.5)
    with pytest.warns(RuntimeWarning, match='warning band') as rec:
        imp = _check_one_congruence(E, 10e-6, 10e-6, LAM, 'error', 'probe')
    assert 0.10 <= imp < 0.20
    assert '0.604' in str(rec[0].message)


def test_one_clean_beam_is_silent():
    from lumenairy.propagators.gbd import _check_one_congruence
    X, Y = _grid(64, 10e-6)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        imp = _check_one_congruence(_beam(X, Y, 150e-6, 0.01), 10e-6, 10e-6,
                                    LAM, 'error', 'probe')
    assert imp < 0.10


@pytest.mark.parametrize('n, dx, t', [(128, 8e-6, 0.01), (256, 4e-6, 0.02)])
def test_equal_crossing_pair_under_a_common_curvature_is_refused(n, dx, t):
    """The case the shared-wavefront test cannot see: two equal beams
    crossing at +-t under a common R +8 mm curvature read as lobes of ONE
    wavefront (residual 0.01-0.02 diffraction angles).  Only the impurity
    reading (0.37-0.50) refuses them; pinned so a later change to either
    detector cannot open the hole silently."""
    X, Y = _grid(n, dx)
    sph = np.exp(1j * K0 * (X ** 2 + Y ** 2) / (2 * 0.008))
    E = ((_beam(X, Y, 150e-6, t) + _beam(X, Y, 150e-6, -t)) * sph).astype(
        complex)
    with pytest.raises(ValueError, match='SEVERAL congruences') as ei:
        la.apply_real_lens_gbd(E, prescription=_lens(), wavelength=LAM,
                               dx=dx, output_plane_distance=5e-3)
    fp = (getattr(ei.value, 'numerics_fingerprint', None)
          or la.last_numerics_fingerprint())
    d = _guard_record(fp)
    assert d['first_reading'] == 'C'
