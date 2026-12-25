"""Multi-congruence refusal: detector C, every group, and the C6 launch (D3).

Refactor stage 1, package 1b (census H10, decision D3).

WHY THE GATE NEVER FIRED.  The chain's two detectors read the field through
its local PHASE GRADIENT: A (residual angular spread, threshold 0.02 rad) and
B (local-wavevector dispersion, threshold 0.06).  Two comparable beams crossing
at a small angle are a real fringe times ONE mean carrier, so every phase
increment reports the mean direction.  Measured on the 64-emitter fan
(+-2.85 mrad about the carrier, the design-larch launch at the grating):
A = 0.0000-0.0027 rad, B = 0.0013-0.0026 -- 7-50x below their thresholds --
while the chain lost 14 % of the frame power.  Detector C
(``elements/_congruence.spectral_impurity``) resolves the DIRECTIONS in local
Hann-windowed tiles and reads 0.89-0.94 on the same fan, 0.50 on two equal
beams, <= 0.06 on every single-congruence fixture.

On main every refusal test here fails (the chain runs to completion with, at
most, a warning; the element has no ``on_multi_congruence``).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.elements._congruence import (SPECTRAL_IMPURITY_THRESH,
                                            spectral_impurity)

LAM = 1.31e-6
K = 2 * np.pi / LAM


def _grid(n, dx):
    x = (np.arange(n) - n / 2) * dx
    return np.meshgrid(x, x)


def _gauss(n, dx, w, tilt=(0.0, 0.0), c=(0.0, 0.0), phase=0.0, R=None):
    X, Y = _grid(n, dx)
    E = np.exp(-((X - c[0]) ** 2 + (Y - c[1]) ** 2) / w ** 2) * np.exp(
        1j * (K * (tilt[0] * X + tilt[1] * Y) + phase))
    if R is not None:
        E = E * np.exp(1j * K * np.sign(R)
                       * (np.sqrt(X ** 2 + Y ** 2 + R ** 2) - abs(R)))
    return E.astype(complex)


def _asm(E, dx, z):
    n = E.shape[0]
    f = np.fft.fftfreq(n, dx)
    FX, FY = np.meshgrid(f, f)
    kz = np.sqrt(np.maximum(0, (1 / LAM) ** 2 - FX ** 2 - FY ** 2))
    return np.fft.ifft2(np.fft.fft2(E) * np.exp(2j * np.pi * kz * z))


def _fan(n, dx, w, half_angle, m=8, random_phase=False):
    rng = np.random.default_rng(7)
    th = np.linspace(-half_angle, half_angle, m)
    E = 0
    for tx in th:
        for ty in th:
            E = E + _gauss(n, dx, w, (tx, ty),
                           phase=rng.uniform(0, 2 * np.pi) if random_phase
                           else 0.0)
    return E


# ---------------------------------------------------------------------------
# detector C on its own
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('n,dx', [(512, 20e-6), (1024, 10e-6)])
def test_detector_c_separates_single_from_multi_at_every_pitch(n, dx):
    w = 3e-3
    X, Y = _grid(n, dx)
    R2 = (X ** 2 + Y ** 2) / w ** 2
    g = _gauss(n, dx, w)
    zr = np.pi * w ** 2 / LAM
    singles = {
        'gauss': g,
        'r4 30 rad': g * np.exp(1j * 30 * R2 ** 2 / 16),
        'coma 30 rad': g * np.exp(1j * 30 * (R2 * X / w) / 8),
        'tilted 2.85 mrad': _gauss(n, dx, w, (2.85e-3, 0)),
        'clip 0.7w + ASM 0.02 zR': _asm(g * (np.sqrt(R2) < 0.7), dx,
                                        0.02 * zr),
        'hard top hat': (np.sqrt(R2) < 1.0).astype(complex),
        'residual defocus R=0.5 m': g * np.exp(1j * K * (X ** 2 + Y ** 2)
                                               / (2 * 0.5)),
    }
    for name, E in singles.items():
        s, _ = spectral_impurity(E, dx, wavelength=LAM)
        assert s < SPECTRAL_IMPURITY_THRESH / 3, (name, s)
    multis = {
        'two beams +-1 mrad': (_gauss(n, dx, w, (1e-3, 0))
                               + _gauss(n, dx, w, (-1e-3, 0))),
        'two beams +-2.85 mrad': (_gauss(n, dx, w, (2.85e-3, 0))
                                  + _gauss(n, dx, w, (-2.85e-3, 0))),
        'two beams +-23 mrad': (_gauss(n, dx, w, (23e-3, 0))
                                + _gauss(n, dx, w, (-23e-3, 0))),
    }
    for name, E in multis.items():
        s, _ = spectral_impurity(E, dx, wavelength=LAM)
        assert s > 2 * SPECTRAL_IMPURITY_THRESH, (name, s)
    for rp in (False, True):
        s, _ = spectral_impurity(_fan(n, dx, w, 2.85e-3, random_phase=rp),
                                 dx, wavelength=LAM)
        assert s > 0.8, (rp, s)


def test_detector_d_sees_separated_beams_and_not_same_direction_lobes():
    """Detector D: spatially DISJOINT beams with different directions (the
    design-larch two-corner-emitter field at the DOE was two components of 0.46
    of the power each, read 0.08 by detector C) -- while a Hermite-Gauss
    mode's two lobes and separated PARALLEL emitters (one direction) pass."""
    from lumenairy.elements._congruence import is_multi_congruence
    n, dx = 1024, 10e-6
    X, Y = _grid(n, dx)
    cases = {
        'separated, +-2.85 mrad': (
            _gauss(n, dx, 0.6e-3, (2.85e-3, 0), c=(-2e-3, 0))
            + _gauss(n, dx, 0.6e-3, (-2.85e-3, 0), c=(2e-3, 0)), True),
        'HG01 (two lobes, one direction)': (
            _gauss(n, dx, 1.5e-3) * X, False),
        '3x3 parallel separated emitters': (
            sum(_gauss(n, dx, 0.5e-3, c=(cx, cy))
                for cx in (-2e-3, 0, 2e-3) for cy in (-2e-3, 0, 2e-3)), False),
        'donut LG01': (_gauss(n, dx, 1.5e-3) * (X + 1j * Y), False),
    }
    for name, (E, want) in cases.items():
        s, info = spectral_impurity(E, dx, wavelength=LAM)
        hit, why = is_multi_congruence(s, info)
        assert hit is want, (name, s, info.get('separated'), why)
    s, info = spectral_impurity(cases['separated, +-2.85 mrad'][0], dx,
                                wavelength=LAM)
    assert s < SPECTRAL_IMPURITY_THRESH          # C alone is blind here
    assert info['separated']['spread_rad'] == pytest.approx(5.7e-3, rel=0.02)


def test_detector_c_is_pitch_independent():
    w = 3e-3
    a = spectral_impurity(_gauss(512, 20e-6, w, (2.85e-3, 0))
                          + _gauss(512, 20e-6, w, (-2.85e-3, 0)), 20e-6)[0]
    b = spectral_impurity(_gauss(1024, 10e-6, w, (2.85e-3, 0))
                          + _gauss(1024, 10e-6, w, (-2.85e-3, 0)), 10e-6)[0]
    assert abs(a - b) < 0.01


def test_why_the_shipped_detectors_missed_the_64_emitter_fan():
    """Pins the diagnosis: A and B are far below threshold on the fan."""
    from lumenairy.propagators.carrier import _chain_entry_congruence_stats
    E = _fan(1024, 10e-6, 3e-3, 2.85e-3)
    resid, mv, _raw, _canon = _chain_entry_congruence_stats(E, 10e-6, LAM)
    assert resid < 0.02 / 5 and mv < 0.06 / 5
    assert spectral_impurity(E, 10e-6)[0] > 0.8


# ---------------------------------------------------------------------------
# the chain refuses by default, at entry and at every group
# ---------------------------------------------------------------------------
@pytest.fixture(scope='module')
def singlet():
    return la.make_singlet(R1=200e-3, R2=-200e-3, d=4e-3, glass='N-BK7',
                           aperture=6e-3)


@pytest.mark.parametrize('kind', ['two', 'fan64'])
def test_chain_refuses_multi_congruence_by_default(kind, singlet):
    n, dx, w = 512, 12e-6, 1.5e-3
    if kind == 'two':
        E = _gauss(n, dx, w, (2.85e-3, 0)) + _gauss(n, dx, w, (-2.85e-3, 0))
    else:
        E = _fan(n, dx, w, 2.85e-3, random_phase=True)
    with pytest.raises(RuntimeError, match='MULTI-CONGRUENCE ROUTE') as ei:
        la.propagate_traced_carrier_chain(E, [singlet], LAM, dx,
                                          ray_subsample=2)
    g = [x for x in ei.value.numerics_fingerprint['guards']
         if x['guard'] == 'on_multi_congruence:measurement']
    assert g and g[0]['value']['spectral_impurity'] > SPECTRAL_IMPURITY_THRESH
    assert g[0]['value']['resid_rad'] < 0.02          # A blind
    assert g[0]['value']['mv_score'] < 0.06           # B blind


def test_single_beam_chain_runs_and_is_measured_at_every_group(singlet):
    n, dx, w = 256, 16e-6, 1.0e-3
    E = _gauss(n, dx, w, (1.0e-3, 0.5e-3))      # one TILTED congruence
    two = [singlet, {'prescription': singlet, 'gap_before': 20e-3}]
    # on_comoving_window='warn' (2026-12-16): the gap before groups[1] wraps
    # (window reading 0.013, a fraction 1.4e-5 of the power beyond the
    # transfer-function window) and the default chain refuses it (asserted
    # below); the subject is the detector's record at every group, so the
    # chain runs under 'warn', the warning and its reading (under twice
    # today's) asserted
    kw = dict(ray_subsample=2, n_workers=1,
              r_in=la.TiltedCarrier(np.inf, 1.0e-3, 0.5e-3))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        res = la.propagate_traced_carrier_chain(
            E, two, LAM, dx, on_comoving_window='warn', **kw)
    reads = [float(str(w.message).split('field error ')[1].split(' ')[0])
             for w in rec if 'on_comoving_window' in str(w.message)
             and 'field error ' in str(w.message)]
    assert reads and 1e-3 < max(reads) < 0.026, reads
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(RuntimeError, match='on_comoving_window'):
            la.propagate_traced_carrier_chain(E, two, LAM, dx, **kw)
    meas = [x for x in la.numerics_fingerprint(res)['guards']
            if x['guard'] == 'on_multi_congruence:measurement']
    # chain entry + one per lens group, none fired
    assert len(meas) == 3
    assert not any(m['fired'] for m in meas)
    assert all(m['value']['spectral_impurity'] < SPECTRAL_IMPURITY_THRESH / 3
               for m in meas)
    wh = [m['detail']['where'] for m in meas]
    assert any('groups[1]' in s for s in wh)


# ---------------------------------------------------------------------------
# D3: the stationary-phase launch refuses a multi-congruence residual, and the
# refusal is right on the PROFILE, not only on power
# ---------------------------------------------------------------------------
def test_stationary_phase_launch_refuses_and_its_absence_is_more_accurate():
    n, dx, w, x0, th, rc = 512, 12e-6, 1.5e-3, 0.6e-3, 2.85e-3, -1.0
    presc = la.make_singlet(R1=200e-3, R2=-200e-3, d=4e-3, glass='N-BK7',
                            aperture=5.5e-3)
    E1 = _gauss(n, dx, w, (th, 0), c=(-x0, 0), R=rc)
    E2 = _gauss(n, dx, w, (-th, 0), c=(x0, 0), R=rc)
    base = dict(prescription=presc, wavelength=LAM, dx=dx, ray_subsample=1,
                n_workers=1, amplitude_model='ray_density',
                preserve_input_phase='remap', remap_sampling='full',
                fit_radius_beam_factor=2.0, on_noncollimated='ignore')

    def T(E, car, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return np.asarray(la.apply_real_lens_traced(E, carrier=car,
                                                        **base, **kw))

    shared = la.TiltedCarrier(rc, 0.0, 0.0)
    # each beam on ITS OWN carrier is the reference (one congruence each)
    ref = T(E1, la.TiltedCarrier(rc, th, 0.0)) + T(E2, la.TiltedCarrier(
        rc, -th, 0.0))
    with pytest.raises(ValueError, match='stationary-phase launch'):
        T(E1 + E2, shared)
    on = T(E1 + E2, shared, on_multi_congruence='ignore')    # legacy: C6 on
    off = T(E1 + E2, shared, on_multi_congruence='warn')     # D3: C6 off
    off2 = T(E1 + E2, shared, stationary_phase_launch=False,
             on_multi_congruence='ignore')
    assert np.array_equal(off, off2)              # 'warn' == launch off

    def rel_I(A):
        Ia, Ir = np.abs(A) ** 2, np.abs(ref) ** 2
        return np.linalg.norm(Ia - Ir) / np.linalg.norm(Ir)
    # measured: C6 on 3.8e-2, C6 off 6.9e-3 relative L2 of the intensity
    assert rel_I(off) < 0.015
    assert rel_I(on) > 3 * rel_I(off)
    # and a SINGLE beam still gets the launch (it is not refused)
    with la.recording_numerics() as recs:
        T(E1, la.TiltedCarrier(rc, 0.0, 0.0))
    r = recs[0]['resolved']
    assert r['stationary_phase_launch_effective'] is True


# ---------------------------------------------------------------------------
# review condition 2: what detectors C and D MISS (a silent gate is not proof
# of one congruence).  The reviewer's fixture (REVIEW_S1_GUARDS.md E2,
# e1b_misses.py / e1_detectors.py): w 1.5 mm Gaussian on 1024 x 10 um at
# 1.31 um; ``ratio`` is the second beam's POWER relative to the first, ``sep``
# the full angle between the two beams.  Each miss is a strict expected
# failure of "the chain gate refuses this two-beam input", so a detector that
# starts catching it shows up here; each catch next to a miss pins the edge.
# ---------------------------------------------------------------------------
_MISS_N, _MISS_DX, _MISS_W = 1024, 10e-6, 1.5e-3


def _gate_verdict(E):
    """(refused, readings) of the chain's own entry gate (A, B, C, D) on
    the envelope ``E`` -- the function the chain calls at entry and at
    every group front."""
    from lumenairy.elements._congruence import is_multi_congruence
    from lumenairy.propagators.carrier import (
        _MULTI_CONGRUENCE_MV_THRESH,
        _chain_entry_congruence_stats,
        _check_chain_entry_congruence,
    )
    resid, mv, _raw, _canon = _chain_entry_congruence_stats(
        E, _MISS_DX, LAM, _MISS_DX)
    imp, info = spectral_impurity(E, _MISS_DX, _MISS_DX, LAM)
    readings = {'A': resid, 'B': mv, 'C': imp,
                'CD_hit': is_multi_congruence(imp, info)[0]}
    try:
        _check_chain_entry_congruence(E, _MISS_DX, LAM, 'error',
                                      _MULTI_CONGRUENCE_MV_THRESH, 'test')
    except RuntimeError:
        return True, readings
    return False, readings


def _pair(ratio, sep):
    g = _gauss(_MISS_N, _MISS_DX, _MISS_W)
    X, _ = _grid(_MISS_N, _MISS_DX)
    return (g * np.exp(1j * K * sep / 2 * X)
            + np.sqrt(ratio) * g * np.exp(-1j * K * sep / 2 * X))


def _curvature_pair(R):
    """A plane wave plus the same Gaussian on a sphere of radius R (paraxial):
    two congruences that differ ONLY in curvature."""
    g = _gauss(_MISS_N, _MISS_DX, _MISS_W)
    X, Y = _grid(_MISS_N, _MISS_DX)
    return g + g * np.exp(1j * K * (X ** 2 + Y ** 2) / (2 * R))


_MISSES = [
    # (ratio, sep, measured C) -- measured on 3a35b27d by the reviewer and
    # here (C against SPECTRAL_IMPURITY_THRESH = 0.20)
    pytest.param(1.0, 2e-3, 0.099, id='equal_2mrad'),
    pytest.param(0.5, 2e-3, 0.130, id='1to2_2mrad'),
    pytest.param(0.1, 4e-3, 0.093, id='1to10_4mrad'),
    pytest.param(0.1, 8e-3, 0.093, id='1to10_8mrad'),
    pytest.param(0.1, 16e-3, 0.094, id='1to10_16mrad'),
]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "MEASURED BLIND SPOT of detectors C/D (review condition 2): equal beams "
    "2 mrad apart (C 0.099), a 1:2 pair at 2 mrad (0.130) and a 1:10 pair at "
    "any separation (0.093-0.094) read below the 0.20 bar, and A / B are "
    "silent; the chain runs on two beams.  Documented in the chain's "
    "on_multi_congruence docstring and elements/_congruence.py."))
@pytest.mark.parametrize('ratio, sep, c_measured', _MISSES)
def test_documented_miss_two_beams_are_refused(ratio, sep, c_measured):
    refused, rd = _gate_verdict(_pair(ratio, sep))
    # the premise: the reading is the documented one (pytest.fail is not an
    # AssertionError, so a moved reading FAILS instead of passing as xfail)
    if abs(rd['C'] - c_measured) > 1e-3:
        pytest.fail(f'premise: C moved from {c_measured} to {rd["C"]:.4f}')
    assert refused, rd


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "MEASURED BLIND SPOT of detectors C/D (review condition 2): two beams "
    "differing only in curvature (a plane wave and an R = 1 m sphere) read "
    "C 0.044 and the chain runs on them; R = 0.2 m is caught (next test)."))
def test_documented_miss_a_curvature_only_pair_is_refused():
    refused, rd = _gate_verdict(_curvature_pair(1.0))
    if abs(rd['C'] - 0.0441) > 1e-3:
        pytest.fail(f'premise: C moved from 0.0441 to {rd["C"]:.4f}')
    assert refused, rd


@pytest.mark.parametrize('ratio, sep, c_measured', [
    pytest.param(1.0, 4e-3, 0.501, id='equal_4mrad'),
    pytest.param(0.5, 4e-3, 0.335, id='1to2_4mrad'),
    # MARGINAL: 0.202 against the 0.20 bar at every separation >= 4 mrad
    pytest.param(0.25, 4e-3, 0.202, id='1to4_4mrad_marginal'),
    pytest.param(0.25, 16e-3, 0.203, id='1to4_16mrad_marginal'),
])
def test_the_edge_next_to_each_miss_is_caught(ratio, sep, c_measured):
    refused, rd = _gate_verdict(_pair(ratio, sep))
    assert rd['C'] == pytest.approx(c_measured, abs=1e-3), rd
    assert refused and rd['CD_hit'], rd


def test_a_strongly_curved_pair_is_caught():
    refused, rd = _gate_verdict(_curvature_pair(0.2))
    assert rd['C'] == pytest.approx(0.4207, abs=1e-3), rd
    assert refused and rd['CD_hit'], rd


def test_the_documentation_states_the_measured_blind_spots():
    """Review condition 2: the chain docstring, the detector module and the
    CHANGELOG state what C and D miss (the measured table above) and that a
    silent gate is not proof of one congruence."""
    import pathlib

    import lumenairy.elements._congruence as cong
    chain_doc = la.propagate_traced_carrier_chain.__doc__
    changelog = (pathlib.Path(la.__file__).resolve().parents[1]
                 / 'CHANGELOG.md').read_text(encoding='utf-8')
    for name, text in (('chain docstring', chain_doc),
                       ('_congruence', cong.__doc__),
                       ('CHANGELOG', changelog)):
        flat = ' '.join(text.split())
        for needle in ('2 mrad apart are missed', 'caught at 4 mrad',
                       '1:2 pair is missed at 2 mrad', '1:4 pair is marginal',
                       '1:10 pair is never caught', 'curvature is missed',
                       'not proof of one congruence'):
            assert needle.lower() in flat.lower(), (name, needle)
