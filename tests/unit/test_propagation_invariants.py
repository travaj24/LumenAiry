"""Permanent physics invariants for the propagation methods (refactor stage 1,
step 3; census 6.7; method-matrix audit; G6 review fixes F1-F7).

Every per-beam-versus-summed (linearity) comparison is made on ONE output
lattice: pinned, and checked with ``PI.assert_same_lattice`` before the
subtraction (an operator that resolves its output grid from its input would
otherwise compare different points; see the support module).

Every accuracy assertion here is a PROFILE assertion, always made TOGETHER WITH
power (focal intensity-profile relative L2, wing level in dB 3-5 spot radii out,
enclosed energy at one spot radius, pointing of the field's own wave vector,
and |P - 1|; a 1.5e-4 loss whose shape the profile metrics cannot tell apart is
caught by power).  Known defects live in ``test_propagation_known_defects.py``
as strict expected failures.

REFERENCES (``tests/support/propagation_invariants.py``).
* Plates: EXACT -- the angular spectrum times exp(i kz t) in the glass with the
  prescription's aperture at both faces (:func:`slab_field`).
* Lenses: the exact-RAY reference (exact sequential ray trace, ray-tube
  intensity transport, eikonal phase).  It has NO diffraction inside the
  element.  Its error against the exact answer, measured on plates of the
  singlet's own thickness and beam (2 mm, w 0.47 mm) and of 5 mm (w 0.5 mm),
  0 - 50 mrad, N 256 / 384 (``test_reference_accuracy_against_exact``):
  exit field 1.3e-3 (2 mm) / 2.8e-3 (5 mm), almost all phase (diffraction in
  the glass); focal intensity profile <= 1.7e-4; EE(1 spot radius) <= 7e-5;
  wing level within 0.5 dB down to -84 dB; pointing < 1 nrad.  No bound below
  is tighter than 2.5x that error (EXACT: I 5e-4, EE1 3e-4).  Its
  self-convergence (241^2 vs 361^2 lattice) is 1e-4 and is asserted too.
* Wings are judged inside the dynamic range only: above max(reference,
  -80 dB) for an excess, and for a deficit only where the reference itself is
  above -80 dB (``PI.wing_verdict``, the one convention of both files).

Cases (``make_cases``): ``ss`` -- N-BK7 biconvex f ~ 30 mm, f/32, w = 0.47 mm,
grid 2.6 mm at N = 256 / 384, beam tilts 0 / 15 / 30 mrad and (15, -10) mrad;
``fplate`` -- 5 mm N-BK7 plate, w = 0.5 mm, grid 2.8 mm at N = 256 / 384, the
same tilts; tilted FINITE-radius carriers (R = +80 / -120 mm, unequal x / y
tilts, elliptical beam 0.47 x 0.33 mm) through ``ss`` and through the two-group
``fpair`` chain.  The second pitch of every ladder is in the slow lane.

COVERAGE (entry point / option: invariants here; "KD" = known-red test in
``test_propagation_known_defects.py``):

====================================================  ==========================================
``angular_spectrum_propagate``, ``_mft``,              analytic Gaussian, linearity, translation,
``rayleigh_sommerfeld_propagate``,                     determinism (``fresnel_tf`` with its paraxial
``fresnel_tf_propagate``                               bound)
``apply_real_lens`` thin / seidel / displaced /        linearity, determinism; power + profile vs
tangent_facet (no carrier)                             tilt (x and y) and pitch, one-direction
                                                       bound; plate vs the exact slab
``apply_real_lens`` tangent_facet / _remap with the    power + profile vs tilt and pitch; with a
beam's own carrier, collimated AND finite-radius       TILTED FINITE-RADIUS carrier (unequal x/y,
tilted (TiltedCarrier(R, L, M))                        elliptical beam); per-beam vs summed: KD
``apply_real_lens(carrier='auto')``                    bounded linearity (input-adaptive)
``apply_real_lens_traced`` (rs 4, no carrier)          linearity, power + profile (one-direction
                                                       bound), determinism
``apply_real_lens_traced`` production settings         linearity, power + profile, plate vs exact,
(remap + ray density + full + own carrier + rs 1 +     finite-radius tilted carrier, fingerprint;
fit_radius_beam_factor 2)                              D1 at rs 4 (also finite-R tilted): KD
``propagate_through_system`` real_lens /               linearity, power + profile; dropped keys: KD
real_lens_traced
``propagate_traced_carrier_chain``                     one group on axis: linearity, power +
                                                       profile, fingerprint; TWO groups on a tilted
                                                       carrier (collimated and finite R, unequal x/y,
                                                       elliptical beam): landing, power, profile;
                                                       tilted beam on an on-axis carrier, two-beam
                                                       detector, C6: KD
``re_reference``, ``aggregate``                        full-field invariance against an analytic
                                                       field (independent eikonal), new pitch and
                                                       origin, tilted finite-R carriers; linearity
``propagate_carrier_referenced`` (Collins leg)         linearity on a PINNED output lattice (the
                                                       resolved lattice moves with the input)
``carrier_referenced_exact_focus_readout``             against the exact ASM zoom, on axis and
                                                       decentred + tilted (elliptical beam)
``carrier_referenced_focus_readout``                   against the exact ASM zoom, on axis
``apply_real_lens_maslov`` (stationary phase,          energy bounds + profile on axis (power
normalize 'none')                                      bound: KD D11); tilt: D8 regression in KD
``apply_real_lens_fga``                                energy bounds + profile on axis; tilt: KD
``apply_real_lens_gbd``                                energy bounds + profile on axis AND at
                                                       10 mrad (x, and x + y) (slow lane)
remap lattice, displaced remap, tilt_aware_rays,       KD only (D3, D5, D6, D10, D9)
multibranch, paraxial GBD through a prescription,
inversion 'fit', Maslov collimated_input,
``propagate(method='auto')``, GBD free space
====================================================  ==========================================

NOT COVERED (no invariant anywhere; open, owner = the stage named):
* full tier: f/3 and faster singlets, cemented doublet, three pitches to
  N = 3072 (stage 1 follow-up, this package's owner);
* the displaced-model and screen-obliquity helper grids in ``_lens_real``
  (``_displaced_carrier_*``, ``_displaced_eikonal_fn``,
  ``_apply_displaced_remap*``, ``_screen_obliquity_*``): a half-pixel shift
  of all of them changed no tested output, bitwise -- they feed smooth
  auxiliary fields below every bound (stage 2, element consolidation);
* routers ``apply_real_lens_auto`` / ``apply_real_lens_universal``; traced
  ``_multi`` / ``_segmented`` / ``_uniform`` (``_uniform`` has NO test at all)
  (stage 2, element consolidation);
* ``propagate_traced_carrier_chain_multi``; ``propagate_carrier_referenced``
  beyond linearity on a pinned lattice (accuracy, power);
  ``carrier_referenced_focus_readout`` with a tilted carrier (stage 2,
  pipeline);
* ``resample_field`` (stage 2's single resampler; its owner adds the tests);
* the simple lens elements ``apply_thin_lens`` / ``apply_spherical_lens`` /
  ``apply_aspheric_lens``; ``fraunhofer_propagate(_mft)``;
  ``angular_spectrum_propagate_tilted``; ``scalable_angular_spectrum_
  propagate``; single-FFT ``fresnel_propagate`` and ``fresnel_propagate_mft``
  beyond the KD refusal test (stage 1 follow-up);
* HF (``propagate_huygens_fresnel_through_prescription``), subaperture
  asymptotic, ``propagate_modal_asymptotic`` and HFPI in their intended
  envelope; JAX twins; vector variants; GPU paths (method owners).
"""
from __future__ import annotations

import functools

import warnings

import numpy as np
import pytest

import lumenairy as la
from tests.support import propagation_invariants as PI

LAM = PI.LAM
TC = la.TiltedCarrier
NW = 2   # Newton pool size: the test boxes are shared; results do not depend on it
SLOW = pytest.mark.slow
CASES = PI.make_cases()


# ---------------------------------------------------------------------------
# shared references (built once per session per case / pitch / tilt)
# ---------------------------------------------------------------------------
def _lm(L):
    """A tilt is ``L`` or ``(L, M)``."""
    return (float(L[0]), float(L[1])) if isinstance(L, tuple) else (float(L), 0.0)


@functools.lru_cache(maxsize=64)
def _ref(case, N, L):
    """EXACT slab for a plate, exact-ray reference otherwise (module doc)."""
    Lx, My = _lm(L)
    return PI.reference(CASES[case], N, Lx, My)


def _run(method, case, N, L, **ctx):
    cs = CASES[case]
    dx = cs['span'] / N
    Lx, My = _lm(L)
    E = PI.gauss(N, dx, cs['w'], L=Lx, M=My)
    out = np.asarray(METHODS[method](E.copy(), cs['presc'], dx, L))
    O, rays = _ref(case, N, L)
    return PI.score(out, E, dx, O, rays, cs['w'], plate='plate' in case), out, E


def _own(L, M=0.0):
    if isinstance(L, tuple):
        L, M = L
    return TC(np.inf, L, M)


_PROD = dict(preserve_input_phase='remap', amplitude_model='ray_density',
             remap_sampling='full', ray_subsample=1, fit_radius_beam_factor=2.0)


def _arl(**kw):
    return lambda E, p, dx, L: la.apply_real_lens(E, prescription=p, wavelength=LAM, dx=dx, **kw)


def _tr(**kw):
    return lambda E, p, dx, L: la.apply_real_lens_traced(E, prescription=p, wavelength=LAM,
                                                         dx=dx, n_workers=NW, **kw)


METHODS = {
    'thin': _arl(),
    'thin_seidel': _arl(seidel_correction=True),
    'displaced': _arl(surface_model='displaced'),
    'tangent_facet': _arl(surface_model='tangent_facet'),
    'tangent_facet_own': lambda E, p, dx, L: la.apply_real_lens(
        E, prescription=p, wavelength=LAM, dx=dx, surface_model='tangent_facet',
        carrier=_own(L), on_screen_obliquity='silent'),
    'tangent_facet_remap_own': lambda E, p, dx, L: la.apply_real_lens(
        E, prescription=p, wavelength=LAM, dx=dx, surface_model='tangent_facet_remap',
        carrier=_own(L), on_screen_obliquity='silent'),
    'tangent_facet_auto': _arl(surface_model='tangent_facet', carrier='auto',
                               on_screen_obliquity='silent'),
    'traced_rs4': _tr(ray_subsample=4),
    'traced_production': lambda E, p, dx, L: la.apply_real_lens_traced(
        E, prescription=p, wavelength=LAM, dx=dx, carrier=_own(L), n_workers=NW, **_PROD),
    'system_real_lens': lambda E, p, dx, L: la.propagate_through_system(
        E, [dict(type='real_lens', prescription=p)], LAM, dx)[0],
    'system_traced': lambda E, p, dx, L: la.propagate_through_system(
        E, [dict(type='real_lens_traced', prescription=p)], LAM, dx)[0],
    'chain_one_group': lambda E, p, dx, L: np.asarray(_CHAIN['chain_one_group'](E, p, dx).field),
}
# the chain rows WITH their result (pitch, stages): a per-beam-versus-summed
# comparison checks the output lattice before it subtracts (PI.assert_same_lattice)
_CHAIN = {
    'chain_one_group': lambda E, p, dx: la.propagate_traced_carrier_chain(E, [p], LAM, dx,
                                                                          n_workers=NW),
}

# Methods that are LINEAR operators (the output does not depend on the input
# through any fitted or adaptive quantity): T(E1 + E2) == T(E1) + T(E2) to
# round-off.  The own-carrier rows are linear for a FIXED carrier, which the
# linearity test holds fixed.
LINEAR = ['thin', 'thin_seidel', 'displaced', 'tangent_facet', 'tangent_facet_own',
          'tangent_facet_remap_own', 'traced_rs4', 'traced_production', 'system_real_lens',
          'chain_one_group']
# Input-adaptive: the operator depends on the input (fitted carrier / launch).
# tangent_facet_remap is linear except for its fold guard's "illuminated
# support" (|E| > 1e-6 of peak), which depends on the input: 3e-9 measured.
# The production traced element and the chain carry the niche-C6 stationary-
# phase launch, which fits the INPUT's residual phase: 5e-9 measured for the
# displaced pair (the beams share the carrier, their residuals differ).
ADAPTIVE_BOUND = {'tangent_facet_auto': 2e-3, 'system_traced': 1e-4,
                  'tangent_facet_remap_own': 1e-7, 'traced_production': 1e-7,
                  'chain_one_group': 1e-7}

# Accuracy classes (measured 2026-12-05 on refactor/option-c 58695ce3 with the
# support module; bounds carry a 2-3x margin and stay below every defect level):
#   EXACT   -- handed the beam's own carrier: at the reference floor
#   ONE_DIR -- no carrier: the one-direction-per-pixel approximation (method
#              audit A1), measured <= 2.5e-3 profile error at 30 mrad on 'ss'
EXACT = ['tangent_facet_own', 'tangent_facet_remap_own', 'traced_production']
ONE_DIR = ['thin', 'thin_seidel', 'displaced', 'tangent_facet', 'traced_rs4',
           'system_real_lens', 'system_traced']
BOUNDS = {
    'EXACT': dict(I=5e-4, wing=1.0, ee1=3e-4, pt=0.2e-6, P=1e-5),
    'ONE_DIR': dict(I=5e-3, wing=2.0, ee1=6e-4, pt=2.0e-6, P=1e-5),
}
# the two-group chain on a tilted carrier: paraxial (Collins) gap transport
CHAIN_FIELD_BOUND = 5e-3   # measured 2.0e-3 (collimated) / 1.1e-3 (R +80 mm)
# and the co-moving grid; measured on option-c (see the test) with ~2x margin
CHAIN_TILT_BOUND = dict(BOUNDS['ONE_DIR'], pt=3.0e-6, field=CHAIN_FIELD_BOUND)
# screen models on a plate: exact slab with the entrance stop only (see the test)
PLATE_SCREEN_BOUND = dict(BOUNDS['EXACT'], I=1e-3, ee1=3e-4)
# focus readouts vs the exact ASM zoom (field and intensity rel L2)
READOUT_BOUND = dict(exact=1e-3, paraxial=2e-3)


TILTS = (0.0, 0.015, 0.03, (0.015, -0.010))


def _tid(L):
    Lx, My = _lm(L)
    return f'L{Lx*1e3:.0f}mrad' + (f'M{My*1e3:.0f}mrad' if My else '')


def _pitch_params(case):
    out = []
    for i, N in enumerate(CASES[case]['Ns']):
        for L in TILTS:
            out.append(pytest.param(N, L, id=f'N{N}-{_tid(L)}',
                                    marks=() if i == 0 else SLOW))
    return out


# ---------------------------------------------------------------------------
# the reference's own accuracy
# ---------------------------------------------------------------------------
# measured error of the exact-RAY reference against the EXACT apertured slab
# (2 mm / w 0.47 mm = the singlet's thickness and beam; 5 mm / w 0.5 mm), with
# ~20 % margin: exit field by thickness (measured 1.30-1.32e-3 / 2.79-2.84e-3),
# focal profile, EE1, wing (dB).
REF_ERR = dict(exit={2.0: 1.6e-3, 5.0: 3.4e-3}, I=2.0e-4, ee1=1.0e-4, wing=0.6)


@pytest.mark.parametrize('N,L', [(256, 0.0), (256, (0.015, -0.010)),
                                 pytest.param(256, 0.05, marks=SLOW),
                                 pytest.param(384, 0.03, marks=SLOW)])
@pytest.mark.parametrize('t_mm', [2.0, 5.0])
def test_reference_accuracy_against_exact(t_mm, N, L):
    """The exact-RAY reference against an EXACT answer (a plate: angular
    spectrum x exp(i kz t), apertures at both faces).  What it lacks is the
    beam's diffraction inside the glass: the exit field is off by 1.3e-3
    (2 mm) / 2.8e-3 (5 mm), almost all phase; the focal profile by <= 2e-4.  The method bounds below are
    asserted not to be tighter than this."""
    w = 0.47e-3 if t_mm == 2.0 else 0.5e-3
    cs = dict(CASES['ss'] if t_mm == 2.0 else CASES['fplate'], w=w,
              presc=la.make_singlet(np.inf, np.inf, t_mm * 1e-3, 'N-BK7',
                                    aperture=2.5e-3 if t_mm == 2.0 else 2.7e-3))
    dx = cs['span'] / N
    Lx, My = _lm(L)
    E = PI.gauss(N, dx, w, L=Lx, M=My)
    O, rays = PI.oracle(cs, N, Lx, M=My)
    s = PI.score(O, E, dx, PI.slab_field(E, dx, cs['presc']), rays, w, plate=True)
    assert s['err'] < REF_ERR['exit'][t_mm], s['err']
    assert s['I_err'] < REF_ERR['I'], s['I_err']
    assert abs(s['EE1'] - s['EE1_ref']) < REF_ERR['ee1'], (s['EE1'], s['EE1_ref'])
    assert abs(s['wing_dB'] - s['wing_dB_ref']) < REF_ERR['wing'], (s['wing_dB'],
                                                                    s['wing_dB_ref'])
    assert s['dpoint'] < 1e-9 and abs(s['P'] - 1) < 1e-5, (s['dpoint'], s['P'])
    # no profile bound is tighter than 2.5x the reference's own error
    for b in BOUNDS.values():
        assert b['I'] >= 2.5 * REF_ERR['I'] and b['ee1'] >= 2.5 * REF_ERR['ee1']


@pytest.mark.parametrize('case,N,L', [
    ('ss', 256, 0.03),
    pytest.param('ss', 384, 0.0, marks=SLOW),
])
def test_reference_self_convergence(case, N, L):
    """The exact-ray reference against a 361^2-lattice version of itself (its
    self-convergence -- NOT its accuracy, which is the test above)."""
    fl = PI.oracle_floor(CASES[case], N, L)
    assert fl['I_err'] < 2e-4, fl
    assert abs(fl['wing_dB'] - fl['wing_dB_ref']) < 0.3, fl
    assert abs(fl['EE1'] - fl['EE1_ref']) < 2e-4, fl
    assert fl['dpoint'] < 0.05e-6, fl


# ---------------------------------------------------------------------------
# (a) linearity
# ---------------------------------------------------------------------------
def _pair(N, dx, w, kind):
    if kind == 'tilt':
        return PI.gauss(N, dx, w, L=3e-3), PI.gauss(N, dx, w, L=-3e-3)
    return PI.gauss(N, dx, w, x0=0.5 * w), PI.gauss(N, dx, w, x0=-0.5 * w)


@pytest.mark.parametrize('kind', ['tilt', 'displaced'])
@pytest.mark.parametrize('method', [m for m in LINEAR if m not in ADAPTIVE_BOUND]
                         + list(ADAPTIVE_BOUND))
def test_linearity(method, kind):
    """T(E1 + E2) against T(E1) + T(E2): two beams at +-3 mrad, or displaced by
    +-0.5 w, through the slow singlet, carrier (where any) held fixed on axis.

    ONE OUTPUT LATTICE.  The elements return on the input grid by construction.
    The chain row has one group and NO free leg, so its output lattice is the
    input's (no Collins leg resolves a pitch from the field); that is asserted
    (``PI.assert_same_lattice``, a refusal, not a failure) before the
    subtraction.  Measured on dc9858b6: dx 10.156 um for E1, E2 and E1 + E2;
    relL2 2.1e-16 (tilt) / 4.9e-9 (displaced) -- the same as before the check."""
    cs = CASES['ss']
    N = cs['Ns'][0]
    dx = cs['span'] / N
    E1, E2 = _pair(N, dx, cs['w'], kind)
    if method in _CHAIN:
        rs = [_CHAIN[method](E, cs['presc'], dx) for E in (E1, E2, E1 + E2)]
        PI.assert_same_lattice(*rs, label=f'{method} {kind}')
        a, b, s = (np.asarray(r.field) for r in rs)
    else:
        f = METHODS[method]
        a, b, s = (np.asarray(f(E, cs['presc'], dx, 0.0)) for E in (E1, E2, E1 + E2))
    err = PI.rel_l2(s, a + b)
    bound = ADAPTIVE_BOUND.get(method, 1e-10)
    assert err < bound, f'{method} {kind}: relL2 {err:.3e} >= {bound:g}'


# ---------------------------------------------------------------------------
# (b) power AND profile against tilt and pitch
# ---------------------------------------------------------------------------
def _check(s, b, label):
    msgs = []
    if abs(s['P'] - 1.0) > b['P']:
        msgs.append(f"power {s['P']:.7f}")
    if s['I_err'] > b['I']:
        msgs.append(f"focal intensity-profile relL2 {s['I_err']:.2e} > {b['I']:g}")
    wv = PI.wing_verdict(s, b['wing'])          # the one wing convention
    if wv:
        msgs.append(wv)
    de = s['EE1'] - s['EE1_ref']
    if abs(de) > b['ee1']:
        msgs.append(f"EE(1 spot radius) {s['EE1']:.5f} vs {s['EE1_ref']:.5f}")
    if not (s['dpoint'] <= b['pt']):
        msgs.append(f"pointing {s['dpoint']*1e6:.3f} urad")
    assert not msgs, f'{label}: ' + '; '.join(msgs)


@pytest.mark.parametrize('N,L', _pitch_params('ss'))
@pytest.mark.parametrize('method', EXACT + ONE_DIR)
def test_singlet_power_and_profile(method, N, L):
    """Slow singlet, beam tilted 0 / 15 / 30 mrad and (15, -10) mrad, two
    pitches."""
    s, _o, _E = _run(method, 'ss', N, L)
    _check(s, BOUNDS['EXACT' if method in EXACT else 'ONE_DIR'],
           f'{method} ss N={N} {_tid(L)}')


PLATE_METHODS = ['thin', 'displaced', 'tangent_facet', 'tangent_facet_own',
                 'traced_production', 'system_real_lens']


@pytest.mark.parametrize('N,L', _pitch_params('fplate'))
@pytest.mark.parametrize('method', PLATE_METHODS)
def test_plate_power_and_profile(method, N, L):
    """5 mm plate, tilt 0 / 15 / 30 / (15, -10) mrad, far-field profile,
    against the EXACT slab (stops at both faces).  The traced element at the
    EXACT bound.  The screen models apply the stop at the ENTRANCE face only
    (asserted exact to 1e-9 by the test below); the missing exit stop costs
    6e-5 / 1.6e-4 / 4.3e-4 / 2.1e-4 in focal profile at these tilts, so they
    are held to PLATE_SCREEN_BOUND."""
    s, _o, _E = _run(method, 'fplate', N, L)
    b = BOUNDS['EXACT'] if method == 'traced_production' else PLATE_SCREEN_BOUND
    _check(s, dict(b, pt=0.5e-6), f'{method} plate N={N} {_tid(L)}')


@pytest.mark.parametrize('L', [0.0, 0.03, (0.015, -0.010)], ids=_tid)
@pytest.mark.parametrize('method', [m for m in PLATE_METHODS if m != 'traced_production'])
def test_screen_models_on_a_plate_are_the_exact_slab(method, L):
    """On a plane-parallel plate every screen model must BE the exact angular
    spectrum transfer through the glass with the stop at the entrance face."""
    cs = CASES['fplate']
    N = cs['Ns'][0]
    dx = cs['span'] / N
    Lx, My = _lm(L)
    E = PI.gauss(N, dx, cs['w'], L=Lx, M=My)
    out = np.asarray(METHODS[method](E.copy(), cs['presc'], dx, L))
    ref = PI.slab_field(E, dx, cs['presc'], apertures='entrance')
    assert PI.field_err(out, ref)[0] < 1e-9, PI.field_err(out, ref)[0]
    assert abs(PI.power(out, dx) / PI.power(ref, dx) - 1) < 1e-12


@pytest.mark.parametrize('method', ['chain_one_group'])
def test_chain_on_axis_power_and_profile(method):
    """The one-group chain on an on-axis beam (its carrier describes the beam)."""
    s, _o, _E = _run(method, 'ss', 256, 0.0)
    # EE1 deficit 3.1e-4 measured against the power-exact reference (it was
    # hidden by the reference's own 2e-4 interpolation loss before)
    _check(s, dict(BOUNDS['ONE_DIR'], wing=3.0), f'{method} ss on axis')


# ---------------------------------------------------------------------------
# (d) energy bounds with output rescaling OFF
# ---------------------------------------------------------------------------
_ENERGY = {
    'maslov_stationary_phase': lambda E, p, dx: la.apply_real_lens_maslov(
        E, prescription=p, wavelength=LAM, dx=dx, integration_method='stationary_phase',
        normalize_output='none'),
    # the subject is the energy bound; this fixture reads D 1.20e-4 (bar
    # 2.2e-4), pinned to its measured band in the test below
    'fga': lambda E, p, dx: la.apply_real_lens_fga(E, prescription=p, wavelength=LAM, dx=dx,
                                                   normalize_output='none'),
}


#: the stationary-phase Maslov element's on-axis power excess (P 1.0000167,
#: the integrator's own): known defect D11 of test_propagation_known_defects
_D11 = pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason='D11 (test_propagation_known_defects.py): stationary-phase Maslov '
           'on axis returns P 1.0000167 > 1 + 1e-6, the integrator\'s own excess')


@pytest.mark.parametrize('method,L', [
    pytest.param(m, 0.0, marks=_D11) if m == 'maslov_stationary_phase'
    else (m, 0.0) for m in _ENERGY]
    + [pytest.param('gbd', L, marks=SLOW, id=f'gbd-{_tid(L)}')
       for L in (0.0, 0.01, (0.01, -0.006))])
def test_energy_bounds_and_profile(method, L):
    """Lossless element, rescaling off: 1 - 1e-3 <= P <= 1 + 1e-6 AND the
    focal profile within 1e-3 of the reference (a power check alone is not
    accepted).  GBD also at 10 mrad (x, and x + y): its launch direction.
    FGA at tilt: KD D10.  The stationary-phase Maslov element at tilt (D8)
    is fixed and is a regression test in test_propagation_known_defects.py;
    on axis it exceeds the power bound by 1.7e-5 (KD D11)."""
    cs = CASES['ss']
    N = 256
    dx = cs['span'] / N
    Lx, My = _lm(L)
    E = PI.gauss(N, dx, cs['w'], L=Lx, M=My)
    if method == 'gbd':
        out = la.apply_real_lens_gbd(E, prescription=cs['presc'], wavelength=LAM, dx=dx,
                                     normalize_output='none')
    else:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter('always')
            out = _ENERGY[method](E, cs['presc'], dx)
        if method == 'fga':
            # D in its measured band (1.20e-4); the call is silent
            D = (la.last_numerics_fingerprint() or {}).get('resolved', {}).get('fga_bend_D')
            assert D is not None and 1.1e-4 < D < 1.3e-4, D
            msgs = [str(w.message) for w in wl if issubclass(w.category, RuntimeWarning)
                    and 'apply_real_lens_fga' in str(w.message)]
            assert not msgs, [m[:100] for m in msgs]
        else:
            for w in wl:
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    O, rays = _ref('ss', N, L)
    s = PI.score(np.asarray(out), E, dx, O, rays, cs['w'])
    assert s['P'] <= 1.0 + 1e-6, s['P']
    assert s['P'] >= 1.0 - 1e-3, s['P']
    assert s['I_err'] < 1e-3, s['I_err']
    # EE1 within the same 1e-3 the power bound allows (GBD keeps P 0.9993:
    # EE1 6e-4 below the power-exact reference)
    assert abs(s['EE1'] - s['EE1_ref']) < 1e-3, (s['EE1'], s['EE1_ref'])
    assert s['dpoint'] < 2e-6, s['dpoint']


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('method', ['thin', 'tangent_facet_own', 'traced_rs4',
                                    'traced_production', 'chain_one_group'])
def test_determinism_bitwise(method):
    cs = CASES['ss']
    N = 256
    dx = cs['span'] / N
    E = PI.gauss(N, dx, cs['w'], L=3e-3)
    a = np.asarray(METHODS[method](E.copy(), cs['presc'], dx, 3e-3))
    b = np.asarray(METHODS[method](E.copy(), cs['presc'], dx, 3e-3))
    assert np.array_equal(a, b)


# ---------------------------------------------------------------------------
# (f) recorded settings
# ---------------------------------------------------------------------------
def test_fingerprint_records_element_settings():
    """The element's record carries exactly the options that were asked for."""
    cs = CASES['ss']
    N = 256
    dx = cs['span'] / N
    E = PI.gauss(N, dx, cs['w'], L=0.01)
    with la.recording_numerics() as recs:
        la.apply_real_lens(E, prescription=cs['presc'], wavelength=LAM, dx=dx,
                           surface_model='tangent_facet', carrier=_own(0.01),
                           on_screen_obliquity='silent')
        la.apply_real_lens_traced(E, prescription=cs['presc'], wavelength=LAM, dx=dx, n_workers=NW,
                                  carrier=_own(0.01), **_PROD)
    assert len(recs) == 2
    p0, p1 = recs[0]['params'], recs[1]['params']
    assert recs[0]['entry'].endswith('apply_real_lens')
    assert p0['surface_model'] == 'tangent_facet'
    assert p0['carrier'] is not None
    assert recs[1]['entry'].endswith('apply_real_lens_traced')
    for k, v in _PROD.items():
        assert p1[k] == v, (k, p1[k], v)
    env = recs[0]['environment']
    assert env['library']['version'] == la.__version__


def test_fingerprint_records_chain_substitutions_and_switches():
    """The chain's record lists the element defaults it substituted, and the
    module switches in force (a switch flipped by a caller is visible)."""
    from lumenairy.elements import _lens_traced as T
    cs = CASES['ss']
    N = 256
    dx = cs['span'] / N
    E = PI.gauss(N, dx, cs['w'])
    old = T.REMAP_STATIONARY_PHASE_LAUNCH
    try:
        T.REMAP_STATIONARY_PHASE_LAUNCH = not old
        r = la.propagate_traced_carrier_chain(E, [cs['presc']], LAM, dx)
    finally:
        T.REMAP_STATIONARY_PHASE_LAUNCH = old
    fp = la.numerics_fingerprint(r)
    assert fp is not None
    subs = {s['param'] for s in fp['substitutions']}
    assert {'amplitude_model', 'preserve_input_phase'} <= subs, subs
    flags = fp['environment']['flags']
    key = [k for k in flags if k.endswith('REMAP_STATIONARY_PHASE_LAUNCH')]
    assert key and flags[key[0]] == (not old), (key, flags.get(key[0]) if key else None)


# ---------------------------------------------------------------------------
# free-space kernels against the analytic Gaussian beam
# ---------------------------------------------------------------------------
W0, Z, SPAN = 0.4e-3, 20e-3, 6.4e-3


def _analytic(N, dx, L, z):
    return PI.analytic_gaussian(N, dx, W0, L, z)


_KERNELS = {
    'asm': (lambda E, dx: la.angular_spectrum_propagate(E, Z, LAM, dx), 1e-5),
    'asm_mft': (lambda E, dx: la.angular_spectrum_propagate_mft(E, Z, LAM, dx, dx, E.shape[0]),
                1e-5),
    'rayleigh_sommerfeld': (lambda E, dx: la.rayleigh_sommerfeld_propagate(E, Z, LAM, dx), 1e-5),
    'fresnel_tf': (lambda E, dx: la.fresnel_tf_propagate(E, Z, LAM, dx), 1e-4),
}


@pytest.mark.parametrize('N', [512, pytest.param(1024, marks=SLOW)])
@pytest.mark.parametrize('L', [0.0, 0.01])
@pytest.mark.parametrize('kernel', list(_KERNELS))
def test_free_space_kernel_against_analytic(kernel, L, N):
    dx = SPAN / N
    E = PI.gauss(N, dx, W0, L=L)
    fn, bound = _KERNELS[kernel]
    out = np.asarray(fn(E, dx))
    ref = _analytic(N, dx, L, Z)
    assert abs(PI.power(out, dx) / PI.power(E, dx) - 1) < 1e-6
    err = PI.field_err(out, ref)[0]
    assert err < bound, f'{kernel} L={L} N={N}: relL2 {err:.2e}'
    Iref = np.abs(ref) ** 2
    assert PI.rel_l2(np.abs(out) ** 2, Iref) < bound


@pytest.mark.parametrize('kernel', ['asm', 'rayleigh_sommerfeld', 'fresnel_tf'])
def test_free_space_kernel_linear_and_shift_invariant(kernel):
    N = 512
    dx = SPAN / N
    fn = _KERNELS[kernel][0]
    E1, E2 = PI.gauss(N, dx, W0, L=0.01), PI.gauss(N, dx, W0, x0=0.5e-3)
    assert PI.rel_l2(fn(E1 + E2, dx), fn(E1, dx) + fn(E2, dx)) < 1e-12
    E0 = PI.gauss(N, dx, W0)
    sh = np.roll(E0, 16, axis=1)
    assert PI.rel_l2(fn(sh, dx), np.roll(fn(E0, dx), 16, axis=1)) < 1e-10


def test_collins_leg_linear_on_a_pinned_lattice():
    """``propagate_carrier_referenced`` (default ``transport='collins'``)
    RESOLVES its output pitch from the field's measured phase-space box, so a
    per-beam-versus-summed comparison is only defined on a PINNED lattice.

    Converging carrier R = -50 mm, leg 20 mm, N = 256 at 8 um; beam 1 centred,
    beam 2 at x = +0.6 mm (w = 0.1 mm).  Resolved (measured dc9858b6): dx_out
    4.80 um for beam 1, (5.537, 4.80) um for beam 2, (5.499, 4.80) um for the
    sum -- three lattices; ``PI.assert_same_lattice`` refuses them.  With
    ``dx_out`` (the sum's resolved x pitch) and ``carrier_out`` = R + z pinned
    the leg is linear to round-off (measured 4.7e-16)."""
    N, dx, R, z, w = 256, 8e-6, -50e-3, 20e-3, 0.10e-3
    E1, E2 = PI.gauss(N, dx, w), PI.gauss(N, dx, w, x0=0.6e-3)

    def leg(E, **kw):
        return la.propagate_carrier_referenced(E, R, z, LAM, dx, **kw)
    free = [leg(E) for E in (E1, E2, E1 + E2)]
    with pytest.raises(PI.LatticeMismatch):          # the premise: the pitch moves
        PI.assert_same_lattice(*free, label='collins leg, resolved')
    d = free[2].dx
    d_pin = float(d[0] if isinstance(d, tuple) else d)
    a, b, s = (leg(E, dx_out=d_pin, carrier_out=R + z) for E in (E1, E2, E1 + E2))
    PI.assert_same_lattice(a, b, s, label='collins leg, pinned')
    err = PI.rel_l2(np.asarray(s.env), np.asarray(a.env) + np.asarray(b.env))
    assert err < 1e-12, err


# ---------------------------------------------------------------------------
# tilted FINITE-radius carriers (G6 review F2): unequal x / y tilts and an
# elliptical beam, so a sign flip or an x <-> y swap of the carrier must show
# ---------------------------------------------------------------------------
TILT_R = [(80e-3, 0.010, -0.006), (-120e-3, -0.008, 0.012)]
WXY = (0.47e-3, 0.33e-3)


def _tilted_input(N, dx, R, L, M, wxy=WXY):
    g = PI.grid(N, dx)
    X, Y = np.meshgrid(g, g)
    env = np.exp(-(X ** 2 / wxy[0] ** 2 + Y ** 2 / wxy[1] ** 2)).astype(np.complex128)
    W, _, _ = PI.tilted_eikonal(X, Y, R, L, M)
    return env, env * np.exp(1j * PI.K0 * W)


def _tilted_launch(R, L, M):
    return lambda x, y: PI.tilted_eikonal(x, y, R, L, M)


@functools.lru_cache(maxsize=8)
def _tiltR_ref(N, R, L, M):
    cs = CASES['ss']
    lat = PI.oracle_lattice(cs['presc'], WXY, 0.0, 0.0, launch=_tilted_launch(R, L, M))
    return PI.oracle_field(lat, N, cs['span'] / N), PI.oracle_rays(lat)


TILTR_METHODS = {
    'traced_production': lambda E, p, dx, car: la.apply_real_lens_traced(
        E, prescription=p, wavelength=LAM, dx=dx, carrier=car, n_workers=NW, **_PROD),
    'tangent_facet': lambda E, p, dx, car: la.apply_real_lens(
        E, prescription=p, wavelength=LAM, dx=dx, surface_model='tangent_facet', carrier=car,
        on_screen_obliquity='silent'),
    'tangent_facet_remap': lambda E, p, dx, car: la.apply_real_lens(
        E, prescription=p, wavelength=LAM, dx=dx, surface_model='tangent_facet_remap',
        carrier=car, on_screen_obliquity='silent'),
}


@pytest.mark.parametrize('N', [256, pytest.param(384, marks=SLOW)])
@pytest.mark.parametrize('R,L,M', TILT_R, ids=['R+80-L10-M-6', 'R-120-L-8-M12'])
@pytest.mark.parametrize('method', list(TILTR_METHODS))
def test_tilted_finite_radius_carrier_through_singlet(method, R, L, M, N):
    """A diverging / converging, tilted (unequal L, M), elliptical beam
    through the singlet, handed its own TiltedCarrier(R, L, M); the input and
    the reference launch use an eikonal written independently of the library."""
    cs = CASES['ss']
    dx = cs['span'] / N
    _env, E = _tilted_input(N, dx, R, L, M)
    out = np.asarray(TILTR_METHODS[method](E.copy(), cs['presc'], dx, TC(R, L, M)))
    O, rays = _tiltR_ref(N, R, L, M)
    s = PI.score(out, E, dx, O, rays, WXY)
    _check(s, BOUNDS['EXACT'], f'{method} R={R*1e3:+.0f} mm L={L} M={M} N={N}')


@pytest.mark.parametrize('N', [320, pytest.param(448, marks=SLOW)])
@pytest.mark.parametrize('R', [np.inf, 80e-3], ids=['collimated', 'R+80'])
def test_tilted_chain_two_groups(R, N):
    """Two singlets 5 mm apart on a TILTED carrier (L, M) = (10, -6) mrad,
    collimated or diverging from 80 mm, elliptical beam: after the first lens
    the chain builds a tilted FINITE-radius carrier for the second.  The beam
    must land on the exact-ray centroid (tracking frame: grid centred on the
    published chief ray, beam at the grid centre), keep its power, and match
    the reference's focal profile."""
    cs = CASES['fpair']
    s1, gap, s2 = cs['parts']
    L, M, fd = 0.010, -0.006, 5e-3
    dx = cs['span'] / N
    env, _E = _tilted_input(N, dx, R, L, M)
    r = la.propagate_traced_carrier_chain(
        env, [{'prescription': s1, 'gap_before': 0.0}, {'prescription': s2, 'gap_before': gap}],
        LAM, dx, r_in=TC(R, L, M), final_distance=fd, n_workers=NW)
    F = np.asarray(r.field)
    st = r.stages[-1]
    lat = PI.oracle_lattice(None, WXY, 0.0, 0.0, launch=_tilted_launch(R, L, M),
                            surfaces=PI.exit_surfaces(cs['presc'], after=fd))
    rays = PI.oracle_rays(lat)
    wt = rays['wt'] / rays['wt'].sum()
    xo, yo = float(np.sum(wt * rays['x'])), float(np.sum(wt * rays['y']))
    xc, yc = st['x_c'], st['y_c']
    I = np.abs(F) ** 2
    g = PI.grid(F.shape[0], r.dx)
    cx, cy = float((I.sum(0) * g).sum() / I.sum()), float((I.sum(1) * g).sum() / I.sum())
    assert abs(xc - xo) < 0.5e-6 and abs(yc - yo) < 0.5e-6, ((xc, yc), (xo, yo))
    assert abs(cx) < 0.5e-6 and abs(cy) < 0.5e-6, (cx, cy)
    # Field reference = COMPOSITION of validated pieces on a fixed axis-centred
    # grid: production traced element (at the reference floor for finite-R
    # tilted carriers, test above) + EXACT angular-spectrum free legs.  The ray
    # reference through the whole system would omit the beam's diffraction over
    # the 5 mm legs; it is used here only for the landing and the focus rays.
    # Group 2's carrier is the one the chain publishes (the element is
    # insensitive to it: R off by 10 % moves its output by 1.6e-4).
    ref = _composition_reference(_E, dx, s1, gap, s2, fd, TC(R, L, M), r)
    rays_c = dict(rays, x=rays['x'] - xc, y=rays['y'] - yc)
    s = PI.score(F, env, r.dx, ref, rays_c, WXY, P_in=PI.power(env, dx))
    _check(s, CHAIN_TILT_BOUND, f'tilted chain R={R} N={N}')
    assert s['err'] < CHAIN_TILT_BOUND['field'], s['err']


def _composition_reference(E, dx, s1, gap, s2, fd, car1, r):
    st0, st1 = r.stages[0], r.stages[1]
    L1, M1 = st0['L_out'], st0['M_out']
    n1 = np.sqrt(1 - L1 * L1 - M1 * M1)
    car2 = TC(st1['R_in'], L1, M1, st0['x_c_out'] + gap * L1 / n1,
              st0['y_c_out'] + gap * M1 / n1)
    tr = dict(wavelength=LAM, dx=dx, n_workers=NW, **_PROD)
    E1 = np.asarray(la.apply_real_lens_traced(E, prescription=s1, carrier=car1, **tr))
    E1 = np.asarray(la.angular_spectrum_propagate(E1, gap, LAM, dx, bandlimit=False))
    E2 = np.asarray(la.apply_real_lens_traced(E1, prescription=s2, carrier=car2, **tr))
    st = r.stages[-1]
    return np.asarray(la.angular_spectrum_propagate_mft(
        E2, fd, LAM, dx, r.dx, np.asarray(r.field).shape[0], centre_out=(st['x_c'], st['y_c']),
        bandlimit=False))


# ---------------------------------------------------------------------------
# re_reference / aggregate (the pipeline's summation; G6 review F6): the FULL
# field is invariant, checked against an analytic field whose carrier eikonal
# is written independently of the library (tests/support.tilted_eikonal)
# ---------------------------------------------------------------------------
def _cf_mod():
    from lumenairy.propagators import carrier_field as CFm
    return CFm


def _abs_grid(N, dx, origin):
    g = PI.grid(N, dx)
    return np.meshgrid(g + origin[0], g + origin[1])


def _beam(X, Y, xb, yb, wx, wy):
    return np.exp(-((X - xb) ** 2 / wx ** 2 + (Y - yb) ** 2 / wy ** 2))


def _carrier_phase(X, Y, spec):
    W, _, _ = PI.tilted_eikonal(X, Y, spec.R, spec.tilt[0], spec.tilt[1], spec.centre[0],
                                spec.centre[1])
    return np.exp(1j * PI.K0 * (W + spec.piston))


# two beams, each on its own tilted finite-radius carrier (unequal x / y)
_RR_BEAMS = [dict(xb=40e-6, yb=-25e-6, wx=150e-6, wy=100e-6,
                  car=(40e-3, (60e-6, -20e-6), (0.004, -0.0025))),
             dict(xb=-30e-6, yb=35e-6, wx=110e-6, wy=140e-6,
                  car=(-55e-3, (-20e-6, 30e-6), (-0.003, 0.002)))]


def _rr_source(b, N=256, dx=4e-6, origin=(50e-6, -30e-6)):
    CFm = _cf_mod()
    spec = CFm.CarrierSpec(b['car'][0], b['car'][1], b['car'][2])
    X, Y = _abs_grid(N, dx, origin)
    env = _beam(X, Y, b['xb'], b['yb'], b['wx'], b['wy']).astype(np.complex128)
    return CFm.CarrierField(envelope=env, grid=CFm.FieldGrid((N, N), dx, dx, origin),
                            carrier=spec, wavelength=LAM)


def _rr_expected(b, N, dx, origin):
    CFm = _cf_mod()
    spec = CFm.CarrierSpec(b['car'][0], b['car'][1], b['car'][2])
    X, Y = _abs_grid(N, dx, origin)
    return _beam(X, Y, b['xb'], b['yb'], b['wx'], b['wy']) * _carrier_phase(X, Y, spec)


_RR_TARGET = dict(N=256, dx=3.3e-6, origin=(80e-6, -10e-6))


@pytest.mark.parametrize('which', [0, 1])
def test_re_reference_preserves_the_full_field(which):
    """Onto another tilted finite-radius carrier AND a new pitch AND a new
    origin: env_new * exp(i k C_new) must equal the analytic full field."""
    CFm = _cf_mod()
    b = _RR_BEAMS[which]
    to = CFm.CarrierSpec(45e-3 if which == 0 else -50e-3, (70e-6, -15e-6), (0.003, -0.002))
    t = _RR_TARGET
    tg = CFm.FieldGrid((t['N'], t['N']), t['dx'], t['dx'], t['origin'])
    out = la.re_reference(_rr_source(b), to, tg)
    X, Y = _abs_grid(t['N'], t['dx'], t['origin'])
    full = np.asarray(out.envelope) * _carrier_phase(X, Y, to)
    ref = _rr_expected(b, t['N'], t['dx'], t['origin'])
    err = PI.rel_l2(full, ref)
    assert err < 1e-6, err
    assert abs(PI.power(full, t['dx']) / PI.power(ref, t['dx']) - 1) < 1e-8


def test_aggregate_is_the_weighted_sum_of_full_fields():
    """Two fields on different tilted finite-radius carriers, weights (1, 0.7),
    onto a common carrier and grid: the full field is the weighted analytic
    sum, and aggregate is exactly re_reference + sum (linearity)."""
    CFm = _cf_mod()
    common = CFm.CarrierSpec(42e-3, (0.0, 0.0), (0.0, 0.0))
    t = _RR_TARGET
    tg = CFm.FieldGrid((t['N'], t['N']), t['dx'], t['dx'], t['origin'])
    src = [_rr_source(b) for b in _RR_BEAMS]
    agg = la.aggregate(src, common, tg, weights=[1.0, 0.7])
    X, Y = _abs_grid(t['N'], t['dx'], t['origin'])
    full = np.asarray(agg.field.envelope) * _carrier_phase(X, Y, common)
    ref = (_rr_expected(_RR_BEAMS[0], t['N'], t['dx'], t['origin'])
           + 0.7 * _rr_expected(_RR_BEAMS[1], t['N'], t['dx'], t['origin']))
    assert PI.rel_l2(full, ref) < 1e-6, PI.rel_l2(full, ref)
    parts = [np.asarray(la.re_reference(f, common, tg).envelope) for f in src]
    assert PI.rel_l2(np.asarray(agg.field.envelope), parts[0] + 0.7 * parts[1]) < 1e-12


# ---------------------------------------------------------------------------
# focus readouts against the exact ASM zoom of the same full field (F6)
# ---------------------------------------------------------------------------
_RO = dict(N=1024, dx=2e-6, R=-20e-3, dx_out=1e-6, N_out=256)


def _ro_field(L, M, x0, y0, wxy, paraxial=False):
    N, dx, R = _RO['N'], _RO['dx'], _RO['R']
    g = PI.grid(N, dx)
    X, Y = np.meshgrid(g, g)
    env = np.exp(-((X - x0) ** 2 / wxy[0] ** 2 + (Y - y0) ** 2 / wxy[1] ** 2))
    if paraxial:
        return env.astype(np.complex128), env * np.exp(1j * PI.K0 * (X ** 2 + Y ** 2) / (2 * R))
    W, _, _ = PI.tilted_eikonal(X, Y, R, L, M, x0, y0)
    return env.astype(np.complex128), env * np.exp(1j * PI.K0 * W)


def _ro_compare(out, E_full, z, centre_out):
    ref = np.asarray(la.angular_spectrum_propagate_mft(
        E_full, z, LAM, _RO['dx'], _RO['dx_out'], _RO['N_out'], centre_out=centre_out,
        bandlimit=False))
    out = np.asarray(out)
    return (PI.field_err(out, ref)[0], PI.rel_l2(np.abs(out) ** 2, np.abs(ref) ** 2),
            PI.power(out, _RO['dx_out']) / PI.power(ref, _RO['dx_out']))


@pytest.mark.parametrize('L,M,x0,y0', [(0.0, 0.0, 0.0, 0.0),
                                       (0.006, -0.004, 60e-6, -40e-6)],
                         ids=['on-axis', 'decentred-tilted'])
def test_exact_focus_readout_against_exact_zoom(L, M, x0, y0):
    """carrier_referenced_exact_focus_readout of a converging (R = -20 mm),
    elliptical beam to its focus, on axis and decentred + tilted (unequal
    x / y), against the exact band-limit-free ASM zoom of the same field."""
    R = _RO['R']
    _env, E = _ro_field(L, M, x0, y0, (0.30e-3, 0.20e-3))
    nz = np.sqrt(1 - L * L - M * M)
    centre_out = (x0 - R * L / nz, y0 - R * M / nz)       # the source point (focus)
    out = la.carrier_referenced_exact_focus_readout(
        E, R, abs(R), LAM, _RO['dx'], dx_out=_RO['dx_out'], N_out=_RO['N_out'],
        centre_out=centre_out, centre=(x0, y0), tilt=(L, M), bandlimit=False)
    ef, ei, p = _ro_compare(out, E, abs(R), centre_out)
    assert ef < READOUT_BOUND['exact'] and ei < READOUT_BOUND['exact'], (ef, ei)
    assert abs(p - 1) < 1e-4, p


@pytest.mark.parametrize('wxy,kw', [((0.30e-3, 0.30e-3), {}),
                                    ((0.30e-3, 0.20e-3), {'transport': 'sziklas'})],
                         ids=['circular-default', 'elliptical-sziklas'])
def test_paraxial_focus_readout_against_exact_zoom(wxy, kw):
    """carrier_referenced_focus_readout (envelope + paraxial carrier) of a
    converging beam on axis, against the exact ASM zoom of the full field it
    describes.  (The default Collins transport with an ELLIPTICAL beam gains
    2.4 % of power: KD.)"""
    R = _RO['R']
    env, E = _ro_field(0.0, 0.0, 0.0, 0.0, wxy, paraxial=True)
    out = la.carrier_referenced_focus_readout(env, R, abs(R), LAM, _RO['dx'],
                                              dx_out=_RO['dx_out'], N_out=_RO['N_out'],
                                              bandlimit=False, **kw)
    ef, ei, p = _ro_compare(out, E, abs(R), (0.0, 0.0))
    assert ef < READOUT_BOUND['paraxial'] and ei < READOUT_BOUND['paraxial'], (ef, ei)
    assert abs(p - 1) < 1e-3, p



# ---------------------------------------------------------------------------
# the production traced element does not depend on its carrier's TILT (G6
# re-check): why an L <-> M swap of the carrier is seen by one test only
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('R,L,M', TILT_R, ids=['R+80-L10-M-6', 'R-120-L-8-M12'])
def test_traced_production_output_independent_of_carrier_tilt(R, L, M):
    """Remap + ray density + full + rs 1: the carrier only references the
    phase; the tilt part changes the output by < 1e-5 (measured 1e-7 - 1e-6
    for L <-> M, -L, -M, no tilt) and the radius by ~1e-4 per 10 % (bound
    5e-4)."""
    cs = CASES['ss']
    N = 256
    dx = cs['span'] / N
    _env, E = _tilted_input(N, dx, R, L, M)

    def run(car):
        return np.asarray(TILTR_METHODS['traced_production'](E.copy(), cs['presc'], dx, car))
    a = run(TC(R, L, M))
    for car in (TC(R, M, L), TC(R, -L, M), TC(R, L, -M), TC(R, 0.0, 0.0)):
        assert PI.rel_l2(run(car), a) < 1e-5, car
    for car in (TC(1.1 * R, L, M), TC(0.9 * R, L, M)):
        assert PI.rel_l2(run(car), a) < 5e-4, car
