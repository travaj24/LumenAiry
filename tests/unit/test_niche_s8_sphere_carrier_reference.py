"""Regression pins for the chain-level EXACT-SPHERE carrier reference
(``propagate_traced_carrier_chain(carrier_reference='sphere')``, audit
AUDIT_TRACED_FROZEN_AMPLITUDE_2026_07_24 S8).

Why it exists: the carrier machinery references the paraxial PARABOLA
``r^2/(2R)`` while a traced element's ray launch / carrier eikonal references
the EXACT sphere ``S(R)``.  The two differ by ``+k r^4/(8R^3)``, which is
several radians at even a modest NA over a long carrier leg (design-willow:
+3.36 rad at r=w at the first group vertex, emitter NA 0.104 over 45.9 mm).
With ``preserve_input_phase=False`` the element re-imposes its own spherical
reference, so the chain's exit carries only the LAST group's own contribution
and the design's distributed correction is discarded (design-willow: +3.11 rad
r^4, 0.347 rad rms, best-focus EE6 79.7%).  With ``'remap'`` the residual IS
carried -- but then the parabola's spurious r^4 is carried too (+4.30 rad).
``carrier_reference='sphere'`` takes the parabola out of the hand-off so
the carried content is the physical residual; together with
``amplitude_model='ray_density'`` + ``preserve_input_phase='remap'`` the
design-willow exit lands on the full-train ray oracle's design floor (r^4 -0.13,
rms 0.015 vs the oracle's 0.018) and the focus on FWHM 3.55 um / EE3 88.4 /
EE6 99.3, dx-flat over N = 1024..4096.

These pins are CI-safe (synthetic singlet, no external assets):

* the conversion factor's analytic form, unit modulus, BOTH arms of the C9
  exact/taper switch (:data:`SPHERE_PARAB_CONVERSION_EXACT`, which ships
  ``True`` -- the historical ``cos^2`` band-limit taper is the fail-before,
  not the shipped path) and the collimated-carrier no-op;
* the mixed-convention-over-the-beam warning;
* the API guard;
* ``'parabola'`` (default) is byte-identical to omitting the kwarg;
* ``'sphere'`` is a NO-OP when the element discards the input phase
  (the measured design-willow property that made the earlier "conversion alone"
  experiments read as null results);
* ``'sphere'`` is EXACTLY equivalent (under ``'remap'``) to pre-referencing
  the input field to the exact sphere by hand -- i.e. it applies the
  conversion with the right sign at the right boundary.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators import carrier as CM
from lumenairy.propagators.carrier import _exact_sphere_eikonal, _sphere_parab_conversion

_WL = 1.31e-6
_K0 = 2.0 * np.pi / _WL


def _singlet(R1, R2, d, glass, ap, name='s'):
    surfaces = [
        {'radius': R1, 'glass_before': 'air', 'glass_after': glass,
         'conic': 0.0, 'radius_y': None, 'conic_y': None,
         'aspheric_coeffs': None, 'aspheric_coeffs_y': None},
        {'radius': R2, 'glass_before': glass, 'glass_after': 'air',
         'conic': 0.0, 'radius_y': None, 'conic_y': None,
         'aspheric_coeffs': None, 'aspheric_coeffs_y': None}]
    return {'name': name, 'aperture_diameter': ap,
            'surfaces': surfaces, 'thicknesses': [d]}


# --------------------------------------------------------------------------
# the conversion factor itself
# --------------------------------------------------------------------------

def test_conversion_factor_analytic_and_unit_modulus():
    """The factor is exactly ``exp(sign*i*k*(S(R) - r^2/2R))``; it is
    unit-modulus everywhere.

    Shipped (C9, ``SPHERE_PARAB_CONVERSION_EXACT = True``) that holds on the
    WHOLE grid.  The sample region below is the core, where the historical
    ``cos^2`` taper arm was identically 1 -- so this pin reads the same on
    both arms of the switch and does not encode either one."""
    N, dx, R = 128, 20e-6, -30e-3
    f = _sphere_parab_conversion((N, N), dx, _WL, R, +1)
    assert f.shape == (N, N)
    np.testing.assert_allclose(np.abs(f), 1.0, atol=1e-12)
    x = (np.arange(N) - N / 2) * dx
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    diff = _exact_sphere_eikonal((N, N), dx, dx, _WL, R) - r2 / (2.0 * R)
    r_safe = (abs(R) ** 3 * _WL / dx) ** (1.0 / 3.0)
    core = np.sqrt(r2) < 0.5 * r_safe          # both switch arms agree here
    np.testing.assert_allclose(f[core], np.exp(1j * _K0 * diff[core]),
                               rtol=0, atol=1e-9)
    # the -1 sign is the exact inverse
    g = _sphere_parab_conversion((N, N), dx, _WL, R, -1)
    np.testing.assert_allclose(f * g, 1.0, atol=1e-9)


def test_conversion_factor_band_limited_taper():
    """Beyond ``r_safe`` the factor rolls off to identity (1+0j), so the
    aliasing guard band carries no phase.

    2026-08-02 (niche C9): the taper is no longer the shipped behaviour -- the
    conversion is applied EXACTLY on the whole grid.  The assertion below is
    unchanged word for word; it is now scored on the FAIL-BEFORE arm
    (``SPHERE_PARAB_CONVERSION_EXACT = False``), which is the library state it
    was calibrated in.  The shipped state is asserted alongside rather than
    instead, so this file still pins BOTH sides of the switch.  Full record:
    ``docs/audits/D_WILLOW_FINAL_CLOSURE_2026_08_02.md`` and
    ``tests/unit/test_niche_c9_sphere_parab_exact_conversion.py``."""
    N, dx, R = 512, 40e-6, -8e-3
    r_safe = (abs(R) ** 3 * _WL / dx) ** (1.0 / 3.0)
    x = (np.arange(N) - N / 2) * dx
    rr = np.sqrt(x[None, :] ** 2 + x[:, None] ** 2)
    assert rr.max() > 1.2 * r_safe, 'test grid must reach past r_safe'
    _old = CM.SPHERE_PARAB_CONVERSION_EXACT
    try:
        CM.SPHERE_PARAB_CONVERSION_EXACT = False
        f = _sphere_parab_conversion((N, N), dx, _WL, R, +1)
        np.testing.assert_allclose(f[rr > r_safe], 1.0 + 0.0j, atol=1e-12)
        # ... and the shipped arm carries the exact phase out there instead.
        CM.SPHERE_PARAB_CONVERSION_EXACT = True
        g = _sphere_parab_conversion((N, N), dx, _WL, R, +1)
        np.testing.assert_allclose(np.abs(g), 1.0, atol=1e-12)
        assert np.abs(g[rr > r_safe] - 1.0).max() > 0.5, (
            'the shipped conversion must NOT be identity beyond r_safe')
        # the two agree exactly inside the old onset, so the change is
        # confined to the annulus
        core = rr < 0.75 * r_safe
        assert core.any()
        CM.SPHERE_PARAB_CONVERSION_EXACT = False
        assert np.array_equal(
            g[core], _sphere_parab_conversion((N, N), dx, _WL, R, +1)[core])
    finally:
        CM.SPHERE_PARAB_CONVERSION_EXACT = _old


@pytest.mark.parametrize('R', [np.inf, -np.inf, 0.0])
def test_conversion_none_for_collimated_or_degenerate(R):
    assert _sphere_parab_conversion((16, 16), 1e-5, _WL, R, +1) is None


def test_conversion_warns_when_band_limit_reaches_into_beam():
    """The band limit reaching into a beam that still carries power there is
    the fail-before's MIXED carrier convention over the skirt; warn.

    C9 made the conversion exact, so on the shipped path nothing is tapered
    -- the warning survives as the diagnostic that the geometry has entered
    the regime where the old taper arm WOULD have mixed conventions."""
    N, dx, R = 256, 40e-6, -4e-3
    r_safe = (abs(R) ** 3 * _WL / dx) ** (1.0 / 3.0)
    with pytest.warns(RuntimeWarning, match='band-limit radius'):
        _sphere_parab_conversion((N, N), dx, _WL, R, +1, w_beam=r_safe)
    with warnings.catch_warnings():
        warnings.simplefilter('error')          # no warning when comfortable
        _sphere_parab_conversion((N, N), dx, _WL, R, +1, w_beam=0.1 * r_safe)


def test_conversion_guard_tests_the_taper_ONSET_not_r_safe():
    """2026-07-31: the guard tests ``0.75*r_safe`` (where the cos^2 roll-off
    STARTS), not ``r_safe``.

    The old ``r_safe < 2*w`` form could not detect the case the warning's own
    message describes.  Design willow's last two carrier planes sit at
    ``r_safe = 2.18 w`` -- clear of that threshold, so silent -- while the
    taper ONSET is at 1.63 w, inside the beam, worth a measured 1.41 EE3
    points on the (-4,-2) congruence (docs/audits/
    APPROXIMATION_AUDIT_POST_C6_2026_07_31.md S2).

    The regime this pins is ``0.375 r_safe < w <= 0.5 r_safe``: warned about
    now, silent before.  Design willow sits at ``w = 0.459 r_safe``, inside it.

    2026-08-02 (niche C9): the TRIGGER is unchanged and so is everything this
    test measures; only the message was reworded (there is no taper to have an
    onset any more), so the ``match`` phrase moved from ``taper ONSET`` to the
    stable ``band-limit radius`` the sibling test above already uses.  No
    threshold, radius or assertion changed."""
    N, dx, R = 256, 40e-6, -4e-3
    r_safe = (abs(R) ** 3 * _WL / dx) ** (1.0 / 3.0)
    with pytest.warns(RuntimeWarning, match='band-limit radius'):
        _sphere_parab_conversion((N, N), dx, _WL, R, +1,
                                 w_beam=0.459 * r_safe)
    # ... and just outside it the guard is still silent, so the threshold
    # moved rather than being removed.
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _sphere_parab_conversion((N, N), dx, _WL, R, +1,
                                 w_beam=0.36 * r_safe)


def test_conversion_guard_is_warning_only():
    """The threshold change must not touch the returned factor -- only its
    detection."""
    N, dx, R = 256, 40e-6, -4e-3
    r_safe = (abs(R) ** 3 * _WL / dx) ** (1.0 / 3.0)
    quiet = _sphere_parab_conversion((N, N), dx, _WL, R, +1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loud = _sphere_parab_conversion((N, N), dx, _WL, R, +1,
                                        w_beam=0.459 * r_safe)
    assert np.array_equal(quiet, loud)


# --------------------------------------------------------------------------
# chain-level semantics
# --------------------------------------------------------------------------

@pytest.fixture(scope='module')
def _chain_setup():
    """A single-group chain with a NON-negligible parabola/sphere gap:
    R_in = 60 mm at w = 4.5 mm (NA 0.075) -> k w^4/(8 R^3) ~ 1.1 rad."""
    N, dx = 512, 30e-6
    w, R_in = 4.5e-3, 60e-3
    presc = _singlet(60.0e-3, -60.0e-3, 3.0e-3, 'N-BK7', 14.0e-3, 'sph')
    x = (np.arange(N) - N // 2) * dx
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    env = np.exp(-r2 / w ** 2).astype(np.complex128)
    gap = 0.0          # zero gap: the boundary conversion is then EXACTLY a
    #                    pre-reference of the input (no transport in between)
    return N, dx, R_in, w, presc, env, gap


def _run(setup, *, carrier_reference='parabola', env=None, **tkw):
    N, dx, R_in, w, presc, env0, gap = setup
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = la.propagate_traced_carrier_chain(
            env0 if env is None else env,
            [{'prescription': presc, 'gap_before': gap}],
            _WL, dx, r_in=R_in, ray_subsample=8, n_workers=1,
            carrier_reference=carrier_reference,
            traced_kwargs=dict(on_undersample='silent',
                               on_noncollimated='silent', **tkw))
    return np.asarray(res.field)


def test_chain_carrier_reference_guard(_chain_setup):
    with pytest.raises(ValueError, match='carrier_reference'):
        _run(_chain_setup, carrier_reference='exact-sphere')


def test_chain_default_is_validated_config_and_legacy_is_reachable(
        _chain_setup):
    """v5.29 default flip (audit S8): omitting every knob must be bit-for-bit
    the validated configuration (carrier_reference='sphere' + ray_density +
    'remap'; since S12 the chain also defaults remap_sampling='full' and
    fit_radius_beam_factor=2.0 -- both arms of this pin inherit those
    non-overridden defaults, so the equality tests the merge, not the full
    triple), and the documented LEGACY escape hatch
    (carrier_reference='parabola' + screen amplitude + preserve_input_phase
    =True) must be bit-for-bit the pre-flip chain."""
    N, dx, R_in, w, presc, env0, gap = _chain_setup
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        default = np.asarray(la.propagate_traced_carrier_chain(
            env0, [{'prescription': presc, 'gap_before': gap}], _WL, dx,
            r_in=R_in, ray_subsample=8, n_workers=1,
            traced_kwargs=dict(on_undersample='silent',
                               on_noncollimated='silent')).field)
    explicit = _run(_chain_setup, carrier_reference='sphere',
                    amplitude_model='ray_density',
                    preserve_input_phase='remap')
    assert np.array_equal(default, explicit)
    # the legacy escape hatch routes through the pre-flip branches (screen
    # amplitude, wave-pair phase, parabola hand-offs) and must therefore
    # differ from the new default on this setup -- guards against the
    # default merge silently not reaching the per-group calls
    legacy = _run(_chain_setup, carrier_reference='parabola',
                  amplitude_model='screen', preserve_input_phase=True)
    assert not np.array_equal(default, legacy)


def test_sphere_reference_is_noop_when_input_phase_discarded(_chain_setup):
    """With ``preserve_input_phase=False`` the element re-imposes its own
    spherical reference and ignores the input wavefront, so the conversion
    cannot change the result (design-willow: identical to 3 digits).  This is
    why 'conversion alone' experiments read as null results -- the fix needs
    the carry as well."""
    kw = dict(amplitude_model='ray_density', preserve_input_phase=False)
    a = _run(_chain_setup, carrier_reference='parabola', **kw)
    b = _run(_chain_setup, carrier_reference='sphere', **kw)
    num = np.linalg.norm(b - a)
    den = np.linalg.norm(a)
    assert num / den < 1e-9, num / den


#: THE 20 mm GAP OF THE TWO TESTS BELOW WRAPS (2026-12-16).  The input
#: window reaches 1.7 beam radii (w 4.5 mm, N 512 at 30 um), and the gap
#: before groups[0] reads 0.018 (a fraction 2.7e-5 of the power beyond the
#: transfer-function window): the default chain refuses it
#: (test_the_relay_gap_is_refused_by_the_window_guard_by_default).  Both
#: tests compare two chain configurations run on the same input, or the
#: final leg against a reference built from the chain's own post-gap exit,
#: so the gap's own error is common to both sides of every comparison: the
#: chains run under on_comoving_window='warn', and _gap_warned asserts that
#: the warning is the gap's (never the final leg's) and that its reading
#: stays under twice today's.
_GAP_READING_MAX = 0.036


def _gap_warned(rec):
    hit = [str(w.message) for w in rec
           if 'on_comoving_window' in str(w.message)]
    assert hit, 'the 20 mm gap no longer wraps: retire the window warn'
    assert all('gap before groups[0]' in m for m in hit), hit
    reads = [float(m.split('field error ')[1].split(' ')[0]) for m in hit
             if 'field error ' in m]
    assert reads and 1e-3 < max(reads) < _GAP_READING_MAX, reads


def test_the_relay_gap_is_refused_by_the_window_guard_by_default():
    """The 20 mm gap below (reading 0.018) is refused at defaults."""
    N, dx = 512, 30e-6
    w, R_in = 4.5e-3, 60e-3
    presc = _singlet(60.0e-3, -60.0e-3, 3.0e-3, 'N-BK7', 14.0e-3, 'sph2')
    x = (np.arange(N) - N // 2) * dx
    env = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2
                 ).astype(np.complex128)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(RuntimeError, match='on_comoving_window'):
            la.propagate_traced_carrier_chain(
                env, [{'prescription': presc, 'gap_before': 20e-3}], _WL, dx,
                r_in=R_in, ray_subsample=8, n_workers=1, final_distance=0.0,
                traced_kwargs=dict(on_undersample='silent',
                                   on_noncollimated='silent',
                                   amplitude_model='ray_density',
                                   preserve_input_phase=False))


@pytest.mark.parametrize('final_distance, sphere_frame', [
    (0.0, True),       # shipped: no final leg -- the exit conversion alone
    (15e-3, False),    # opt-out: parabola-frame final leg, convert-back
])
def test_sphere_reference_exit_conversion_is_physically_invariant(
        final_distance, sphere_frame, monkeypatch):
    """The EXIT-side conversion (sign -1) must be undone exactly wherever the
    chain returns to the parabola, so with the element ignoring the input
    phase the returned PHYSICAL field is the same for both references.
    Measured margin: 6e-16 here vs 5.9e-2 if the exit-side sign is flipped.

    Since 2026-12-05 the 'sphere' chain carries a plain final leg in the
    sphere frame (``CHAIN_FINAL_LEG_SPHERE_FRAME``): the leg transports the
    sphere-referenced envelope and converts at its OUTPUT, which is the
    accurate transport (the parabola-frame leg is the paraxial Fresnel
    propagation of the full field).  The two references then legitimately
    differ after a nonzero final distance -- measured 2.30e-3 here -- so the
    invariance is pinned where it must still hold: with no final leg (the
    exit conversion alone) and on the opt-out parabola-frame leg, whose
    convert-back must still cancel exactly."""
    monkeypatch.setattr(CM, 'CHAIN_FINAL_LEG_SPHERE_FRAME', sphere_frame)
    N, dx = 512, 30e-6
    w, R_in = 4.5e-3, 60e-3
    presc = _singlet(60.0e-3, -60.0e-3, 3.0e-3, 'N-BK7', 14.0e-3, 'sph2')
    x = (np.arange(N) - N // 2) * dx
    env = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2
                 ).astype(np.complex128)
    out = {}
    for cr in ('parabola', 'sphere'):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter('always')
            out[cr] = np.asarray(la.propagate_traced_carrier_chain(
                env, [{'prescription': presc, 'gap_before': 20e-3}],
                _WL, dx, r_in=R_in, ray_subsample=8, n_workers=1,
                carrier_reference=cr, final_distance=final_distance,
                on_comoving_window='warn',
                traced_kwargs=dict(on_undersample='silent',
                                   on_noncollimated='silent',
                                   amplitude_model='ray_density',
                                   preserve_input_phase=False)).field)
        _gap_warned(rec)
    rel = (np.linalg.norm(out['sphere'] - out['parabola'])
           / np.linalg.norm(out['parabola']))
    assert rel < 1e-10, rel


def test_sphere_chain_final_leg_matches_the_exact_reference():
    """The sphere chain WITH a 15 mm final leg (no longer pinned above) is
    scored against an EXACT reference: the final_distance = 0 exit envelope,
    Fourier-interpolated 4x, carrier re-attached on the fine grid, carried
    15 mm by the exact angular spectrum onto the chain's own output lattice.
    Measured (review of 2026-12-05): field rel L2 2.0e-4 for 'sphere' (the
    sphere-frame leg) against 1.97e-3 for 'parabola'.  Bars: sphere < 5e-4
    and at least 5x better than the parabola chain.

    The 20 mm gap before the group wraps and runs under
    on_comoving_window='warn' (_GAP_READING_MAX); its error does not enter
    the comparison, because the reference is built from the chain's own
    field after that gap, and the final leg itself must raise no window
    warning (_gap_warned)."""
    from lumenairy.propagators.carrier import (carrier_referenced_envelope,
                                               carrier_referenced_reconstruct)
    N, dx = 512, 30e-6
    w, R_in = 4.5e-3, 60e-3
    presc = _singlet(60.0e-3, -60.0e-3, 3.0e-3, 'N-BK7', 14.0e-3, 'sph2')
    x = (np.arange(N) - N // 2) * dx
    env = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2
                 ).astype(np.complex128)
    kw = dict(r_in=R_in, ray_subsample=8, n_workers=1,
              on_comoving_window='warn',
              traced_kwargs=dict(on_undersample='silent',
                                 on_noncollimated='silent',
                                 amplitude_model='ray_density',
                                 preserve_input_phase=False))
    groups = [{'prescription': presc, 'gap_before': 20e-3}]
    res = {}
    for cr, fd in (('ref', 0.0), ('sphere', 15e-3), ('parabola', 15e-3)):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter('always')
            res[cr] = la.propagate_traced_carrier_chain(
                env, groups, _WL, dx,
                carrier_reference='sphere' if cr == 'ref' else cr,
                final_distance=fd, **kw)
        # the gap wraps (see _GAP_READING_MAX); the final leg must not
        _gap_warned(rec)
    r0 = res.pop('ref')
    # exact reference: band-limited 4x interpolation of the fd = 0 ENVELOPE,
    # carrier re-attached where it is sampled, exact angular spectrum
    dx0 = float(np.atleast_1d(r0.dx)[0])
    e0 = carrier_referenced_envelope(np.asarray(r0.field), r0.R, _WL, dx0)
    n0 = e0.shape[0]
    F = np.fft.fftshift(np.fft.fft2(e0))
    up = 4
    Fp = np.zeros((up * n0, up * n0), dtype=complex)
    s = (up * n0 - n0) // 2
    Fp[s:s + n0, s:s + n0] = F
    e_f = np.fft.ifft2(np.fft.ifftshift(Fp)) * up * up
    E_f = carrier_referenced_reconstruct(e_f, r0.R, _WL, dx0 / up)
    errs = {}
    for cr, r in res.items():
        dxo = float(np.atleast_1d(r.dx)[0])
        out = np.asarray(r.field)
        ref = np.asarray(la.angular_spectrum_propagate_mft(
            E_f, 15e-3, _WL, dx0 / up, dxo, out.shape[0], bandlimit=False))
        c = np.vdot(out, ref) / np.vdot(out, out)
        errs[cr] = float(np.linalg.norm(c * out - ref) / np.linalg.norm(ref))
    assert errs['sphere'] < 5e-4, errs
    assert errs['sphere'] * 5.0 < errs['parabola'], errs


def test_sphere_reference_equals_prereferenced_input_under_remap(
        _chain_setup):
    """'sphere' must apply the (S - parabola) conversion with the RIGHT sign
    at the element boundary: with a zero gap it is exactly equivalent to
    handing the PARABOLA chain an input envelope pre-multiplied by the same
    band-limited factor.  A sign or reference error breaks this."""
    N, dx, R_in, w, presc, env0, gap = _chain_setup
    kw = dict(amplitude_model='ray_density', preserve_input_phase='remap')
    f = _sphere_parab_conversion((N, N), dx, _WL, R_in, +1)
    a = _run(_chain_setup, carrier_reference='sphere', **kw)
    b = _run(_chain_setup, carrier_reference='parabola', env=env0 * f, **kw)
    num = np.linalg.norm(b - a)
    den = np.linalg.norm(a)
    assert num / den < 1e-9, num / den
    # ... and it is NOT the same as leaving the parabola in place (the
    # conversion actually does something at this NA)
    c = _run(_chain_setup, carrier_reference='parabola', **kw)
    assert np.linalg.norm(c - a) / den > 1e-3, (
        np.linalg.norm(c - a) / den)
