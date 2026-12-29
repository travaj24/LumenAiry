"""Tilted chain carriers -- niche D1 (roadmap
ROADMAP_DESIGN_WILLOW_FULL_CONFIGURATION_2026_07_27 P1a).

Why it exists.  ``propagate_traced_carrier_chain`` reduced every hand-off to a
scalar sphere (``R = float(R_carrier)``), so a tilted congruence
``W = S_R(r) + L x + M y`` could not be carried chain-level even though the
ELEMENT already accepted an arbitrary ``W``.  A +-46 mrad DOE order therefore
had no way to be carried as its own congruence: its residual after the (scalar)
carrier is the FULL split angle, 2.3x outside the documented
``_NONCOLLIMATED_RESID_THRESH = 0.02 rad`` envelope, and the traced correction
is applied to a reference the beam does not follow.

``r_in=TiltedCarrier(R, L, M)`` carries ``(R, L, M)`` plus the chief-ray
position instead.  The state is closed under the group transfer -- ``R`` by
the paraxial wavefront Moebius law, and the CHIEF RAY ``(x_c, y_c, L, M)`` by
an EXACT ray trace through that group's own surfaces (niche C3, 2026-07-30;
see ``_group_chief_transfer``, which keeps the lumped paraxial ABCD only as
its paraxial limit and as a fall-back for a group that cannot be traced) --
and, in the chief-ray-tracking frame, the ENVELOPE transport is the untouched
scalar code, which is what makes the ``L = M = 0`` path byte-identical.

Everything here is SELF-CONTAINED (synthetic N-BK7 singlets built inline, no
prescription asset) and every physical claim is checked against an inline
oracle that does not share code with the chain: an exact meridional ray trace
through the real spherical surfaces, the measured WAVE centroid, and the group
ABCD.

Pins, in order:

* the ``TiltedCarrier`` eikonal / gradient are ANALYTIC (and strictly better
  than the pre-existing ndarray-carrier route, whose gradient is a finite
  difference sampled nearest-neighbour);
* ``_tilt_obliquity`` is the exact ``1/cos(theta)``, whose ``z L^3/2``
  correction is the whole reason the wave centroid lands on the ray trace;
* ``L = M = 0`` reproduces the scalar chain to <= 1e-10 * scale (the shipped
  design-willow acceptance cannot move);
* the per-group chief-ray closure reproduces a WHOLE-SYSTEM exact ray trace at
  every intermediate plane (measured residual 0.0), where the lumped paraxial
  ABCD it replaced read 0.044 um out at gA and 0.288 um at gB;
* a 46 mrad congruence through a 2-group relay lands on the EXACT meridional
  ray trace and reaches the same diffraction-limited spot the on-axis run
  does, while the scalar chain fed the same physical field, every guard at
  its default, is REFUSED at chain entry by the multi-congruence gate (a
  disposition, not a number: until 2026-12-09 this file pinned a "smear"
  that was the readings of an identically zero tile -- see
  ``test_scalar_chain_with_every_guard_at_its_default_is_refused_at_entry``);
* energy is conserved;
* the per-order residual angular spread is inside the 0.02 rad envelope
  (tilted) and outside it (scalar) -- the point of the whole exercise.
"""
from __future__ import annotations

import contextlib
import dataclasses
import warnings

import numpy as np
import pytest

import lumenairy as la
import lumenairy.elements as _elements
from lumenairy.elements._lens_traced import (
    _NONCOLLIMATED_RESID_THRESH,
    _carrier_residual_rms,
    _compute_carrier,
    _input_beam_amp_radius,
)
from lumenairy.propagators.carrier import (
    _group_abcd,
    _group_chief_transfer,
    _shift_envelope,
    _tilt_obliquity,
)
from lumenairy.raytrace import RayBundle, Surface, make_ray, trace
from lumenairy.raytrace.trace import surfaces_from_prescription

# The relay itself (constants, prescriptions, paraxial state, exact chief
# ray) is defined ONCE in tests/support/niche_d1_relay.py and re-exported
# here, so importers of this module still find every name.
from tests.support.niche_d1_relay import (  # noqa: E402,F401
    _DX, _DXO, _GAP, _K0, _N, _NO, _TILT, _TKW, _TKW_SCALAR, _W_IN, _WL,
    _exact_chief_height, _gauss_env, _paraxial_state, _relay_prescriptions,
    _relay_surfaces, _singlet,
)


_FLAT = dict(radius=np.inf, conic=0.0, semi_diameter=np.inf,
             glass_before='air', glass_after='air', is_mirror=False)


def _chief_state(surfaces, x=0.0, y=0.0, L=0.0, M=0.0):
    """``(x, y, L, M)`` of ONE exactly-traced ray at the end of ``surfaces``,
    angles as direction cosines (what :func:`make_ray` takes and what the chain
    carries)."""
    r = trace(make_ray(x, y, L, M, wavelength=_WL), surfaces, _WL).image_rays
    return (float(r.x[0]), float(r.y[0]), float(r.L[0]), float(r.M[0]))


def _leg_surfaces(presc, pre=0.0, post=0.0):
    """``pre`` metres of air, one GROUP, ``post`` metres of air, ending on a
    flat plane -- so a single exact trace covers a whole gap+group+leg chain
    and can be compared with the chain's own composed bookkeeping.

    ``post = pre = 0`` is the group's front-vertex -> back-vertex transfer, the
    plane pair the chain's per-group closure is stated on."""
    sf = surfaces_from_prescription(presc)
    sf[-1] = dataclasses.replace(sf[-1], thickness=float(post))
    sf = sf + [Surface(thickness=0.0, label='img', **_FLAT)]
    if pre:
        sf = [Surface(thickness=float(pre), label='entry', **_FLAT)] + sf
    return sf


def _exact_ray_centroid(gA, gB, tilt, image_distance, n=15):
    """Gaussian-weighted meridional ray centroid -- the geometric analogue of
    the wave centroid (it carries the coma-side weighting the single chief ray
    does not)."""
    xs = np.linspace(-2.0 * _W_IN, 2.0 * _W_IN, n)
    surfs = _relay_surfaces(gA, gB, image_distance)
    hits, wgt = [], []
    for xe in xs:
        r = trace(make_ray(float(xe), 0.0, tilt, 0.0, wavelength=_WL),
                  surfs, _WL).image_rays
        if np.isfinite(r.x[0]):
            hits.append(float(r.x[0]))
            wgt.append(np.exp(-2.0 * xe ** 2 / _W_IN ** 2))
    hits, wgt = np.asarray(hits), np.asarray(wgt)
    return float((hits * wgt).sum() / wgt.sum())


def _exact_ray_rms_radius(gA, gB, tilt, image_distance, n=61):
    """Gaussian-weighted GEOMETRIC rms spot radius from a 2-D exact skew ray
    trace -- the independent oracle for how much of the wave spot's width is
    the relay's own aberration rather than diffraction (niche C5)."""
    t = np.linspace(-2.5 * _W_IN, 2.5 * _W_IN, n)
    X, Y = np.meshgrid(t, t)
    wq = np.exp(-2.0 * (X ** 2 + Y ** 2) / _W_IN ** 2).ravel()
    N0 = np.sqrt(1.0 - tilt ** 2)
    rb = RayBundle(x=X.ravel().copy(), y=Y.ravel().copy(),
                   z=np.zeros(X.size), L=np.full(X.size, float(tilt)),
                   M=np.zeros(X.size), N=np.full(X.size, N0),
                   wavelength=_WL, alive=np.ones(X.size, bool),
                   opd=np.zeros(X.size))
    ir = trace(rb, _relay_surfaces(gA, gB, image_distance), _WL,
               output_filter='last').image_rays
    ok = (np.asarray(ir.alive) & np.isfinite(np.asarray(ir.x))
          & np.isfinite(np.asarray(ir.y)))
    xx, yy, ww = np.asarray(ir.x)[ok], np.asarray(ir.y)[ok], wq[ok]
    cx = float((xx * ww).sum() / ww.sum())
    cy = float((yy * ww).sum() / ww.sum())
    r2 = float((((xx - cx) ** 2 + (yy - cy) ** 2) * ww).sum() / ww.sum())
    return float(np.sqrt(r2))


def _spot(field, dx_out, centre_abs):
    """(absolute centroid, x FWHM, encircled fraction within 25 um, window
    power) of a focal field on a grid centred at ``centre_abs``."""
    inten = np.abs(np.asarray(field)) ** 2
    tot = float(inten.sum())
    n = inten.shape[-1]
    ax = (np.arange(n) - n / 2) * dx_out
    cx = float((inten.sum(axis=0) * ax).sum() / tot)
    cy = float((inten.sum(axis=1) * ax).sum() / tot)
    row = inten[np.unravel_index(np.argmax(inten), inten.shape)[0]]
    idx = np.where(row >= 0.5 * row.max())[0]
    fwhm = float(idx[-1] - idx[0] + 1) * dx_out
    rr = np.hypot(ax[None, :] - cx, ax[:, None] - cy)
    return (centre_abs + cx, fwhm, float(inten[rr <= 25e-6].sum() / tot),
            tot * dx_out * dx_out)


# ===========================================================================
# 1.  the TiltedCarrier spec itself
# ===========================================================================

def test_tilted_carrier_eikonal_and_gradient_are_analytic():
    """The EXACT displaced-point-source eikonal about ``(x0, y0)``, with the
    gradient its exact derivative -- checked against the closed form and
    against a finite difference of ``W`` itself.

    UPDATED 2026-07-30 (niche C5).  This used to pin ``W = S_R(rho) + L u +
    M v`` -- an on-axis sphere with a linear ramp ADDED, which is not a
    solution of the eikonal equation.  See ``TiltedCarrier`` and
    ``tests/unit/test_niche_c5_exact_tilted_reference.py`` for the
    replacement and the measurement that forced it."""
    n, dx, R = 64, 20e-6, -30e-3
    L, M, x0, y0 = 0.046, -0.017, 1.3e-4, -2.1e-4
    ax = (np.arange(n) - n / 2) * dx
    Y, X = np.meshgrid(ax, ax, indexing='ij')
    spec = la.TiltedCarrier(R, L, M, x0, y0)
    W, grad, wfn = _compute_carrier(spec, None, _WL, dx, X, Y)
    u, v = X - x0, Y - y0
    N = np.sqrt(1.0 - L * L - M * M)
    # THE REFERENCE IS RATIONALIZED, and at this tolerance it has to be
    # (VERIFY_ARCHITECTURE F10/P2-7, adjudicated 2026-08-12).  Written as
    # ``-(sqrt(uu^2+vv^2+R^2) - |R|/N)`` this reference carries its OWN
    # catastrophic cancellation -- measured 2.45e-18 m against a 60-digit
    # decimal oracle, i.e. 2.5x LOOSER than the atol=1e-18 it was policing
    # with.  The assertion only passed because both sides made the same
    # error.  The difference of squares collapses analytically (the R^2/N^2
    # terms cancel against R^2 because N^2 = 1 - L^2 - M^2), so the
    # cancellation-free reference below is EXACTLY the same function:
    rho = np.sqrt((u + R * L / N) ** 2 + (v + R * M / N) ** 2 + R * R)
    ref = -((u * u + v * v + 2.0 * R * (L * u + M * v) / N)
            / (rho + abs(R) / N))
    np.testing.assert_allclose(W, ref, rtol=0, atol=1e-18)

    # ... and the rationalized reference is the ACCURATE one.  Oracle: the
    # same closed form in 60-digit decimal arithmetic.  Measured on this
    # fixture: subtraction 2.453e-18 m, rationalized 6.776e-21 m, 362x.
    import decimal
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        D = decimal.Decimal
        Nn = (D(1) - D(L) * D(L) - D(M) * D(M)).sqrt()
        e_sub = e_rat = 0.0
        for i, j in ((0, 0), (0, 1), (10, 20), (32, 32), (63, 63), (5, 50)):
            a = D(float(u[i, j])) + D(R) * D(L) / Nn
            b = D(float(v[i, j])) + D(R) * D(M) / Nn
            exact = float(-((a * a + b * b + D(R) * D(R)).sqrt()
                            - abs(D(R)) / Nn))
            sub = -(float(rho[i, j]) - abs(R) / N)
            e_sub = max(e_sub, abs(sub - exact))
            e_rat = max(e_rat, abs(float(ref[i, j]) - exact))
    assert e_rat < e_sub / 50.0, (
        f"the rationalized reference ({e_rat:.3e} m) does not decisively "
        f"beat the subtraction form ({e_sub:.3e} m) against a 60-digit "
        f"oracle -- one of the two forms has regressed")
    assert e_rat < 1e-19, (
        f"the reference itself is only good to {e_rat:.3e} m, which is not "
        f"tight enough to police an atol of 1e-18")
    assert abs(wfn(np.array([x0]), np.array([y0]))[0]) < 1e-18   # W(x0,y0)=0
    # the chief ray leaves (x0, y0) along EXACTLY (L, M)
    _g0 = grad(np.array([x0]), np.array([y0]))
    np.testing.assert_allclose(_g0[0], L, rtol=1e-14)
    np.testing.assert_allclose(_g0[1], M, rtol=1e-14)
    # fail-before: the superseded sphere-plus-ramp form is a DIFFERENT
    # function -- 0.078 waves over this (deliberately small, 1.28 mm) grid,
    # and 2.5 waves within one beam radius on design willow's last coarse leg
    _old = -(np.sqrt(u ** 2 + v ** 2 + R * R) - abs(R)) + L * u + M * v
    assert np.abs(W - _old).max() / _WL == pytest.approx(0.0775, rel=0.05)
    h = 1e-9
    xq, yq = np.array([3e-4]), np.array([-1e-4])
    gx, gy = grad(xq, yq)
    np.testing.assert_allclose(
        gx, (wfn(xq + h, yq) - wfn(xq - h, yq)) / (2 * h), rtol=2e-6)
    np.testing.assert_allclose(
        gy, (wfn(xq, yq + h) - wfn(xq, yq - h)) / (2 * h), rtol=2e-6)


def test_tilted_carrier_collimated_is_the_pure_tilted_plane():
    """``R = +/-inf`` must give ``W = L u + M v`` with a CONSTANT gradient --
    not the all-NaN ``inf - inf`` sentinel that silently disables the engage
    test (the trap the scalar branch documents)."""
    n, dx = 32, 20e-6
    ax = (np.arange(n) - n / 2) * dx
    Y, X = np.meshgrid(ax, ax, indexing='ij')
    for R in (np.inf, -np.inf):
        W, grad, _ = _compute_carrier(la.TiltedCarrier(R, 0.046, -0.01),
                                      None, _WL, dx, X, Y)
        assert np.isfinite(W).all()
        np.testing.assert_allclose(W, 0.046 * X - 0.01 * Y, atol=1e-18)
        gx, gy = grad(np.array([1e-4, -2e-4]), np.array([0.0, 3e-4]))
        np.testing.assert_allclose(gx, 0.046, atol=1e-15)
        np.testing.assert_allclose(gy, -0.01, atol=1e-15)


def test_tilted_carrier_beats_the_equivalent_ndarray_wavefront():
    """The element also accepts an ``ndarray`` W, but that branch can only ever
    be as good as the grid: it differentiates by ``np.gradient`` (central
    difference of step ``dx``) and then samples that derivative field
    BILINEARLY.  The analytic spec is exact everywhere -- including OFF the
    grid lattice, which is exactly where the Newton entrance heights land.

    Both errors are policed against a DERIVED bar, not a recorded number.  For
    the tilted sphere the exact gradient is ``g(x) = -uu/s`` with
    ``uu = x + R L / N`` and ``s = sqrt(uu^2 + R^2)``, so
    ``g'' = 3 R^2 uu / s^5``, and the two discretisations contribute

        central difference    (dx^2 / 6) |g''|
        linear interpolation  (dx^2 / 8) |g''|

    i.e. ``|err| <= (7/24) dx^2 max|g''|`` over the query's own cell.  The
    band is checked on a 4x refinement ladder, which IS the O(dx^2) statement
    without a fragile measured ratio in it.

    History.  This arm used to read ``err_ndarray > 1e-5`` as a fail-before
    pin, because the branch sampled NEAREST-NEIGHBOUR through a TRUNCATING
    index -- a half-pixel error LINEAR in dx (measured 3.324e-04 on this
    fixture, 4.3 decades worse than the bilinear sampler).  Audit 2026-09-11
    T12 replaced that lookup, so the pin is restated as the property that now
    holds: the analytic spec is EXACT, the ndarray spec is discretisation-
    limited, TiltedCarrier is still no worse, and neither can regress without
    leaving the derived band (a return to nearest-neighbour overshoots the
    upper bar by four decades).
    """
    n, dx, R, L = 64, 20e-6, -30e-3, 0.046
    spec = la.TiltedCarrier(R, L, 0.0)
    xq = np.array([0.37 * dx, 4.5 * dx])          # deliberately off-lattice
    yq = np.zeros_like(xq)
    # niche C5: the exact congruence's own gradient (its source projection
    # sits at -R L / N), not the superseded sphere-plus-ramp one
    _N = np.sqrt(1.0 - L ** 2)
    _uu = xq + R * L / _N
    exact = -_uu / np.sqrt(_uu ** 2 + R * R)

    for k in (1, 2, 4):                           # dx = 20 / 10 / 5 um
        nk, dxk = n * k, dx / k
        ax = (np.arange(nk) - nk / 2) * dxk
        Y, X = np.meshgrid(ax, ax, indexing='ij')
        W, grad_a, _ = _compute_carrier(spec, None, _WL, dxk, X, Y)
        _, grad_n, _ = _compute_carrier(np.asarray(W), None, _WL, dxk, X, Y)
        # the analytic congruence is closed form: exact, at every rung
        np.testing.assert_allclose(grad_a(xq, yq)[0], exact, rtol=1e-12)
        err_a = np.abs(grad_a(xq, yq)[0] - exact)
        err_n = np.abs(grad_n(xq, yq)[0] - exact)
        # max |g''| over the cell the query sits in (+-1 pixel)
        xc = np.concatenate([xq - dxk, xq, xq + dxk])
        uc = xc + R * L / _N
        g2 = np.abs(3.0 * R * R * uc
                    / np.sqrt(uc ** 2 + R * R) ** 5).reshape(3, -1).max(0)
        bar = (7.0 / 24.0) * dxk * dxk * g2
        assert (err_n <= 1.5 * bar).all(), (
            f'dx={dxk:g}: ndarray gradient error {err_n} exceeds the derived '
            f'O(dx^2) discretisation bar {bar} -- the sampler has regressed '
            f'(nearest-neighbour reads ~3.3e-04 here)')
        assert (err_n >= 0.3 * bar).all(), (
            f'dx={dxk:g}: ndarray gradient error {err_n} is BELOW the '
            f'discretisation floor {bar} that np.gradient + bilinear '
            f'interpolation must have -- the branch is no longer measuring '
            f'what this test thinks it measures')
        # and the analytic spec is still no worse than the sampled one
        assert err_a.max() <= err_n.max()


def test_tilted_carrier_guards():
    ax = (np.arange(8) - 4) * 1e-5
    Y, X = np.meshgrid(ax, ax, indexing='ij')
    with pytest.raises(ValueError, match='own focus'):
        _compute_carrier(la.TiltedCarrier(0.0, 0.1), None, _WL, 1e-5, X, Y)
    assert la.TiltedCarrier(1.0).is_tilted is False
    assert la.TiltedCarrier(1.0, 0.0, 0.0, 1e-9).is_tilted is True


# ===========================================================================
# 2.  the analytic transport pieces
# ===========================================================================

def test_tilt_obliquity_is_exact_secant_not_the_paraxial_one():
    """``1/sqrt(1-L^2-M^2)``: the ``z L^3/2`` term it adds to the chief-ray
    advance is what puts the wave centroid on the ray trace (measured 2.73 um
    on the D1 single-group case, 0.15 of the spot FWHM)."""
    for th in (0.0, 5e-3, 0.046, 0.3):
        L, M = np.sin(th) * 0.6, np.sin(th) * 0.8
        assert _tilt_obliquity(L, M, 'fn') == pytest.approx(
            1.0 / np.cos(th), rel=1e-14)
    # paraxial limit, and the cubic term is the whole correction
    L = 0.046
    assert _tilt_obliquity(L, 0.0, 'fn') - 1.0 == pytest.approx(
        0.5 * L ** 2, rel=2e-3)
    with pytest.raises(ValueError, match='DIRECTION COSINES'):
        _tilt_obliquity(0.8, 0.7, 'fn')


def test_shift_envelope_is_exact_for_a_band_limited_envelope():
    """Sub-pixel, band-limited and lossless -- the hand-off relies on it to
    place the beam at its physical position without quantising the offset."""
    n, dx, w = 128, 5e-6, 6e-5
    ax = (np.arange(n) - n / 2) * dx
    env = np.exp(-(ax[None, :] ** 2 + ax[:, None] ** 2) / w ** 2
                 ).astype(np.complex128)
    s = 3.37 * dx
    out = _shift_envelope(env, s, 0.0, dx)
    ref = np.exp(-((ax[None, :] - s) ** 2 + ax[:, None] ** 2) / w ** 2)
    np.testing.assert_allclose(np.abs(out), ref, atol=1e-9)
    back = _shift_envelope(out, -s, 0.0, dx)
    np.testing.assert_allclose(back, env, atol=1e-12)
    assert np.array_equal(_shift_envelope(env, 0.0, 0.0, dx), env)


# ===========================================================================
# 3.  the byte-identity pin -- the shipped acceptance must not move
# ===========================================================================

@pytest.mark.parametrize('final_distance', [0.0, 8e-3])
def test_zero_tilt_reproduces_the_scalar_chain(final_distance):
    """``TiltedCarrier(R, 0, 0)`` REDUCES to the scalar path: the new entry
    point must not perturb the shipped scalar default.  A 2-group relay with a
    gap and a final leg, compared with a TOLERANCE (<= 1e-10 * scale) rather
    than array_equal, since both arms are live FFT work.  (Measured margin
    here: exactly 0.)

    WHAT THIS DOES NOT COVER (niche C1 item 2, 2026-07-30).
    ``_parse_chain_carrier(TiltedCarrier(R, 0.0, 0.0), fn)`` reports
    ``tilted=False``, so both arms below are literally the SAME code path and
    the zero margin says nothing at all about the tilted branch -- not about
    the tilted transport, not about the obliquity piston, not about the
    chief-ray bookkeeping.  That is deliberate and it is this test's whole
    scope: the REDUCTION.  The tilted branch itself is pinned by
    ``test_tilted_relay_lands_on_the_exact_ray_trace`` /
    ``test_chief_ray_closure_matches_the_exact_chief_trace`` here (meridional)
    and by ``tests/unit/test_niche_c1_consolidation.py``'s SKEW pins, which
    score a
    (44, 26) mrad congruence against an exact skew ray trace and demonstrate a
    fail-before for each of the three mechanisms."""
    n, dx, w, R_in = 512, 30e-6, 4.5e-3, 60e-3
    presc = _singlet(60e-3, -60e-3, 3e-3, 'N-BK7', 14e-3, 'p')
    env = _gauss_env(n, dx, w)
    groups = [{'prescription': presc, 'gap_before': 20e-3},
              {'prescription': presc, 'gap_before': 10e-3}]
    kw = dict(ray_subsample=8, n_workers=1, final_distance=final_distance,
              traced_kwargs=_TKW)
    # The relay's first gap wraps (2026-12-16): the window reaches 1.7 beam
    # radii and the gap before groups[0] reads 0.018, so the default chain
    # refuses it (asserted below).  The subject is the identity of two
    # spellings of the same carrier, so both run under
    # on_comoving_window='warn', the warning named and its reading bounded at
    # twice today's.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(RuntimeError, match='on_comoving_window'):
            la.propagate_traced_carrier_chain(env, groups, _WL, dx,
                                              r_in=R_in, **kw)
    kw['on_comoving_window'] = 'warn'
    # The no-answer stencil warning (s1-lattice-amplitude) fires on this
    # relay's second group at rs 8 -- 2100 mixed-stencil pixels against 2407
    # no-answer nodes -- because the exit field at that edge reaches
    # 1.215e-02 of its peak amplitude (measured, edge_amplitude_over_peak
    # 0.012147; tolerance 1e-3).  Expected with exactly that level.
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter('always')
        with _named_warnings((_W_RD_NO_ANSWER_EDGE, _W_WINDOW),
                             'zero-tilt reduction'):
            a = la.propagate_traced_carrier_chain(env, groups, _WL, dx,
                                                  r_in=R_in, **kw)
            b = la.propagate_traced_carrier_chain(
                env, groups, _WL, dx, r_in=la.TiltedCarrier(R_in, 0.0, 0.0),
                **kw)
    reads = _window_reads(wrec)
    assert reads and 1e-3 < max(reads) < 0.036, reads
    A, B = np.asarray(a.field), np.asarray(b.field)
    assert A.shape == B.shape and A.dtype == B.dtype
    margin = float(np.abs(A - B).max())
    assert margin <= 1e-10 * float(np.abs(A).max()), margin
    # and no tilt bookkeeping leaks into the scalar result contract.  Pinned
    # as "the tilt keys are absent, and the two runs agree on the key set"
    # rather than as a closed list: niche C3 added the per-leg
    # ``gap_*`` transport diagnostics to EVERY stage, and a closed list makes
    # any future scalar-side diagnostic look like a tilt leak.
    assert len(a.stages) == len(b.stages) == 2
    _TILT_KEYS = {'L_out', 'M_out', 'x_c_out', 'y_c_out', 'L', 'M', 'x_c',
                  'y_c'}
    for sa, sb in zip(a.stages, b.stages):
        assert set(sa) == set(sb)
        assert {'name', 'R_in', 'R_out', 'dx', 'w', 'power'} <= set(sa)
        assert not (set(sa) & _TILT_KEYS)


# ===========================================================================
# 4.  the 46 mrad relay -- position, spot, energy, residual
# ===========================================================================

@pytest.fixture(scope='module')
def _relay():
    gA, gB = _relay_prescriptions()
    st = _paraxial_state(gA, gB, _TILT)
    x_exact = _exact_chief_height(gA, gB, _TILT, st['fd'])
    x_ray_centroid = _exact_ray_centroid(gA, gB, _TILT, st['fd'])
    env = _gauss_env()
    groups = [{'prescription': gA, 'gap_before': 0.0},
              {'prescription': gB, 'gap_before': _GAP}]
    return dict(gA=gA, gB=gB, st=st, x_exact=x_exact,
                x_ray_centroid=x_ray_centroid, env=env, groups=groups)


# 2026-12-04: the SCALAR arm below (a 46 mrad field carried on an untilted
# carrier) is the deliberately mis-referenced configuration this file pins as
# the "smear".  Its readings were taken with the historical remap arithmetic,
# which bilinearly ATTENUATED the untracked residual tilt (power loss) and so
# kept the misplaced light inside the readout window.  With the default
# remap_interp='field' that light is conserved and the readout's containment
# guard refuses the run -- the right verdict for a mis-referenced chain, but
# not the comparison this file documents -- so the scalar arm states the
# historical arithmetic explicitly.
# 2026-12-05 NEW DEFAULT NUMBER (refactor rule): with the default transport
# (field, quintic B-spline since audit D4) the scalar chain lands the spot with
# the tilted chain's own FWHM (1.92e-05 m both) -- but NOT its profile: field
# relative L2 0.419 against the carrier-arm field, 0.556 of the power in the
# window (refactor 1b review condition 7; it was a strict xfail here).
# 2026-12-09: neither scalar-arm readout is asserted in this file any more
# (see test_scalar_chain_with_every_guard_at_its_default_is_refused_at_entry);
# the phasor transport stays only for the per-order residual test, which
# reads the group fronts.
# _TKW_SCALAR (the phasor transport) is defined in the support module.

# 2026-12-09 (ledger s1-opl-upsample, ruling on the d1 scalar arm): EVERY
# warning a chain call in this file may emit is NAMED here, and a call that
# emits anything else fails.  Until then ``_run_chain`` ran under a blanket
# ``warnings.simplefilter('ignore')``, which hid all of the following (each
# measured on 1d31cbc6 and on the s1-opl-upsample head):
#   tilted arm   -- _W_CHIEF_OFF_AXIS, _W_APERTURE (x2), _W_PARAXIAL_READOUT;
#   on-axis arm  -- _W_APERTURE (x2), _W_LSTSQ_QR (1-2), _W_PARAXIAL_READOUT;
#   scalar arm   -- _W_OUTSIDE_ENVELOPE (x3), _W_TILT, _W_SZIKLAS_FRAME,
#                   _W_APERTURE (x2), _W_READOUT_UNMEASURABLE, and, with the
#                   readout window waived, a UserWarning that the window leaves
#                   the faithful zone of the discrete transform; on the default
#                   transport also _W_RD_ENERGY (x2: the ray-density energy
#                   self-check FAILED, exit / aperture-transmitted power 0.77
#                   and 0.74).  With every guard at its default the scalar arm
#                   emits NONE of these: it is refused at chain entry first.
_W_APERTURE = (UserWarning, r'prescription aperture\(s\) exceed the simulation grid')
_W_PARAXIAL_READOUT = (RuntimeWarning, r'PARAXIAL read-out drops k z')
_W_CHIEF_OFF_AXIS = (RuntimeWarning, r"chief ray sits .* off the OPTICAL AXIS")
_W_LSTSQ_QR = (RuntimeWarning, r'deterministic least-squares: the Gram matrix screened as numerically '
                               r'singular')
_W_OUTSIDE_ENVELOPE = (RuntimeWarning, r'OUTSIDE the single-congruence envelope')
_W_TILT = (RuntimeWarning, r'tilt_aware_rays=False with a non-trivial single-beam input tilt')
_W_SZIKLAS_FRAME = (RuntimeWarning, r"outside the SZIKLAS-SIEGMAN FRAME's validity")
_W_READOUT_UNMEASURABLE = (RuntimeWarning, r"paraxial read-out's dropped phase is NOT MEASURABLE")
_W_RD_ENERGY = (RuntimeWarning, r"amplitude_model='ray_density' energy self-check FAILED")
_W_RD_NO_ANSWER_EDGE = (RuntimeWarning, r"ray_subsample=8: 2100 exit pixel\(s\) .*no answer.* reaches "
                                        r"1\.215e-02 of its peak amplitude")
_EXPECT_TILTED = (_W_CHIEF_OFF_AXIS, _W_APERTURE, _W_PARAXIAL_READOUT)
_EXPECT_ON_AXIS = (_W_APERTURE, _W_LSTSQ_QR, _W_PARAXIAL_READOUT)
_EXPECT_SCALAR = (_W_OUTSIDE_ENVELOPE, _W_TILT, _W_SZIKLAS_FRAME, _W_APERTURE,
                  _W_READOUT_UNMEASURABLE, _W_RD_ENERGY, _W_PARAXIAL_READOUT)
# s1-gap-guard, the scalar arm's gap into gB with on_gap_q_eff / on_gap_spread
# at 'warn' (one run on the merged head: Q_eff 0.1494, above the 0.05 warning;
# spread fraction 0.9317 against F(N_w) 0.3923 at N_w 98.6).
_W_GAP_Q_EFF = (RuntimeWarning, r'reads Q_eff = .*\(on_gap_q_eff;')
_W_GAP_SPREAD = (RuntimeWarning, r'envelope-spread fraction of .*\(on_gap_spread\)')
_EXPECT_SCALAR_GAP = (_W_GAP_Q_EFF, _W_GAP_SPREAD)
# on_comoving_window='warn' (2026-12-16): a gap leg whose transfer-function
# window cannot hold the beam (the window / route guard's warning); the
# tests that run such a leg assert its reading with _window_reads.
_W_WINDOW = (RuntimeWarning, r'on_comoving_window')
# the chain's one summary of its element calls' envelope-diffraction reading
# (on_envelope_diffraction='warn' by default): named here and allowed on
# every chain call of this file; any other warning still fails
_W_ENVELOPE_CHAIN = (RuntimeWarning,
                     r"propagate_traced_carrier_chain: envelope_diffraction="
                     r"'\w+': \d+ of \d+ element calls read ")


def _window_reads(rec):
    """The predicted field errors the window guard quoted in ``rec``."""
    out = []
    for w in rec:
        m = str(w.message)
        if 'on_comoving_window' not in m:
            continue
        for key in ('Predicted field error ', 'predicted field error '):
            if key in m:
                out.append(float(m.split(key)[1].split(' ')[0]))
    return out
# The other chain / element calls of this file (review S3, 2026-12-09) ran
# under a blanket ``simplefilter('ignore')`` too.  Measured on the
# s1-opl-upsample head, what each was hiding:
#   test_zero_tilt_reproduces_the_scalar_chain          -- nothing;
#   test_exact_final_leg_now_runs_for_a_tilted_carrier  -- _W_CHIEF_OFF_AXIS
#       (at the EXACT final leg the chief ray sits 1.2237 mm = 2.163 beam
#       radii off the optical axis), _W_G8 (the inverse-characteristic
#       evaluator refused to build at guard G8, off-lattice OPL error
#       1.03e-4 waves against the incumbent Newton path) and _W_APERTURE (x2:
#       apply_real_lens_traced and apply_real_lens, the 10 mm system aperture
#       past a 3.96 mm grid);
#   test_tilted_run_without_a_focus_readout             -- nothing;
#   test_per_group_tilted_override_reseeds_the_congruence -- nothing;
#   test_multi_broadcasts_one_shared_tilted_carrier     -- _W_APERTURE (the
#       6 mm aperture past a 5.12 mm grid: 3x from apply_real_lens_traced,
#       22x from apply_real_lens);
#   test_on_axis_beam_centre_is_inert, test_beam_centre_validation (element
#       calls) -- nothing.
_W_G8 = (RuntimeWarning, r'inverse-characteristic per-pixel evaluator refused '
                         r'to build -- guard G8')
# the chain-entry multi-congruence gate (guard ``on_multi_congruence``,
# refactor 1b; default 'error'), refusing on the measured residual angular
# spread -- detector A, the reading this arm's mis-referenced tilt produces
_MULTI_CONGRUENCE_REFUSAL = (
    r'propagate_traced_carrier_chain: the input is OUTSIDE the '
    r'single-congruence envelope .*residual transverse angular spread '
    r".*This refuses by default \(on_multi_congruence='error'\)")


def _check_warnings(recorded, expect, label):
    """Every recorded warning must be one of ``expect`` (category, regex) or
    the chain's envelope-diffraction summary (``_W_ENVELOPE_CHAIN``)."""
    import re
    expect = tuple(expect) + (_W_ENVELOPE_CHAIN,)
    bad = [f'{w.category.__name__}: {str(w.message)[:160]}' for w in recorded
           if not any(issubclass(w.category, c) and re.search(p, str(w.message))
                      for c, p in expect)]
    assert not bad, f'{label}: unexpected warning(s): ' + ' | '.join(bad)


@contextlib.contextmanager
def _named_warnings(expect, label):
    """The same discipline as ``_run_chain`` for a call made directly: every
    warning recorded, any not named in ``expect`` fails, the rest re-emitted.
    (2026-12-09, review S3: these calls ran under a blanket
    ``simplefilter('ignore')``; what each one was hiding is listed with
    ``_W_G8`` above.)"""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        yield
    _check_warnings(rec, expect, label)
    for w in rec:
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)


def _run_chain(relay, field, r_in, centre_abs, n_out=_NO, tkw=None,
               expect=(), waive_replica=False, readout=True, fr_extra=None,
               **extra):
    """One relay chain.  ``expect`` names the warnings this call may emit (any
    other fails).  ``waive_replica`` -- ONLY the tilted arm sets it: D3
    (2026-08-06) ``on_replica='ignore'`` because this relay's readout window
    is wider than one Bluestein period, as it always has been, and every
    metric this file takes on the tilted arm is a CENTROID or a peak position
    on the core plus power bookkeeping -- the outer window is not read.
    Waived rather than shrinking _NO, which sets the common grid every
    placement claim in the file is expressed on.  ``readout=False`` runs the
    chain without a focus readout and without the final leg (final_distance
    0) -- for a test that reads only the group fronts;
    ``fr_extra`` adds readout keys.  The recorded warnings are checked against
    ``expect`` and then RE-EMITTED, so ``pytest.warns`` around a call sees
    them and nothing is hidden from the run's warning summary."""
    fr = None
    if readout:
        fr = dict(dx_out=_DXO, N_out=n_out, centre_out=(centre_abs, 0.0))
        if waive_replica:
            fr['on_replica'] = 'ignore'
        fr.update(fr_extra or {})
    res = exc = None
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        try:
            res = la.propagate_traced_carrier_chain(
                field, relay['groups'], _WL, _DX, r_in=r_in, ray_subsample=8,
                n_workers=1,
                final_distance=relay['st']['fd'] if readout else 0.0,
                focus_readout=fr,
                traced_kwargs=_TKW if tkw is None else tkw, **extra)
        except Exception as ex:  # noqa: BLE001 -- re-raised below, after the check
            exc = ex
    _check_warnings(rec, expect, 'relay chain')
    for w in rec:
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    if exc is not None:
        raise exc
    return res


def _scalar_in(relay):
    """The SAME physical field as the tilted arm -- the 46 mrad ramp, resolved
    by ``_DX`` -- handed to the chain on an UNTILTED carrier."""
    x = (np.arange(_N) - _N // 2) * _DX
    return relay['env'] * np.exp(1j * _K0 * _TILT * x[None, :])


@pytest.fixture(scope='module')
def _runs(_relay):
    tilted = _run_chain(_relay, _relay['env'],
                        la.TiltedCarrier(np.inf, _TILT, 0.0),
                        _relay['x_exact'], expect=_EXPECT_TILTED,
                        waive_replica=True)
    on_axis = _run_chain(_relay, _relay['env'], np.inf, 0.0,
                         expect=_EXPECT_ON_AXIS)
    return dict(tilted=tilted, on_axis=on_axis, scalar_in=_scalar_in(_relay))


def test_the_scalar_arm_is_refused_at_the_gap_by_default(_relay):
    """s1-gap-guard: the scalar arm (a 46 mrad field on an untilted carrier)
    is a wrong answer the tests here measure on purpose; with only the
    multi-congruence gate set to 'warn', the gap guards refuse its gap into gB
    (measured 4.27 % field against the exact leg, on 8a26dac8).  The
    assertion is on the RECORD written before the raise (review N4), not on
    the reading against a bound: the spread guard refuses with a wide margin
    (fraction 0.9317 against F 0.3923); Q_eff sits at its refusal level
    (0.1494 against 0.15 on the merged head, 0.1501 on 8a26dac8), so either
    guard may be the one that refuses, and the record says which.  The
    warnings before the refusal, from one run on the merged head: the
    single-congruence envelope (chain entry and the gA front vertex), the
    element's tilt warning, and the Q_eff warning."""
    x = (np.arange(_N) - _N // 2) * _DX
    scalar_in = _relay['env'] * np.exp(1j * _K0 * _TILT * x[None, :])
    with pytest.raises(RuntimeError) as ei:
        _run_chain(_relay, scalar_in, np.inf, _relay['x_exact'], n_out=1024,
                   tkw=_TKW_SCALAR, on_multi_congruence='warn',
                   expect=(_W_OUTSIDE_ENVELOPE, _W_TILT, _W_GAP_Q_EFF))
    legs = ei.value.numerics_fingerprint['resolved']['gap_legs']
    gap = [g for g in legs if g['leg'] == 'gap'][-1]
    assert gap['verdict_spread'] == 'refuse', gap
    assert gap['verdict_q_eff'] in ('refuse', 'warn'), gap
    assert gap['refused_by'] == ('on_gap_q_eff'
                                 if gap['verdict_q_eff'] == 'refuse'
                                 else 'on_gap_spread'), gap
    assert gap['refused_by'] in str(ei.value), str(ei.value)[:300]
    assert gap['dispositions'] == {'on_gap_focus': 'error',
                                   'on_gap_q_eff': 'error',
                                   'on_gap_spread': 'error'}, gap


def test_chief_ray_closure_matches_the_exact_chief_trace(_relay, _runs):
    """The per-group ``(x_c_out, L_out)`` the chain reports must be the EXACT
    chief-ray trace through that group's own surfaces, front vertex -> back
    vertex -- the closure that makes the tilted state carryable at all.

    RENAMED 2026-07-30 (niche C3).  This test used to be
    ``..._matches_the_group_abcd`` and pinned the group's lumped paraxial
    ABCD, BY CONSTRUCTION.  That premise is obsolete: the chain deliberately no
    longer uses the ABCD for the chief ray, because a lumped group ABCD is
    neither a sine nor a tangent convention (refraction is linear in SINES,
    intra-group transfer in TANGENTS) while the chain carries ``(L, M)`` as
    DIRECTION COSINES.  Measured on this fixture against an exact trace: the
    ABCD predictor is 0.044 um out at gA's back vertex, 0.288 um at gB's and
    +0.1214 um at the image plane; a cosine<->slope conversion of the same
    ABCD is +1.1208 um, i.e. 9x WORSE; the exact trace is 0.0.

    The oracle here is the same whole-system exact trace
    ``test_tilted_relay_lands_on_the_exact_ray_trace`` uses, stopped one plane
    early -- so gB's pin is ONE five-surface trace against the chain's
    (trace gA) + (obliquity free leg) + (trace gB) composition, which is a
    genuinely different computation and is what validates the composition.

    The ABCD is NOT dropped: it is pinned in its two remaining documented
    roles, the PARAXIAL LIMIT of the exact transfer and the FALL-BACK for a
    group the ray engine cannot build.
    """
    st, stages = _relay['st'], _runs['tilted'].stages
    gA, gB = _relay['gA'], _relay['gB']
    assert [s['name'] for s in stages] == ['gA', 'gB', '<target>']
    # --- gA back vertex: exact trace of the same 46 mrad chief ray
    xa, _ya, La, _Ma = _chief_state(_leg_surfaces(gA), L=_TILT)
    assert stages[0]['x_c_out'] == pytest.approx(xa, rel=1e-12)
    assert stages[0]['L_out'] == pytest.approx(La, rel=1e-12)
    # --- gB back vertex: the WHOLE relay, stopped there (image_distance = 0)
    xb, _yb, Lb, _Mb = _chief_state(_relay_surfaces(gA, gB, 0.0), L=_TILT)
    assert stages[1]['x_c_out'] == pytest.approx(xb, rel=1e-12)
    assert stages[1]['L_out'] == pytest.approx(Lb, rel=1e-12)
    # the SPHERE still follows the paraxial ABCD Moebius law -- only the chief
    # ray moved, and that separation is the whole D1 closure
    assert stages[0]['R_out'] == pytest.approx(st['R_A'], rel=1e-12)
    assert stages[1]['R_out'] == pytest.approx(st['R_B'], rel=1e-12)
    assert stages[0]['y_c_out'] == 0.0 and stages[0]['M_out'] == 0.0
    # --- fail-before: the superseded ABCD chief ray is measurably wrong, and
    # this test used to assert exactly those two numbers
    assert abs(st['x_A'] - xa) == pytest.approx(0.0440e-6, rel=0.05)
    assert abs(st['x_B'] - xb) == pytest.approx(0.2881e-6, rel=0.05)
    # --- the ABCD is the exact transfer's PARAXIAL LIMIT ...
    abcd = _group_abcd(gA, _WL)
    tiny = 1e-7
    x_t, _, L_t, _ = _group_chief_transfer(gA, abcd, 0.0, 0.0, tiny, 0.0,
                                           _WL, 'fn')
    assert x_t == pytest.approx(abcd[1] * tiny, rel=1e-9)
    assert L_t == pytest.approx(abcd[3] * tiny, rel=1e-9)
    # ... and its documented FALL-BACK, for a group the ray engine cannot
    # build (here an unknown glass): the predictor degrades to the ABCD
    # rather than killing the propagation
    bad = dict(gA, surfaces=[dict(s) for s in gA['surfaces']])
    bad['surfaces'][0]['glass_after'] = 'NOT-A-REAL-GLASS'
    bad['surfaces'][1]['glass_before'] = 'NOT-A-REAL-GLASS'
    assert _group_chief_transfer(bad, abcd, 0.0, 0.0, _TILT, 0.0, _WL,
                                 'fn') == (abcd[1] * _TILT, 0.0,
                                           abcd[3] * _TILT, 0.0)
    # ... and the untilted short-circuit that keeps the on-axis path
    # byte-identical returns the zeros the ABCD returned too
    assert _group_chief_transfer(gA, abcd, 0.0, 0.0, 0.0, 0.0, _WL, 'fn') == \
        (0.0, 0.0, 0.0, 0.0)


def test_tilted_relay_lands_on_the_exact_ray_trace(_relay, _runs):
    """THE acceptance for P1a's position claim.  The measured WAVE centroid
    must land on the EXACT meridional ray trace of the 46 mrad chief ray
    through the real spherical surfaces.

    Discriminating power (all measured on this fixture): dropping the
    element's ``C x_c`` chief-ray bending moves the image by ~430 um, the
    ``B L`` term by ~92 um, and using the PARAXIAL advance ``L z`` instead of
    the exact ``z L / cos(theta)`` by 0.77 um -- against a 0.30 um tolerance
    and a measured 0.014 um wave residual (the image height itself is
    1.783 mm, so that is 8e-6 relative).

    The chain's own analytic tracking used to be a SEPARATE number here: it
    pushed the chief ray through the lumped paraxial group ABCD and landed
    +0.1214 um from the exact trace.  Since niche C3 (2026-07-30) it TRACES
    the chief ray through each group, so it now EQUALS the exact trace
    (measured residual 0.0, i.e. the two agree to the last bit).

    UPDATED 2026-07-30 (niche C5).  The judge here is the CHIEF RAY, and for
    an aberrated off-axis spot the intensity centroid is NOT on the chief ray
    -- it sits at the energy-weighted RAY CENTROID.  On this relay a 2-D
    exact ray trace puts that centroid **0.279 um** off the chief ray (the
    meridional-only ``_exact_ray_centroid`` says 0.209 um) and reads a
    geometric rms spot radius of 1.469 um at 46 mrad against 0.419 um on
    axis: the relay really is comatic off axis.  Pre-C5 the chain's tilted
    carrier reference was an on-axis sphere plus a linear ramp, which is not
    a wavefront, and it SUPPRESSED that coma -- the wave centroid landed
    0.014 um from the chief ray, i.e. 0.195 um from the truth.  With the
    exact congruence it lands 0.116 um from the chief ray and **0.093 um from
    the ray centroid**, i.e. twice as close to the right answer.  So the
    number this test used to celebrate was an artefact of the reference.
    """
    tol = 0.30e-6
    x_meas, _, _, _ = _spot(_runs['tilted'].field, _DXO, _relay['x_exact'])
    # the test must be able to SEE the exact-obliquity term at all: a
    # fully-paraxial chain lands 0.77 um away, 2.6x the tolerance
    assert abs(_relay['st']['x_img_paraxial'] - _relay['x_exact']) > 2 * tol
    assert abs(x_meas - _relay['x_exact']) < tol, (
        x_meas, _relay['x_exact'])
    # ... and it is nearer the Gaussian-weighted ray centroid than a full
    # spot radius, i.e. the whole geometric image position is reproduced
    assert abs(x_meas - _relay['x_ray_centroid']) < 1.0e-6
    # the chain's own analytic chief-ray tracking IS the exact ray trace
    assert _runs['tilted'].stages[-1]['x_c'] == pytest.approx(
        _relay['x_exact'], rel=1e-9)
    # fail-before: the superseded ABCD predictor is 0.1214 um out, and the
    # WAVE (an independent judge of both) is 7.7x nearer the new one
    x_abcd = _relay['st']['x_img_abcd']
    assert abs(x_abcd - _relay['x_exact']) == pytest.approx(0.1214e-6,
                                                            rel=0.05)
    # ... and, judged against the RAY CENTROID rather than the chief ray, the
    # wave lands within half the coma offset.  (niche C5: this replaces an
    # ``< 0.2 * |x_abcd - x_meas|`` chief-ray pin, which the pre-C5 reference
    # passed only by erasing the relay's own coma -- see the docstring.)
    assert abs(x_meas - _relay['x_ray_centroid'])         < 0.5 * abs(_relay['x_ray_centroid'] - _relay['x_exact'])


def test_tilted_relay_reaches_the_on_axis_diffraction_limit(_relay, _runs):
    """Same relay, same beam, 46 mrad off axis: the spot must be the on-axis
    diffraction spot BROADENED BY THIS RELAY'S OWN OFF-AXIS COMA, and by no
    more than that.

    UPDATED 2026-07-30 (niche C5).  Two uncorrected N-BK7 singlets are not
    diffraction-limited at 46 mrad: an exact skew ray trace of the same
    Gaussian bundle reads a geometric rms spot radius of **1.469 um** off
    axis against 0.419 um on axis.  Folded into the 18.8 um on-axis FWHM in
    quadrature that predicts ``sqrt(18.8^2 + (2.355*1.469)^2) = 19.12 um``.
    The chain now measures **19.20 um**; pre-C5 it measured 18.80 um --
    EXACTLY the on-axis width, because the sphere-plus-ramp carrier reference
    was suppressing the coma.  This test therefore pins the geometric
    prediction, not equality with the on-axis spot."""
    _, fwhm_t, ee_t, _ = _spot(_runs['tilted'].field, _DXO, _relay['x_exact'])
    _, fwhm_0, ee_0, _ = _spot(_runs['on_axis'].field, _DXO, 0.0)
    rms_geo = _exact_ray_rms_radius(_relay['gA'], _relay['gB'], _TILT,
                                    _relay['st']['fd'])
    rms_ax = _exact_ray_rms_radius(_relay['gA'], _relay['gB'], 0.0,
                                   _relay['st']['fd'])
    assert rms_geo / rms_ax == pytest.approx(3.51, rel=0.10)
    fwhm_pred = np.sqrt(fwhm_0 ** 2 + (2.3548 * rms_geo) ** 2)
    assert fwhm_t == pytest.approx(fwhm_pred, abs=1.5 * _DXO), (
        fwhm_t, fwhm_pred, fwhm_0)
    assert fwhm_t > fwhm_0 - 0.5 * _DXO
    assert ee_t == pytest.approx(ee_0, abs=0.01)
    pk_t = float(np.abs(np.asarray(_runs['tilted'].field)).max() ** 2)
    pk_0 = float(np.abs(np.asarray(_runs['on_axis'].field)).max() ** 2)
    assert 0.98 < pk_t / pk_0 < 1.0
    # and it is the ABCD/Gaussian diffraction width, not just "same as x"
    w_exit = _runs['tilted'].stages[1]['w']
    na = w_exit / abs(_relay['st']['R_B'])
    fwhm_gauss = np.sqrt(2 * np.log(2)) * _WL / (np.pi * na)
    assert fwhm_t == pytest.approx(fwhm_gauss, rel=0.10), (fwhm_t, fwhm_gauss)


def test_scalar_chain_with_every_guard_at_its_default_is_refused_at_entry(
        _relay):
    """The SAME physical (tilted) field handed to the scalar chain -- unaliased,
    ``dx`` resolves the 46 mrad ramp -- on an UNTILTED carrier, with NO waiver
    at all: ``on_multi_congruence``, ``on_replica`` and
    ``on_focus_containment`` at their defaults, the default residual transport
    and no traced keyword.  The claim is a DISPOSITION, not a number.

    WHICH GUARD.  The chain-entry multi-congruence gate
    (``on_multi_congruence='error'``, refactor 1b) refuses FIRST, before any
    group runs: the input's residual transverse angular spread after its
    (untilted) carrier is the whole 46 mrad ramp, 0.0460 rad against the
    documented 0.02 rad envelope (``_NONCOLLIMATED_RESID_THRESH``).  Measured
    at ray_subsample 8 and 1 on 1d31cbc6, on the s1-opl-upsample head and on
    the s1-readout-guards head (e2db3fa7), with this traced-keyword set and
    with none, on both residual transports -- the gate sits ahead of the ray
    lattice, so no tree or lattice moves it.  ``expect=()`` makes the
    ordering part of the claim: a warning from anything that ran before the
    refusal fails the test.  The tilt warning (``tilt_aware_rays=False`` with
    a 46 mrad single-beam tilt) therefore cannot fire here; it is asserted
    where the element does run on this arm,
    ``test_per_order_residual_stays_inside_the_documented_envelope``.

    WHAT USED TO BE HERE (ruling on the d1 scalar arm, 2026-12-09, and its
    amendment; ledger STATUS_REFACTOR, s1-opl-upsample).
    (1) A pinned "smear", read with ``on_multi_congruence='warn'``, the
    historical phasor transport and the readout's replica guard waived: FWHM
    21.33x the tilted arm's, power in the core 0, peak 0.  Those readings
    were of an IDENTICALLY ZERO tile (0 nonzero pixels, delivered power 0.0
    against an input of 1.57e-6, on 1d31cbc6 as on later heads): the readout
    went to the Sziklas route (the K1 ratio sat one ulp over 1), its
    co-moving grid contracted about the axis, the beam wrapped and the replica
    fill zeroed the tile -- and _spot reports the full window as the FWHM of
    an empty field.  (2) A strict expected failure on the default transport,
    read with the same two waivers: FWHM equal to the tilted arm's
    (1.92e-05 m), field relative L2 0.419 against the carrier-arm field,
    intensity 0.041, 0.556 of the power in the window, EE(25 um) 0.967
    against 0.991.  (3) For one commit, two tests asserting the readout's
    replica (Bluestein-period) refusal with only ``on_multi_congruence``
    waived.  Dropped: s1-readout-guards (e2db3fa7) changes this arm's
    readout.  It adds a K1 tolerance after which the phasor arm routes
    one-step and RETURNS a non-zero wrong field once the replica guard is
    waived (window power 0.858 of the input, peak amplitude 54.3, where
    1d31cbc6 and the s1-opl-upsample head return an all-zero tile; capture
    0.868 and ghost lobes 0.26 / 0.22 of peak per that package), and with
    only ``on_focus_containment`` waived it emits stop-plane warnings (beam
    centre off the grid, beam wrapped) that the replica test did not name,
    so that test fails there.  Neither readout outcome is a property of this
    arm; the faithful-route physics test, with an independent reference and
    the ghost lobes, belongs to s1-readout-guards.  Diagnosed with a faithful
    readout, the scalar arm is not a stable number to pin either: side lobes
    at ~26 % of peak amplitude 70 um either side of the spot, and unconverged
    in ray_subsample (0.373 of the input power after gA at rs 1 against 0.997
    at rs 8)."""
    with pytest.raises(RuntimeError, match=_MULTI_CONGRUENCE_REFUSAL):
        _run_chain(_relay, _scalar_in(_relay), np.inf, _relay['x_exact'],
                   n_out=1024, tkw={}, expect=())


def test_energy_is_conserved_through_the_tilted_relay(_relay, _runs):
    """No energy is created or lost by the tilt bookkeeping (all of it is
    unit-modulus phase plus one band-limited shift)."""
    p_in = float((np.abs(_relay['env']) ** 2).sum()) * _DX * _DX
    _, _, _, pw_t = _spot(_runs['tilted'].field, _DXO, _relay['x_exact'])
    _, _, _, pw_0 = _spot(_runs['on_axis'].field, _DXO, 0.0)
    assert pw_t <= p_in * (1.0 + 1e-9)
    assert pw_t / p_in > 0.98
    assert pw_t == pytest.approx(pw_0, rel=0.02)
    for st in _runs['tilted'].stages[:2]:
        assert st['power'] == pytest.approx(p_in, rel=0.02)
    assert np.isfinite(np.asarray(_runs['tilted'].field)).all()


def test_per_order_residual_stays_inside_the_documented_envelope(_relay):
    """The whole point of P1a: with its own ``(R, L, M)`` an order's residual
    after the carrier is the ordinary small diffraction residual, INSIDE
    ``_NONCOLLIMATED_RESID_THRESH``; the scalar chain's is the full split
    angle and worse downstream."""
    x = (np.arange(_N) - _N // 2) * _DX
    scalar_in = _relay['env'] * np.exp(1j * _K0 * _TILT * x[None, :])
    seen = {}

    def _measure(tag, field, r_in, tkw=None, **extra):
        rec = []
        orig = _elements.apply_real_lens_traced

        def _spy(E_in, **kw):
            rec.append((np.asarray(E_in), kw['carrier'], kw['dx']))
            return orig(E_in, **kw)

        _elements.apply_real_lens_traced = _spy
        try:
            # readout=False (2026-12-09): this test reads the GROUP FRONTS the
            # spy records; the final leg and the focus readout after the last
            # group are not part of it (and on the scalar arm the readout
            # measures a wrapped alias -- see
            # test_scalar_chain_with_every_guard_at_its_default_is_refused_at_entry).
            _run_chain(_relay, field, r_in, 0.0, tkw=tkw, readout=False,
                       **extra)
        finally:
            _elements.apply_real_lens_traced = orig
        out = []
        for E_f, carr, dxg in rec:
            n = E_f.shape[-1]
            ax = (np.arange(n) - n / 2) * dxg
            Yg, Xg = np.meshgrid(ax, ax, indexing='ij')
            W = None
            if not (carr is None
                    or (np.isscalar(carr) and not np.isfinite(carr))):
                W, _, _ = _compute_carrier(carr, E_f, _WL, dxg, Xg, Yg)
            out.append(_carrier_residual_rms(E_f, W, _WL, dxg, dxg))
        seen[tag] = out

    _measure('tilted', _relay['env'], la.TiltedCarrier(np.inf, _TILT, 0.0),
             expect=_EXPECT_TILTED)
    # refactor 1b: the scalar arm is refused by default (it is the wrong
    # answer this test measures); ask for it explicitly.  This is the one
    # place in the file where the element runs on the scalar arm, so the tilt
    # it was not given is asserted here: tilt_aware_rays=False with a 46 mrad
    # single-beam tilt.
    # s1-gap-guard: its gap into gB is refused by the gap guards too (the
    # same wrong answer), so they are set to 'warn' and the warnings they
    # give are named in the expected list.
    # on_comoving_window='warn' (2026-12-16): the same gap into gB is read
    # by the window / route guard at 1.9e-3, within a factor 2 over its
    # tolerance, and refused by default; this arm IS the wrong answer the test
    # measures (at the group fronts), so the gap runs under 'warn', the
    # warning named and its reading asserted between the tolerance and twice
    # today's (a drift across the bar fails here, naming it).
    with pytest.warns(_W_TILT[0], match=_W_TILT[1]) as wt:
        _measure('scalar', scalar_in, np.inf, tkw=_TKW_SCALAR,
                 expect=_EXPECT_SCALAR + _EXPECT_SCALAR_GAP + (_W_WINDOW,),
                 on_multi_congruence='warn', on_gap_q_eff='warn',
                 on_gap_spread='warn', on_comoving_window='warn')
    reads = _window_reads(wt)
    # Margin: the reading sits 1.9x over the tolerance.  If, after a library
    # change, this fails with no window warning, the reading moved (under
    # 1e-3); the test is not wrong.
    assert reads and 1e-3 < max(reads) < 3.8e-3, reads
    # The same scalar-arm call at every default is refused.  The window guard
    # is NOT the first to refuse it: the chain-entry multi-congruence gate
    # refuses before any group runs (see
    # test_scalar_chain_with_every_guard_at_its_default_is_refused_at_entry).
    with pytest.raises(RuntimeError, match=_MULTI_CONGRUENCE_REFUSAL):
        _run_chain(_relay, scalar_in, np.inf, 0.0, tkw=_TKW_SCALAR,
                   readout=False, expect=())
    assert len(seen['tilted']) == len(seen['scalar']) == 2
    for r in seen['tilted']:
        assert r < 0.1 * _NONCOLLIMATED_RESID_THRESH, seen
    for r in seen['scalar']:
        assert r > 2.0 * _NONCOLLIMATED_RESID_THRESH, seen


# ===========================================================================
# 5.  guards
# ===========================================================================

def test_sequence_shorthand_matches_the_dataclass():
    a = la.propagate_traced_carrier_chain.__doc__
    assert 'TiltedCarrier' in a
    from lumenairy.propagators.carrier import _parse_chain_carrier
    assert _parse_chain_carrier((-30e-3, 0.01, 0.02), 'fn') == (
        -30e-3, 0.01, 0.02, 0.0, 0.0, True)
    assert _parse_chain_carrier(
        la.TiltedCarrier(-30e-3, 0.01, 0.02, 1e-4, 2e-4), 'fn') == (
        -30e-3, 0.01, 0.02, 1e-4, 2e-4, True)
    assert _parse_chain_carrier(np.inf, 'fn') == (
        np.inf, 0.0, 0.0, 0.0, 0.0, False)
    with pytest.raises(ValueError, match=r'\(R, L, M\)'):
        _parse_chain_carrier((1.0, 2.0), 'fn')
    with pytest.raises(ValueError, match='own focus'):
        _parse_chain_carrier((0.0, 0.01, 0.0), 'fn')


def test_non_propagating_tilt_raises_before_any_work():
    with pytest.raises(ValueError, match='DIRECTION COSINES'):
        la.propagate_traced_carrier_chain(
            _gauss_env(32, 1e-5, 5e-5), [], _WL, 1e-5,
            r_in=la.TiltedCarrier(np.inf, 0.9, 0.5))


def test_offgrid_chief_ray_raises_instead_of_wrapping():
    """The band-limited shift is periodic, so a chief ray further off axis
    than the grid can hold would wrap the beam to the far edge -- a
    plausible-looking wrong answer.  Raise, naming the grid it would need."""
    gA, _ = _relay_prescriptions()
    n, dx = 128, 20e-6                      # half-extent 1.28 mm
    with pytest.raises(ValueError, match='does not fit on the co-moving grid'):
        la.propagate_traced_carrier_chain(
            _gauss_env(n, dx, 2e-4),
            [{'prescription': gA, 'gap_before': 0.0}], _WL, dx,
            r_in=la.TiltedCarrier(np.inf, 0.0, 0.0, 5.0e-3, 0.0),
            ray_subsample=8, n_workers=1, traced_kwargs=_TKW)


def test_exact_final_leg_now_runs_for_a_tilted_carrier(_relay, _runs):
    """D1's documented limitation is CLOSED by niche D6.

    The exact high-NA final leg used to raise ``NotImplementedError`` for any
    tilted congruence: its pre-readout re-trace cropped to a few beam radii
    about the GRID CENTRE, which cannot also hold an off-axis chief ray.  D6
    made that crop tilt-aware (the retrace window grows to
    ``2*max(|x_c|,|y_c|) + window_factor*w`` so ONE axis-centred grid holds
    both, and the readout takes its own crop about the chief ray), so the leg
    now runs and lands on the same chief ray the paraxial route reports.  Full
    coverage, including the fail-before/pass-after against an independent
    Kirchhoff oracle, lives in ``test_niche_d6_exact_tilted_leg.py``."""
    with _named_warnings((_W_CHIEF_OFF_AXIS, _W_G8, _W_APERTURE), 'exact final leg'):
        res = la.propagate_traced_carrier_chain(
            _relay['env'], _relay['groups'], _WL, _DX,
            r_in=la.TiltedCarrier(np.inf, _TILT, 0.0), ray_subsample=8,
            n_workers=1, final_distance=_relay['st']['fd'],
            final_leg='exact', traced_kwargs=_TKW,
            on_tilt_exact_grid='warn',
            focus_readout=dict(dx_out=_DXO, N_out=_NO,
                               centre_out=(_relay['x_exact'], 0.0),
                               on_replica='ignore'))
    assert np.isfinite(np.asarray(res.field)).all()
    assert any(s.get('exact_final') for s in res.stages)
    tgt = res.stages[-1]
    assert tgt.get('target') and tgt.get('exact_final')
    # the exact leg reports the SAME chief ray as the paraxial route -- the
    # closure is shared, only the readout changed
    assert tgt['x_c'] == pytest.approx(
        _runs['tilted'].stages[-1]['x_c'], rel=1e-12)


# ===========================================================================
# 6.  the remaining tilted routes (no readout, legacy reference, overrides)
# ===========================================================================

def _small_setup():
    n, dx, w = 256, 20e-6, 4e-4
    presc = _singlet(60e-3, -60e-3, 3e-3, 'N-BK7', 3e-3, 'p')
    return n, dx, w, presc, _gauss_env(n, dx, w)


@pytest.mark.parametrize('carrier_reference', ['sphere', 'parabola'])
def test_tilted_run_without_a_focus_readout(carrier_reference):
    """The plain-reconstruct landing: the returned grid is CENTRED ON THE
    CHIEF RAY, its absolute position is reported, and the tilt ramp is put
    back on the field so the result is the physical field, not an envelope.
    Exercised under BOTH carrier references (the legacy escape hatch shares
    the tilt plumbing but skips the sphere conversions)."""
    n, dx, w, presc, env = _small_setup()
    tkw = dict(_TKW)
    if carrier_reference == 'parabola':
        tkw.update(amplitude_model='screen', preserve_input_phase=True)
    L, M = 0.02, 0.01
    with _named_warnings((), f'no focus readout ({carrier_reference})'):
        res = la.propagate_traced_carrier_chain(
            env, [{'prescription': presc, 'gap_before': 2e-3}], _WL, dx,
            r_in=la.TiltedCarrier(np.inf, L, M), ray_subsample=8,
            n_workers=1, final_distance=5e-3,
            carrier_reference=carrier_reference, traced_kwargs=tkw)
    field = np.asarray(res.field)
    assert np.isfinite(field).all()
    assert res.R is not None and np.isfinite(res.R)
    tgt = res.stages[-1]
    assert tgt['name'] == '<target>' and tgt['target'] is True
    # ORACLE: ONE exact skew trace of the whole thing -- 2 mm of air, the real
    # spherical surfaces, then the 5 mm final leg -- against the chain's
    # composed (obliquity leg) + (traced group) + (obliquity leg) bookkeeping.
    # Before niche C3 the group step was the lumped paraxial ABCD, which lands
    # 0.0037 um short in x and 0.0018 um in y here (rel 2.1e-5); the traced
    # step reproduces the single trace to 2e-16 relative.
    xt, yt, Lt, Mt = _chief_state(_leg_surfaces(presc, pre=2e-3, post=5e-3),
                                  L=L, M=M)
    assert tgt['x_c'] == pytest.approx(xt, rel=1e-12)
    assert tgt['y_c'] == pytest.approx(yt, rel=1e-12)
    assert tgt['L'] == pytest.approx(Lt, rel=1e-12)
    assert tgt['M'] == pytest.approx(Mt, rel=1e-12)
    # fail-before: the ABCD group step really is a different, worse answer
    A, B, C, D = _group_abcd(presc, _WL)
    ob0 = _tilt_obliquity(L, M, 'fn')
    x1, y1 = L * 2e-3 * ob0, M * 2e-3 * ob0
    x2, L2a = A * x1 + B * L, C * x1 + D * L
    y2, M2a = A * y1 + B * M, C * y1 + D * M
    ob2 = _tilt_obliquity(L2a, M2a, 'fn')
    assert abs((x2 + L2a * 5e-3 * ob2) - xt) == pytest.approx(0.00369e-6,
                                                              rel=0.05)
    assert abs((y2 + M2a * 5e-3 * ob2) - yt) == pytest.approx(0.00184e-6,
                                                              rel=0.05)
    # the tilt ramp really is on the returned FIELD: its mean transverse
    # phase gradient is the carried tilt, not zero
    row = field[field.shape[0] // 2]
    lo, hi = 3 * len(row) // 8, 5 * len(row) // 8
    grad = np.angle(row[lo + 1:hi] * np.conj(row[lo:hi - 1])) \
        / (_K0 * res.dx)
    assert float(np.median(grad)) == pytest.approx(Lt, abs=2e-3)


def test_per_group_tilted_override_reseeds_the_congruence():
    """A group-level ``'r_in'`` may itself be a TiltedCarrier -- that is how a
    DOE plane hands each order its own congruence mid-chain.

    The reseeded congruence enters at the group's FRONT VERTEX (the override
    replaces the state the gap left), so the oracle is one exact trace of a
    10 mrad chief ray from that vertex to the back vertex.  Before niche C3
    the chain reported the ABCD's ``(B t, D t)`` instead, which is 0.00045 um
    out in height and 8.5e-9 out in direction cosine here."""
    n, dx, w, presc, env = _small_setup()
    with _named_warnings((), 'per-group tilted override'):
        res = la.propagate_traced_carrier_chain(
            env, [{'prescription': presc, 'gap_before': 2e-3,
                   'r_in': la.TiltedCarrier(np.inf, 0.01, 0.0)}],
            _WL, dx, r_in=np.inf, ray_subsample=8, n_workers=1,
            traced_kwargs=_TKW)
    A, B, C, D = _group_abcd(presc, _WL)
    xo, _yo, Lo, _Mo = _chief_state(_leg_surfaces(presc), L=0.01)
    tgt = res.stages[-1]
    assert tgt['name'] == '<target>'
    assert tgt['L'] == pytest.approx(Lo, rel=1e-12)
    assert tgt['x_c'] == pytest.approx(xo, rel=1e-12)
    assert np.isfinite(np.asarray(res.field)).all()
    # fail-before: the superseded ABCD closure is a different answer
    assert abs(B * 0.01 - xo) == pytest.approx(0.000452e-6, rel=0.05)
    assert abs(D * 0.01 - Lo) == pytest.approx(8.545e-9, rel=0.05)


# ---------------------------------------------------------------------------
# The P2 aperture:beam cliff guard under a DECENTRED beam (D1 fixer,
# adversarial kill 2026-07-28).
#
# The chain defaults ``fit_radius_beam_factor=2.0`` (audit
# AUDIT_TRACED_PRODUCTION_READINESS_2026_07_24 S4) because the aperture:beam
# cliff is SILENT -- measured exit-wavefront Strehl 0.998 -> 0.105 -> 0.039.
# Both halves of that guard were referenced to the GRID ORIGIN: the beam radius
# is an intensity second moment about the origin, and the ray-fit disc is a
# disc about the origin.  D1 hands the element a beam at its physical chief-ray
# position, so the "beam radius" became sqrt(2 x_c^2 + w^2) and the disc it
# sizes grew with the DECENTRE until it covered the whole launch domain -- the
# guard silently stopped guarding on exactly the path D1 added.
#
# Oracle: ``newton_fit='spline'`` is a LOCAL bicubic interpolant of the same
# traced map.  It needs no fit-domain restriction and is immune to the global
# tensor-Chebyshev aliasing the discs exist to prevent (see
# ``_CARRIER_FIT_RADIUS_FRAC``: "the local bicubic spline is immune"), so it is
# the reference both polynomial guards must reproduce.
# ---------------------------------------------------------------------------

_OFFAX_AP = 12e-3               # 30x the beam 1/e^2 diameter -- cliff regime
_OFFAX_N, _OFFAX_DX = 1024, 20e-6
_OFFAX_W = 0.40e-3
_OFFAX_XC = 3.2e-3              # 8 w off axis, still 3.2 mm inside the grid
_OFFAX_FD = 30e-3


def _offax_prescription():
    return _singlet(32e-3, -32e-3, 1.6e-3, 'N-BK7', _OFFAX_AP, 'offax')


def _offax_focus_centroid(extra_kw, x_c=_OFFAX_XC, r_in=np.inf):
    """x centroid (m) of the focal spot of a beam launched ``x_c`` off axis
    through one fast singlet.  ``r_in`` finite ENGAGES the carrier, which also
    switches on the aperture-relative ``_CARRIER_FIT_RADIUS_FRAC`` disc, so the
    two discs have to be intersected rather than min-combined."""
    env = _gauss_env(_OFFAX_N, _OFFAX_DX, _OFFAX_W)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        res = la.propagate_traced_carrier_chain(
            env, [{'prescription': _offax_prescription(), 'gap_before': 0.0}],
            _WL, _OFFAX_DX,
            r_in=la.TiltedCarrier(r_in, 0.0, 0.0, x_c, 0.0),
            ray_subsample=8, n_workers=1, final_distance=_OFFAX_FD,
            final_leg='paraxial',
            focus_readout=dict(dx_out=0.5e-6, N_out=1024,
                               centre_out=(0.0, 0.0),
                               on_replica='ignore'),
            traced_kwargs=dict(_TKW, on_aperture_beam='silent', **extra_kw))
    inten = np.abs(np.asarray(res.field)) ** 2
    axis = (np.arange(1024) - 1024 // 2) * 0.5e-6
    return (float((inten.sum(axis=0) * axis).sum() / inten.sum()),
            [str(m.message) for m in rec])


def test_beam_radius_is_measured_about_the_beam_not_the_grid_origin():
    """The second moment that SIZES the cliff guard must follow the beam.

    About the origin a beam of radius ``w`` at ``x_c`` reads
    ``sqrt(2 x_c^2 + w^2)``: at 8 w off axis that is 11.4x the true radius, so
    the disc the guard builds from it is 11.4x too big.  Closed form, no
    tolerance slop."""
    n, dx, w, x_c = 512, 20e-6, 4.0e-4, 3.0e-3
    x = (np.arange(n) - n // 2) * dx
    env = np.exp(-((x[None, :] - x_c) ** 2 + x[:, None] ** 2) / w ** 2
                 ).astype(np.complex128)
    about_beam = _input_beam_amp_radius(env, dx, centre=(x_c, 0.0))
    about_origin = _input_beam_amp_radius(env, dx)
    assert about_beam == pytest.approx(w, rel=2e-3)
    assert about_origin == pytest.approx(np.sqrt(2 * x_c ** 2 + w ** 2),
                                         rel=2e-3)
    assert about_origin > 7.0 * about_beam
    # y decentre, and the on-axis no-op
    env_y = np.exp(-(x[None, :] ** 2 + (x[:, None] - x_c) ** 2) / w ** 2
                   ).astype(np.complex128)
    assert _input_beam_amp_radius(env_y, dx, centre=(0.0, x_c)) == \
        pytest.approx(w, rel=2e-3)
    on_axis = _gauss_env(n, dx, w)
    assert _input_beam_amp_radius(on_axis, dx, centre=(0.0, 0.0)) == \
        _input_beam_amp_radius(on_axis, dx)
    assert _input_beam_amp_radius(on_axis, dx, centre=None) == \
        _input_beam_amp_radius(on_axis, dx)


def test_off_axis_fit_disc_tracks_the_local_spline_map():
    """FAIL-BEFORE / PASS-AFTER for the kill.

    ``beam_centre=(0, 0)`` reproduces the origin-referenced guard exactly (what
    D1 shipped): its focus centroid walks away from the aliasing-immune local
    spline map.  The beam-referenced default lands on it."""
    c_spline, _ = _offax_focus_centroid({'newton_fit': 'spline'})
    c_origin, _ = _offax_focus_centroid({'beam_centre': (0.0, 0.0)})
    c_beam, _ = _offax_focus_centroid({})
    # the beam-referenced disc reproduces the local map to well under a
    # thousandth of the spot (rms spot radius ~31 um here)
    assert abs(c_beam - c_spline) < 5.0e-8
    # the origin-referenced disc does not -- and by >10x the pass tolerance
    assert abs(c_origin - c_spline) > 5.0e-7
    assert abs(c_origin - c_spline) > 10.0 * abs(c_beam - c_spline)


@pytest.mark.parametrize('x_c_mm', [4.4, 5.6])
def test_engaged_carrier_intersects_the_two_fit_discs(x_c_mm):
    """With the carrier ENGAGED both discs are live and they are NOT
    concentric, so ``min`` of the two radii is not their intersection.

    ``x_c = 4.4 mm`` puts the beam disc partly outside the 4.50 mm
    aperture-relative disc (the intersection tier); ``5.6 mm`` puts it wholly
    outside (the beam-disc-alone fallback, which must NOT degrade to the whole
    launch square).  Both must still reproduce the local spline map."""
    x_c, r_in = x_c_mm * 1e-3, 60e-3
    c_spline, _ = _offax_focus_centroid({'newton_fit': 'spline'},
                                        x_c=x_c, r_in=r_in)
    c_beam, msgs = _offax_focus_centroid({}, x_c=x_c, r_in=r_in)
    assert np.isfinite(c_beam)
    assert abs(c_beam - c_spline) < 5.0e-8
    assert not [m for m in msgs if 'ray-fit domain' in m], msgs


def test_tilted_carrier_supplies_the_beam_centre_by_default():
    """A TiltedCarrier already STATES the chief-ray position, so the element
    takes the beam centre from it -- the chain needs no extra plumbing, and a
    direct ``apply_real_lens_traced`` call with a decentred TiltedCarrier is
    guarded too.  An explicit ``beam_centre`` still wins.

    THE "DIFFERENT COMPUTATION" ARM IS READ UPSTREAM (2026-08-13), and that is
    why this test still runs AT THE SHIPPED DEFAULT rather than being scoped
    out of it like the five siblings of ``FIX_G8_PROBE_2026_08_12`` S6.1/S6.2.

    It used to be read off the RETURNED FIELD (``max|derived - origin| >
    1e-6 * scale``).  That reading is a shadow of the difference, not the
    difference, and the inverse-characteristic model (``TRACED_INVERSE_MAP``,
    shipped ``True`` since ``FIX_G8_PROBE_2026_08_12``) supersedes it: with the
    model supplying the OPL, the entrance coordinates and ``det J`` per pixel,
    the returned field stops depending on which disc the FORWARD fit was
    restricted to.  Measured on this fixture: ``max|derived - origin|`` reads
    **2.715e-03** of a 0.9855 peak on the forward path and **4.155e-08** of a
    1.0206 peak with the model engaged -- a 65 000x collapse, landing 25x
    UNDER the 1e-6 bar.  No returned bit is wrong; the observable moved.

    So the difference is now asserted where it is MADE.  The beam centre
    resolves a ray-fit disc, and the element names that disc's centre in
    millimetres in its own announcement (``_lens_traced.py`` :9190, :9392):
    the derived and explicit arms both resolve a restriction about
    ``(1.2000, 0.0000) mm`` -- the carrier's chief-ray position, to four
    decimals -- and the origin arm resolves none at all, because its
    origin-referenced second moment ``sqrt(2 x_c^2 + w^2)`` (the very failure
    niche D1 exists to fix, pinned in
    ``test_beam_radius_is_measured_about_the_beam_not_the_grid_origin``) sizes
    a disc that covers the whole launch square.  That announcement is resolved
    ABOVE the model and is byte-identical under both settings of the flag, so
    the pin cannot go inert again the way the field reading did.  It is also
    strictly more specific than "the two fields differ": it names the number
    the carrier supplied.

    ``on_aperture_beam`` moves ``'silent' -> 'warn'`` to read it, which changes
    no returned bit: ``_w_in_beam`` is measured whenever
    ``fit_radius_beam_factor is not None`` (:8537), so the knob only decides
    whether the resolution is reported.  Measured, not assumed -- the two
    dispositions return BYTE-IDENTICAL fields on both arms
    (``np.array_equal`` True, max abs diff 0.000e+00), and the message count
    is exactly one on the derived and explicit arms and zero on the origin
    arm.

    NOTHING IS DELETED: the original field assertion is kept word for word on
    the forward path, where it is real.
    """
    n, dx, w = 256, 20e-6, 3e-4
    x_c = 1.2e-3
    x = (np.arange(n) - n // 2) * dx
    env = np.exp(-((x[None, :] - x_c) ** 2 + x[:, None] ** 2) / w ** 2
                 ).astype(np.complex128)
    presc = _singlet(20e-3, -20e-3, 1.2e-3, 'N-BK7', 4e-3, 'p')
    kw = dict(prescription=presc, wavelength=_WL, dx=dx, ray_subsample=8,
              n_workers=1, fit_radius_beam_factor=2.0,
              amplitude_model='ray_density', newton_amp_mask_rel=0.0,
              on_undersample='silent', on_noncollimated='silent',
              on_aperture_beam='warn')
    tc = la.TiltedCarrier(np.inf, 0.0, 0.0, x_c, 0.0)

    def _run(**extra):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter('always')
            out = np.asarray(la.apply_real_lens_traced(
                env, carrier=tc, **kw, **extra))
        return out, [str(m.message) for m in rec
                     if 'ray-fit domain' in str(m.message)]

    derived, m_derived = _run()
    explicit, m_explicit = _run(beam_centre=(x_c, 0.0))
    _origin, m_origin = _run(beam_centre=(0.0, 0.0))
    scale = float(np.max(np.abs(derived)))
    assert scale > 0.0
    assert np.max(np.abs(derived - explicit)) <= 1e-10 * scale
    # ... and the disc the element resolved is the CARRIER's chief ray, named
    # to four decimals by the element itself
    assert m_derived, (
        'the element resolved no ray-fit domain to report.  This fixture '
        'reads the announcement of an ABANDONED off-axis disc (41 coarse '
        'samples against the 64 an order-6 fit needs); if the disc now holds '
        'enough samples the restriction is applied silently and there is '
        'nothing to read -- raise ray_subsample until it is short again, do '
        'not weaken the arm')
    assert '|r - (1.2000, 0.0000) mm|' in m_derived[0], m_derived[0]
    assert '1.2000 mm off the grid centre' in m_derived[0], m_derived[0]
    assert m_explicit == m_derived
    # and the origin-referenced guard really is a DIFFERENT computation: it
    # resolves no off-axis disc at all
    assert not m_origin, m_origin
    # On the FORWARD path, where the fit domain still reaches the returned
    # field, the same difference is visible there too -- the original
    # assertion, word for word.
    d_fwd, _ = _run(inverse_map=False)
    o_fwd, _ = _run(beam_centre=(0.0, 0.0), inverse_map=False)
    s_fwd = float(np.max(np.abs(d_fwd)))
    assert s_fwd > 0.0
    assert np.max(np.abs(d_fwd - o_fwd)) > 1e-6 * s_fwd


def test_on_axis_beam_centre_is_inert():
    """``beam_centre`` must not perturb the shipped on-axis path: omitted,
    ``None`` and ``(0, 0)`` are the same computation (tolerance pin, not
    array_equal -- live FFT/cache calls)."""
    n, dx, w = 256, 20e-6, 3e-4
    env = _gauss_env(n, dx, w)
    presc = _singlet(20e-3, -20e-3, 1.2e-3, 'N-BK7', 4e-3, 'p')
    kw = dict(prescription=presc, wavelength=_WL, dx=dx, ray_subsample=8,
              n_workers=1, fit_radius_beam_factor=2.0,
              amplitude_model='ray_density', newton_amp_mask_rel=0.0,
              on_undersample='silent', on_noncollimated='silent',
              on_aperture_beam='silent')
    with _named_warnings((), 'beam_centre inert'):
        base = np.asarray(la.apply_real_lens_traced(env, **kw))
        none_ = np.asarray(la.apply_real_lens_traced(
            env, beam_centre=None, **kw))
        zero = np.asarray(la.apply_real_lens_traced(
            env, beam_centre=(0.0, 0.0), **kw))
    scale = float(np.max(np.abs(base)))
    assert scale > 0.0
    assert np.max(np.abs(base - none_)) <= 1e-10 * scale
    assert np.max(np.abs(base - zero)) <= 1e-10 * scale


def test_beam_centre_validation():
    """Bad ``beam_centre`` raises naming the argument, before any ray work."""
    n, dx, w = 64, 20e-6, 3e-4
    env = _gauss_env(n, dx, w)
    presc = _singlet(20e-3, -20e-3, 1.2e-3, 'N-BK7', 1e-3, 'p')
    kw = dict(prescription=presc, wavelength=_WL, dx=dx, ray_subsample=8,
              n_workers=1, on_undersample='silent',
              on_noncollimated='silent', on_aperture_beam='silent')
    with _named_warnings((), 'beam_centre validation'):
        for bad in (1.0, (1e-3,), (1e-3, 2e-3, 3e-3), 'x'):
            with pytest.raises(ValueError, match='beam_centre'):
                la.apply_real_lens_traced(env, beam_centre=bad, **kw)
        for bad in ((np.nan, 0.0), (0.0, np.inf)):
            with pytest.raises(ValueError, match='beam_centre'):
                la.apply_real_lens_traced(env, beam_centre=bad, **kw)


def test_off_axis_fit_domain_shortfall_names_the_off_axis_disc():
    """When the beam-relative disc is too thin to constrain the fit the
    restriction is abandoned -- and the message must say the disc is OFF AXIS,
    or the advice ("lower ray_subsample") reads as a sampling problem on a
    centred disc that does not exist."""
    n, dx, w = 256, 20e-6, 3e-4
    x_c = 1.2e-3
    x = (np.arange(n) - n // 2) * dx
    env = np.exp(-((x[None, :] - x_c) ** 2 + x[:, None] ** 2) / w ** 2
                 ).astype(np.complex128)
    presc = _singlet(20e-3, -20e-3, 1.2e-3, 'N-BK7', 4e-3, 'p')
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        la.apply_real_lens_traced(
            env, prescription=presc, wavelength=_WL, dx=dx, ray_subsample=8,
            n_workers=1, fit_radius_beam_factor=0.02,
            beam_centre=(x_c, 0.0), on_undersample='silent',
            on_noncollimated='silent', on_aperture_beam='warn')
    msgs = [str(m.message) for m in rec if 'ray-fit domain' in str(m.message)]
    assert msgs, [str(m.message)[:80] for m in rec]
    assert 'off the grid centre' in msgs[0]
    assert '1.2000' in msgs[0]        # the decentre, in mm


# ---------------------------------------------------------------------------
# The off-centre fit disc must be applied as WEIGHTS, not as a hard sample mask
# (adversarial kill 2026-07-28, second round).
#
# Restricting a GLOBAL tensor-Chebyshev fit to a small disc leaves the rest of
# the launch domain unconstrained.  While the disc is CONCENTRIC with the
# basis's own domain the leftover freedom inherits the map's radial symmetry
# and the extrapolation stays monotone; off centre it does not, the fitted
# forward map FOLDS, the Newton inverse sends far exit pixels back into the
# bright beam and ``amplitude_model='ray_density'`` gives them real amplitude.
# That is a bright spurious lobe in the RETURNED FIELD -- invisible to any
# centroid metric, and exactly the "populated, credible-looking, power-
# scrambled" failure the roadmap's P1/P3 exist to prevent.
#
# ``_FIT_DISC_OUTSIDE_WEIGHT_REL = 0`` degenerates the weights back to the hard
# mask, so it is the fail-before switch for every test below.
# ---------------------------------------------------------------------------

_GHOST_AP, _GHOST_N, _GHOST_DX = 12e-3, 1024, 20e-6
_GHOST_W, _GHOST_XC, _GHOST_RIN = 0.40e-3, 5.6e-3, 60e-3


#: The DECENTRE LADDER the fail-before arms scan (metres), first rung first.
#:
#: WHY A LADDER AND NOT THE ONE VALUE (2026-09-11, CI KERNEL SWEEP,
#: ``docs/audits/CI_KERNEL_SWEEP_2026_09_11.md``).  The witness below
#: reconstructs a pre-D1 ghost by driving a deliberately near-singular fit
#: into a fold.  WHETHER a given decentre folds is a rounding-level property
#: of that fit, so it is decided by the BLAS micro-kernel: at the historical
#: 5.60 mm the ghost reads ``bad_rel`` **0.490 on Haswell** and **1.00e-03 on
#: Sandybridge, Nehalem and Katmai alike** -- three decades under the 0.02 bar,
#: i.e. the witness simply does not reproduce there.  It is not gone; it has
#: MOVED.  Measured 2026-09-11 at one thread, the first rung of this ladder
#: that reproduces:
#:
#:     kernel        rung      bad_rel     (5.60 mm reads)
#:     Haswell       5.60 mm   4.900e-01   --
#:     Nehalem       5.80 mm   1.329e-01   1.003e-03
#:     Katmai        5.80 mm   9.608e-01   1.003e-03
#:     Sandybridge   5.85 mm   1.495e-01   1.003e-03
#:
#: ``docs/TESTING_STANDARDS.md`` restatement 3 is explicit about this shape:
#: "Scan a ladder if needed; hard-fail only when the ladder is exhausted AND
#: the fixed path misbehaves -- the fixed-path claim stays unconditional on
#: every arm."  The ladder is ordered so the historical rung is tried first
#: (Haswell stops at rung 1, Nehalem and Katmai at rung 2, Sandybridge at
#: rung 3), which keeps the cost at one or two extra solves.
#: ROUND 2 of the same day: the ladder needed a WIDER reach than the 5.50 ..
#: 6.00 mm it opened with.  The SIBLING witness
#: (:func:`test_off_centre_fit_disc_does_not_ghost_the_exit_field`) is
#: stricter -- it compares the broken arm against a spline ORACLE and needs
#: that oracle UNFOLDED at the same decentre -- and inside 5.50 .. 6.00 mm on
#: Nehalem there is exactly ONE loud rung (5.95 mm, 2.34e-02) and the oracle
#: folds there too.  5.30 mm is the near rung that satisfies both on that
#: kernel (3.00e-01 with a clean oracle); 6.60 mm is loud there as well
#: (2.44e-02) but its oracle folds.  The wide rungs sit AFTER the near ones,
#: so a kernel that matches early never pays for them.
_GHOST_XC_LADDER = (5.60e-3, 5.80e-3, 5.85e-3, 5.30e-3, 5.65e-3, 5.50e-3,
                    5.95e-3, 5.55e-3, 5.70e-3, 5.75e-3, 5.90e-3, 6.00e-3,
                    5.45e-3, 5.40e-3, 6.05e-3, 6.10e-3, 6.20e-3, 6.40e-3,
                    6.60e-3)


def _ghost_geometry(xc=None):
    """``(radius from the beam centre, input envelope, 3w beam-disc mask,
    input power)`` for the decentred-ghost fixture.

    ``xc`` defaults to the shipped ``_GHOST_XC``; the fail-before arms pass a
    rung of :data:`_GHOST_XC_LADDER`.
    """
    xc = _GHOST_XC if xc is None else float(xc)
    x = (np.arange(_GHOST_N) - _GHOST_N // 2) * _GHOST_DX
    r2 = (x[None, :] - xc) ** 2 + x[:, None] ** 2
    env = np.exp(-r2 / _GHOST_W ** 2).astype(np.complex128)
    return (np.sqrt(r2), env, r2 <= (3 * _GHOST_W) ** 2,
            float(np.sum(np.abs(env) ** 2)))


def _ghost_field(xc=None, **kw):
    """``(|E_out|, warning messages)`` for one decentred beam through one fast
    singlet.  ``kw`` overrides any ``apply_real_lens_traced`` argument -- used
    for the ``newton_fit='spline'`` oracle.

    ``x_c = 5.6 mm`` puts the beam disc wholly outside the aperture-relative
    ``_CARRIER_FIT_RADIUS_FRAC`` disc, i.e. the beam-disc-alone tier."""
    xc = _GHOST_XC if xc is None else float(xc)
    _, env, _, _ = _ghost_geometry(xc)
    call = dict(
        prescription=_singlet(32e-3, -32e-3, 1.6e-3, 'N-BK7',
                              _GHOST_AP, 'ghost'),
        wavelength=_WL, dx=_GHOST_DX, ray_subsample=8, n_workers=1,
        carrier=la.TiltedCarrier(_GHOST_RIN, 0.0, 0.0, xc, 0.0),
        fit_radius_beam_factor=2.0, amplitude_model='ray_density',
        preserve_input_phase='remap', remap_sampling='full',
        on_aperture_beam='silent')
    call.update(_TKW)
    call.update(kw)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        out = np.asarray(la.apply_real_lens_traced(env, **call))
    return np.abs(out), [str(m.message) for m in rec]


def _ghost_metrics(xc=None, **kw):
    """(off-beam power / input power, max off-beam amplitude / on-beam peak,
    warning messages)."""
    _, _, near, p_in = _ghost_geometry(xc)
    amp, msgs = _ghost_field(xc, **kw)
    peak = float(amp[near].max())
    assert peak > 0.0
    off_p = float(np.sum(amp[~near] ** 2)) / p_in
    return off_p, float(amp[~near].max()) / peak, msgs


def _folds(msgs):
    """How many 'fold caustic' warnings a run emitted."""
    return sum('fold caustic' in m for m in msgs)


def _pin_the_pre_d1_era(monkeypatch, _lt):
    """Pin every flag whose SHIPPED value independently cures the D1 ghost.

    A fail-before that inherits a default is not a fail-before.  Four separate
    later fixes each suppress this witness on their own -- the pre-C6 ray
    launch, the pre-D1 weighted restriction, the C13 conditioning step-down
    and the D15 deterministic Gram -- and the long comments at the two call
    sites record what each of them measures when left on.
    """
    monkeypatch.setattr(_lt, 'REMAP_STATIONARY_PHASE_LAUNCH', False)
    monkeypatch.setattr(_lt, '_FIT_DISC_OUTSIDE_WEIGHT_REL', 0.0)
    # another independent cure of the same hard-mask ghost: the forward
    # ring fill (2026-12-05) takes the band beyond the disc's image from
    # the traced map, so the fail-before arm switches it off too
    monkeypatch.setattr(_lt, 'REMAP_FORWARD_RING_FILL', False)
    monkeypatch.setattr(_lt, 'DECENTRED_FIT_PREDICTOR', False)
    monkeypatch.setattr(_lt, 'DECENTRED_FIT_ARBITER', False)
    monkeypatch.setattr(_lt, 'LSTSQ_CONDITIONING_STEPDOWN', False)
    monkeypatch.setattr(_lt, 'DETERMINISTIC_TRACED_FIT', False)


def _first_reproducing_rung(bar, quiet_oracle=False):
    """Walk :data:`_GHOST_XC_LADDER` until the pre-D1 ghost reproduces.

    Call with the pre-D1 era already pinned.  Returns
    ``(xc, amplitude, rel, msgs, scanned)`` for the FIRST rung whose off-beam
    relative amplitude clears ``bar`` AND whose run trips the fold detector --
    both, because a loud halo that the detector misses is a different defect
    from the one this witness is about.

    ``quiet_oracle`` adds a THIRD condition: the spline oracle at the same
    rung must itself be unfolded.  The caller that compares the broken arm
    against that oracle needs it (an oracle that folds is not the unfolded
    reference the comparison assumes), and the caller that only asks "does the
    fold detector fire on the broken arm" does not -- so it is opt-in, and the
    extra solve is paid only where it buys something.  MEASURED 2026-09-11:
    the oracle DOES fold at 5.80 mm on Nehalem, which is the rung the
    unqualified scan stops at there, so this is not a hypothetical.

    Raises with the whole scanned ladder if no rung reproduces: that is the
    "ladder exhausted" case of ``docs/TESTING_STANDARDS.md`` restatement 3,
    and it means the witness needs re-deriving rather than widening.
    """
    scanned = []
    for xc in _GHOST_XC_LADDER:
        _, _, near, p_in = _ghost_geometry(xc)
        amp, msgs = _ghost_field(xc)
        peak = float(amp[near].max())
        assert peak > 0.0, xc
        rel = float(amp[~near].max()) / peak
        nf = _folds(msgs)
        if not (rel > bar and nf >= 1):
            scanned.append((xc, rel, nf, None))
            continue
        if quiet_oracle:
            _ref, ref_msgs = _ghost_field(xc, newton_fit='spline')
            nf_ref = _folds(ref_msgs)
            scanned.append((xc, rel, nf, nf_ref))
            if nf_ref:
                continue
        else:
            scanned.append((xc, rel, nf, None))
        return xc, amp, rel, msgs, scanned
    raise AssertionError(
        'the pre-D1 ghost reproduces at NO rung of the decentre ladder '
        '(bar %.3e, quiet_oracle=%s): %s.  The witness must be re-derived, '
        'not widened -- see _GHOST_XC_LADDER and '
        'docs/audits/CI_KERNEL_SWEEP_2026_09_11.md.'
        % (bar, quiet_oracle,
           ['x_c=%.2f mm rel=%.4e folds=%d oracle_folds=%s'
            % (x * 1e3, r, f, o) for x, r, f, o in scanned]))


def _off_beam_peak(amp, near, rad):
    """``(flat index, radius, amplitude)`` of the brightest pixel OUTSIDE the
    3w beam disc."""
    j = int(np.argmax(np.where(near, -1.0, amp)))
    return j, float(rad.ravel()[j]), float(amp.ravel()[j])


def test_off_centre_fit_disc_does_not_ghost_the_exit_field(monkeypatch):
    """FAIL-BEFORE / PASS-AFTER for the exit FIELD (not just its centroid).

    Oracle: ``newton_fit='spline'``, the local bicubic interpolant of the same
    traced map -- it needs no fit-domain restriction at all, so whatever halo
    it shows is the real one."""
    import lumenairy.elements._lens_traced as _lt

    rad, _env, near, p_in = _ghost_geometry()
    ref, ref_msgs = _ghost_field(newton_fit='spline')
    ref_peak = float(ref[near].max())
    ref_off_p = float(np.sum(ref[~near] ** 2)) / p_in
    ref_rel = float(ref[~near].max()) / ref_peak
    assert ref_off_p < 1e-5 and ref_rel < 0.01     # the true halo is nothing

    good, good_msgs = _ghost_field()
    off_p = float(np.sum(good[~near] ** 2)) / p_in
    rel = float(good[~near].max()) / float(good[near].max())
    assert off_p < 10.0 * ref_off_p
    assert rel < 10.0 * ref_rel

    # fail-before: weight 0 outside the disc IS the hard sample mask.
    #
    # niche C6 (2026-07-30): the witness must ALSO be taken on the pre-C6 ray
    # launch.  This fixture hands ``preserve_input_phase='remap'`` an input
    # that does NOT carry its carrier's phase (a REAL Gaussian envelope under a
    # ``TiltedCarrier(R=60 mm)``), so the carrier-de-chirped residual is the
    # whole sphere and C6's stationary-phase launch correctly launches the
    # nearly-COLLIMATED congruence the field actually is.  That map is far less
    # aberrated over the launch square, and the hard-mask fit no longer folds:
    # measured with C6 on, ``bad_p`` 1.25e-7 against ``ref_off_p`` 1.45e-7 and
    # ``bad_rel`` 0.00075 -- i.e. the D1 defect this witness reproduces is
    # ALREADY absent.  The PASS-AFTER half above is unaffected and still runs
    # on the shipped configuration; only the historical fail-before needs its
    # historical launch.
    monkeypatch.setattr(_lt, 'REMAP_STATIONARY_PHASE_LAUNCH', False)
    monkeypatch.setattr(_lt, '_FIT_DISC_OUTSIDE_WEIGHT_REL', 0.0)
    # another independent cure of the same hard-mask ghost: the forward
    # ring fill (2026-12-05) takes the band beyond the disc's image from
    # the traced map, so the fail-before arm switches it off too
    monkeypatch.setattr(_lt, 'REMAP_FORWARD_RING_FILL', False)
    # 5.32.1: this arm reconstructs the pre-D1 library, so it has to pin
    # the pre-D1 SOLVER and the pre-D1 SELECTOR as well.  Both moved, and
    # each of them ALONE is enough to stop this witness reproducing:
    #
    #   * ``DECENTRED_FIT_PREDICTOR`` / ``DECENTRED_FIT_ARBITER`` now ship
    #     ``True``, and the selector reroutes the deliberately broken arm
    #     to whichever candidate fits the traced map better (measured:
    #     bad_rel 1.00e-03 against good_rel 7.51e-04, 1.3x, against a
    #     5x / 0.02 bar);
    #   * ``LSTSQ_CONDITIONING_STEPDOWN`` (niche C13) now solves the hard
    #     -mask fit stably instead of through a numerically singular Gram,
    #     and THE FOLD SIMPLY DOES NOT HAPPEN -- bad_p 2.29e-07 against a
    #     true halo of 1.30e-07 (1.8x, against a 50x bar), and the fold
    #     detector goes silent.  That is not this test breaking: D1's
    #     weighted restriction and C13's stable solve are two INDEPENDENT
    #     cures for the same defect (D1 removed the near-singularity from
    #     the design matrix, C13 removed the instability from the solve),
    #     and either one alone suppresses the ghost.  See
    #     ``docs/audits/C13_DEGREE6_CONDITIONING_2026_08_03.md``.
    #
    # A fail-before that inherits a default is not a fail-before.  Pin the
    # era; the witness assertions follow.
    monkeypatch.setattr(_lt, 'DECENTRED_FIT_PREDICTOR', False)
    monkeypatch.setattr(_lt, 'DECENTRED_FIT_ARBITER', False)
    monkeypatch.setattr(_lt, 'LSTSQ_CONDITIONING_STEPDOWN', False)
    #   * ``DETERMINISTIC_TRACED_FIT`` (niche D15, 2026-08-23) is a
    #     THIRD independent cure, and it acts one step earlier than
    #     C13's: it forms the hard-mask fit's Gram through a fixed
    #     pairwise tree instead of a threaded BLAS reduction, which is
    #     measurably more accurate, and the null-space draw this
    #     witness needs does not survive it.  Measured with it left on
    #     and the two flags above pinned: the ghost lobe collapses from
    #     6.737 mm to 1.200 mm (against a 1.400 mm detached-lobe bar)
    #     and ``bad_rel`` reads 1.00e-03 against a 0.02 bar.  Same
    #     sentence as C13's above: not this test breaking, a third cure
    #     for the same defect -- and a fail-before that inherits a
    #     default is not a fail-before.
    monkeypatch.setattr(_lt, 'DETERMINISTIC_TRACED_FIT', False)
    # LADDER, with the ORACLE condition (2026-09-11, CI KERNEL SWEEP,
    # docs/audits/CI_KERNEL_SWEEP_2026_09_11.md).  WHICH decentre folds is a
    # rounding-level property of the near-singular fit, so the kernel decides
    # it -- see _GHOST_XC_LADDER.  This witness is the STRICTER of the two: it
    # compares the broken arm against a spline ORACLE, so the rung it stops on
    # must ALSO leave that oracle unfolded, and every reference below is
    # recomputed at the rung actually found so the comparison stays
    # like-for-like.  MEASURED: Haswell, Sandybridge and Katmai stop at the
    # historical 5.60 mm; Nehalem walks to 5.30 mm (3.00e-01, clean oracle),
    # because inside 5.50 .. 6.00 mm its only loud rung has a folded oracle.
    xc_bad, bad, bad_rel, bad_msgs, _scan = _first_reproducing_rung(
        max(5.0 * ref_rel, 0.02), quiet_oracle=True)
    rad, _env2, near, p_in = _ghost_geometry(xc_bad)
    ref, ref_msgs = _ghost_field(xc_bad, newton_fit='spline')
    ref_peak = float(ref[near].max())
    ref_off_p = float(np.sum(ref[~near] ** 2)) / p_in
    ref_rel = float(ref[~near].max()) / ref_peak
    bad_p = float(np.sum(bad[~near] ** 2)) / p_in

    # ==================================================================
    # 2026-08-15 (docs/audits/FIX_RUNNER_PINS_2_2026_08_15.md).
    #
    # This site used to read ``assert bad_p > 50.0 * ref_off_p``.  That bar
    # HAD ALREADY BURNED once: the comment it carried recorded "the broken
    # arm's ghost magnitude is BLAS-build-dependent -- measured
    # bad_p / ref_off_p >1000x on local + 3.10/3.11/3.12 CI, 365x on 3.13
    # CI, the old 1000x bar failed there", and the response was to widen the
    # ratio 20x.  Widening a per-build magnitude is not a fix: it left a bar
    # sitting 7.3x above the worst measured platform on a quantity the file
    # itself calls build-dependent, with no principle setting the number.
    #
    # The ghost is a PRESENCE claim, not a magnitude claim.  It is replaced
    # by two discriminators that do not care how large the lobe comes out on
    # a given LAPACK:
    #
    #   (a) the FOLD DETECTOR -- a boolean the library already emits.  It
    #       fires on the broken arm and is silent on the spline oracle.
    #   (b) SUPPORT LOCATION -- WHERE the off-beam power sits.  The oracle's
    #       halo is a monotonically decaying Gaussian tail ATTACHED to the
    #       beam, so its brightest off-disc pixel is by construction the
    #       first pixel outside the 3w disc.  The broken arm's brightest
    #       off-disc pixel is a DETACHED lobe far outside it, at a radius
    #       where the oracle's field has no support at all.
    #
    # MEASURED, identical to every digit on both mounts (Windows py3.14 /
    # numpy 2.4.4 and WSL py3.12 / numpy 2.5.1):
    #
    #                folds   r(off-beam max)   |E| there   oracle |E| there
    #   oracle         0        1.200 mm        7.73e-04      7.73e-04
    #   shipped        0        1.200 mm        4.73e-04      7.73e-04
    #   broken         1        6.737 mm        4.89e-01      8.15e-121
    #
    # 1.200 mm IS 3w (the first pixel outside the disc); the "attached"
    # bar below allows 10 further pixels (1.400 mm), and the broken arm
    # sits 4.8x beyond it.  The oracle's amplitude under the ghost is 121
    # decades down -- 109 decades below the 1e-12 * peak support floor,
    # while the oracle's own halo maximum is 9 decades ABOVE it, so the
    # floor cleanly separates "has support" from "has none".
    # ==================================================================
    print(f'[D1 ghost] bad_p={bad_p:.6e} ref_off_p={ref_off_p:.6e} '
          f'ratio={bad_p / ref_off_p:.4g} (informational, not asserted); '
          f'bad_rel={bad_rel:.6e} ref_rel={ref_rel:.6e}')

    # (a) the fold detector fires on the broken arm, and only on it.
    assert _folds(ref_msgs) == 0, (
        f'the spline oracle must not trip the fold detector -- it is the '
        f'unfolded reference the broken arm is compared against; got '
        f'{ref_msgs}')
    assert _folds(bad_msgs) >= 1, (
        f'the broken (hard-mask, pre-D1/C13) arm must trip the ray-density '
        f'fold detector; got {bad_msgs}')

    # (b) support location: attached halo vs detached lobe.
    _, r_ref, _ = _off_beam_peak(ref, near, rad)
    _, r_good, _ = _off_beam_peak(good, near, rad)
    j_bad, r_bad, a_bad = _off_beam_peak(bad, near, rad)
    attached = 3.0 * _GHOST_W + 10.0 * _GHOST_DX      # 1.400 mm
    assert r_ref <= attached, (
        f"construction check: the spline oracle's halo must be ATTACHED to "
        f"the beam (brightest off-disc pixel within 10 px of the 3w edge); "
        f"got r = {r_ref * 1e3:.3f} mm")
    assert r_good <= attached, (
        f"the shipped arm's brightest off-disc pixel must sit on the "
        f"attached halo like the oracle's; got r = {r_good * 1e3:.3f} mm")
    assert r_bad > attached, (
        f"the broken arm's ghost must be a DETACHED lobe (measured "
        f"6.737 mm against a 1.400 mm bar); got r = {r_bad * 1e3:.3f} mm -- "
        f"the witness is no longer reproducing the D1 defect.")
    assert float(ref.ravel()[j_bad]) < 1e-12 * ref_peak, (
        f"the broken arm's ghost must land where the oracle has NO support: "
        f"oracle |E| = {float(ref.ravel()[j_bad]):.3e} against peak "
        f"{ref_peak:.3e} (measured 8.15e-121, i.e. 121 decades down) at "
        f"r = {r_bad * 1e3:.3f} mm where the broken arm carries "
        f"{a_bad:.3e}.")

    assert bad_rel > max(5.0 * ref_rel, 0.02), (bad_rel, ref_rel)


def test_the_fold_warning_on_an_off_centre_disc_was_a_true_positive(monkeypatch):
    """The ray-density caustic scan is NOT masked away for a decentred beam.

    It fired on exactly the calls that returned the spurious lobe above, so it
    was the only diagnostic the library emitted about a wrong field.  With the
    fit regularised the fold is gone at the source and the same unmasked scan
    is silent -- which is the only acceptable way for that warning to stop."""
    import lumenairy.elements._lens_traced as _lt

    _, good_rel, msgs = _ghost_metrics()
    assert _folds(msgs) == 0, msgs

    # niche C6: the fail-before witness needs the pre-C6 ray launch as well --
    # see the note in test_off_centre_fit_disc_does_not_ghost_the_exit_field.
    # The PASS-AFTER assertion above (no fold on the shipped configuration) is
    # taken with C6 in force and is unchanged.
    monkeypatch.setattr(_lt, 'REMAP_STATIONARY_PHASE_LAUNCH', False)
    monkeypatch.setattr(_lt, '_FIT_DISC_OUTSIDE_WEIGHT_REL', 0.0)
    # another independent cure of the same hard-mask ghost: the forward
    # ring fill (2026-12-05) takes the band beyond the disc's image from
    # the traced map, so the fail-before arm switches it off too
    monkeypatch.setattr(_lt, 'REMAP_FORWARD_RING_FILL', False)
    # 5.32.1: this arm reconstructs the pre-D1 library, so it has to pin
    # the pre-D1 SOLVER and the pre-D1 SELECTOR as well.  Both moved, and
    # each of them ALONE is enough to stop this witness reproducing:
    #
    #   * ``DECENTRED_FIT_PREDICTOR`` / ``DECENTRED_FIT_ARBITER`` now ship
    #     ``True``, and the selector reroutes the deliberately broken arm
    #     to whichever candidate fits the traced map better (measured:
    #     bad_rel 1.00e-03 against good_rel 7.51e-04, 1.3x, against a
    #     5x / 0.02 bar);
    #   * ``LSTSQ_CONDITIONING_STEPDOWN`` (niche C13) now solves the hard
    #     -mask fit stably instead of through a numerically singular Gram,
    #     and THE FOLD SIMPLY DOES NOT HAPPEN -- bad_p 2.29e-07 against a
    #     true halo of 1.30e-07 (1.8x, against a 50x bar), and the fold
    #     detector goes silent.  That is not this test breaking: D1's
    #     weighted restriction and C13's stable solve are two INDEPENDENT
    #     cures for the same defect (D1 removed the near-singularity from
    #     the design matrix, C13 removed the instability from the solve),
    #     and either one alone suppresses the ghost.  See
    #     ``docs/audits/C13_DEGREE6_CONDITIONING_2026_08_03.md``.
    #
    # A fail-before that inherits a default is not a fail-before.  Pin the
    # era; the assertions below are the originals, unchanged.
    monkeypatch.setattr(_lt, 'DECENTRED_FIT_PREDICTOR', False)
    monkeypatch.setattr(_lt, 'DECENTRED_FIT_ARBITER', False)
    monkeypatch.setattr(_lt, 'LSTSQ_CONDITIONING_STEPDOWN', False)
    #   * ``DETERMINISTIC_TRACED_FIT`` (niche D15, 2026-08-23) is a
    #     THIRD independent cure, and it acts one step earlier than
    #     C13's: it forms the hard-mask fit's Gram through a fixed
    #     pairwise tree instead of a threaded BLAS reduction, which is
    #     measurably more accurate, and the null-space draw this
    #     witness needs does not survive it.  Measured with it left on
    #     and the two flags above pinned: the ghost lobe collapses from
    #     6.737 mm to 1.200 mm (against a 1.400 mm detached-lobe bar)
    #     and ``bad_rel`` reads 1.00e-03 against a 0.02 bar.  Same
    #     sentence as C13's above: not this test breaking, a third cure
    #     for the same defect -- and a fail-before that inherits a
    #     default is not a fail-before.
    monkeypatch.setattr(_lt, 'DETERMINISTIC_TRACED_FIT', False)
    # LADDER, not the one decentre -- see _GHOST_XC_LADDER and the note at the
    # sibling witness.  The first rung that reproduces is Haswell 5.60 mm,
    # Nehalem / Katmai 5.80 mm, Sandybridge 5.85 mm.
    _xc_bad, _bad, bad_rel, bad_msgs, _scan = _first_reproducing_rung(
        max(5.0 * good_rel, 0.02))
    # ENVELOPE, not an absolute pin (2026-08-02): the broken configuration's
    # ghost magnitude is BLAS-build-dependent -- measured > 0.1 on local
    # builds and CPython 3.12/3.13 CI, but 0.0283 on 3.11 CI, which failed
    # the old absolute ``> 0.1`` bar without ever reaching the fold-fires
    # assertion below (the actual witness).  The platform-robust claim is
    # comparative: the broken arm is MUCH worse than the shipped one, and
    # the fold detector fires on it.
    assert bad_rel > max(5.0 * good_rel, 0.02), (bad_rel, good_rel)
    assert _folds(bad_msgs) >= 1, \
        'the fold detector no longer flags the folded fit -- retune the case'
    assert not hasattr(_lt, '_RAY_DENSITY_SCAN_SUPPORT_REL'), \
        'the caustic scan must not be masked to the beam support again'


def test_cheb2d_weights_are_a_weighted_least_squares():
    """Unit pin on the fit primitive, no optics.

    ``weights=None`` must take the historical unweighted branch exactly, and a
    weight array must solve ``min sum (w_i r_i)^2`` -- checked against an
    independent ``np.linalg.lstsq`` on the row-scaled system."""
    from lumenairy.elements._lens_traced import _Cheb2DEvaluator

    rng = np.random.default_rng(20260728)
    xs = np.linspace(-1.0, 1.0, 21)
    Xg, Yg = np.meshgrid(xs, xs, indexing='ij')
    vals = (0.3 + 1.1 * Xg - 0.7 * Yg + 0.4 * Xg ** 2 * Yg
            + 0.05 * rng.standard_normal(Xg.shape))
    ev_none = _Cheb2DEvaluator(xs, xs, vals, order=3)
    ev_ones = _Cheb2DEvaluator(xs, xs, vals, order=3,
                               weights=np.ones_like(vals))
    scale = float(np.max(np.abs(vals)))
    assert np.max(np.abs(np.asarray(ev_none.coeffs)
                         - np.asarray(ev_ones.coeffs))) <= 1e-10 * scale
    # a genuinely weighted case, against an independent lstsq
    w = np.where(Xg > 0.0, 1.0, 1e-3)
    ev_w = _Cheb2DEvaluator(xs, xs, vals, order=3, weights=w)
    mi = [(a, b) for a in range(4) for b in range(4 - a)]
    A = np.column_stack([np.polynomial.chebyshev.chebval(Xg.ravel(),
                                                         np.eye(4)[a])
                         * np.polynomial.chebyshev.chebval(Yg.ravel(),
                                                           np.eye(4)[b])
                         for a, b in mi])
    ref, *_ = np.linalg.lstsq(A * w.ravel()[:, None], vals.ravel() * w.ravel(),
                              rcond=None)
    assert np.max(np.abs(np.asarray(ev_w.coeffs) - ref)) <= 1e-8 * scale
    assert np.max(np.abs(np.asarray(ev_w.coeffs)
                         - np.asarray(ev_none.coeffs))) > 1e-3 * scale
    with pytest.raises(ValueError, match='weights shape'):
        _Cheb2DEvaluator(xs, xs, vals, order=3, weights=np.ones(3))


def test_multi_broadcasts_one_shared_tilted_carrier():
    """``TiltedCarrier`` is a ``NamedTuple``, i.e. a ``tuple``.

    ``apply_real_lens_traced_multi`` picks 'per-emitter list' vs 'broadcast'
    with an ``isinstance(..., (list, tuple))`` test, so one shared spec used to
    be UNPACKED into its five fields as five per-emitter scalar carriers --
    silently, and only for n == 5 (any other n raised naming a list the caller
    never wrote)."""
    n_grid, dx, w = 256, 20e-6, 3e-4
    x = (np.arange(n_grid) - n_grid // 2) * dx
    presc = _singlet(60e-3, -60e-3, 3e-3, 'N-BK7', 6e-3, 'm')
    tc = la.TiltedCarrier(0.200, 0.020, 0.010, 0.5e-3, 0.25e-3)
    # on_carrier_frame='ignore' (refactor 1b per-emitter frame check): one
    # DECENTRED carrier shared by emitters at (0.4 k mm, 0) names a position
    # none of them sits at; the subject is tuple-vs-list broadcasting only.
    kw = dict(prescription=presc, wavelength=_WL, dx=dx, ray_subsample=8,
              n_workers=1, on_carrier_frame='ignore', **_TKW)
    for n in (2, 5):
        fields = [np.exp(-((x[None, :] - 0.4e-3 * k) ** 2 + x[:, None] ** 2)
                         / w ** 2).astype(np.complex128) for k in range(n)]
        with _named_warnings((_W_APERTURE,), f'multi, n = {n}'):
            one = np.asarray(la.apply_real_lens_traced_multi(
                fields, carriers=tc, **kw))
            many = np.asarray(la.apply_real_lens_traced_multi(
                fields, carriers=[tc] * n, **kw))
        scale = float(np.max(np.abs(many)))
        assert scale > 0.0
        assert np.max(np.abs(one - many)) <= 1e-10 * scale
    # a genuine per-emitter list of the WRONG length still raises
    fields = [fields[0], fields[1]]
    with pytest.raises(ValueError, match='carriers list length'):
        la.apply_real_lens_traced_multi(fields, carriers=[tc] * 3, **kw)
