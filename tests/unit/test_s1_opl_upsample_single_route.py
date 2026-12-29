"""s1-opl-upsample: ONE coarse->fine OPL upsample (cubic) for every input.

``apply_real_lens_traced`` solves the OPL on a coarse ray lattice (spacing
``h = ray_subsample * dx``) and interpolates it to the wave grid.  Until
s1-opl-upsample that interpolation was BILINEAR whenever no input carrier
engaged (every collimated / plane-wave input), cubic otherwise.  The bilinear
residual ``h^2 OPL'' t (1 - t) / 2`` is periodic in the lattice: a PHASE
ripple with a period of ``ray_subsample`` pixels, i.e. spectral lines at
``m / (rs dx)``.  It was the whole of the "fast free leg" known defect
(``test_propagation_known_defects.py::test_chain_free_leg_after_a_fast_group``,
now an ordinary regression test).

Every assertion here is STRUCTURAL -- no number copied from a run:
  * the route: the collimated input, the engaged-carrier input, the row-band
    assembly and the backward-trace inversion all go through the ONE helper;
  * the spectrum: at the lattice frequencies the exit field holds no more power
    (relative to the same field's power at the same radius off the axes) than
    the converged rs-1 field does -- the lattice adds no line;
  * the convergence: the exit phase approaches the rs-1 phase at the cubic
    order in ``h`` (4), not the bilinear one (2); and the helper itself, on an
    analytic eikonal, converges at order 4 where an order-1 interpolation of
    the same samples converges at order 2 (the control that shows the
    assertion can fail);
  * the NaN fill (review of the plain-cubic 0-fill form, 38d36696..07adce6c,
    F1): the cubic prefilter carries the
    value of a NaN cell several cells into the lit support, so the route
    subtracts the paraxial quadratic and fills NaN cells with the nearest
    residual.  Asserted as (a) exact equivariance -- adding any quadratic to
    a coarse OPL with NaN holes adds exactly that quadratic to the output --
    and (b) on the element, the lit field does not depend on how far the
    DARK Newton mask extends (a 0-fill made that dependence the whole rs-8
    error).
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import os
import re
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.elements import _lens_traced as LT

LAM = 1.31e-6

# Every warning the element and chain calls in this file may emit, NAMED
# (review S1 / S3, 2026-12-09: they ran under a blanket
# ``simplefilter('ignore')``; the child process of the BLAS-thread test is
# the one exception -- only its bytes are read).  Measured on this route: the fast singlet's
# polynomial ray-map fit misses the traced rays by 1.5-5.6 waves rms where the
# beam is, 10-23 % of the Newton pixels stop at the iteration cap, the
# evaluator refuses at guard G2 (det J changes sign), the exit NA asks for a
# finer dx than the grid has, and the narrow beam trips the aperture:beam
# ratio guard.  None of them is the subject of these tests; each is named so a
# NEW warning fails here instead of passing silently.
_W_NEWTON_CAP = (RuntimeWarning, r'Newton inversion: \d+/\d+ pixels .* did not converge')
_W_NA_EXIT = (RuntimeWarning, r'the exit beam converges at NA_exit=')
_W_G2 = (RuntimeWarning, r'inverse-characteristic per-pixel evaluator refused to build -- guard G2')
_W_FIT_MISS = (RuntimeWarning, r'the polynomial ray-map fit misses the traced rays where the beam is')
_W_AP_BEAM = (RuntimeWarning, r'aperture:beam ratio beyond which the traced OPL fit can be corrupted')
_EXPECT_FAST_SINGLET = (_W_NEWTON_CAP, _W_NA_EXIT, _W_G2, _W_FIT_MISS, _W_AP_BEAM)
# The evaluator-off notice is NOT tolerated anywhere: it is REQUIRED on the
# backward_trace case (that inversion_method turns the inverse-characteristic
# evaluator off, and the call must say so) and asserted ABSENT on the others.
_W_EVAL_OFF = (RuntimeWarning, r'the inverse-characteristic per-pixel evaluator is OFF for this '
                               r"configuration \(inversion_method='backward_trace'\)")
# The parabola <-> sphere band-limit notice, named on the chain coarse-leg
# fixture only (see there).
_W_SPHERE_PARAB = (RuntimeWarning, r'_sphere_parab_conversion: the band-limit radius r_safe=')
# The chain's one summary of its element calls' envelope-diffraction reading
# (on_envelope_diffraction='warn' by default), named on the chain coarse-leg
# fixture only.
_W_ENVELOPE_CHAIN = (RuntimeWarning, r"propagate_traced_carrier_chain: envelope_diffraction="
                                     r"'\w+': \d+ of \d+ element calls read ")


class UnexpectedWarning(Exception):
    """A warning no test named.  NOT an AssertionError: a strict
    ``xfail(raises=AssertionError)`` must be met by its own measurement, never
    by an unexpected warning raised inside a shared fixture."""


def _matches(w, named):
    return any(issubclass(w.category, c) and re.search(p, str(w.message)) for c, p in named)


@contextlib.contextmanager
def _named_warnings(expect, label, required=()):
    """Record every warning; raise :class:`UnexpectedWarning` on any not named
    in ``expect`` or ``required`` (category, regex); assert that each of
    ``required`` WAS emitted; re-emit the rest so the run's summary (or an
    enclosing recorder) still sees them."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        yield
    bad = [f'{w.category.__name__}: {str(w.message)[:600]}' for w in rec
           if not _matches(w, tuple(expect) + tuple(required))]
    if bad:
        raise UnexpectedWarning(f'{label}: unexpected warning(s): ' + ' | '.join(bad))
    for c, p in required:
        assert any(_matches(w, ((c, p),)) for w in rec), f'{label}: the required warning {p!r} was not raised'
    for w in rec:
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)


@contextlib.contextmanager
def _upsample_calls(monkeypatch):
    """Count the calls to the ONE coarse->fine OPL route while the block runs
    (pins a test to that route: if the inverse-characteristic evaluator ever
    ENGAGED on its fixture, the route would not run and the test would read
    nothing about it)."""
    calls = []
    real = LT._opl_upsample

    def spy(prepared, coords):
        calls.append(np.shape(coords))
        return real(prepared, coords)
    monkeypatch.setattr(LT, '_opl_upsample', spy)
    try:
        yield calls
    finally:
        monkeypatch.setattr(LT, '_opl_upsample', real)


def _fast_singlet():
    """f = 8 mm biconvex N-BK7 singlet (the known-defects fast-leg lens)."""
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 8e-3
    return la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=4e-3)


def _gauss(N, span, w):
    dx = span / N
    x = (np.arange(N) - N / 2) * dx
    return np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2).astype(np.complex128), dx


def _call(E, dx, rs, required=(), **kw):
    kw.setdefault('inverse_map', False)          # the coarse-lattice route is the subject
    with _named_warnings(_EXPECT_FAST_SINGLET, f'element call, rs {rs}, {sorted(kw)}',
                         required=required):
        return np.asarray(la.apply_real_lens_traced(
            E, prescription=_fast_singlet(), wavelength=LAM, dx=dx,
            ray_subsample=rs, n_workers=1, **kw))


@functools.lru_cache(maxsize=1)
def _exit_fields():
    """Collimated w = 0.8 mm beam through the fast singlet, N = 384 on a 6 mm
    grid (wider than the 4 mm aperture, so the field's own spectrum carries no
    periodic-wrap streaks), at ray_subsample 1 / 2 / 4 / 8."""
    E, dx = _gauss(384, 6e-3, 0.8e-3)
    return dx, {rs: _call(E, dx, rs) for rs in (1, 2, 4, 8)}


# ---------------------------------------------------------------------------
# the route
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('case', ['collimated', 'carrier', 'banded', 'backward_trace'])
def test_every_input_takes_the_one_upsample_route(monkeypatch, case):
    """Every input goes through the one helper.  The evaluator-off notice is
    part of the claim: the backward_trace case runs with the
    inverse-characteristic evaluator OFF and must SAY so; every other case
    must not raise it."""
    calls = []
    real = LT._opl_upsample

    def spy(prepared, coords):
        calls.append(np.shape(coords))
        return real(prepared, coords)
    monkeypatch.setattr(LT, '_opl_upsample', spy)
    E, dx = _gauss(128, 4e-3, 0.8e-3)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        if case == 'collimated':
            _call(E, dx, 4)
        elif case == 'carrier':
            x = (np.arange(128) - 64) * dx
            r2 = x[None, :] ** 2 + x[:, None] ** 2
            Ec = E * np.exp(1j * 2 * np.pi / LAM * r2 / (2 * 0.05))
            _call(Ec, dx, 4, carrier=0.05)
        elif case == 'banded':
            _call(E, dx, 4, sag_chunk_rows=32)
        else:
            _call(E, dx, 4, required=(_W_EVAL_OFF,), inversion_method='backward_trace',
                  inverse_map=None)
    eval_off = [w for w in seen if _matches(w, (_W_EVAL_OFF,))]
    if case == 'backward_trace':
        assert eval_off, 'backward_trace: the evaluator-off notice was not raised'
    else:
        assert not eval_off, f'{case}: the evaluator-off notice was raised'
    assert calls, f'{case}: the coarse OPL never went through _opl_upsample'
    if case == 'banded':
        assert len(calls) == 4, calls               # one call per 32-row band of 128


def test_band_assembly_matches_the_whole_grid_on_a_collimated_input():
    """The collimated input now takes the cubic route on BOTH decompositions;
    map_coordinates is pointwise in the output, so they agree to the bit."""
    E, dx = _gauss(128, 4e-3, 0.8e-3)
    assert np.array_equal(_call(E, dx, 4, sag_chunk_rows=0), _call(E, dx, 4, sag_chunk_rows=16))


# ---------------------------------------------------------------------------
# the spectrum
# ---------------------------------------------------------------------------
def _axis_line_over_diagonal(env, rs, rad=2.5):
    """Power in discs on the axes at the lattice frequencies k = m N / rs
    (m = 1 .. rs-1), over the power in the same discs at 45 degrees (same
    |k|): the field's own spectrum at that radius is the reference."""
    N = env.shape[0]
    P = np.abs(np.fft.fft2(env)) ** 2
    kk = np.fft.fftfreq(N) * N
    KX, KY = np.meshgrid(kk, kk)

    def disc(cx, cy):
        return P[(KX - cx) ** 2 + (KY - cy) ** 2 <= rad * rad].sum()
    on = off = 0.0
    for m in range(1, rs):
        k = m * N / rs
        if k > N / 2:
            k -= N
        a = abs(k) / np.sqrt(2.0)
        for s in (1, -1):
            on += disc(s * k, 0) + disc(0, s * k)
        off += sum(disc(sx * a, sy * a) for sx in (1, -1) for sy in (1, -1))
    return on / off


@pytest.mark.parametrize('rs', [4, 8])
def test_no_spectral_line_at_the_lattice_frequencies(rs):
    """The exit field referenced to the rs-1 wavefront, ``E_rs exp(-i arg E_1)``,
    must not concentrate power on the axes at ``m / (rs dx)`` beyond what the
    converged field itself shows there (the same ratio on ``|E_1|``).  The
    factor 2 reads "no more than doubles the field's own axis/diagonal
    contrast"; the bilinear route exceeded it by two to three orders of
    magnitude on this fixture (CHANGELOG, s1-opl-upsample)."""
    _dx, F = _exit_fields()
    ref = np.exp(-1j * np.angle(F[1]))
    own = _axis_line_over_diagonal(F[1] * ref, rs)
    got = _axis_line_over_diagonal(F[rs] * ref, rs)
    assert got <= 2.0 * own, f'rs {rs}: axis/diagonal power {got:.3g} against the field\'s own {own:.3g}'


# ---------------------------------------------------------------------------
# the convergence
# ---------------------------------------------------------------------------
def _phase_rms_vs(F, R, frac=0.1):
    A = np.abs(R)
    m = A > frac * A.max()
    d = np.angle(F[m] * np.conj(R[m]))
    w = A[m] ** 2
    d = np.angle(np.exp(1j * (d - np.angle(np.sum(w * np.exp(1j * d))))))
    return float(np.sqrt(np.sum(w * d * d) / w.sum()))


def test_exit_phase_converges_at_the_cubic_order():
    """Exit phase against the rs-1 result where the beam is (|E| > 0.1 max),
    at rs 2 / 4 / 8: it must fall monotonically as rs falls, and the fitted
    order in h must be the cubic spline's (4), not the bilinear route's (2).
    The bar, 3, sits between the two."""
    _dx, F = _exit_fields()
    rss = (2, 4, 8)
    e = [_phase_rms_vs(F[rs], F[1]) for rs in rss]
    assert e[0] < e[1] < e[2], e
    p = np.polyfit(np.log(rss), np.log(e), 1)[0]
    assert p >= 3.0, f'order {p:.2f} in h (errors {e})'


def test_helper_converges_at_order_four_and_order_one_at_two():
    """``_opl_upsample`` on samples of an analytic eikonal (a sphere of radius
    8 mm, the OPL of an f = 8 mm focus): interior max error at h, h/2, h/4
    away from the lattice edge.  Cubic: order 4.  The CONTROL -- order-1
    interpolation of the same samples -- gives order 2, so the assertion can
    tell the two routes apart."""
    from scipy.ndimage import map_coordinates
    f, L, N = 8e-3, 2.4e-3, 384
    dx = L / N
    x = (np.arange(N) - N / 2) * dx
    exact = np.sqrt(x[None, :] ** 2 + x[:, None] ** 2 + f * f)
    inner = np.zeros((N, N), bool)
    inner[N // 4:3 * N // 4, N // 4:3 * N // 4] = True
    hs, e3, e1 = (16, 8, 4), [], []
    for sub in hs:
        coarse = exact[::sub, ::sub]
        ax = np.arange(N, dtype=np.float64) / sub
        co = np.empty((2, N, N))
        co[0] = ax[:, None]
        co[1] = ax[None, :]
        e3.append(float(np.abs(LT._opl_upsample(LT._opl_upsample_prepare(coarse), co)
                               - exact)[inner].max()))
        e1.append(float(np.abs(map_coordinates(coarse, co, order=1, mode='nearest') - exact)[inner].max()))
    p3 = np.polyfit(np.log(hs), np.log(e3), 1)[0]
    p1 = np.polyfit(np.log(hs), np.log(e1), 1)[0]
    assert p3 >= 3.5, (p3, e3)
    assert p1 <= 2.5, (p1, e1)


# ---------------------------------------------------------------------------
# the NaN fill (review F1 of the plain-cubic 0-fill form, 38d36696..07adce6c)
# ---------------------------------------------------------------------------
def test_adding_a_quadratic_to_the_coarse_opl_adds_exactly_that_quadratic():
    """Equivariance: for a coarse OPL with a NaN region (a disc boundary, as a
    clipped support has), ``upsample(opl + q) - upsample(opl)`` must equal
    ``q`` at every fine pixel nearer a valid cell, for any quadratic ``q``
    (piston, tilt, defocus, astigmatism).  The route fits and removes the
    paraxial quadratic before the cubic prefilter, so a change of the
    quadratic part cannot reach the interpolated residual at all -- and in
    particular cannot steer the edge transient.  A 0-filled NaN cell (the
    plain-cubic form, 38d36696..07adce6c) turns an added piston into a jump at
    the NaN edge and
    fails this by orders of magnitude.  Bar: 1e-9 of the added quadratic's
    range -- the lstsq and float rounding floor, ten decades under a jump."""
    rng = np.random.default_rng(12)
    n, sub = 48, 8
    u = np.arange(n, dtype=np.float64)
    U, V = np.meshgrid(u, u, indexing='ij')
    rr = np.hypot(U - 23.3, V - 24.6)
    base = 1e-3 * (rr / 20.0) ** 4 + 3e-5 * np.sin(U / 7.0) * np.cos(V / 9.0)
    base[rr > 19.5] = np.nan
    N = n * sub
    ax = np.arange(N, dtype=np.float64) / sub
    co = np.empty((2, N, N))
    co[0] = ax[:, None]
    co[1] = ax[None, :]
    valid = np.hypot(co[0] - 23.3, co[1] - 24.6) < 19.0
    out0 = LT._opl_upsample(LT._opl_upsample_prepare(base), co)
    for _ in range(3):
        c = rng.normal(size=6) * np.array([5e-3, 1e-4, 1e-4, 2e-6, 2e-6, 2e-6])

        def q(a, b):
            return c[0] + c[1] * a + c[2] * b + c[3] * a * a + c[4] * a * b + c[5] * b * b
        out1 = LT._opl_upsample(LT._opl_upsample_prepare(base + q(U, V)), co)
        want = q(co[0], co[1])
        rng_q = float(np.ptp(want[valid]))
        err = float(np.max(np.abs((out1 - out0 - want)[valid])))
        assert err <= 1e-9 * rng_q, (err, rng_q)


def test_the_lit_field_does_not_depend_on_how_far_the_dark_mask_extends(monkeypatch):
    """Element, DEFAULT call (ray_subsample 8, inverse_map left to its
    default; on this fixture the evaluator refuses at guard G2 and the coarse
    route runs -- ASSERTED, review S1, so the test cannot go vacuous if the
    evaluator ever engages here), a w = 0.5 mm beam whose Newton amplitude mask (|E| > 1e-4 of
    peak, dilated by ``newton_mask_dilate_coarse_px`` coarse cells) ends
    inside the 4 mm aperture: moving that dark NaN edge out by two coarse
    cells (dilation 2 -> 4) changes nothing the beam can see, so the lit
    phase (|E| > 1e-2 of peak) must not move by more than a tenth of the
    call's own interpolation error against rs 1.  With the 0-filled NaN
    cells of the plain-cubic form (38d36696..07adce6c, measured on 07adce6c)
    the transient from the dark edge reached the lit
    region and the dependence was the WHOLE rs-8 error (ratio 0.94); one
    decade is the line between "does not dominate" and "is the error"."""
    E, dx = _gauss(384, 6e-3, 0.5e-3)
    kw = dict(prescription=_fast_singlet(), wavelength=LAM, dx=dx, n_workers=1)

    def run(rs, dil):
        with _named_warnings(_EXPECT_FAST_SINGLET, f'rs {rs}, dilation {dil}'), \
                _upsample_calls(monkeypatch) as calls:
            out = np.asarray(la.apply_real_lens_traced(
                E, ray_subsample=rs, newton_mask_dilate_coarse_px=dil, **kw))
        if rs > 1:
            assert calls, f'rs {rs}, dilation {dil}: the coarse OPL route did not run'
        return out
    F1 = run(1, 2)
    A = np.abs(F1)
    lit = A > 1e-2 * A.max()
    w = A[lit] ** 2

    def ph_rms(a, b):
        d = np.angle(a[lit] * np.conj(b[lit]))
        d = np.angle(np.exp(1j * (d - np.angle(np.sum(w * np.exp(1j * d))))))
        return float(np.sqrt(np.sum(w * d * d) / w.sum()))
    F8 = run(8, 2)
    dep = ph_rms(F8, run(8, 4))
    err = ph_rms(F8, F1)
    assert dep <= 0.1 * err, f'mask dependence {dep:.3e} rad against the rs-8 error {err:.3e} rad'


# ---------------------------------------------------------------------------
# a LIT support edge, read in the rim band, one test per route (review F1)
# ---------------------------------------------------------------------------
_AP_R = 2e-3                       # the fast singlet's aperture radius


def _rim_vs_interior(F, R, dx):
    """(rim, interior) intensity-weighted rms phase error of ``F`` against
    ``R`` on the lit pixels (|R| > 1e-2 of peak): rim = 0.8-1.0 of the
    aperture radius, interior = inside 0.8 of it."""
    n = R.shape[0]
    x = (np.arange(n) - n / 2) * dx
    r = np.hypot(x[None, :], x[:, None]) / _AP_R
    A = np.abs(R)
    lit = A > 1e-2 * A.max()
    d = np.angle(F * np.conj(R))
    w = A ** 2
    d0 = np.angle(np.sum(w[lit] * np.exp(1j * d[lit])))
    d = np.angle(np.exp(1j * (d - d0)))

    def rms(m):
        return float(np.sqrt(np.sum(w[m] * d[m] ** 2) / np.sum(w[m])))
    return rms(lit & (r >= 0.8) & (r < 1.0)), rms(lit & (r < 0.8))


def _assert_edge_not_limiting(rim, inner, label):
    """At rs 4 a lit, clipped support edge must not be the limiting term: the
    rim band's rms phase error within one decade of the interior's.  The
    0-filled NaN cells of the plain-cubic form (measured on 07adce6c) put it at 49x on this fixture (and the
    bilinear route at ~1x only because its interior error was itself
    0.17 rad).  At rs 8 the edge IS still the limiting term (~30x, 1.3e-3
    rad against an O(h^4) interior of 4e-5 rad) -- recorded in the
    CHANGELOG, not asserted."""
    assert rim <= 10.0 * inner, f'{label}: rim {rim:.3e} rad against interior {inner:.3e} rad'


def _clipped():
    """w = 1.6 mm beam on the 4 mm aperture: the aperture cuts the beam at
    0.21 of its peak amplitude, so the support edge is LIT."""
    return _gauss(384, 6e-3, 1.6e-3)


@pytest.mark.parametrize('route', ['whole_grid', 'default_call', 'banded'])
def test_a_lit_clipped_edge_is_not_the_limiting_term_at_rs_4(route, monkeypatch):
    """``default_call`` leaves ``inverse_map`` at its default: on this fixture
    the evaluator refuses (guard G2) and the coarse route runs -- asserted
    through the route spy (review S1)."""
    E, dx = _clipped()
    kw = {'whole_grid': dict(inverse_map=False, sag_chunk_rows=0),
          'default_call': {},
          'banded': dict(inverse_map=False, sag_chunk_rows=48)}[route]
    with _named_warnings(_EXPECT_FAST_SINGLET, route):
        F1 = np.asarray(la.apply_real_lens_traced(
            E, prescription=_fast_singlet(), wavelength=LAM, dx=dx, ray_subsample=1, n_workers=1))
        with _upsample_calls(monkeypatch) as calls:
            F4 = np.asarray(la.apply_real_lens_traced(
                E, prescription=_fast_singlet(), wavelength=LAM, dx=dx, ray_subsample=4, n_workers=1,
                **kw))
    assert calls, f'{route}: the coarse OPL route did not run'
    _assert_edge_not_limiting(*_rim_vs_interior(F4, F1, dx), route)


@functools.lru_cache(maxsize=1)
def _chain_leg_fields():
    """The chain's coarse legs force ``inverse_map=False`` and take the coarse
    route on every group: a collimated first group (no engaged carrier) with
    the lit clipped edge, read at the group exit (final_distance 0), at
    ray_subsample 1 / 4 / 8."""
    E, dx = _clipped()
    g = [{'prescription': _fast_singlet(), 'gap_before': 0.0}]
    out = {}
    for rs in (1, 4, 8):
        # _W_SPHERE_PARAB: r_safe ~ 2.5 w here (clipped w 1.6 mm beam behind the |R| 7.65 mm singlet); its consumer, apply_real_lens_traced, is the unaffected path.
        with _named_warnings(_EXPECT_FAST_SINGLET + (_W_SPHERE_PARAB, _W_ENVELOPE_CHAIN),
                             f'chain coarse leg, rs {rs}'):
            r = la.propagate_traced_carrier_chain(E, g, LAM, dx, r_in=np.inf, ray_subsample=rs,
                                                  n_workers=1, final_distance=0.0)
        out[rs] = (np.asarray(r.field), float(r.dx))
    assert len({d for _, d in out.values()}) == 1, [d for _, d in out.values()]
    return out


def test_the_chain_coarse_leg_interior_follows_the_cubic_order():
    """Interior (< 0.8 of the aperture radius, lit) phase error against rs 1
    on the chain leg, rs 8 against rs 4: within one decade of the h^4 law
    (ratio <= 10 * 2^4).  The 0-filled route read a ratio of ~890 here --
    the lit edge's transient reaching 0.8 a at rs 8 (1.85e-3 rad against
    3.9e-5 with the fill)."""
    F = _chain_leg_fields()
    i4 = _rim_vs_interior(F[4][0], F[1][0], F[1][1])[1]
    i8 = _rim_vs_interior(F[8][0], F[1][0], F[1][1])[1]
    assert i8 <= 10.0 * 2 ** 4 * i4, (i8, i4)


def test_a_lit_clipped_edge_is_not_the_limiting_term_on_a_chain_coarse_leg():
    """Strict xfail until s1-lattice-amplitude: the rim band read 0.45 rad rms
    phase at rs 4 (the entrance stop formed on the coarse lattice).  With the
    stop read per pixel it reads 4.9e-6 rad against an interior of 2.1e-6 rad
    (bound 2.1e-5 rad)."""
    F = _chain_leg_fields()
    _assert_edge_not_limiting(*_rim_vs_interior(F[4][0], F[1][0], F[1][1]), 'chain coarse leg')


def test_a_lit_clipped_edge_is_not_the_limiting_term_on_the_gpu_route():
    """``use_gpu=True`` runs the fits and the Newton on the device and brings
    the coarse OPL back (cp.asnumpy) to the same upsample helper."""
    if not LT._ensure_cupy_loaded():
        pytest.skip('CuPy not available to lumenairy on this box')
    E, dx = _clipped()
    with _named_warnings(_EXPECT_FAST_SINGLET, 'gpu route'):
        F1 = np.asarray(la.apply_real_lens_traced(
            E, prescription=_fast_singlet(), wavelength=LAM, dx=dx, ray_subsample=1, n_workers=1))
        try:
            F4 = np.asarray(la.apply_real_lens_traced(
                E, prescription=_fast_singlet(), wavelength=LAM, dx=dx, ray_subsample=4,
                n_workers=1, use_gpu=True))
        except Exception as ex:  # noqa: BLE001 -- only a CuPy / CUDA toolchain failure skips
            if type(ex).__module__.split('.')[0] in ('cupy', 'cupy_backends'):
                pytest.skip(f'CuPy present but its kernels do not build here: {type(ex).__name__}')
            raise
    _assert_edge_not_limiting(*_rim_vs_interior(F4, F1, dx), 'gpu')


# ---------------------------------------------------------------------------
# the reference fit: no gelsd, thread-invariant bits (review B1)
# ---------------------------------------------------------------------------
def test_the_reference_fit_never_reaches_gelsd(monkeypatch):
    """``np.linalg.lstsq`` (LAPACK gelsd) is banned in ``_lens_traced`` (B7:
    its OpenMP pool deadlocks nested inside JAX's), and the exit field is
    promised thread-invariant (``DETERMINISTIC_TRACED_FIT``, D15).  The
    quadratic reference must therefore go through
    ``_solve_lstsq_thread_safe``.  Poisoned ``lstsq``; the element's coarse
    route on a clipped beam (NaN holes in the coarse OPL) must still run, and
    so must the helper on its own.  The first form of the fill (44e564fa)
    called ``np.linalg.lstsq`` directly and fails here."""
    def _poisoned(*a, **k):
        raise AssertionError('np.linalg.lstsq (gelsd) reached from the OPL reference fit')
    monkeypatch.setattr(LT.np.linalg, 'lstsq', _poisoned)
    n = 40
    u = np.arange(n, dtype=np.float64)
    rr = np.hypot(u[:, None] - 19.5, u[None, :] - 20.5)
    coarse = 1e-3 * (rr / n) ** 2 + 1e-6 * (rr / n) ** 4
    coarse[rr > 17.0] = np.nan
    assert LT._opl_upsample_prepare(coarse)[2] == 'quadratic'
    E, dx = _gauss(384, 6e-3, 1.6e-3)
    with _upsample_calls(monkeypatch) as calls:
        out = _call(E, dx, 8)
    assert calls and np.isfinite(out).all()


_THREAD_CHILD = textwrap.dedent(
    """
    import hashlib, sys, warnings
    import numpy as np
    import lumenairy as la
    assert la.__file__.startswith(sys.argv[1]), (la.__file__, sys.argv[1])
    LAM = 1.31e-6
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 8e-3
    presc = la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=4e-3)
    N, span, w = 1024, 6e-3, 1.6e-3
    dx = span / N
    x = (np.arange(N) - N / 2) * dx
    E = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2).astype(np.complex128)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')   # a child process: only the bytes are read
        F = np.asarray(la.apply_real_lens_traced(
            E, prescription=presc, wavelength=LAM, dx=dx, ray_subsample=8,
            inverse_map=False, n_workers=1))
    print('SHA', hashlib.sha1(np.ascontiguousarray(F).tobytes()).hexdigest())
    """)


def test_the_exit_field_does_not_move_with_the_blas_thread_count():
    """The coarse route's exit field (``inverse_map=False``, rs 8, N 1024, a
    clipped beam so the NaN fill and the reference fit both run) must have
    the SAME BYTES with 1 and with 8 BLAS / OpenMP threads, each in a fresh
    process.  What this pins is the D15 promise for the whole call, the new
    reference fit included.  Measured on the OpenBLAS 0.3.31 build of the box
    this was written on: the gelsd call of 44e564fa happened to be
    thread-invariant there too (same bytes at 1 / 4 / 8 threads), so this
    test does not by itself fail on 44e564fa -- the poisoned-gelsd test above
    is the fail-before; this one is the guarantee the change is for."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(la.__file__)))
    shas = []
    for th in ('1', '8'):
        env = dict(os.environ)
        for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
            env[k] = th
        env['PYTHONPATH'] = root + os.pathsep + env.get('PYTHONPATH', '')
        proc = subprocess.run([sys.executable, '-c', _THREAD_CHILD, os.path.dirname(os.path.abspath(la.__file__))],
                              env=env, capture_output=True, stdin=subprocess.DEVNULL, text=True, timeout=600)
        assert proc.returncode == 0, f'{th} threads:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr[-2000:]}'
        shas.append([ln for ln in proc.stdout.splitlines() if ln.startswith('SHA ')][-1])
    assert shas[0] == shas[1], shas


# ---------------------------------------------------------------------------
# the lowest-order reference the data supports (review N1)
# ---------------------------------------------------------------------------
def _patch(cells, n=12):
    """A coarse OPL that is finite only on ``cells`` (row, col): a large
    piston, a tilt and a small curvature, NaN elsewhere -- a LIT support edge
    on every side of the patch."""
    u = np.arange(n, dtype=np.float64)
    U, V = np.meshgrid(u, u, indexing='ij')
    full = 2e-3 + 3e-6 * U - 2e-6 * V + 4e-8 * (U - 5.0) ** 2
    opl = np.full((n, n), np.nan)
    rr, cc = zip(*cells)
    opl[list(rr), list(cc)] = full[list(rr), list(cc)]
    return opl, full


@pytest.mark.parametrize('cells, fill', [
    ([(r, c) for r in range(4, 8) for c in range(4, 8)], 'quadratic'),     # 16 cells
    ([(r, c) for r in range(4, 7) for c in range(4, 7)], 'plane'),         # 9 cells
    ([(5, 3), (5, 4), (5, 5), (5, 6)], 'constant'),                        # collinear
    ([(5, 5)], 'constant'),
])
def test_a_small_lit_support_takes_the_highest_reference_it_supports(cells, fill):
    """Below 12 finite cells (two per quadratic term) or on a degenerate
    support, the reference steps down -- plane if at least 3 non-collinear
    cells, else the mean -- and the residual is STILL nearest-continued, so a
    lit support edge sees no jump.  Read at the fine pixels the order-1 NaN
    pass keeps (nearer a finite cell than a NaN one): the upsample must stay
    within the patch's own OPL range widened by its own span, where the
    silent 0-fill this replaces (44e564fa, below 12 cells) put the whole
    2 mm-scale piston as a jump into the same pixels."""
    from scipy.ndimage import map_coordinates
    opl, full = _patch(cells)
    coef, ref, got = LT._opl_upsample_prepare(opl)
    assert got == fill, (got, fill)
    sub, n = 8, opl.shape[0]
    ax = np.arange(n * sub, dtype=np.float64) / sub
    co = np.empty((2, ax.size, ax.size))
    co[0] = ax[:, None]
    co[1] = ax[None, :]
    out = LT._opl_upsample((coef, ref, got), co)
    keep = map_coordinates(np.isnan(opl).astype(np.float64), co, order=1, mode='nearest') <= 0.5
    vals = opl[np.isfinite(opl)]
    span = max(float(np.ptp(vals)), 1e-9)
    assert keep.any()
    dev = float(np.max(np.maximum(out[keep] - (vals.max() + span), (vals.min() - span) - out[keep])))
    assert dev <= 0.0, f'{fill}: the upsample leaves the patch range by {dev:.3e} m (span {span:.3e} m)'
    if fill == 'plane':
        # a plane reference reproduces the plane part exactly: on an exactly
        # PLANE patch the upsample IS that plane wherever the NaN pass keeps it
        pl = 2e-3 + 3e-6 * co[0] - 2e-6 * co[1]
        opl_p, _ = _patch(cells)
        fin = np.isfinite(opl_p)
        U, V = np.nonzero(fin)
        opl_p[fin] = 2e-3 + 3e-6 * U - 2e-6 * V
        out_p = LT._opl_upsample(LT._opl_upsample_prepare(opl_p), co)
        assert float(np.max(np.abs(out_p - pl)[keep])) <= 1e-12 * 2e-3


def test_no_finite_cell_is_the_none_fill():
    coef, ref, fill = LT._opl_upsample_prepare(np.full((6, 6), np.nan))
    assert fill == 'none' and ref is None and not np.any(coef)


def test_the_fill_is_recorded_in_the_numerics_fingerprint():
    """The reference the data supported is recorded on the call's numerics
    fingerprint (guard ``traced:opl_upsample_fill``), whatever it was."""
    E, dx = _gauss(384, 6e-3, 1.6e-3)
    _call(E, dx, 8)
    g = [x for x in la.last_numerics_fingerprint()['guards'] if x['guard'] == 'traced:opl_upsample_fill']
    assert g, 'no traced:opl_upsample_fill record on the call'
    assert g[-1]['value'] == 'quadratic' and g[-1]['fired'] is False


# ---------------------------------------------------------------------------
# one prefilter per call, the same bits (review S5)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('sub', [8, 6, 48])
def test_one_prefilter_per_call_gives_the_bits_of_a_prefilter_per_band(sub, monkeypatch):
    """The residual is spline-prefiltered ONCE (in ``_opl_upsample_prepare``)
    and evaluated with ``prefilter=False``; the row-band path used to re-run
    the prefilter over the whole lattice for every band.  The result must be
    the same BYTES as ``map_coordinates(residual, coords, order=3,
    mode='nearest', prefilter=True)`` plus the reference, band by band and
    whole -- including a non-power-of-two ``sub`` (inexact coordinates) and
    the trailing band past the last lattice sample."""
    import scipy.ndimage as ndi
    from scipy.ndimage import map_coordinates
    seen = []
    real = ndi.spline_filter

    def spy(x, *a, **k):
        seen.append(np.array(x, copy=True))
        return real(x, *a, **k)
    monkeypatch.setattr(ndi, 'spline_filter', spy)
    n = 37
    u = np.arange(n, dtype=np.float64)
    rr = np.hypot(u[:, None] - 17.3, u[None, :] - 18.6)
    coarse = 1e-3 * (rr / n) ** 2 + 2e-6 * np.sin(u[:, None] / 3.0) * np.cos(u[None, :] / 4.0)
    coarse[rr > 15.5] = np.nan
    prepared = LT._opl_upsample_prepare(coarse)
    monkeypatch.setattr(ndi, 'spline_filter', real)
    pad = LT._OPL_SPLINE_PAD
    res = seen[-1][pad:-pad, pad:-pad]
    N = n * sub - sub // 2                          # not a multiple of sub
    ax = np.arange(N, dtype=np.float64) / sub
    co = np.empty((2, N, N))
    co[0] = ax[:, None]
    co[1] = ax[None, :]
    want = map_coordinates(res, co, order=3, mode='nearest', prefilter=True) \
        + LT._opl_quadratic_eval(prepared[1], co[0], co[1])
    assert hashlib.sha1(LT._opl_upsample(prepared, co).tobytes()).digest() == \
        hashlib.sha1(want.tobytes()).digest()
    for r0 in range(0, N, 23):                      # bands, as the band loop cuts them
        cb = np.array([co[0][r0:r0 + 23], co[1][r0:r0 + 23]])
        assert np.array_equal(LT._opl_upsample(prepared, cb), want[r0:r0 + 23])
