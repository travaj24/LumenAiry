"""The coarse-lattice ray-density amplitude: the ENTRANCE STOP and ``|E_in|``
are evaluated per WAVE-GRID pixel (s1-lattice-amplitude, 2026-12-08).

THE TWO DEFECTS THIS FILE PINS SHUT.  On a ``ray_subsample > 1`` call without
the inverse map, ``amplitude_model='ray_density'`` is built on a coarse Newton
lattice and upsampled.  Until this package the lattice carried two things it
should not have:

1. THE STOP.  A coarse node whose entrance lay beyond the aperture was set
   NaN, and the upsample treated that NaN like a Newton failure: every wave
   pixel whose bilinear stencil touched it went dark (the remap 'field' path)
   or drooped (the plain path).  A rim band ONE COARSE CELL wide lost its light
   -- measured on the battery triplet (633 nm, aperture 1.2x the beam) at
   ``ray_subsample`` 8 / 4 / 2: element power 0.9923 / 0.9967 / 0.9986 of
   rs 1, rim field error 0.087 / 0.057 / 0.037; at the chain output 0.084 /
   0.053 / 0.031 (relay 1310 nm: 0.105 / 0.065 / 0.033).
2. ``|E_in|``.  The standalone path (no remap) sampled ``|E_in|`` at the
   coarse nodes and re-interpolated it bilinearly -- below a concave Gaussian
   core, a uniform power loss scaling as ``h^2`` (0.99696 / 0.99927 / 0.99985
   at rs 4 / 2 / 1), although ``|E_in|`` is known exactly on the wave grid.

Now only the smooth Jacobian factor and the entrance pullback come off the
lattice; ``|E_in|`` and the stop are read per pixel at the upsampled pullback
(``_rd_entrance_sample``), the same construction the remap 'field' (chain)
path and the per-pixel routes use.

EVERY TOLERANCE HERE IS A MODEL OF THE DEFECT, NOT A NUMBER FROM A RUN:

* ``f_band(h)`` -- the fraction of the admitted input power in the annulus one
  coarse cell inside the stop, computed from this test's own input field.  The
  stop-on-the-lattice defect removed a sizeable part of exactly that annulus
  (about half, measured), so its power deficit is O(f_band) and its rim field
  error O(sqrt(f_band)).  The assertions demand 5 % of that model -- the band
  must be GONE, not merely smaller -- and the model shrinks only as ``h``, so a
  rim band that scales like ``h^1`` (or slower) fails at every ``rs``.
* ``bilinear_core_deficit(h)`` -- the core power loss the old construction
  makes, computed here by re-interpolating this input's ``|E_in|`` from the
  lattice exactly as the old code did.  The element must sit below 5 % of it
  at every ``rs``: a deficit that scales with ``h^2`` fails.

ASCII only.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

import lumenairy as la
from lumenairy.elements import _lens_traced as LT

_WL = 0.633e-6
_N = 512
_W0 = 1.6e-3
_RS = (8, 4, 2)


def _surf(r, gb, ga):
    return {'radius': r, 'glass_before': gb, 'glass_after': ga, 'conic': 0.0,
            'radius_y': None, 'conic_y': None, 'aspheric_coeffs': None,
            'aspheric_coeffs_y': None}


def _t1(ap):
    """The battery triplet's first group (positive BK7 singlet)."""
    return {'name': 't1', 'aperture_diameter': ap, 'thicknesses': [3.0e-3],
            'surfaces': [_surf(22.0e-3, 'air', 'N-BK7'),
                         _surf(-100.0e-3, 'N-BK7', 'air')]}


def _grid(ap):
    dx = float(2.2 * max(ap, 3.0 * _W0) / _N)
    x = (np.arange(_N) - _N / 2) * dx
    X, Y = np.meshgrid(x, x)
    E0 = np.exp(-(X ** 2 + Y ** 2) / _W0 ** 2).astype(np.complex128)
    return dx, np.hypot(X, Y), E0


_KW = {
    # the chain's coarse-leg element keywords (remap 'field' path)
    'chain': dict(carrier=la.TiltedCarrier(np.inf, 0.0, 0.0),
                  amplitude_model='ray_density', preserve_input_phase='remap',
                  remap_sampling='full',
                  fit_radius_beam_factor=LT._FIT_RADIUS_BEAM_FACTOR_DEFAULT,
                  inverse_map=False, parallel_amp=False,
                  on_undersample='silent'),
    # standalone ray-density without the inverse map (preserve_input_phase
    # left at its default True: |E_in| read by the amplitude itself)
    'standalone': dict(amplitude_model='ray_density', inverse_map=False,
                       on_undersample='silent'),
}

_CACHE = {}


def _run(config, ratio, rs):
    key = (config, ratio, rs)
    if key not in _CACHE:
        ap = ratio * 2.0 * _W0
        dx, _, E0 = _grid(ap)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            _CACHE[key] = np.asarray(la.apply_real_lens_traced(
                E0, prescription=_t1(ap), wavelength=_WL, dx=dx, n_workers=1,
                ray_subsample=rs, **_KW[config]))
    return _CACHE[key]


def _f_band(ratio, rs):
    """Admitted-power fraction in the annulus one coarse cell inside the stop."""
    ap = ratio * 2.0 * _W0
    dx, R, E0 = _grid(ap)
    I = np.abs(E0) ** 2
    Rs = 0.5 * ap
    return float(I[(R <= Rs) & (R > Rs - rs * dx)].sum() / I[R <= Rs].sum())


# ---------------------------------------------------------------------------
# 1.  The stop: power at every rs, and the rim profile against rs 1.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('config', ['chain', 'standalone'])
def test_clipped_beam_power_does_not_depend_on_ray_subsample(config):
    """Aperture 1.2x the beam (it clips): the exit power at rs 8 / 4 / 2 equals
    rs 1's to within 5 % of the power of a one-coarse-cell rim band -- the
    defect removed about half of that band."""
    ratio = 1.2
    dx = _grid(ratio * 2.0 * _W0)[0]
    P1 = float(np.sum(np.abs(_run(config, ratio, 1)) ** 2))
    assert P1 > 0.0
    for rs in _RS:
        P = float(np.sum(np.abs(_run(config, ratio, rs)) ** 2))
        fb = _f_band(ratio, rs)
        assert fb > 1e-3, f'fixture does not clip at the stop (f_band {fb:.2e})'
        assert abs(P / P1 - 1.0) < 0.05 * fb, (
            f'{config} rs {rs}: P/P(rs 1) = {P / P1:.6f}; a one-cell rim band '
            f'carries {fb:.3e} of the admitted power (h = {rs * dx * 1e6:.1f} '
            f'um) -- the stop is being formed on the coarse lattice again')


@pytest.mark.parametrize('config', ['chain', 'standalone'])
def test_clipped_beam_rim_profile_matches_rs1(config):
    """The rim AMPLITUDE profile (outside the radius holding 95 % of rs 1's
    power) against rs 1, after one global scale: below 5 % of the error a
    one-cell dark band would make, at every rs -- i.e. the band is gone, not
    scaling like h.

    The amplitude, because that is what this package builds; the exit PHASE is
    the OPL upsample's (``_opl_upsample``) and is pinned with it.  On this
    N = 512 fixture at rs 8 (165 um cells) the complex rim error is dominated
    by that phase -- measured 2.8e-04 of the power in 0.90-0.97 R_stop against
    8e-10 in the amplitude -- and is identical on both configs."""
    ratio = 1.2
    dx, R, _ = _grid(ratio * 2.0 * _W0)
    E1 = _run(config, ratio, 1)
    I1 = np.abs(E1) ** 2
    o = np.argsort(R.ravel())
    c = np.cumsum(I1.ravel()[o]) / I1.sum()
    rim = R > R.ravel()[o][np.searchsorted(c, 0.95)]
    for rs in _RS:
        A, A1 = np.abs(_run(config, ratio, rs)), np.abs(E1)
        cc = float(np.sum(A * A1) / np.sum(A1 * A1))
        err = float(np.sqrt(np.sum((A - cc * A1)[rim] ** 2)
                            / np.sum((cc * A1) ** 2)))
        bound = 0.05 * np.sqrt(_f_band(ratio, rs))
        assert err < bound, (
            f'{config} rs {rs}: rim amplitude error vs rs 1 = {err:.3e} against a '
            f'bound of {bound:.3e} (5 % of the one-coarse-cell band model)')


# ---------------------------------------------------------------------------
# 2.  |E_in| on the wave grid: no h-scaling core deficit.
# ---------------------------------------------------------------------------
def _bilinear_core_deficit(ratio, rs):
    """The core power change the OLD construction makes: ``|E_in|`` sampled at
    the coarse nodes and bilinearly re-interpolated to the wave grid."""
    ap = ratio * 2.0 * _W0
    _, R, E0 = _grid(ap)
    a = np.abs(E0)
    ac = a[::rs, ::rs]
    ax = np.arange(_N, dtype=np.float64) / rs
    co = np.empty((2, _N, _N))
    co[0] = ax[:, None]
    co[1] = ax[None, :]
    ab = map_coordinates(ac, co, order=1, mode='nearest')
    core = R < 0.4 * 0.5 * ap
    return float(np.sum(ab[core] ** 2) / np.sum(a[core] ** 2) - 1.0)


def test_unclipped_standalone_core_power_does_not_scale_with_h():
    """Aperture 2.5x the beam (no clipping): the standalone path's core power
    at rs 8 / 4 / 2 equals rs 1's to within 5 % of the loss the old
    lattice-sampled ``|E_in|`` makes on this very input."""
    ratio = 2.5
    _, R, _ = _grid(ratio * 2.0 * _W0)
    core = R < 0.4 * 0.5 * ratio * 2.0 * _W0
    P1 = float(np.sum(np.abs(_run('standalone', ratio, 1)[core]) ** 2))
    for rs in _RS:
        model = _bilinear_core_deficit(ratio, rs)
        assert model < -1e-5, f'model deficit too small to test ({model:.2e})'
        dev = float(np.sum(np.abs(_run('standalone', ratio, rs)[core]) ** 2)
                    / P1 - 1.0)
        assert abs(dev) < 0.05 * abs(model), (
            f'rs {rs}: core power vs rs 1 = {1.0 + dev:.7f}; the lattice-'
            f'sampled |E_in| would give {1.0 + model:.7f}')


# ---------------------------------------------------------------------------
# 3.  The two kinds of NaN stay apart.
# ---------------------------------------------------------------------------
def _synthetic(sub=4, n=96, R_px=30.25):
    """An identity ray map on a coarse lattice: entrance = exit position,
    Jacobian factor 1, ``|E_in| = 1``, stop radius ``R_px`` pixels.

    ``R_px`` is 30.25 for the tests whose subject is NOT the tie: at 30,
    twelve pixel centres sit exactly ON the stop (``(0, 30)``, ``(18, 24)``,
    ...).  At 30.25 no centre ties (``i^2 + j^2`` is never ``915.0625``).
    No bound changed.  The tie itself stays at 30, asserted pixel by pixel on
    every route, in :func:`test_a_pixel_on_the_stop_is_decided_deterministically`."""
    dx = 1.0
    nc = n // sub
    xc = (np.arange(nc) * sub - n / 2) * dx
    Xc, Yc = np.meshgrid(xc, xc)
    ax = np.arange(n, dtype=np.float64) / sub
    co = np.empty((2, n, n))
    co[0] = ax[:, None]
    co[1] = ax[None, :]
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    return dict(sub=sub, n=n, dx=dx, Xc=Xc, Yc=Yc, co=co, X=X, Y=Y,
                ap=2.0 * R_px * dx, absin=np.ones((n, n)))


def _amp(s, jac_c, xe_c, ye_c, field=False):
    """``field=True``: the remap 'field' route (``|E_in|`` rides in the
    residual, ``absin=None``); else the plain route (``|E_in| = 1``)."""
    fill, census = LT._rd_lattice_prepare(jac_c, xe_c, ye_c, s['ap'])
    a, _, _ = LT._rd_lattice_amplitude(
        fill, xe_c, ye_c, s['co'], absin=None if field else s['absin'],
        org_x=0.0, org_y=0.0, dx=s['dx'], dy=s['dx'], n=s['n'],
        aperture=s['ap'], nan_c=census)
    return a, census


def _stencil_touches(s, i, j):
    """Wave pixels whose bilinear stencil includes coarse node ``(i, j)``."""
    ax = np.arange(s['n'], dtype=np.float64) / s['sub']
    r = np.abs(ax - i) < 1.0
    c = np.abs(ax - j) < 1.0
    return r[:, None] & c[None, :]


def test_the_stop_is_per_pixel_and_a_no_answer_node_darkens_its_stencil():
    s = _synthetic()
    inside = np.hypot(s['X'], s['Y']) <= 0.5 * s['ap']
    jac = np.ones_like(s['Xc'])

    # (a) the stop alone: lit exactly inside it, pixel by pixel, on both routes
    for field in (False, True):
        a, census = _amp(s, jac, s['Xc'], s['Yc'], field)
        assert census is None, 'a smooth map across the stop made a no-answer node'
        assert np.array_equal(np.isfinite(a), inside)
        assert np.allclose(a[inside], 1.0)

    # (b) a GENUINE no-answer node inside the stop.  Remap 'field' route: its
    # whole stencil goes dark, and nothing else does.  Plain route: nothing
    # outside its stencil goes dark, the node's own pixel does, and the rest of
    # the stencil keeps the node-level interpolation (never above the lit
    # value).
    jb = jac.copy()
    i, j = s['n'] // s['sub'] // 2, s['n'] // s['sub'] // 2 + 2
    jb[i, j] = np.nan
    dark = _stencil_touches(s, i, j)
    a, census = _amp(s, jb, s['Xc'], s['Yc'], field=True)
    assert census is not None and census.sum() == 1.0
    assert not np.isfinite(a[dark]).any()
    assert np.array_equal(np.isfinite(a), inside & ~dark)
    a, _ = _amp(s, jb, s['Xc'], s['Yc'], field=False)
    assert np.array_equal(np.isfinite(a) | dark, inside | dark)
    assert not np.isfinite(a[i * s['sub'], j * s['sub']])
    fin = np.isfinite(a) & dark
    assert fin.any() and np.all(a[fin] <= 1.0 + 1e-12)

    # (c) a node beyond the stop whose entrance does NOT continue the map (a
    # folded Newton answer: the mirror point) is a no-answer node; a smooth
    # node beyond the stop is not
    rc = np.hypot(s['Xc'], s['Yc'])
    ring = np.argwhere((rc > 0.5 * s['ap']) & (rc < 0.5 * s['ap'] + s['sub']))
    fi, fj = ring[0]
    xe, ye = s['Xc'].copy(), s['Yc'].copy()
    xe[fi, fj], ye[fi, fj] = -xe[fi, fj], -ye[fi, fj]
    a, census = _amp(s, jac, xe, ye, field=True)
    assert census is not None and census[fi, fj] == 1.0
    assert census.sum() == 1.0, 'smooth nodes beyond the stop were condemned'
    dark = _stencil_touches(s, fi, fj)
    assert np.array_equal(np.isfinite(a), inside & ~dark)


def test_a_node_without_a_finite_entrance_lights_no_pixel():
    """The pullback reads the coarse entrance through ``nan_to_num``, so a
    node with no finite entrance would drag every pullback in its stencil
    toward ``(0, 0)`` -- where the caller also samples the 'full' residual.
    Such a node (here: finite Jacobian, NaN entrance, inside the stop, so it
    is NOT in the no-answer census) must light no pixel of its stencil, on
    either route, and change nothing outside it.  Measured: no library
    fixture produces one (C8 ``_GHOST``, the vignetted triplet, the
    forward-ring plate at rs 2 / 4 / 8); without the guard the identity map
    here lights the whole stencil."""
    s = _synthetic()
    inside = np.hypot(s['X'], s['Y']) <= 0.5 * s['ap']
    jac = np.ones_like(s['Xc'])
    i, j = s['n'] // s['sub'] // 2, s['n'] // s['sub'] // 2 + 2
    xe = s['Xc'].copy()
    xe[i, j] = np.nan
    touch = _stencil_touches(s, i, j)
    assert (touch & inside).sum() > 0
    for field in (False, True):
        a, _ = _amp(s, jac, xe, s['Yc'], field)
        assert not np.isfinite(a[touch]).any(), field
        assert np.array_equal(np.isfinite(a), inside & ~touch), field


#: The twelve pixel centres ON a 30 px stop (row, col) on the 96 px fixture.
_ON_STOP_30 = ((18, 48), (24, 30), (24, 66), (30, 24), (30, 72), (48, 18),
               (48, 78), (66, 24), (66, 72), (72, 30), (72, 66), (78, 48))


def test_the_stop_is_the_closed_disc_compared_exactly():
    """``_rd_stop_passes``: ON the stop passes (closed disc), one ulp inside
    passes, one ulp beyond does not -- the comparison is exact, with no
    tolerance.  (A relative tie tolerance of 1e-9 on ``R^2`` was carried for
    the withdrawn filled-cubic pullback; no bilinear-route fixture needed it
    -- the identity-map fixture's twelve on-stop centres land within 2e-16
    of ``R^2`` on the passing side at five pitches -- and it was removed.
    With it, the one-ulp-beyond case below passed.)"""
    R = 15.0
    for xe, want in ((R, True), (np.nextafter(R, 0.0), True),
                     (np.nextafter(R, np.inf), False)):
        assert bool(LT._rd_stop_passes(xe, 0.0, 2.0 * R)) is want, xe
        assert bool(LT._rd_stop_passes(0.0, xe, 2.0 * R)) is want, xe


def test_a_pixel_on_the_stop_is_decided_deterministically():
    """THE TIE.  At ``R_px = 30`` twelve pixel centres lie exactly on the
    stop.  The library's rule (``_rd_stop_passes``: the closed disc,
    compared with no tolerance) passes every one of them, and
    must do so on every route of the lattice finisher -- whole grid and row
    bands, plain and remap 'field' -- with a bit-identical result everywhere.
    Every pixel off the tie (further than 1e-12 px) is decided exactly by
    ``r <= R``.

    The bilinear pullback puts all twelve exactly on the stop (``r^2 - R^2 =
    0``, measured), so this test pins the closed disc and the route
    invariance.  (A 1-vs-8 BLAS-thread arm stood here; the finisher is
    ``map_coordinates`` and elementwise NumPy, which no BLAS thread count
    reaches, so it could not fail and was removed.)"""
    s = _synthetic(R_px=30.0)
    R = 0.5 * s['ap']
    r = np.hypot(s['X'], s['Y'])
    tie = np.abs(r - R) <= 1e-12
    assert sorted(map(tuple, np.argwhere(tie).tolist())) == sorted(_ON_STOP_30)
    jac = np.ones_like(s['Xc'])
    fill, census = LT._rd_lattice_prepare(jac, s['Xc'], s['Yc'], s['ap'])
    ref = None
    for field in (False, True):
        for rows in (0, 7, 13):
            n = s['n']
            bands = ([(0, n)] if rows == 0 else
                     [(r0, min(n, r0 + rows)) for r0 in range(0, n, rows)])
            a = np.concatenate([LT._rd_lattice_amplitude(
                fill, s['Xc'], s['Yc'], s['co'][:, r0:r1],
                absin=None if field else s['absin'], org_x=0.0, org_y=0.0,
                dx=s['dx'], dy=s['dx'], n=n, aperture=s['ap'],
                nan_c=census)[0] for r0, r1 in bands])
            where = (field, rows)
            for i, j in _ON_STOP_30:
                assert np.isfinite(a[i, j]), (where, i, j)
            assert np.array_equal(np.isfinite(a)[~tie], (r <= R)[~tie]), where
            if ref is None:
                ref = a.tobytes()
            assert a.tobytes() == ref, where


def test_the_entrance_sample_reads_row_from_y_and_col_from_x():
    """niche D9's index convention in ``_rd_entrance_sample``: ``col`` from x
    about ``org_x`` at pitch ``dx``, ``row`` from y about ``org_y`` at pitch
    ``dy``, handed to ``map_coordinates`` as ``(row, col)``.  The fixture is
    asymmetric on purpose -- origin off zero and different in x and y,
    different pitches (so different x / y extents), and ``|E_in|`` linear in
    row and col with different slopes, which bilinear sampling reproduces
    exactly -- so swapping row and col, or x and y anywhere, changes the
    answer.  (Every other fixture of this file is x/y-symmetric about 0.)"""
    n, dx, dy, ox, oy = 64, 2.0e-6, 3.0e-6, 11.0e-6, -17.0e-6
    row, col = np.meshgrid(np.arange(n, dtype=np.float64),
                           np.arange(n, dtype=np.float64), indexing='ij')
    absin = 1.0 + 0.01 * col + 0.003 * row
    rng = np.random.default_rng(7)
    c_q = rng.uniform(3.0, n - 4.0, 200)
    r_q = rng.uniform(3.0, n - 4.0, 200)
    xe = ox + (c_q - n / 2.0) * dx
    ye = oy + (r_q - n / 2.0) * dy
    a_in, passed = LT._rd_entrance_sample(xe, ye, absin, ox, oy, dx, dy, n,
                                          None)
    assert passed is None
    np.testing.assert_allclose(a_in, 1.0 + 0.01 * c_q + 0.003 * r_q,
                               rtol=1e-12, atol=0.0)
    # the stop is read at the same entrance point, in absolute coordinates
    ap = 2.0 * float(np.sqrt(np.median(xe * xe + ye * ye)))
    _, passed = LT._rd_entrance_sample(xe, ye, None, ox, oy, dx, dy, n, ap)
    assert np.array_equal(passed, xe * xe + ye * ye <= (0.5 * ap) ** 2)
    assert 0 < int(passed.sum()) < passed.size


def test_the_continuity_ratio_is_four_lattice_spacings():
    """``_RD_STOP_CONTINUITY_RATIO`` itself (4), not only its limits.  The
    identity-map fixture (lattice spacing h = 4 px), one node just beyond
    the stop on the x axis, its entrance moved radially outward by D.  Its
    distances to its four neighbours are ``|D - h|``, ``D + h`` and twice
    ``sqrt(h^2 + D^2)``; it is discontinuous when three of the four exceed
    ratio x h, i.e. for ``D > h sqrt(ratio^2 - 1)`` -- 15.49 px at ratio 4.
    D = 13.5 px is kept (it is condemned at ratio 3.52 and below); D = 17.5 px
    is condemned (it is kept at ratio 4.49 and above).  In both cases no
    other node is touched: its neighbours each have ONE long edge (the
    majority vote)."""
    s = _synthetic()
    jac = np.ones_like(s['Xc'])
    i = s['n'] // s['sub'] // 2
    j = int(np.argmin(np.abs(s['Xc'][i] - 32.0)))
    assert s['Xc'][i, j] == 32.0 and s['Yc'][i, j] == 0.0
    assert 32.0 > 0.5 * s['ap']
    for D, condemned in ((13.5, False), (17.5, True)):
        xe = s['Xc'].copy()
        xe[i, j] += D
        _, census = LT._rd_lattice_prepare(jac, xe, s['Yc'], s['ap'])
        got = bool(census is not None and census[i, j] == 1.0)
        assert got is condemned, (D, LT._RD_STOP_CONTINUITY_RATIO)
        assert (0.0 if census is None else census.sum()) == float(condemned), D


def test_merging_the_stop_into_the_no_answer_census_is_visible():
    """Fail-before arm: NaN-ing the nodes beyond the stop (the pre-package
    lattice) darkens pixels INSIDE the stop -- the rim band -- so the test
    above can tell the two constructions apart."""
    s = _synthetic()
    inside = np.hypot(s['X'], s['Y']) <= 0.5 * s['ap']
    jac = np.where(np.hypot(s['Xc'], s['Yc']) <= 0.5 * s['ap'], 1.0, np.nan)
    a, _ = _amp(s, jac, s['Xc'], s['Yc'], field=True)
    lost = inside & ~np.isfinite(a)
    assert lost.sum() > 0
    # ... and they form a band at most one coarse cell inside the stop
    r = np.hypot(s['X'], s['Y'])[lost]
    assert r.min() > 0.5 * s['ap'] - np.sqrt(2.0) * s['sub']


def test_library_lattice_keeps_nodes_beyond_the_stop():
    """On a real clipped element the coarse census handed to the finisher must
    hold the nodes just beyond the stop as VALID (the stop is per pixel), and
    must not condemn any of them on a smooth lens."""
    seen = {}
    orig = LT._rd_lattice_prepare

    def spy(jac_c, xe_c=None, ye_c=None, aperture=None):
        out = orig(jac_c, xe_c, ye_c, aperture)
        seen.update(jac=np.array(jac_c), xe=np.array(xe_c),
                    ye=np.array(ye_c), ap=aperture, census=out[1])
        return out

    LT._rd_lattice_prepare = spy
    try:
        ratio = 1.2
        ap = ratio * 2.0 * _W0
        dx, _, E0 = _grid(ap)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            la.apply_real_lens_traced(
                E0, prescription=_t1(ap), wavelength=_WL, dx=dx, n_workers=1,
                ray_subsample=8, **_KW['standalone'])
    finally:
        LT._rd_lattice_prepare = orig
    assert seen, 'the lattice finisher was not reached'
    r = np.hypot(seen['xe'], seen['ye'])
    near = (r > 0.5 * ap) & (r < 0.6 * ap)
    assert near.any()
    assert np.isfinite(seen['jac'][near]).all(), (
        'nodes just beyond the stop arrive as NaN: the stop is on the lattice')
    if seen['census'] is not None:
        assert not (seen['census'][near] > 0).any()


# ---------------------------------------------------------------------------
# 4.  Nothing silent: the pixels the lattice still forms are counted and
#     warned about.
# ---------------------------------------------------------------------------
def _call_record(presc, ap, rs, config):
    dx, _, E0 = _grid(ap)
    with warnings.catch_warnings(record=True) as wr:
        warnings.simplefilter('always')
        la.apply_real_lens_traced(
            E0, prescription=presc, wavelength=_WL, dx=dx, n_workers=1,
            ray_subsample=rs, **_KW[config])
    rec = ((la.last_numerics_fingerprint() or {}).get('resolved', {})
           .get('ray_density_no_answer_stencil'))
    msgs = [str(w.message) for w in wr if 'no answer' in str(w.message)]
    return rec, msgs


@pytest.mark.parametrize('config', ['chain', 'standalone'])
def test_no_answer_stencil_pixels_are_recorded_and_warned(config):
    """A clipped but un-vignetted element: no lit pixel's stencil touches a
    no-answer node (the launch domain ends at 1.5 stop radii) -- recorded as
    0, no warning.  The same element with its rear surface vignetting at 0.8
    of the stop radius (dead launch nodes INSIDE the stop): the count is
    positive, recorded, and the call warns with that number."""
    ap = 1.2 * 2.0 * _W0
    rec, msgs = _call_record(_t1(ap), ap, 8, config)
    assert rec is not None, 'the lattice did not record its no-answer census'
    assert rec['n_px'] == 0 and msgs == []
    p = _t1(ap)
    p['surfaces'][1]['semi_diameter'] = 0.8 * 0.5 * ap
    rec, msgs = _call_record(p, ap, 8, config)
    assert rec is not None and rec['n_px'] > 0 and rec['n_no_answer_nodes'] > 0
    assert len(msgs) == 1 and (' %d exit pixel' % rec['n_px']) in msgs[0]


def _guard(name):
    return [g for g in (la.last_numerics_fingerprint() or {}).get('guards', [])
            if g.get('guard') == name]


def test_the_no_answer_edge_level_is_the_light_at_that_edge():
    """The warning is tied to a MEASURED light level, not to the count.  The
    vignetted element above (rear surface at 0.8 of the stop radius), rs 4:
    the record carries ``edge_amplitude_over_peak`` -- the largest ``|E_out|``
    on and next to the counted pixels over the peak -- and the call warns
    because it is above ``_RD_HALO_AMAX_TOL``.

    Independent check: the rs-1 field (no lattice) read at the pixel the
    record names, over the rs-1 peak, must equal the recorded level.  Measured
    0.40045 against 0.40045, relative difference 4e-12 (2: 1.4e-12, 8: 7e-11):
    the largest value of a bilinear interpolant of positive node values sits
    on a node, where the upsample is exact.  Tolerance 1e-6 relative, five
    decades above that and far below any level the rule turns on.
    On feb05885 the record had no level (the warning followed the count)."""
    ap = 1.2 * 2.0 * _W0
    p = _t1(ap)
    p['surfaces'][1]['semi_diameter'] = 0.8 * 0.5 * ap
    rec, msgs = _call_record(p, ap, 4, 'standalone')
    assert rec is not None and rec['n_px'] > 0
    assert 'edge_amplitude_over_peak' in rec, (
        'the no-answer record carries no measured edge level', rec)
    lvl = rec['edge_amplitude_over_peak']
    assert lvl > LT._RD_HALO_AMAX_TOL and rec['tolerance'] == LT._RD_HALO_AMAX_TOL
    assert len(msgs) == 1 and ('%.3e of its peak amplitude' % lvl) in msgs[0]
    g = _guard('traced:ray_density_no_answer_stencil')
    assert len(g) == 1 and g[0]['fired'] is True
    assert g[0]['value'] == lvl and g[0]['threshold'] == LT._RD_HALO_AMAX_TOL
    assert g[0]['detail']['n_px'] == rec['n_px']
    i, j = rec['edge_pixel']
    dx, _, E0 = _grid(ap)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        A1 = np.abs(np.asarray(la.apply_real_lens_traced(
            E0, prescription=p, wavelength=_WL, dx=dx, n_workers=1,
            ray_subsample=1, **_KW['standalone'])))
    ref = float(A1[i, j] / A1.max())
    assert abs(lvl - ref) <= 1e-6 * ref, (lvl, ref)


def test_a_dark_no_answer_edge_is_recorded_not_warned():
    """The count is geometric: a coarse lattice whose no-answer nodes border
    live ones counts pixels whether or not light is there.  The battery
    singlet with a 5 mm air leg behind it, aperture 1.2x the beam (the
    clipped steep-Jacobian fixture), N 512, rs 4: 360 counted pixels, all
    0.78-0.91 mm off axis where the exit beam (95 % radius 0.44 mm) has no
    light (rs-1 power on them: 0) -- edge level exactly 0, and the rs-1
    field at the pixel the record names is 0 as well.  Recorded (n_px > 0, guard present and not fired), no
    warning.  On feb05885 this call warned on the count alone."""
    import copy

    import tests.unit.test_niche_p2_design_battery as P2
    w0, ratio, n = 1.2e-3, 1.2, 512
    ap = ratio * 2.0 * w0
    presc = copy.deepcopy(P2._d_singlet(ap)[0][0])
    presc['surfaces'].append(_surf(np.inf, 'air', 'air'))
    presc['thicknesses'] = list(presc['thicknesses']) + [5.0e-3]
    dx = float(2.2 * max(ap, 3.0 * w0) / n)
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E0 = np.exp(-(X ** 2 + Y ** 2) / w0 ** 2).astype(np.complex128)

    def call(rs):
        with warnings.catch_warnings(record=True) as wr:
            warnings.simplefilter('always')
            E = np.asarray(la.apply_real_lens_traced(
                E0, prescription=presc, wavelength=P2._WL, dx=dx, n_workers=1,
                ray_subsample=rs, **_KW['standalone']))
        rec = ((la.last_numerics_fingerprint() or {}).get('resolved', {})
               .get('ray_density_no_answer_stencil'))
        return E, rec, [str(w.message) for w in wr if 'no answer' in str(w.message)]

    _, rec, msgs = call(4)
    assert rec is not None and rec['n_px'] > 0, rec
    assert msgs == [], msgs
    assert rec.get('edge_amplitude_over_peak', np.inf) <= LT._RD_HALO_AMAX_TOL, rec
    g = _guard('traced:ray_density_no_answer_stencil')
    assert len(g) == 1 and g[0]['fired'] is False and g[0]['detail']['n_px'] == rec['n_px']
    if rec['edge_pixel'] is not None:
        A1 = np.abs(call(1)[0])
        i, j = rec['edge_pixel']
        assert A1[i, j] <= LT._RD_HALO_AMAX_TOL * A1.max()


# ---------------------------------------------------------------------------
# 5.  The discontinuous-node class, scored on the PROFILE against the
#     exact-ray reference.
# ---------------------------------------------------------------------------
def test_ghost_fixture_profile_matches_the_exact_ray_reference():
    """niche C8's ``_GHOST`` fixture (order-10 decentred fit restricted to 2
    beam radii, so Newton beyond the stop answers from an extrapolation).
    Reference: the library's exact sequential ray trace of this very input
    wavefront (converging carrier sphere plus the ``alpha (r/w)^4`` residual)
    through the prescription, ray-tube intensity transport
    (``tests/support/propagation_invariants.py``).

    With the beyond-stop CONTINUITY rule the exit amplitude follows that
    reference everywhere (measured: relative L2 1e-4, largest deviation 9e-4
    of the peak).  Without it (fail-before arm, ratio infinite) a node whose
    Newton entrance jumped from -7.3 to +10.9 mm is used as interpolation
    support and its bilinear midpoint reads the bright beam: a lobe AT THE
    PEAK amplitude (measured largest deviation 1.00 of the peak).  Bars: a
    manufactured lobe is O(peak); the reference agreement is two decades
    inside the bar."""
    import tests.unit.test_niche_c8_inverse_support_bound as C8
    from tests.support import propagation_invariants as PI
    G = C8._GHOST
    k = 2.0 * np.pi / C8._WL
    w, rc, alpha = G['w'], G['rc'], G['alpha']
    sg = 1.0 if rc > 0 else -1.0

    def launch(xs, ys):
        r2 = xs * xs + ys * ys
        rho = np.sqrt(r2 + rc * rc)
        S = sg * (rho - abs(rc)) + (alpha / k) * (r2 / (w * w)) ** 2
        gq = (alpha / k) * 4.0 * r2 / w ** 4
        return S, sg * xs / rho + gq * xs, sg * ys / rho + gq * ys

    presc = C8._singlet(G['r1'], G['r2'], G['th'], G['z'], G['ap'])
    lat = PI.oracle_lattice(presc, w, 0.0, n_across=301, extent=3.0,
                            lam=C8._WL, launch=launch)
    AO = np.abs(PI.oracle_field(lat, G['n'], G['dx'], lam=C8._WL))

    def score(F):
        A = np.abs(F)
        c = float(np.sum(A * AO) / np.sum(AO * AO))
        return (float(np.linalg.norm(A - c * AO) / np.linalg.norm(c * AO)),
                float(np.max(np.abs(A - c * AO)) / (c * AO.max())))

    rel, dev = score(C8._call(G, bound=True, guard=True)[0])
    assert rel < 0.01 and dev < 0.02, (rel, dev)
    old = LT._RD_STOP_CONTINUITY_RATIO
    LT._RD_STOP_CONTINUITY_RATIO = np.inf
    try:
        rel0, dev0 = score(C8._call(G, bound=True, guard=True)[0])
    finally:
        LT._RD_STOP_CONTINUITY_RATIO = old
    assert dev0 > 0.5, (
        f'the fail-before arm no longer manufactures the lobe '
        f'(largest deviation {dev0:.3e} of the peak); this test proves '
        f'nothing about the rule')


def test_the_c8_taper_is_taken_at_the_nodes_on_a_plain_no_answer_edge():
    """The plain path (``remap_interp='phasor'``: ``|E_in|`` read by the
    amplitude) keeps the node-level interpolation where a pixel's stencil
    touches a no-answer node, and there the C8 exit-support taper must
    multiply AT THE NODES, as the pre-package lattice applied it.  Applied per
    pixel after the interpolation, a node beyond the traced support keeps its
    extrapolated factor and lights the taper's plateau cells next to it.

    ``_GHOST``, bound and guard on, rs 4, phasor, no inverse map.  Beyond
    7 mm the rs-1 field is below 4.3e-08 of the peak (measured 4.24e-08).
    Measured: taper at the nodes 8.910e-04 of the peak there (the
    pre-package code: 8.91e-04); taper per pixel after the interpolation
    (feb05885) 1.206e-02, 64 pixels at r 8.54-8.59 mm above 1e-3.  Bar: the
    module's ray-density amplitude tolerance ``_RD_HALO_AMAX_TOL``, the level
    the halo self-check holds a manufactured lobe to."""
    import tests.unit.test_niche_c8_inverse_support_bound as C8
    G = C8._GHOST
    ax = (np.arange(G['n']) - G['n'] // 2) * G['dx']
    R = np.hypot(ax[None, :], ax[:, None])
    F, _ = C8._call(G, bound=True, guard=True, ray_subsample=4,
                    inverse_map=False, remap_interp='phasor')
    A = np.abs(F)
    lvl = float(A[R > 7e-3].max() / A.max())
    assert lvl <= LT._RD_HALO_AMAX_TOL, (
        f'light beyond the traced support at {lvl:.3e} of the peak: the C8 '
        f'taper is not taken at the nodes on the plain no-answer edge')


def test_a_ring_node_beyond_the_stop_stays_valid_for_the_amplitude():
    """The forward ring (exit pixels inside the traced hull but outside the
    fit's domain, placed by the traced map) hands the AMPLITUDE consumer the
    nodes it places by the domain clauses only (``opl_amp``): a ring node
    whose entrance lies beyond the stop is a valid point of the ray map, and
    the stop is the amplitude's own per-pixel test.  Folding the stop into
    it (as the OPL consumer's ``opl`` does) made such a node a no-answer NaN,
    which the lattice spreads over a whole stencil.

    Fixture: a plate behind a converging singlet (1310 nm, N 768, carrier
    -5.653 mm), aperture 1.6 mm, rs 4 -- the ring is engaged and places 192
    lattice nodes beyond the stop (measured; 472 at a 4.0 mm aperture).
    The ring call is observed through the module's stop helper (its caller's
    domain mask before the stop is applied) and the lattice through
    ``_rd_lattice_prepare``: every such node must arrive with a FINITE
    amplitude factor and stay out of the no-answer census."""
    import sys
    LAM, N, carrier = 1.31e-6, 768, -5.653e-3
    nb = float(la.get_glass_index('N-BK7', LAM))
    r_lens = 2.0 * (nb - 1.0) * 8e-3
    lens = la.make_singlet(r_lens, -r_lens, 2e-3, 'N-BK7', aperture=4e-3)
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
    placed, seen = {}, {}
    o_stop, o_prep = LT._rd_stop_passes, LT._rd_lattice_prepare

    def stop_spy(xe, ye, aperture):
        r = o_stop(xe, ye, aperture)
        f = sys._getframe(1)
        if f.f_code.co_name == '_fwd_ring_compute':
            loc = f.f_locals
            nodes = loc['idx'][loc['inr']][loc['_gr'] & ~np.asarray(r)]
            placed.setdefault(int(loc['xq'].size), set()).update(
                int(k) for k in nodes)
        return r

    def prep_spy(jac_c, xe_c=None, ye_c=None, aperture=None):
        out = o_prep(jac_c, xe_c, ye_c, aperture)
        seen.update(jac=np.array(jac_c, dtype=np.float64).ravel(),
                    census=None if out[1] is None else out[1].ravel())
        return out

    LT._rd_stop_passes, LT._rd_lattice_prepare = stop_spy, prep_spy
    try:
        diag = {}
        plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=1.6e-3)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            la.apply_real_lens_traced(
                Eg, prescription=plate, wavelength=LAM, dx=dx, carrier=carrier,
                ray_subsample=4, n_workers=1, amplitude_model='ray_density',
                preserve_input_phase='remap', fit_radius_beam_factor=2.0,
                remap_sampling='full', inverse_map=False,
                on_input_sampling='ignore', _remap_launch_out=diag)
    finally:
        LT._rd_stop_passes, LT._rd_lattice_prepare = o_stop, o_prep
    assert (diag.get('forward_ring') or {}).get('engaged'), diag
    assert seen, 'the lattice finisher was not reached'
    nodes = np.array(sorted(placed.get(seen['jac'].size, ())), dtype=np.int64)
    assert nodes.size > 0, 'no ring node beyond the stop: the case is not reached'
    assert np.isfinite(seen['jac'][nodes]).all(), (
        f"{int((~np.isfinite(seen['jac'][nodes])).sum())} of {nodes.size} ring "
        f"nodes beyond the stop arrive as no-answer NaN: the stop is folded "
        f"into the amplitude consumer's ring")
    if seen['census'] is not None:
        assert not (seen['census'][nodes] > 0).any()
