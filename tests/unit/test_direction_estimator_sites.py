"""Every copy of "local direction from a sampled field" that was biased (a
gradient form, which reads sin(h)/h of a phase step of h rad per pixel), that
divided a y difference by the x pitch, that wrapped early, or that stored a
midpoint reading at the lower pixel, now reads through the ONE estimator in
``lumenairy._math.local_direction``.  Each test below states the correct
reading against an exact reference and failed before that change (the
failure it gave is named in each docstring; the full before / after table is
validation/refactor/direction_estimator_out/).
"""
import warnings

import numpy as np
import pytest

WL = 1.31e-6
K = 2.0 * np.pi / WL


def _grid(n, dx, dy):
    x = (np.arange(n) - n / 2) * dx
    y = (np.arange(n) - n / 2) * dy
    return np.meshgrid(x, y)


def _tilted(n, dx, dy, hx, hy, w=None):
    """Field whose phase steps are hx / hy rad per pixel along x / y."""
    X, Y = _grid(n, dx, dy)
    L, M = hx / (K * dx), hy / (K * dy)
    amp = 1.0 if w is None else np.exp(-(X ** 2 + Y ** 2) / w ** 2)
    return amp * np.exp(1j * K * (L * X + M * Y)), L, M, X, Y


def _parabolic(n, dx, dy, w, R):
    X, Y = _grid(n, dx, dy)
    r2 = X ** 2 + Y ** 2
    return np.exp(-r2 / w ** 2) * np.exp(1j * K * r2 / (2.0 * R)), X, Y


# --------------------------------------------------------------------------
# curvature fit (carrier_referenced_fit_radius / _aperture)
# --------------------------------------------------------------------------
def _fit_field(dx):
    w, R, span = 200e-6, -2e-3, 1.6e-3
    n = int(round(span / dx))
    n += n % 2
    E, _, _ = _parabolic(n, dx, dx, w, R)
    return E, R


def test_fit_radius_default_does_not_depend_on_the_pitch():
    """Before: the default estimator was the central difference: R_fit / R =
    1.0177 at 0.78 um and 1.3244 at 3.125 um (h 1.5 rad per pixel) on the
    same physical field.  Now 1.000000 and 1.00104."""
    from lumenairy.propagators.carrier import carrier_referenced_fit_radius
    got = []
    for dx in (0.78125e-6, 3.125e-6):
        E, R = _fit_field(dx)
        got.append(carrier_referenced_fit_radius(
            E, WL, dx, on_aliased='ignore', centre='origin') / R)
    assert abs(got[0] - 1.0) < 1e-5
    assert abs(got[1] - 1.0) < 1.5e-3


def test_the_legacy_gradient_name_warns_and_runs_the_one_estimator():
    """Before: estimator='gradient' silently ran the biased central
    difference (1.3244 against 1.00104)."""
    from lumenairy.propagators.carrier import carrier_referenced_fit_radius
    E, R = _fit_field(3.125e-6)
    with pytest.warns(DeprecationWarning, match="'gradient' is deprecated"):
        r_leg = carrier_referenced_fit_radius(E, WL, 3.125e-6,
                                              estimator='gradient',
                                              on_aliased='ignore',
                                              centre='origin')
    r_inc = carrier_referenced_fit_radius(E, WL, 3.125e-6,
                                          estimator='increment',
                                          on_aliased='ignore', centre='origin')
    assert r_leg == r_inc


def test_aperture_refit_default_is_unbiased():
    """Before: refit_estimator defaulted to the central difference: the
    refitted radius of a residual parabola stepping 1.5 rad per pixel at the
    beam's 1/e radius came out 32 % long."""
    from lumenairy.propagators.carrier import carrier_referenced_aperture
    dx = 3.125e-6
    E, R = _fit_field(dx)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = carrier_referenced_aperture(E, np.inf, WL, dx, radius=1.0,
                                          refit_carrier=True)
    assert abs(float(out.R) / R - 1.0) < 1.5e-3


# --------------------------------------------------------------------------
# mean tilt / beam quality
# --------------------------------------------------------------------------
@pytest.mark.parametrize('h', [0.5, 1.5, 2.5])
def test_gbd_mean_input_tilt_under_reads_a_single_tilt_by_sin_h_over_h(h):
    """The GBD mean input tilt is the momentum mean (refactor stage 2 round
    4): on ONE tilted beam it reads sin(h)/h of the tilt per axis (times the
    envelope's exp(-d^2 / (2 w^2)), 1 - 1.25e-3 / 2.8e-3 here), the
    documented cost of reading beam pairs right (next test).  Measured:
    0.9611 / 0.6958 / 0.3316 of the tilt at h 0.5 / 1.5 / 2.5.  PIN MOVED:
    rounds 1-3 used the angle-form mean, exact here (to 1e-9); the released
    central difference read the same sin(h)/h as now."""
    from lumenairy.propagators.gbd import _mean_input_tilt
    dx, dy, w = 1e-6, 1.5e-6, 20e-6
    E, L, M, _, _ = _tilted(128, dx, dy, h, -0.6 * h, w=w)
    want = np.hypot(np.sin(h) / dx * np.exp(-dx ** 2 / (2 * w ** 2)),
                    np.sin(0.6 * h) / dy * np.exp(-dy ** 2 / (2 * w ** 2))) / K
    got = _mean_input_tilt(E, dx, dy, WL)
    assert abs(got / want - 1.0) < 1e-9, (got, want, got / np.hypot(L, M))


@pytest.mark.parametrize('theta', [0.01, 0.05])
@pytest.mark.parametrize('e', [1e-3, 0.1])
def test_gbd_mean_input_tilt_reads_a_beam_pair_by_its_power(theta, e):
    """Two Gaussian beams at +-theta (amplitudes 1 and 1 + e; w 150 um, dx
    2 um, 1310 nm): the mean tilt is the power-weighted one, read within
    sin(h)/h of it (h the step of one beam).  On the previous round's head
    (angle-form pair-weighted mean) the step of about pi across every
    interference null was added at the pair's weight: measured 4.16e-3
    against 5.0e-5 (theta 0.05, e 1e-3; 83x), 4.4e-5 against 1.0e-5
    (theta 0.01, e 1e-3), 8.15e-3 against 4.75e-3 (theta 0.05, e 0.1).
    The released central difference read 4.81e-5 / 9.98e-6 / 4.57e-3, the
    same as now."""
    from lumenairy.propagators.gbd import _mean_input_tilt
    n, dx, w = 512, 2e-6, 150e-6
    X, Y = _grid(n, dx, dx)
    env = np.exp(-(X ** 2 + Y ** 2) / w ** 2)
    E = env * (np.exp(1j * K * theta * X)
               + (1 + e) * np.exp(-1j * K * theta * X))
    truth = theta * ((1 + e) ** 2 - 1) / (1 + (1 + e) ** 2)
    h = K * theta * dx
    want = truth * np.sin(h) / h * np.exp(-dx ** 2 / (2 * w ** 2))
    got = _mean_input_tilt(E, dx, dx, WL)
    assert abs(got / want - 1.0) < 1e-6, (got, want, truth)


@pytest.mark.parametrize('h_edge,bar', [(0.5, 1e-11), (1.0, 1e-11),
                                        (1.5, 2e-8)])
def test_m2_of_a_curved_gaussian_is_one(h_edge, bar):
    """Before: the Wigner cross term used a central difference, so M^2 of a
    perfect (curved) Gaussian came out 1.209 / 2.814 / 5.837 at an edge step
    of 0.5 / 1.0 / 1.5 rad per pixel on this grid.  Now 1 within 1e-11 /
    1e-11 / 2e-8 (measured 9.2e-14 / 6.3e-13 / 6.7e-9)."""
    from lumenairy.analysis.beam_stats import M2
    n, dx = 256, 1e-6
    w = n * dx / 8
    R = K * dx * w * np.sqrt(np.log(20.0)) / h_edge
    E, _, _ = _parabolic(n, dx, dx, w, R)
    m2x, m2y = M2(E, dx, WL)
    assert abs(m2x - 1.0) < bar and abs(m2y - 1.0) < bar


def test_fga_global_mean_tilt_of_a_centred_curved_beam_is_zero():
    """Before: a forward difference stored at the lower pixel read a centred
    converging beam as tilted by dx / (2 R) = 2.5e-4 here, and a uniform
    tilted plane wave 1/N low (the last column held 0)."""
    from lumenairy.propagators.fga import _global_mean_tilt
    n, dx, R = 127, 1e-6, -2e-3
    x = (np.arange(n) - (n - 1) // 2) * dx     # exactly symmetric samples
    X, Y = np.meshgrid(x, x)
    r2 = X ** 2 + Y ** 2
    E = np.exp(-r2 / (20e-6) ** 2) * np.exp(1j * K * r2 / (2.0 * R))
    tx, ty = _global_mean_tilt(E, dx, dx, WL)
    assert abs(tx) < 1e-12 and abs(ty) < 1e-12
    Ep, L, M, _, _ = _tilted(n, dx, dx, 0.8, 0.3)
    tx, ty = _global_mean_tilt(Ep, dx, dx, WL)
    assert abs(tx / L - 1.0) < 1e-12 and abs(ty / M - 1.0) < 1e-12


# --------------------------------------------------------------------------
# wrong pitch on the y axis
# --------------------------------------------------------------------------
def test_carrier_auto_fit_reads_y_on_the_y_pitch():
    """Before: carrier='auto' divided the y step and placed the y samples by
    the x pitch, so on dy = 1.5 dx the fitted y tilt was 1.5x the truth
    (reachable through apply_real_lens with dy != dx)."""
    from lumenairy.elements._lens_traced import _compute_carrier
    dx, dy = 1e-6, 1.5e-6
    E, L, M, X, Y = _tilted(96, dx, dy, 0.4, -0.7, w=25e-6)
    _, grad_fn, _ = _compute_carrier('auto', E, WL, dx, X, Y, dy=dy)
    Lr, Mr = grad_fn(np.array([0.0, 5e-6]), np.array([0.0, -4e-6]))
    assert np.allclose(Lr, L, rtol=1e-9) and np.allclose(Mr, M, rtol=1e-9)


def test_envelope_mean_direction_reads_y_on_the_y_pitch():
    """Before: no y pitch: the y mean direction was divided by dx (27.7 %
    wrong at dy = 1.5 dx; TypeError for the keyword)."""
    from lumenairy.propagators.carrier import _envelope_mean_direction
    E, L, M, _, _ = _tilted(64, 1e-6, 1.5e-6, 0.3, 0.9, w=20e-6)
    tx, ty = _envelope_mean_direction(E, 1e-6, WL, dy=1.5e-6)
    # The reading is the centroid of the angular power spectrum.  On this
    # field (a Gaussian cut at 1.6 w by its 64-sample window) it is limited
    # by the field's jump at the window edge: periodically continued that
    # jump biased the x read by 3.1e-4; with the transform zero-padded to
    # twice its length and the period read about the spectrum's circular
    # centre (as the library does) the read is 1.5e-6 (x) / 1.1e-9 (y).
    # Bar: 1e-5, about 7x the larger of those.
    assert abs(tx / L - 1.0) < 1e-5 and abs(ty / M - 1.0) < 1e-5
    # ... and the test's purpose, the PITCH: the same field read with the x
    # pitch on the y axis is off by the pitch ratio (it reads 1.5 M: the
    # same phase step over a pitch 1.5x too short), not by 1e-5
    _, ty_wrong = _envelope_mean_direction(E, 1e-6, WL, dy=1e-6)
    assert abs(ty_wrong / M - 1.5) < 1.5e-5


def test_traced_tilt_statistics_read_y_on_the_y_pitch():
    """Before: no y pitch (TypeError); the y increments were divided by dx
    (17.7 % wrong tilt rms at dy = 1.5 dx)."""
    from lumenairy.elements._lens_traced import _input_tilt_stats
    E, L, M, _, _ = _tilted(64, 1e-6, 1.5e-6, 0.5, 0.5)
    rms, coh = _input_tilt_stats(E, WL, 1e-6, dy=1.5e-6)
    assert abs(rms / np.hypot(L, M) - 1.0) < 1e-9
    assert abs(coh - 1.0) < 1e-9


def test_traced_launch_tilts_read_y_on_the_y_pitch():
    """Before: no y pitch (TypeError); the y reading and the y launch index
    used the x pitch (60.6 % wrong at dy = 1.5 dx)."""
    from lumenairy.elements._lens_traced import _sample_local_tilts
    E, L, M, X, Y = _tilted(64, 1e-6, 1.5e-6, 0.4, 0.6)
    sl = (slice(4, -4, 5), slice(4, -4, 5))
    Lr, Mr = _sample_local_tilts(E, WL, 1e-6, X[sl], Y[sl],
                                 smooth_sigma_px=0.0, dy=1.5e-6)
    assert np.allclose(Lr, L, rtol=1e-9) and np.allclose(Mr, M, rtol=1e-9)


@pytest.mark.parametrize('h', [1.0, 2.0, 2.8])
def test_focus_bridge_rays_read_the_direction_to_the_grid_limit(h):
    """Before: a two-pixel difference that wrapped at h = pi/2 (157 % error at
    2 rad per pixel), and the y step divided by the x pitch."""
    from lumenairy.propagators.carrier import _ray_crossings
    dx, dy = 1e-6, 1.5e-6
    E, L, M, _, _ = _tilted(48, dx, dy, h, -0.5 * h, w=12e-6)
    x0, y0, tx, ty, *_ = _ray_crossings(E, np.inf, WL, dx, False, dy=dy)
    s = np.sqrt(1.0 + tx * tx + ty * ty)
    assert np.allclose(tx / s, L, rtol=1e-9) and np.allclose(ty / s, M,
                                                             rtol=1e-9)
    assert np.isclose(y0.max() / x0.max(), 1.5, rtol=0.1)


# --------------------------------------------------------------------------
# half-pixel position of the reading
# --------------------------------------------------------------------------
def test_maslov_local_direction_cosines_sit_on_their_pixels():
    """Before: forward differences stored at the lower pixel: every reading
    of a curved wavefront off by dx / (2 R) (2.7 % rms on a spherical wave)."""
    from lumenairy.elements.lenses_maslov import _local_direction_cosines
    dx, dy, R = 1e-6, 1.25e-6, 2e-3
    E, X, Y = _parabolic(64, dx, dy, 16e-6, R)
    ux, uy = _local_direction_cosines(E, dx, dy, WL)
    inner = (slice(1, -1), slice(1, -1))
    assert np.max(np.abs(ux[inner] - X[inner] / R)) < 1e-12
    assert np.max(np.abs(uy[inner] - Y[inner] / R)) < 1e-12


def test_maslov_jax_twin_sits_on_its_pixels_and_matches_numpy():
    jax = pytest.importorskip('jax')
    jax.config.update('jax_enable_x64', True)
    from lumenairy.elements._lens_jax import _local_direction_cosines_jax
    from lumenairy.elements.lenses_maslov import _local_direction_cosines
    dx, dy, R = 1e-6, 1.25e-6, 2e-3
    E, X, Y = _parabolic(48, dx, dy, 12e-6, R)
    uxj, uyj = _local_direction_cosines_jax(jax.numpy.asarray(E), dx, dy, WL,
                                            jax.numpy)
    ux, uy = _local_direction_cosines(E, dx, dy, WL)
    assert np.allclose(np.asarray(uxj), ux, rtol=0, atol=1e-15)
    assert np.allclose(np.asarray(uyj), uy, rtol=0, atol=1e-15)
    inner = (slice(1, -1), slice(1, -1))
    assert np.max(np.abs(np.asarray(uxj)[inner] - X[inner] / R)) < 1e-12


# --------------------------------------------------------------------------
# a neighbour of exactly zero amplitude
# --------------------------------------------------------------------------
def test_a_dead_neighbour_does_not_halve_the_gbd_launch_direction():
    """Before: the node mean averaged the zero product's phase-less 0 in, so
    a pixel next to an exact zero read HALF its tilt."""
    from lumenairy.propagators.gbd import _local_wavevector
    E, L, _, _, _ = _tilted(16, 1e-6, 1e-6, 0.7, 0.0)
    E[:, 8] = 0.0
    kx, _ = _local_wavevector(E, 1e-6, 1e-6, np)
    assert np.allclose(kx[:, [7, 9]] / K, L, rtol=1e-12)


def test_unwrap_gradient_reads_the_same_as_complex_gradient():
    """Before: angle_method='unwrap_gradient' read the phase of a zero pixel
    as 0, so its two neighbours read 2.5 x and -0.5 x the true direction
    here (exact unless the true phase there happens to be 0)."""
    from lumenairy.raytrace import from_field as ff
    E, L, _, _, _ = _tilted(16, 1e-6, 1e-6, 0.7, 0.0)
    E[:, 5] = 0.0                   # true phase there -2.1 rad, read as 0
    ix = np.array([4, 6, 12])
    iy = np.array([5, 5, 5])
    Lu, _, _, _ = ff._angle_unwrap_gradient(E, 1e-6, 1e-6, ix, iy, K)
    Lc, _, _, _ = ff._angle_complex_gradient(E, 1e-6, 1e-6, ix, iy, K, 1e-4)
    assert np.allclose(Lu, L, rtol=1e-12) and np.allclose(Lc, L, rtol=1e-12)


# --------------------------------------------------------------------------
# round 2
# --------------------------------------------------------------------------
def test_ray_angles_keep_a_node_whose_two_steps_straddle_pi():
    """Quadratic phase: node derivative 3.05 rad per pixel, steps 2.90 and
    3.20 either side.  Before round 2 the node took the arithmetic mean of
    the WRAPPED steps and read -0.0916 rad per pixel (the earlier
    unit-phasor bisector of rays_from_field read 3.05)."""
    from lumenairy.raytrace import from_field as ff
    j = np.arange(7) - 3.0
    E = np.exp(1j * (3.05 * j + 0.15 * j * j))[None, :].repeat(3, axis=0)
    dx = 1e-6
    for fn in (ff._angle_complex_gradient, ff._angle_unwrap_gradient):
        args = (E.astype(complex), dx, dx, np.array([3]), np.array([1]), K)
        L = fn(*(args + ((1e-4,) if fn is ff._angle_complex_gradient
                        else ())))[0]
        assert abs(float(L[0]) * K * dx - 3.05) < 1e-12


def _real_hg1():
    n, dx, w = 128, 1e-6, 20e-6
    X, Y = _grid(n, dx, dx)
    u = X - 7.3e-6              # the zero crossing between two samples
    return (u * np.exp(-(u ** 2 + (Y + 3e-6) ** 2) / w ** 2)).astype(
        complex), dx, X, Y


def test_a_real_field_with_a_sign_change_has_no_direction():
    """A real, decentred first-order Hermite-Gaussian: every product is real
    and the one across the zero crossing is NEGATIVE (a sign-less pi step).
    Before round 2: GBD mean tilt 4.2e-5, fitted radius -47.8 m, M2 cross
    term -2.0e-4 (84f32dbd read 0 / inf / 0).  Now exactly 0 / inf / 0."""
    from lumenairy.analysis.beam_stats import M2
    from lumenairy.propagators.carrier import carrier_referenced_fit_radius
    from lumenairy.propagators.gbd import _mean_input_tilt
    E, dx, X, Y = _real_hg1()
    assert _mean_input_tilt(E, dx, dx, WL) == 0.0
    assert np.isinf(carrier_referenced_fit_radius(E, WL, dx,
                                                  on_aliased='ignore'))
    # M2 with a zero cross term, from the same moments M2 itself uses
    I = np.abs(E) ** 2
    P = I.sum()
    cx = (X * I).sum() / P
    sx2 = ((X - cx) ** 2 * I).sum() / P
    F = np.abs(np.fft.fftshift(np.fft.fft2(E))) ** 2
    kx = np.fft.fftshift(np.fft.fftfreq(E.shape[1], dx)) * 2 * np.pi
    KX = np.broadcast_to(kx[None, :], F.shape)
    ck = (KX * F).sum() / F.sum()
    skx2 = ((KX - ck) ** 2 * F).sum() / F.sum()
    m2x, _ = M2(E, dx, WL)
    assert m2x == pytest.approx(2.0 * np.sqrt(sx2 * skx2), rel=1e-12)


def test_a_nan_sample_is_not_read_as_a_finite_direction():
    """Before round 2 a pair with a NaN product was dropped like a zero
    one, so the readings beside a NaN came back finite.  84f32dbd read NaN
    at the GBD launch and the Maslov cosines, as these do again."""
    from lumenairy.elements.lenses_maslov import _local_direction_cosines
    from lumenairy.propagators.gbd import _local_wavevector
    E, _, _, _, _ = _tilted(16, 1e-6, 1e-6, 0.5, 0.3, w=6e-6)
    E[8, 8] = np.nan
    with np.errstate(invalid='ignore'):
        kx, ky = _local_wavevector(E, 1e-6, 1e-6, np)
        ux, uy = _local_direction_cosines(E, 1e-6, 1e-6, WL)
    for a in (kx, ux):
        assert np.all(np.isnan(np.asarray(a)[8, 7:10]))
        assert np.isfinite(np.asarray(a)[8, 3])
    for a in (ky, uy):
        assert np.all(np.isnan(np.asarray(a)[7:10, 8]))


# ---- non-square pitch at the remaining sites -----------------------------
_NS = (1e-6, 1.5e-6)


def test_fga_mean_tilt_and_marginal_slope_on_a_non_square_grid():
    from lumenairy.propagators.fga import (_global_mean_tilt,
                                           _input_marginal_slope)
    dx, dy = _NS
    E, L, M, _, _ = _tilted(96, dx, dy, 0.6, -0.8)
    tx, ty = _global_mean_tilt(E, dx, dy, WL)
    assert abs(tx / L - 1.0) < 1e-12 and abs(ty / M - 1.0) < 1e-12
    R = -3e-3
    Ec, X, Y = _parabolic(96, dx, dy, 15e-6, R)   # edges at 2e-9 of peak
    a2 = np.abs(Ec) ** 2
    inv_r = _input_marginal_slope(Ec, a2, X, Y, dx, dy, WL, 1.0)
    assert abs(inv_r * R - 1.0) < 1e-8


def test_gbd_launch_wavevector_on_a_non_square_grid():
    from lumenairy.propagators.gbd import _local_wavevector
    dx, dy = _NS
    E, L, M, _, _ = _tilted(48, dx, dy, 1.7, 2.6, w=15e-6)
    kx, ky = _local_wavevector(E, dx, dy, np)
    assert np.allclose(kx / K, L, rtol=1e-12)
    assert np.allclose(ky / K, M, rtol=1e-12)


def test_m2_of_a_curved_gaussian_on_a_non_square_grid():
    from lumenairy.analysis.beam_stats import M2
    dx, dy = _NS
    n, w = 256, 40e-6
    E, _, _ = _parabolic(n, dx, dy, w, 1.5e-3)
    m2x, m2y = M2(E, dx, WL, dy=dy)
    # measured -3.8e-9 / -2e-15; bar 2e-8 (5x)
    assert abs(m2x - 1.0) < 2e-8 and abs(m2y - 1.0) < 2e-8


def test_rays_from_field_on_a_non_square_grid():
    import lumenairy as la
    dx, dy = _NS
    E, L, M, _, _ = _tilted(64, dx, dy, 0.9, -1.2, w=18e-6)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rays = la.rays_from_field(E, dx=dx, dy=dy, wavelength=WL, n_rays=50,
                                  random_state=3)
    alive = np.asarray(rays.alive)
    assert alive.sum() >= 40
    assert np.allclose(np.asarray(rays.L)[alive], L, rtol=1e-11)
    assert np.allclose(np.asarray(rays.M)[alive], M, rtol=1e-11)


@pytest.mark.parametrize('half,score', [
    (0.010, 0.002966744183625579),
    (0.023, 0.010450233686304045),
    (0.046, 0.030011411051013716)])
def test_the_multi_valuedness_score_is_unchanged_on_its_oracle(half, score):
    """fga._tilt_dispersion keeps its per-pair step (now read through the
    shared estimator): pinned to the values 84f32dbd returns on the +-theta
    crossing-beam oracle of the chain's canonical form.  A node reading would
    read 0 here: the two symmetric beams make a REAL field, whose sign-less
    pi steps at the fringe nulls are exactly what this score measures."""
    from lumenairy.propagators.fga import _tilt_dispersion
    n, dx, w = 512, 1e-6, 60e-6
    X, Y = _grid(n, dx, dx)
    G = np.exp(-(X ** 2 + Y ** 2) / w ** 2)
    E = G * np.exp(1j * K * half * X) + G * np.exp(-1j * K * half * X)
    assert _tilt_dispersion(E, dx, dx, WL, 1.0) == pytest.approx(score,
                                                                 rel=1e-12)


def test_caustic_zone_row_slope_matches_the_exact_slope():
    """The caustic-zone fan reads its launch slopes off the centre row with
    the shared estimator (it used np.unwrap + np.gradient).  Reference: the
    SAME function with the row slope replaced by the exact slope of the
    parabolic input, x / R; the two zones must agree."""
    import lumenairy as la
    from lumenairy._math import local_direction as ld
    from lumenairy.propagators import fga
    lam, n, dx, R = 1.0e-6, 192, 2.0e-6, -60e-3
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = (np.exp(-(X ** 2 + Y ** 2) / (100e-6) ** 2)
         * np.exp(1j * 2 * np.pi / lam * (X ** 2 + Y ** 2) / (2 * R)))
    lens = la.make_singlet(1.2e-3, -1.2e-3, 0.8e-3, 'N-BK7', aperture=0.6e-3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        got = fga._caustic_zone(E.astype(complex), dx, lens, lam)
    k = 2 * np.pi / lam
    real = ld.local_phase_slope
    try:
        ld.local_phase_slope = (
            lambda row, d, axis=-1, at='node', xp=None:
            k * (np.arange(row.shape[-1]) - row.shape[-1] // 2) * d / R)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ref = fga._caustic_zone(E.astype(complex), dx, lens, lam)
    finally:
        ld.local_phase_slope = real
    assert got is not None and ref is not None
    assert np.allclose(got, ref, rtol=1e-9, atol=0.0), (got, ref)


# --------------------------------------------------------------------------
# round 3: real UP TO ROUNDING
# --------------------------------------------------------------------------
def _near_real_fields():
    """Two real fixtures (a decentred HG10 with one sign change, a cos fringe
    under a Gaussian with many) and three ways of making them real only up
    to rounding: a global phase, an FFT round trip, both."""
    lam, n, dx = 1.31e-6, 256, 2e-6
    X, Y = _grid(n, dx, dx)
    w, x0 = 80e-6, 23e-6
    hg = (X - x0) * np.exp(-((X - x0) ** 2 + Y ** 2) / w ** 2)
    fr = np.cos(2 * np.pi * X / 37e-6) * np.exp(-(X ** 2 + Y ** 2) / w ** 2)
    out = []
    for fname, a in (('HG10', hg), ('fringe', fr)):
        a = a.astype(complex)
        for vname, E in (
                ('phase', a * np.exp(0.3j)),
                ('fft', np.fft.ifft2(np.fft.fft2(a))),
                ('both', np.fft.ifft2(np.fft.fft2(a * np.exp(0.3j))))):
            out.append(('%s-%s' % (fname, vname), E, lam, dx, X, Y))
    return out


@pytest.mark.parametrize('case', range(6))
def test_a_field_real_up_to_rounding_has_no_direction(case):
    """Exactly-real answer: no tilt, no curvature, no cross term.  Before
    round 3 only a bit-exact real negative product was sign-less, so the
    rounding decided the reading: on the fringe with an FFT round trip the
    GBD mean tilt read 3.7e-4, the fitted 1/R -1.66 /m, the FGA marginal
    1/R 0.94 /m, the M2 cross term 1.5e-2 (measured; the sign changed with
    the rounding).  Measured in round 3 (dtype-based tolerance): at most
    1e-18 in tilt, 3e-15 /m in 1/R, 2e-16 in the cross term; with round 4's
    one tolerance (3.45e-4) and a 0.7 rad global phase: at most 6e-19 in
    tilt and 2.4e-15 /m in 1/R.  The bounds below are 1e3..1e6 above that
    and below every round-2 reading."""
    from lumenairy._math.local_direction import local_wavevector
    from lumenairy.propagators import fga
    from lumenairy.propagators.carrier import carrier_referenced_fit_radius
    from lumenairy.propagators.gbd import _mean_input_tilt
    name, E, lam, dx, X, Y = _near_real_fields()[case]
    assert abs(_mean_input_tilt(E, dx, dx, lam)) < 1e-12, name
    R = carrier_referenced_fit_radius(E, lam, dx, dx, on_aliased='ignore')
    assert (not np.isfinite(R)) or abs(1.0 / R) < 1e-9, (name, R)
    assert np.hypot(*fga._global_mean_tilt(E, dx, dx, lam)) < 1e-12, name
    a2 = np.abs(E) ** 2
    assert abs(fga._input_marginal_slope(E, a2, X, Y, dx, dx, lam, 1.0)) \
        < 1e-9, name
    kx, _ = local_wavevector(E, dx, dx)
    P = a2.sum()
    cross = ((X - (X * a2).sum() / P) * a2 * kx).sum() / P
    assert abs(cross) < 1e-12, (name, cross)


def test_the_two_grid_limit_constructions_read_the_same():
    """exp(i pi j) and (-1)**j are the same sampled field; the first is real
    only up to rounding.  Before round 3 it read +-pi per pixel and the
    second read 0."""
    from lumenairy._math.local_direction import local_phase_slope
    j = np.arange(16)
    a = np.exp(1j * np.pi * j)[None, :].repeat(3, axis=0)
    b = ((-1.0) ** j)[None, :].repeat(3, axis=0).astype(complex)
    assert np.array_equal(local_phase_slope(a, 1.0), local_phase_slope(b, 1.0))
    assert not np.any(local_phase_slope(a, 1.0))


def test_a_step_just_under_pi_is_still_read():
    """The tolerance (one value, 3.45e-4, refactor stage 2 round 4) gives up
    steps within about 3.45e-4 rad of pi, in both precisions: a plane wave
    stepping pi - 1e-3 per pixel still reads pi - 1e-3; one stepping
    pi - 1e-4 reads no direction (round 3, with the dtype-based 1.5e-8 in
    double, read pi - 1e-6; that is what round 4 gives up)."""
    from lumenairy._math.local_direction import local_phase_slope
    j = np.arange(16)
    for dt, atol in ((np.complex128, 1e-12), (np.complex64, 1e-5)):
        c = np.exp(1j * (np.pi - 1e-3) * j)[None, :].repeat(3, axis=0)
        got = local_phase_slope(c.astype(dt), 1.0)
        assert np.allclose(got, np.pi - 1e-3, rtol=0, atol=atol), dt
        c = np.exp(1j * (np.pi - 1e-4) * j)[None, :].repeat(3, axis=0)
        assert not np.any(local_phase_slope(c.astype(dt), 1.0)), dt


def test_a_real_field_stored_in_single_precision_and_upcast_has_no_curvature():
    """A real decentred HG10 with a global phase, stored as complex64 and
    read back as complex128 (128 x 1 um, w 20 um).  With the dtype-based
    tolerance its zero crossings escaped the sign-less rule: the fitted
    1/R read -2.36e-3 /m (R -424 m) and the FGA marginal 1/R -0.110 /m
    (measured on the previous round's head; the released tree: R -1.5e6 m).
    Measured now: -6.9e-7 /m and -5.1e-7 /m (the single-precision phase
    rounding of the data, the same as the complex64 field read as is:
    -3.7e-6 /m and -2.8e-6 /m)."""
    from lumenairy.propagators import fga
    from lumenairy.propagators.carrier import carrier_referenced_fit_radius
    n, dx = 128, 1e-6
    X, Y = _grid(n, dx, dx)
    hg = ((X - 7.3e-6) * np.exp(-((X - 7.3e-6) ** 2 + (Y + 3e-6) ** 2)
                                / (20e-6) ** 2)).astype(complex)
    E = (hg * np.exp(0.7j)).astype(np.complex64).astype(np.complex128)
    R = carrier_referenced_fit_radius(E, WL, dx, dx, on_aliased='ignore')
    assert abs(1.0 / R) < 1e-5, R
    a2 = np.abs(E) ** 2
    assert abs(fga._input_marginal_slope(E, a2, X, Y, dx, dx, WL, 1.0)) < 1e-5


# --------------------------------------------------------------------------
# round 4: apply_real_lens_auto decides multi-valuedness before the zone
# --------------------------------------------------------------------------
def _auto_fixture():
    import lumenairy as la
    lam, n, dx = 1.0e-6, 192, 2.0e-6
    X, Y = _grid(n, dx, dx)
    k0 = 2 * np.pi / lam
    fast = la.make_singlet(1.2e-3, -1.2e-3, 0.8e-3, 'N-BK7', aperture=0.30e-3)

    def beam(t, amp=1.0):
        return (amp * np.exp(-(X ** 2 + Y ** 2) / (100e-6) ** 2)
                * np.exp(1j * k0 * t * X)).astype(complex)
    return lam, dx, fast, beam


def _auto_choices(monkeypatch, E, planes, **kw):
    """apply_real_lens_auto's choice at each plane, through the public
    function, with both propagators replaced by stubs (no propagation)."""
    import lumenairy.elements as el
    from lumenairy.propagators import fga
    lam, dx, fast, _ = _auto_fixture()
    monkeypatch.setattr(fga, 'apply_real_lens_fga', lambda E, **k: 'fga')
    monkeypatch.setattr(el, 'apply_real_lens_gbd', lambda E, **k: 'gbd')
    out = []
    for z in planes:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            got, m = fga.apply_real_lens_auto(
                E, prescription=fast, wavelength=lam, dx=dx,
                output_plane_distance=z, return_method=True, **kw)
        assert got == m
        out.append(m)
    return out


_PLANES = (0.5e-3, 0.9e-3, 1.027e-3, 1.2e-3, 2.0e-3, 3.0e-3)


@pytest.mark.parametrize('variant', ['exact', '1e-12', '1e-9', '1e-6', '1e-3',
                                     'fft'])
def test_auto_routes_a_beam_pair_to_fga_at_every_plane(monkeypatch, variant):
    """Two beams at +-0.05 rad through a fast singlet (the S10 fixture).  The
    released router reached 'fga' at all six planes through a wide caustic
    zone; the previous round's head read a narrow zone on the exact, 1e-12,
    1e-9 and FFT-round-tripped variants and chose 'gbd' at 0.5 / 1.2 / 2.0 /
    3.0 mm, where 'gbd' is not linear on this field (gbd vs fga relative L2
    0.33 / 0.39 at 0.5 / 2.0 mm).  Now the multi-valuedness score (0.326 to
    0.331 here, bar 0.06) decides first.  The '1e-6' and '1e-3' variants
    chose 'fga' at every plane on the previous round's head too: they are
    regression guards, not fail-before cases."""
    lam, dx, fast, beam = _auto_fixture()
    if variant == 'exact':
        E = beam(0.05) + beam(-0.05)
    elif variant == 'fft':
        E = np.fft.ifft2(np.fft.fft2(beam(0.05) + beam(-0.05)))
    else:
        E = beam(0.05, 1 + float(variant)) + beam(-0.05)
    assert _auto_choices(monkeypatch, E, _PLANES) == ['fga'] * 6


def test_auto_routes_a_single_beam_as_before_and_honours_the_override(
        monkeypatch):
    """A single beam keeps its zone-based route (measured the same on the
    released tree: gbd fga fga gbd gbd gbd); multivalued=True forces 'fga',
    multivalued=False skips the detector (the beam pair then takes the
    zone)."""
    lam, dx, fast, beam = _auto_fixture()
    single = ['gbd', 'fga', 'fga', 'gbd', 'gbd', 'gbd']
    assert _auto_choices(monkeypatch, beam(0.0), _PLANES) == single
    assert _auto_choices(monkeypatch, beam(0.05), _PLANES) == single
    assert _auto_choices(monkeypatch, beam(0.0), _PLANES,
                         multivalued=True) == ['fga'] * 6
    two = beam(0.05) + beam(-0.05)
    assert _auto_choices(monkeypatch, two, _PLANES,
                         multivalued=False) == single
    assert _auto_choices(monkeypatch, two, _PLANES,
                         multivalued_threshold=1.0) == single


# --------------------------------------------------------------------------
# round 5 (ruling V1): the curvature fit on interference fields
# --------------------------------------------------------------------------
def _pair_with_curvature(theta, e, R, n=512, dx=2e-6, w=150e-6):
    X, Y = _grid(n, dx, dx)
    env = np.exp(-(X ** 2 + Y ** 2) / w ** 2)
    C = np.exp(1j * K * (X ** 2 + Y ** 2) / (2 * R))
    return env * C * (np.exp(1j * K * theta * X)
                      + (1 + e) * np.exp(-1j * K * theta * X)), dx


@pytest.mark.parametrize('theta,e,R', [(0.05, 0.0, -50e-3),
                                       (0.05, 1e-3, -50e-3),
                                       (0.05, 0.0, -5e-3)])
def test_the_default_fit_reads_a_balanced_beam_pair_with_curvature(theta, e,
                                                                   R):
    """Two Gaussian beams at +-theta (amplitudes 1, 1 + e; w 150 um, 2 um
    pitch, 1310 nm) under a common curvature R, through the DEFAULT public
    call.  Rounds 1-4 read the pair across each amplitude null, whose step
    of about pi took the sign of the curvature step riding on it:
    R_fit / R - 1 = -35.3 (R_fit +1.71 m, the wrong sign), +10.6 and
    +0.115 on these rows, with no refusal.  The released code read 6.0e-2,
    6.0e-2 and 7.1e-2.  Measured now: 2e-16, 8e-14, 0."""
    from lumenairy.propagators.carrier import carrier_referenced_fit_radius
    E, dx = _pair_with_curvature(theta, e, R)
    r = carrier_referenced_fit_radius(E, WL, dx, dx)
    assert abs(r / R - 1.0) < 1e-9, r / R


def test_the_default_fit_keeps_its_gains_on_imbalanced_pairs_and_arrays():
    """Pins.  Two beams at +-0.05 with e 0.1, R -50 mm: measured -7.6e-12
    (rounds 1-4 -2.3e-11, released 6.0e-2).  ONE 3x3 beam array (20 mrad
    order spacing, order amplitudes 1 + 0.1 N(0, 1) and random phases,
    seed 5), R -50 mm: measured -2.6e-4 with the local half-plane (released
    1.2e-2; rounds 1-4 3.3e-5; the global half-plane of round 5 8.5e-4).
    The bar is specific to this fixture; the seed-set pin below covers
    arrays in general."""
    from lumenairy.propagators.carrier import carrier_referenced_fit_radius
    E, dx = _pair_with_curvature(0.05, 0.1, -50e-3)
    r = carrier_referenced_fit_radius(E, WL, dx, dx)
    assert abs(r / -50e-3 - 1.0) < 1e-9, r
    n, w, R = 512, 150e-6, -50e-3
    X, Y = _grid(n, dx, dx)
    rng = np.random.default_rng(5)
    S = 0
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            a = 1.0 + 0.1 * rng.standard_normal()
            ph = rng.uniform(0, 2 * np.pi)
            S = S + a * np.exp(1j * (K * 0.02 * (i * X + j * Y) + ph))
    E = (np.exp(-(X ** 2 + Y ** 2) / w ** 2)
         * np.exp(1j * K * (X ** 2 + Y ** 2) / (2 * R)) * S)
    r = carrier_referenced_fit_radius(E, WL, dx, dx)
    assert abs(r / R - 1.0) < 1e-3, r / R


def _array(n_side, spread, seed, R, n=512, dx=2e-6, w=150e-6):
    X, Y = _grid(n, dx, dx)
    rng = np.random.default_rng(seed)
    S = 0
    for i in range(-(n_side // 2), n_side // 2 + 1):
        for j in range(-(n_side // 2), n_side // 2 + 1):
            S = S + (1 + spread * rng.standard_normal()) * np.exp(
                1j * (K * 0.02 * (i * X + j * Y) + rng.uniform(0, 2 * np.pi)))
    C = 1.0 if not np.isfinite(R) else np.exp(
        1j * K * (X ** 2 + Y ** 2) / (2 * R))
    return np.exp(-(X ** 2 + Y ** 2) / w ** 2) * C * S, dx


def test_the_default_fit_on_beam_arrays_over_several_seeds():
    """Random beam arrays (3x3 with order-amplitude spread 0.1 and 0.5, 5x5
    with spread 0.3; 20 mrad order spacing; seeds 0-3), R -50 mm, default
    call: measured |R_fit / R - 1| 8.7e-6 to 4.2e-3 (released 1.0e-2 to
    3.9e-2; validation/refactor/direction_estimator_out/round6_fit.txt).
    Bar 5e-3."""
    from lumenairy.propagators.carrier import carrier_referenced_fit_radius
    worst = 0.0
    for seed in range(4):
        for n_side, spread in ((3, 0.1), (3, 0.5), (5, 0.3)):
            E, dx = _array(n_side, spread, seed, -50e-3)
            r = carrier_referenced_fit_radius(E, WL, dx, dx)
            worst = max(worst, abs(r / -50e-3 - 1.0))
    assert worst < 5e-3, worst


# --------------------------------------------------------------------------
# round 6 (ruling V2): a steep single-beam wavefront keeps its pairs
# --------------------------------------------------------------------------
def _aberrated(R, c, n=512, dx=2e-6, w=150e-6):
    X, Y = _grid(n, dx, dx)
    r2 = X ** 2 + Y ** 2
    return np.exp(-r2 / w ** 2) * np.exp(1j * K * (r2 / (2 * R)
                                                   + c * r2 ** 2)), dx, X


@pytest.mark.parametrize('R,c,inv_fit,inv_ref', [
    (-5e-3, 5e9, 229.7025, 239.036), (-3e-3, 5e9, 103.0541, 108.518),
    (-5e-3, 3e9, 68.6616, 69.2349)])
def test_the_default_fit_reads_a_steep_aberrated_beam_whole(R, c, inv_fit,
                                                           inv_ref):
    """A single Gaussian (w 150 um, 2 um pitch) with phase
    k (r^2 / 2R + c r^4): steps up to 5.8 / 6.1 / 3.6 rad per pixel at 2 w.
    The fit is a moment; its reference here is the same moment on the exact
    gradient over the pairs whose step is under pi (inv_ref).  The global
    half-plane of round 5 dropped every pair more than a quarter turn from
    the beam's MEAN step and read the inner region only: 1/R 200.1 / 78.6
    / 62.0 /m.  The local half-plane keeps a smooth wavefront's pairs and
    reads what the increment fit over every pair read (rounds 1-4): the
    pins.  The released central difference refused the first two and read
    58.1 on the third."""
    from lumenairy.propagators.carrier import carrier_referenced_fit_radius
    E, dx, _ = _aberrated(R, c)
    inv = 1.0 / carrier_referenced_fit_radius(E, WL, dx, dx)
    assert inv == pytest.approx(inv_fit, rel=1e-5), inv
    assert abs(inv / inv_ref - 1.0) < 0.06


def test_the_default_fit_on_an_aberrated_beam_pair_reads_the_single_beam():
    """Aberration and interference together: two beams at +-0.05 rad with
    equal amplitudes under the phase of the aberrated beam above (R -5 mm,
    c 2e9).  The single beam reads 1/R -20.0605 /m; the pair now reads
    within 5e-4 of it.  The increment fit over every pair (rounds 1-4) read
    -8.38 on the pair; the global half-plane (round 5) -21.04."""
    from lumenairy.propagators.carrier import carrier_referenced_fit_radius
    E, dx, X = _aberrated(-5e-3, 2e9)
    single = 1.0 / carrier_referenced_fit_radius(E, WL, dx, dx)
    assert single == pytest.approx(-20.0605, rel=1e-4)
    Ep = E * (np.exp(1j * K * 0.05 * X) + np.exp(-1j * K * 0.05 * X))
    pair = 1.0 / carrier_referenced_fit_radius(Ep, WL, dx, dx)
    assert abs(pair / single - 1.0) < 1e-3, (pair, single)


def test_auto_routes_a_strongly_aberrated_single_beam_to_fga(monkeypatch):
    """A single Gaussian (w 100 um) with two waves of spherical aberration,
    exp(i 2 pi 2 (r/w)^4), scores 0.090 on the multi-valuedness detector
    (bar 0.06), so apply_real_lens_auto now sends it to 'fga' at every
    plane; the released router chose gbd gbd fga fga fga fga.  Disclosed in
    the router's docstring and the changelog, with the comparison against
    the traced member at the two planes that changed
    (direction_estimator_round6.py 'routen1')."""
    lam, dx, fast, beam = _auto_fixture()
    X, Y = _grid(192, dx, dx)
    r2 = X ** 2 + Y ** 2
    E = (np.exp(-r2 / (100e-6) ** 2)
         * np.exp(1j * 2 * np.pi * 2 * (r2 / (100e-6) ** 2) ** 2))
    assert _auto_choices(monkeypatch, E, _PLANES) == ['fga'] * 6


@pytest.mark.parametrize('s,inv_fit', [(1.5, -15.791355), (1.6, -19.999835)])
def test_the_fit_reads_a_phase_step_below_a_quarter_turn_and_not_above(
        s, inv_fit):
    """THE DEFINITION'S SWITCH, pinned on both sides.  The fit measures the
    curvature of the wavefront between jumps: a pair that jumps by more
    than a quarter turn against its neighbours is a discontinuity (a null
    crossing or a phase step) and is left out; a smaller step is part of
    the wavefront.  Gaussian w 150 um under R -50 mm with a phase step of
    s rad at x = 30 um, under the bright envelope: s 1.5 is kept and the fit
    returns the moment including the step (-15.79 /m); s 1.6 is dropped and
    the fit returns the bare parabola (-20.00 /m), a 27 % jump.  Against the
    increment moment of the true phase the fit is 0.289 / 0.390 off at
    s 1.6 / 2.0, where the released code was 0.107 / 0.211 off (review
    measurement); rounds 1-4 read the moment continuously."""
    from lumenairy.propagators.carrier import carrier_referenced_fit_radius
    n, dx, w = 512, 2e-6, 150e-6
    X, Y = _grid(n, dx, dx)
    r2 = X ** 2 + Y ** 2
    E = np.exp(-r2 / w ** 2) * np.exp(1j * (K * r2 / (2 * -50e-3)
                                            + s * (X > 30e-6)))
    inv = 1.0 / carrier_referenced_fit_radius(E, WL, dx, dx)
    assert inv == pytest.approx(inv_fit, rel=1e-6), inv
