"""The single local-direction estimator (``lumenairy._math.local_direction``).

Every reading is checked against an exact reference: a tilted plane wave
(linear phase: exact at every step below pi), a parabolic wavefront
(quadratic phase: exact at the node and at the midpoint), on a square AND a
non-square pitch, with an amplitude taper.
"""
import math

import numpy as np
import pytest

from lumenairy._math import local_direction as ld

WL = 1.31e-6
K = 2.0 * np.pi / WL


def _grid(n, dx, dy):
    x = (np.arange(n) - n / 2) * dx
    y = (np.arange(n) - n / 2) * dy
    return np.meshgrid(x, y)


@pytest.mark.parametrize('dy_over_dx', [1.0, 1.5, 0.6])
@pytest.mark.parametrize('step', [0.05, 0.5, 1.0, 1.5, 2.5, 3.0])
def test_a_tilted_plane_wave_reads_exactly_at_every_step_below_pi(step,
                                                                  dy_over_dx):
    n, dx = 48, 1e-6
    dy = dy_over_dx * dx
    X, Y = _grid(n, dx, dy)
    L, M = step / (K * dx), -0.7 * step / (K * dy)
    E = np.exp(-(X ** 2 + Y ** 2) / (12 * dx) ** 2) * np.exp(
        1j * K * (L * X + M * Y))
    for at in ('node', 'midpoint'):
        Lr, Mr = ld.local_direction_cosines(E, dx, dy, WL, at=at)
        assert np.max(np.abs(Lr - L)) <= 1e-12 * abs(L)
        assert np.max(np.abs(Mr - M)) <= 1e-12 * abs(M)
        kx, ky = ld.local_wavevector(E, dx, dy, at=at)
        assert np.max(np.abs(kx - K * L)) <= 1e-12 * abs(K * L)
        assert np.max(np.abs(ky - K * M)) <= 1e-12 * abs(K * M)


def test_the_gradient_form_it_replaces_under_reads_by_sin_h_over_h():
    """What the kernel is not: the complex central difference reads
    sin(h)/h of the step (33 % low at 1.5 rad per pixel)."""
    n, dx, h = 32, 1e-6, 1.5
    X, _ = _grid(n, dx, dx)
    E = np.exp(1j * h * X / dx)
    grad = np.imag(np.conj(E) * np.gradient(E, dx, axis=1))[:, 1:-1] / K
    L = h / (K * dx)
    assert np.allclose(grad / L, math.sin(h) / h, rtol=1e-12)
    Lr, _ = ld.local_direction_cosines(E, dx, dx, WL)
    assert np.allclose(Lr, L, rtol=1e-12)


@pytest.mark.parametrize('dy_over_dx', [1.0, 1.7])
def test_a_parabolic_wavefront_is_exact_at_the_nodes_and_midpoints(dy_over_dx):
    n, dx = 64, 1e-6
    dy = dy_over_dx * dx
    X, Y = _grid(n, dx, dy)
    R = 3e-3
    E = np.exp(-(X ** 2 + Y ** 2) / (16 * dx) ** 2) * np.exp(
        1j * K * (X ** 2 + Y ** 2) / (2 * R))
    L, M = ld.local_direction_cosines(E, dx, dy, WL, at='node')
    inner = (slice(1, -1), slice(1, -1))
    assert np.max(np.abs(L[inner] - X[inner] / R)) < 1e-12
    assert np.max(np.abs(M[inner] - Y[inner] / R)) < 1e-12
    Lm, Mm = ld.local_direction_cosines(E, dx, dy, WL, at='midpoint')
    xm = 0.5 * (X[:, 1:] + X[:, :-1])
    ym = 0.5 * (Y[1:, :] + Y[:-1, :])
    assert Lm.shape == (n, n - 1) and Mm.shape == (n - 1, n)
    assert np.max(np.abs(Lm - xm / R)) < 1e-12
    assert np.max(np.abs(Mm - ym / R)) < 1e-12


def test_edges_and_dead_neighbours_take_the_one_usable_step():
    """The first / last sample and a sample next to an exact zero read the
    one step that carries phase (not half of it, which is what averaging
    with a phase-less pair would give)."""
    n, dx, h = 16, 1e-6, 0.4
    j = np.arange(n)
    E = np.exp(1j * h * j)[None, :].repeat(3, axis=0)
    E[:, 8] = 0.0
    s = ld.local_phase_slope(E, dx, axis=-1, at='node') * dx
    assert np.allclose(s[:, [0, 7, 9, n - 1]], h, rtol=1e-12)
    assert np.allclose(s[:, 8], 0.0)          # no usable pair at all
    assert np.allclose(s[:, 1:7], h, rtol=1e-12)


def test_one_dimensional_rows_and_stacks_of_fields():
    dx, h = 2e-6, 0.9
    row = np.exp(1j * h * np.arange(20))
    s = ld.local_phase_slope(row, dx, axis=-1)
    assert s.shape == row.shape and np.allclose(s * dx, h, rtol=1e-12)
    X, Y = _grid(24, dx, dx)
    stack = np.stack([np.exp(1j * K * 0.01 * X), np.exp(1j * K * 0.02 * Y)])
    kx, ky = ld.local_wavevector(stack, dx, dx)
    assert kx.shape == stack.shape
    assert np.allclose(kx[0] / K, 0.01) and np.allclose(ky[1] / K, 0.02)
    assert np.allclose(ky[0], 0.0) and np.allclose(kx[1], 0.0)


@pytest.mark.parametrize('kind', ['weighted', 'circular'])
def test_mean_wavevector_reads_the_tilt_of_a_tapered_beam(kind):
    n, dx, dy = 64, 1e-6, 1.5e-6
    X, Y = _grid(n, dx, dy)
    L, M = 2.2 / (K * dx), -1.1 / (K * dy)
    E = np.exp(-(X ** 2 + Y ** 2) / (10e-6) ** 2) * np.exp(
        1j * K * (L * X + M * Y))
    kx, ky = ld.mean_wavevector(E, dx, dy, kind=kind)
    assert abs(kx / K - L) < 1e-12 * abs(L)
    assert abs(ky / K - M) < 1e-12 * abs(M)
    # mask keeps only pairs inside it: a second beam outside is ignored
    E2 = E + 0.5 * np.exp(1j * K * 0.05 * X) * (X > 20e-6)
    mask = X < 0.0
    kx2, _ = ld.mean_wavevector(E2, dx, dy, kind=kind, mask=mask)
    kx3, _ = ld.mean_wavevector(np.where(mask, E2, 0), dx, dy, kind=kind)
    assert abs(kx2 - kx3) <= 1e-12 * abs(kx3)


def test_pitches_are_required_and_checked():
    E = np.ones((4, 4), complex)
    with pytest.raises(TypeError):
        ld.local_wavevector(E, 1e-6)              # dy missing
    with pytest.raises(ValueError, match='y pitch'):
        ld.local_wavevector(E, 1e-6, 0.0)
    with pytest.raises(ValueError, match='x pitch'):
        ld.local_direction_cosines(E, -1e-6, 1e-6, WL)
    with pytest.raises(ValueError, match='negative index'):
        ld.phase_steps(E, 1)
    with pytest.raises(ValueError, match="'node' or 'midpoint'"):
        ld.local_wavevector(E, 1e-6, 1e-6, at='forward')
    with pytest.raises(ValueError, match="'weighted', 'circular' or "
                                         "'momentum'"):
        ld.mean_wavevector(E, 1e-6, 1e-6, kind='mean')


def test_a_real_field_reads_exactly_zero():
    E = np.abs(np.random.default_rng(0).standard_normal((20, 30))) + 0.1
    L, M = ld.local_direction_cosines(E.astype(complex), 1e-6, 2e-6, WL)
    assert not L.any() and not M.any()
    assert ld.mean_wavevector(E.astype(complex), 1e-6, 2e-6) == (0.0, 0.0)


def test_jax_backend_matches_numpy_and_is_traceable():
    jax = pytest.importorskip('jax')
    jax.config.update('jax_enable_x64', True)
    jnp = jax.numpy
    n, dx, dy = 32, 1e-6, 1.3e-6
    X, Y = _grid(n, dx, dy)
    E = np.exp(-(X ** 2 + Y ** 2) / (8e-6) ** 2) * np.exp(
        1j * K * (0.03 * X + 0.05 * Y + (X ** 2 + Y ** 2) / 4e-3))
    Ln, Mn = ld.local_direction_cosines(E, dx, dy, WL)
    Lj, Mj = ld.local_direction_cosines(jnp.asarray(E), dx, dy, WL)
    assert np.allclose(np.asarray(Lj), Ln, rtol=0, atol=1e-15)
    assert np.allclose(np.asarray(Mj), Mn, rtol=0, atol=1e-15)

    @jax.jit
    def f(Ej):
        a, b = ld.local_direction_cosines(Ej, dx, dy, WL, xp=jnp)
        return jnp.sum(a * a + b * b)

    assert np.isclose(float(f(jnp.asarray(E))), float((Ln ** 2 + Mn ** 2).sum()),
                      rtol=1e-12)


# --------------------------------------------------------------------------
# round 2: circular node form, unusable pairs, non-finite samples, dtypes
# --------------------------------------------------------------------------
def test_a_node_whose_two_steps_straddle_pi_keeps_its_reading():
    """Quadratic phase with node derivative 3.05 rad per pixel and steps 2.90
    and 3.20 either side (the second wraps to -3.083).  The circular mean
    reads 3.05; an arithmetic mean of the wrapped steps read -0.0916."""
    j = np.arange(5) - 2.0
    E = np.exp(1j * (3.05 * j + 0.15 * j * j))[None, :].repeat(3, axis=0)
    s = ld.phase_steps(E, -1)
    assert np.allclose(s[0, 1:3], [2.90, 3.20 - 2 * np.pi], atol=1e-12)
    node = ld.local_phase_slope(E, 1.0, axis=-1)
    assert np.allclose(node[:, 2], 3.05, atol=1e-12)
    # mirrored: the same with the opposite sign
    node_m = ld.local_phase_slope(np.conj(E), 1.0, axis=-1)
    assert np.allclose(node_m[:, 2], -3.05, atol=1e-12)


def test_the_circular_node_equals_the_arithmetic_mean_bit_for_bit_below_pi():
    rng = np.random.default_rng(5)
    E = np.exp(1j * np.cumsum(rng.uniform(-1.4, 1.4, (6, 40)), axis=1))
    s = ld.phase_steps(E, -1)
    node = ld.local_phase_slope(E, 1.0, axis=-1)
    assert np.array_equal(node[:, 1:-1], (s[:, :-1] + s[:, 1:]) / 2.0)


def test_two_exactly_opposite_steps_read_their_arithmetic_mean():
    """Unit phasors that cancel have no circular mean; the documented choice
    is the arithmetic mean of the two steps."""
    E = np.array([[1.0, -1j, 1.0]])          # steps -pi/2 and +pi/2, exactly
    s = ld.phase_steps(E, -1)[0]
    assert s[1] - s[0] == np.pi
    node = ld.local_phase_slope(E, 1.0, axis=-1)[0, 1]
    assert node == (s[0] + s[1]) / 2.0 == 0.0


def test_a_real_field_with_sign_changes_reads_exactly_zero():
    """A real negative product is a sign-less pi step: no direction."""
    x = np.linspace(-1.0, 1.0, 41)
    E = ((x - 0.13) * np.exp(-x * x))[None, :].repeat(5, axis=0)
    E = (E * np.cos(3 * x)[:, None][:5]).astype(complex)
    assert np.any(ld.phase_steps(E, -1) == np.pi)   # the premise
    L, M = ld.local_direction_cosines(E, 1e-6, 2e-6, WL)
    assert not np.any(L) and not np.any(M)
    assert ld.mean_wavevector(E, 1e-6, 2e-6) == (0.0, 0.0)
    assert not np.any(ld.pair_usable(E, -1)[ld.phase_steps(E, -1) == np.pi])


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf,
                                 complex(np.nan, 1.0)])
def test_a_non_finite_sample_gives_nan_where_it_is_read(bad):
    E = np.exp(1j * 0.4 * np.arange(10))[None, :].repeat(3, axis=0)
    E = E.astype(complex)
    E[1, 4] = bad
    with np.errstate(invalid='ignore'):
        mid = ld.phase_steps(E, -1)
        node = ld.local_phase_slope(E, 1.0, axis=-1)
        mw = ld.mean_wavevector(E, 1.0, 1.0)
        mc = ld.mean_wavevector(E, 1.0, 1.0, kind='circular')
    assert np.all(np.isnan(mid[1, 3:5]))
    assert np.all(np.isnan(node[1, 3:6]))
    assert np.allclose(node[0], 0.4) and np.allclose(node[1, [0, 1, 2]], 0.4)
    assert np.isnan(mw[0]) and np.isnan(mc[0])


def test_complex64_input_gives_float32_readings_to_float32_accuracy():
    n, dx, dy = 48, 1e-6, 1.5e-6
    X, Y = _grid(n, dx, dy)
    L, M = 1.3 / (K * dx), -0.9 / (K * dy)
    E = np.exp(1j * K * (L * X + M * Y))
    for at in ('node', 'midpoint'):
        l64, m64 = ld.local_direction_cosines(E, dx, dy, WL, at=at)
        l32, m32 = ld.local_direction_cosines(E.astype(np.complex64), dx, dy,
                                              WL, at=at)
        assert l32.dtype == np.float32 and m32.dtype == np.float32
        assert l64.dtype == np.float64
        assert np.max(np.abs(l32 - L)) < 2e-6 * abs(L)
        assert np.max(np.abs(m32 - M)) < 2e-6 * abs(M)


def test_jax_gradient_of_a_reading_matches_finite_differences():
    """d/da of the mean direction of exp(i k a x) * smooth field is 1 per
    unit a; jax.grad through the kernel must give the finite-difference
    value (the reading is smooth in the field away from exact zeros)."""
    jax = pytest.importorskip('jax')
    jax.config.update('jax_enable_x64', True)
    jnp = jax.numpy
    n, dx, dy = 32, 1e-6, 1.3e-6
    X, Y = _grid(n, dx, dy)
    Xj, Yj = jnp.asarray(X), jnp.asarray(Y)
    W = jnp.exp(-(Xj ** 2 + Yj ** 2) / (8e-6) ** 2)

    def f(a):
        E = W * jnp.exp(1j * K * (a * Xj + 0.02 * Yj
                                  + (Xj ** 2 + Yj ** 2) / 6e-3)
                        + 1j * 3.0 * a * a * K * Xj * Yj / 1e-5)
        Lx, My = ld.local_direction_cosines(E, dx, dy, WL, xp=jnp)
        return jnp.sum(W * (Lx + 0.3 * My)) / jnp.sum(W)

    a0, h = 0.031, 1e-6
    g = float(jax.grad(f)(a0))
    fd = (float(f(a0 + h)) - float(f(a0 - h))) / (2 * h)
    assert abs(g - fd) < 1e-6 * max(abs(fd), 1.0)
    assert abs(float(jax.jit(f)(a0)) - float(f(a0))) < 1e-14


def test_a_real_negative_product_up_to_rounding_is_sign_less():
    """Sign-less: Re p < 0 and |Im p| <= tol |Re p|, with ONE tol for every
    dtype, sqrt of the single-precision eps (3.45e-4; it was sqrt(eps) of
    the dtype, 1.5e-8 in double, until refactor stage 2 round 4).  Within it
    a pair carries no direction; beyond it, it does."""
    from lumenairy._math.local_direction import _SIGNLESS_TOL
    assert _SIGNLESS_TOL == pytest.approx(3.4527e-4, rel=1e-4)
    for dt in (np.complex128, np.complex64):
        for tilt, usable in ((1e-4, False), (3.4e-4, False), (3.6e-4, True),
                             (1e-3, True)):
            E = np.array([[1.0, -1.0 + 1j * tilt]], dtype=dt)
            assert bool(ld.pair_usable(E, -1)[0, 0]) is usable, (dt, tilt)
    # a sign-less pair is dropped from the node: the other side is used
    E = np.array([[1.0, np.exp(0.4j), -np.exp(0.4j) * (1 + 1e-12j)]])
    assert np.isclose(ld.local_phase_slope(E, 1.0)[0, 1], 0.4, atol=1e-12)


# --------------------------------------------------------------------------
# round 4: one sign-less tolerance; the momentum whole-field mean
# --------------------------------------------------------------------------
def test_data_stored_in_single_precision_and_upcast_is_still_real():
    """A real field with a global phase, stored as complex64 and read back as
    complex128: its zero crossings make products real and negative to about
    1e-7, which the dtype-based tolerance (1.5e-8 in double) did not cover,
    so they read +-pi with a rounding-decided sign.  Here the crossing's
    product has |Im| / |Re| = 3.7e-8 (measured): usable under the
    dtype-based rule, sign-less now."""
    x = np.linspace(-1.0, 1.0, 41)
    E = ((x - 0.13) * np.exp(-x * x))[None, :].repeat(3, axis=0)
    E = (E * np.exp(1.1j)).astype(np.complex64).astype(np.complex128)
    p = ld.neighbour_products(E, -1)
    cross = np.real(p[1]) < 0
    assert cross.sum() == 1                                # the premise
    rel = np.abs(np.imag(p[1][cross])) / np.abs(np.real(p[1][cross]))
    assert 1.5e-8 < rel[0] < 3.45e-4                       # between the rules
    assert not ld.pair_usable(E, -1)[1][cross][0]


def test_the_momentum_mean_reads_sin_h_of_a_plane_wave_on_each_pitch():
    n, dx, dy = 48, 1e-6, 1.5e-6
    j = np.arange(n)
    for hx, hy in ((0.3, -0.2), (1.5, 2.5), (2.9, -3.0)):
        E = np.exp(1j * (hx * j[None, :] + hy * j[:, None]))
        kx, ky = ld.mean_wavevector(E, dx, dy, kind='momentum')
        assert abs(kx - np.sin(hx) / dx) < 1e-12 * abs(np.sin(hx) / dx)
        assert abs(ky - np.sin(hy) / dy) < 1e-12 * abs(np.sin(hy) / dy)


def test_the_momentum_mean_of_a_beam_pair_is_power_weighted():
    """Two Gaussian beams at +-h rad per pixel with amplitudes 1 and 1 + e:
    the momentum mean is (P1 sin h - P2 sin h) / (P1 + P2) / dx times the
    envelope's own factor exp(-dx^2 / (2 w^2)); no weight on the nulls.  The
    pair-weighted angle mean ('weighted') reads 4.2e-3 at e 1e-3 where this
    reads -4.8e-5 (h 0.48, w 150 um, dx 2 um)."""
    n, dx, w = 512, 2e-6, 150e-6
    X, Y = _grid(n, dx, dx)
    env = np.exp(-(X ** 2 + Y ** 2) / w ** 2)
    for h in (0.096, 0.48):
        for e in (0.0, 1e-3, 0.1):
            E = env * (np.exp(1j * h * X / dx)
                       + (1 + e) * np.exp(-1j * h * X / dx))
            p1, p2 = 1.0, (1 + e) ** 2
            want = ((p1 - p2) / (p1 + p2) * np.sin(h) / dx
                    * np.exp(-dx ** 2 / (2 * w ** 2)))
            kx, ky = ld.mean_wavevector(E, dx, dx, kind='momentum')
            assert abs(kx - want) <= 1e-6 * abs(want) + 1e-9, (h, e, kx, want)
            assert abs(ky) < 1e-9
    E = env * (np.exp(1j * 0.48 * X / dx) + 1.001 * np.exp(-1j * 0.48 * X / dx))
    kw = ld.mean_wavevector(E, dx, dx, kind='weighted')[0]
    assert abs(kw * dx) > 1e-2     # the angle mean over-reads it 80-fold


def test_the_momentum_mean_of_a_real_field_and_its_mask_and_nan():
    E = np.abs(np.random.default_rng(1).standard_normal((20, 30))) + 0.1
    E = E * ((-1.0) ** np.arange(30))[None, :]
    assert ld.mean_wavevector(E.astype(complex), 1e-6, 2e-6,
                              kind='momentum') == (0.0, 0.0)
    n, dx = 64, 1e-6
    X, Y = _grid(n, dx, dx)
    E = np.exp(-(X ** 2 + Y ** 2) / (10e-6) ** 2) * np.exp(1j * 0.7 * X / dx)
    E2 = E + 0.5 * np.exp(1j * 2.0 * X / dx) * (X > 20e-6)
    mask = X < 0.0
    # the mask keeps pairs whose two samples are in it: the second beam,
    # outside, changes nothing (zeroing it instead would not be the same:
    # a pair at the mask edge would keep half its power in the denominator)
    a = ld.mean_wavevector(E2, dx, dx, kind='momentum', mask=mask)
    b = ld.mean_wavevector(E, dx, dx, kind='momentum', mask=mask)
    assert a == b and a[0] > 0.0
    E3 = E.astype(complex)
    E3[5, 5] = np.nan
    with np.errstate(invalid='ignore'):
        assert np.isnan(ld.mean_wavevector(E3, dx, dx, kind='momentum')[0])


def _row(steps, amp=None):
    ph = np.concatenate([[0.0], np.cumsum(steps)])
    a = np.ones_like(ph) if amp is None else np.asarray(amp, float)
    return (a * np.exp(1j * ph))[None, :]


def test_the_local_half_plane_drops_a_jump_against_its_surroundings():
    """local_half_plane=True leaves out a pair whose product is more than a
    quarter turn from the sum of its neighbouring products: the jump of
    about pi across an amplitude null, between two dim samples, goes; a
    steep but smooth run of steps (2.0 to 2.8 rad, which a half-plane about
    0 would drop) stays."""
    E = _row([0.4, 0.45, 0.5, 0.5 + np.pi, 0.55, 0.6],
             amp=[1.0, 1.0, 0.8, 0.1, 0.1, 0.8, 1.0])
    assert ld.pair_usable(E, -1).tolist() == [[True] * 6]
    got = ld.pair_usable(E, -1, local_half_plane=True)[0].tolist()
    assert got == [True, True, True, False, True, True]
    E = _row([2.0, 2.2, 2.4, 2.6, 2.8])
    assert ld.pair_usable(E, -1, local_half_plane=True).all()
    # the same along y
    assert ld.pair_usable(E.T, -2, local_half_plane=True).all()


def test_the_local_half_plane_rules_at_edges_cancelling_neighbours_and_nan():
    """An edge pair compares with its one neighbour; a pair whose two
    neighbours cancel has no reference and is kept; a pair with no usable
    neighbour is kept; a non-finite pair stays usable."""
    E = _row([0.2, 0.2 + 2.0])        # edge pairs: each other's neighbour
    assert ld.pair_usable(E, -1, local_half_plane=True).tolist() == [
        [False, False]]
    E = _row([0.3, 1.0 + np.pi, 0.3 + np.pi])
    assert ld.pair_usable(E, -1, local_half_plane=True)[0, 1]
    E = _row([0.3, 0.4])
    E[0, 0] = 0.0                     # the first pair is exactly zero
    assert ld.pair_usable(E, -1, local_half_plane=True).tolist() == [
        [False, True]]
    E = _row([0.1, 0.2, 0.3, 0.4])
    E[0, 2] = np.nan
    with np.errstate(invalid='ignore'):
        got = ld.pair_usable(E, -1, local_half_plane=True)[0]
    assert got[1] and got[2]
