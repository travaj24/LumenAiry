"""Stage 2: the ONE complex-field resampler (lumenairy._math.field_resample).

Kernel contract: exact at every sample, exactly linear in the field,
de-chirps against a named reference and puts it back analytically, separate x
/ y pitch, mirror-symmetric on the centred support, and a recorded
residual-step guard ('error' / 'warn' / 'ignore') whose predicted kept power is
the interpolator's closed form.  The site regressions (each failing on the
stage-2 base) are in test_s2_resampler_sites.py.

Measured loss laws of every policy the library used, against an exact
reference: validation/probe_field_resampler/measure_resample_policies.py.
"""
import warnings

import numpy as np
import pytest

from lumenairy._math import field_resample as FR

LAM = 1.0e-6
K0 = 2.0 * np.pi / LAM


def _gauss(x, y, w, L=0.0, M=0.0, R=np.inf):
    iR = 0.0 if not np.isfinite(R) else 1.0 / R
    r2 = x * x + y * y
    return np.exp(-r2 / (w * w)) * np.exp(1j * K0 * (L * x + M * y
                                                      + 0.5 * iR * r2))


def _grid(n, dx, dy):
    x = (np.arange(n) - n / 2) * dx
    y = (np.arange(n) - n / 2) * dy
    return x, y


# ---------------------------------------------------------------------------
# kernel
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('order', [1, 3, 5])
def test_exactly_linear_in_the_field(order):
    rng = np.random.default_rng(1)
    F = rng.standard_normal((48, 48)) + 1j * rng.standard_normal((48, 48))
    G = rng.standard_normal((48, 48)) + 1j * rng.standard_normal((48, 48))
    rq = rng.uniform(-2, 50, 500)
    cq = rng.uniform(-2, 50, 500)

    def s(A):
        fs = FR.prepare_field_spline(A, dx=1.0, order=order,
                                     on_undersampled='ignore')
        return FR.sample_field_spline_index(fs, rq, cq)
    a = s(F + (0.3 - 2j) * G)
    b = s(F) + (0.3 - 2j) * s(G)
    assert np.max(np.abs(a - b)) <= 1e-12 * np.max(np.abs(a))


def test_dechirp_against_the_named_reference_on_a_non_square_pitch():
    """A tilted, curved Gaussian at 1.57 rad/px in x on dy = 1.6 dx, read at a
    shifted and magnified target set: with the reference the error is the
    spline's on a slow residual; without it the tilt costs three decades."""
    n, dx, dy = 128, 1.0e-6, 1.6e-6
    x, y = _grid(n, dx, dy)
    w = 0.15 * n * dx
    L = (np.pi / 2) / (K0 * dx)
    M = 0.4 / (K0 * dy)
    R = -4e-3
    E = _gauss(x[None, :], y[:, None], w, L, M, R)
    X, Y = np.meshgrid(x, y)
    xt, yt = 1.1 * X + 0.37 * dx, 0.9 * Y - 0.21 * dy
    exact = _gauss(xt, yt, w, L, M, R)
    ref = FR.quadratic_reference(c0=L, d0=M, c1=1 / R, d2=1 / R, k0=K0)
    kw = dict(dx=dx, dy=dy, x0=x[0], y0=y[0], on_undersampled='ignore')
    a = FR.resample_field_spline(E, xt, yt, reference=ref, **kw)
    b = FR.resample_field_spline(E, xt, yt, **kw)
    rl = lambda v: np.linalg.norm(v - exact) / np.linalg.norm(exact)  # noqa: E731
    assert rl(a) < 2e-5
    assert rl(b) > 1e-3
    pa = (np.abs(a) ** 2).sum() / (np.abs(exact) ** 2).sum()
    assert abs(pa - 1.0) < 1e-6


def test_reference_from_a_carrier_spec_matches_its_eikonal():
    from lumenairy.propagators.carrier_field import CarrierSpec
    spec = CarrierSpec(R=-5e-3, centre=(2e-6, -1e-6), tilt=(0.02, -0.01))
    ph = FR.reference_from_carrier(spec, LAM)
    xs = np.array([0.0, 1e-5, -3e-5])
    ys = np.array([2e-5, 0.0, 1e-5])
    assert np.allclose(ph(xs, ys), K0 * spec.eikonal_at(xs, ys), rtol=0,
                       atol=1e-9)


def test_centred_support_is_mirror_symmetric_on_an_even_grid():
    """An edge-reaching, mirror-symmetric field on the (arange(N) - N/2) d
    axis: with the unpaired sample left out, reads at +x and -x agree to
    rounding (the grid support breaks it by ~1e-3 here)."""
    n = 64
    x = np.arange(n) - n / 2.0
    X, Y = np.meshgrid(x, x)
    F = np.exp(-(X ** 2 + Y ** 2) / 30.0 ** 2) * np.exp(0.3j * (X ** 2) / 30)
    t = np.linspace(-29.5, 29.5, 97)
    T, S = np.meshgrid(t, 0.5 * t)
    c0 = n / 2.0
    out = {}
    for sup in ('centred', 'grid'):
        fs = FR.prepare_field_spline(F, dx=1.0, support=sup,
                                     on_undersampled='ignore')
        p = FR.sample_field_spline_index(fs, S + c0, T + c0)
        m = FR.sample_field_spline_index(fs, -S + c0, -T + c0)
        out[sup] = np.max(np.abs(p - m)) / np.max(np.abs(p))
    assert out['centred'] < 1e-13
    assert out['grid'] > 1e-6


def test_grid_sampler_equals_the_pointwise_sampler_bitwise():
    rng = np.random.default_rng(3)
    F = rng.standard_normal((40, 36)) + 1j * rng.standard_normal((40, 36))
    fs = FR.prepare_field_spline(F, dx=1.0, on_undersampled='ignore')
    rows = np.linspace(-1.5, 41.0, 53)
    cols = np.linspace(-2.0, 37.5, 47)
    R, C = np.meshgrid(rows, cols, indexing='ij')
    a = FR.sample_field_spline_grid(fs, rows, cols, band_elems=100)
    b = FR.sample_field_spline_index(fs, R, C)
    assert np.array_equal(a, b)


def test_tone_kept_power_closed_forms():
    phi = np.array([0.1, 0.5, 1.0, 2.0])
    # bilinear: mean over offsets of |(1-u) + u e^{i phi}|^2
    assert np.allclose(FR.tone_kept_power(phi, 1),
                       1.0 - (1.0 - np.cos(phi)) / 3.0, atol=1e-6)
    # measured on a tone through the kernel itself, half-pixel offset average
    n = 256
    for order, st in ((3, 1.4), (5, 1.4), (5, 2.0)):
        k = np.arange(n, dtype=np.float64)
        F = np.exp(1j * st * k)[None, :] * np.ones((8, 1))
        fs = FR.prepare_field_spline(F, dx=1.0, order=order,
                                     on_undersampled='ignore')
        u = (np.arange(64) + 0.5) / 64.0
        cc = (64 + np.arange(128)[:, None] + u[None, :]).ravel()
        z = FR.sample_field_spline_index(fs, np.full(cc.shape, 4.0), cc)
        meas = np.mean(np.abs(z) ** 2)
        assert abs(meas - FR.tone_kept_power(st, order)) < 2e-4, (order, st)


def test_step_report_reads_the_tone_on_each_axis():
    n = 96
    j, i = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    F = np.exp(-((i - 48) ** 2 + (j - 48) ** 2) / 20.0 ** 2) \
        * np.exp(1j * (1.3 * i + 0.2 * j))
    rep = FR.residual_step_report(F, 5)
    # the report's band arithmetic is single precision (statistics of the
    # steps, resolved to ~1e-7 rad), the sums double
    assert abs(rep['step_rms_x'] - 1.3) < 1e-6
    assert abs(rep['step_rms_y'] - 0.2) < 1e-6
    assert abs(rep['step_p999_x'] - 1.3) < 2e-3
    kx = float(FR.tone_kept_power(1.3, 5))
    ky = float(FR.tone_kept_power(0.2, 5))
    assert abs(rep['kept_power'] - kx * ky) < 1e-6
    # banding does not change it
    rep2 = FR.residual_step_report(F, 5, band_elems=500)
    assert all(abs(rep[k] - rep2[k]) < 1e-12 for k in rep if k != 'order')


def _judged(F, order=None, pol=None, seed=1, margin=12, **kw):
    """Prepare ``F`` and sample it once at random interior targets (the
    guard judges at the first sampling, for those targets); the report."""
    rng = np.random.default_rng(seed)
    ny, nx = F.shape
    fs = FR.prepare_field_spline(F, dx=1.0, order=order,
                                 on_undersampled=pol, **kw)
    FR.sample_field_spline_index(
        fs, rng.uniform(margin, ny - 1 - margin, 4000),
        rng.uniform(margin, nx - 1 - margin, 4000))
    return fs.report


def test_guard_dispositions():
    n = 64
    i = np.arange(n)[None, :] * np.ones((n, 1))
    F = np.exp(1j * 2.2 * i)                      # kept power 0.95 (quintic)
    with pytest.raises(ValueError, match='under-resolved'):
        _judged(F, pol='error')
    with pytest.warns(RuntimeWarning, match='under-resolved'):
        rep = _judged(F, pol='warn')
    assert rep['fired'] is True
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        rep = _judged(F, pol='silent')
        assert rep['disposition'] == 'ignore'
        assert rep['fired'] is True
        rep = _judged(np.exp(0.2j * i), pol='error')
        assert rep['fired'] is False
    with pytest.raises(ValueError, match='guard policy'):
        FR.prepare_field_spline(F, dx=1.0, on_undersampled='loud')


def test_jax_is_refused_not_copied():
    jnp = pytest.importorskip('jax.numpy')
    with pytest.raises(NotImplementedError, match='to_numpy'):
        FR.prepare_field_spline(jnp.ones((8, 8), dtype=jnp.complex64), dx=1.0)


def test_a_non_finite_residual_fires_the_guard():
    """A NaN is not a flat phase: the report says non-finite and the guard
    fires (it used to read as 'no power, nothing to score')."""
    F = np.ones((16, 16), dtype=np.complex128)
    F[5, 7] = np.nan
    rep = FR.residual_step_report(F)
    assert rep.get('non_finite') is True
    with pytest.raises(ValueError, match='non-finite'):
        FR.prepare_field_spline(F, dx=1.0, on_undersampled='error')


def test_linear_extension_reproduces_an_affine_field_up_to_and_past_the_edge():
    """``extend='linear'`` (odd reflection about the edge sample) continues an
    affine field exactly, so the spline reproduces it to rounding right up to
    the edge and half a sample past it; ``'edge'`` (constant continuation)
    leaves a kink the global prefilter carries inwards."""
    n = 24
    j, i = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float),
                       indexing='ij')
    F = (1.0 + 0.3 * i - 0.2 * j) + 1j * (0.1 * i + 0.05 * j)
    r = np.linspace(-0.5, n - 0.5, 61)
    R, C = np.meshgrid(r, r, indexing='ij')
    want = (1.0 + 0.3 * C - 0.2 * R) + 1j * (0.1 * C + 0.05 * R)
    lin = FR.sample_field_spline_index(
        FR.prepare_field_spline(F, dx=1.0, extend='linear',
                                on_undersampled='ignore'), R, C)
    edg = FR.sample_field_spline_index(
        FR.prepare_field_spline(F, dx=1.0, extend='edge',
                                on_undersampled='ignore'), R, C)
    assert np.max(np.abs(lin - want)) < 1e-12
    assert np.max(np.abs(edg - want)) > 1e-3


# ---------------------------------------------------------------------------
# round 2: the guard judges the predicted ERROR, refuses by default, and
# refuses non-finite input
# ---------------------------------------------------------------------------
def _grid_field(fn, n=128):
    k = np.arange(n, dtype=float)
    X, Y = np.meshgrid(k, k)
    return fn(X, Y), fn


def _measured_rel_l2(E, fn, order, n=128, seed=3):
    """Interpolation error against the exact field, at uniformly random
    targets away from the grid edge (offset-averaged)."""
    rng = np.random.default_rng(seed)
    fs = FR.prepare_field_spline(E, dx=1.0, order=order,
                                 on_undersampled='ignore', record=False)
    r = rng.uniform(12, n - 13, 20000)
    c = rng.uniform(12, n - 13, 20000)
    z = FR.sample_field_spline_index(fs, r, c)
    ex = fn(c, r)
    return np.linalg.norm(z - ex) / np.linalg.norm(ex)


def test_the_default_disposition_refuses():
    """A resample predicted to miss the field by more than the bar is a wrong
    answer: with no disposition given it refuses (the base only warned)."""
    assert FR.ON_UNDERSAMPLED == 'error'
    i = np.arange(64)[None, :] * np.ones((64, 1))
    with pytest.raises(ValueError, match='under-resolved'):
        _judged(np.exp(2.2j * i))


def test_a_non_finite_field_is_refused_whatever_the_disposition():
    """One NaN reaches every output sample of a global spline (100 % of a
    64 x 64 order-5 output); it is refused outright, like every other entry of
    the library -- not scored, not warned."""
    F = np.ones((64, 64), dtype=np.complex128)
    F[10, 20] = np.nan
    for pol in (None, 'warn', 'ignore'):
        with pytest.raises(ValueError, match='non-finite'):
            FR.prepare_field_spline(F, dx=1.0, on_undersampled=pol)


@pytest.mark.parametrize('name, fn', [
    ('amplitude-modulated grating',
     lambda x, y: (1.0 + 0.9 * np.cos(2.55 * x)) + 0j),
    ('slow tone plus a weak fast one',
     lambda x, y: np.exp(0.3j * x) + 0.3 * np.exp(2.6j * x)),
    ('real standing wave', lambda x, y: np.cos(1.96 * x) + 0j)])
def test_the_guard_sees_amplitude_modulation_and_beats(name, fn):
    """The base scored the phase step per pixel: an amplitude grating has
    none, a beat hides under a strong slow tone, so these went through
    unflagged with 0.06 - 0.10 relative L2 error.  The spectral prediction
    sees them: relative L2 and power deficit within 25 % of the measured
    ones at the same targets, and the deficit (1.6e-2 - 4.7e-2, the judged
    quantity) far above its bar, so they stay refused."""
    E, f = _grid_field(fn)
    rng = np.random.default_rng(3)
    r = rng.uniform(12, 115, 20000)
    c = rng.uniform(12, 115, 20000)
    fs = FR.prepare_field_spline(E, dx=1.0, on_undersampled='ignore')
    z = FR.sample_field_spline_index(fs, r, c)
    ex = f(c, r)
    rep = fs.report
    assert rep['fired'] is True, name
    meas = np.linalg.norm(z - ex) / np.linalg.norm(ex)
    meas_d = 1.0 - np.sum(np.abs(z) ** 2) / np.sum(np.abs(ex) ** 2)
    assert 0.8 < rep['rel_l2'] / meas < 1.25, (name, rep['rel_l2'], meas)
    assert 0.8 < rep['deficit'] / meas_d < 1.25, (name, rep['deficit'],
                                                   meas_d)
    assert rep['deficit'] > 20 * FR.DEFICIT_BAR
    with pytest.raises(ValueError, match='under-resolved'):
        _judged(E)


@pytest.mark.parametrize('order', [1, 3, 5])
@pytest.mark.parametrize('step', [0.5, 1.0, 1.5, 2.0])
def test_the_prediction_tracks_the_measured_error(order, step):
    """Tilted and curved Gaussians: predicted relative L2 within a factor of
    2 of the measured one, in both directions (the guard's acceptance),
    wherever the measurement is above 1e-5 (below, the prediction is an
    upper bound).  Measured predicted / measured, tilted and curved, steps
    0.5 / 1.0 / 1.5 / 2.0: order 1 1.02 / 1.01 / 1.01 / 1.01 and 1.23 /
    1.22 / 1.21 / 1.19; order 3 1.06 / 1.03 / 1.02 / 1.01 and 1.29 / 1.27
    / 1.23 / 1.09; order 5 (step 0.5 below 1e-5) 1.05 / 1.03 / 1.03 and
    1.50 / 1.22 / 0.91.  Chirped content is over-predicted by up to about
    1.5x (the kernel's documented limit)."""
    c = 64.0
    for fn in (
            lambda x, y: np.exp(-((x - c) ** 2 + (y - c) ** 2) / 25.0 ** 2)
            * np.exp(1j * step * x),
            lambda x, y: np.exp(-((x - c) ** 2 + (y - c) ** 2) / 25.0 ** 2)
            * np.exp(0.5j * step * ((x - c) ** 2 + (y - c) ** 2) / 25.0)):
        E, f = _grid_field(fn)
        pred = FR.prepare_field_spline(E, dx=1.0, order=order,
                                       on_undersampled='ignore'
                                       ).report['rel_l2']
        meas = _measured_rel_l2(E, f, order)
        if meas > 1e-5:
            assert 0.5 < pred / meas < 2.0, (order, step, pred, meas)
        else:
            assert pred < 1e-4, (order, step, pred, meas)


def test_the_order_zero_table_is_finite():
    """The base's order-0 kept-power table was NaN (``0 ** 0`` in the
    B-spline formula): every order-0 call fired with 'nan' and NumPy
    warnings.  A flat field now predicts no error; a tone the nearest-sample
    interpolant's own error."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert np.all(np.isfinite(FR.tone_kept_power(np.linspace(0, 3, 7),
                                                     0)))
        rep = _judged(np.ones((32, 32), complex), order=0, pol='error',
                      margin=4)
        assert rep['rel_l2'] == 0.0 and rep['fired'] is False
    E, f = _grid_field(lambda x, y: np.exp(0.5j * x) + 0j)
    pred = FR.prepare_field_spline(E, dx=1.0, order=0,
                                   on_undersampled='ignore').report['rel_l2']
    assert abs(pred - float(FR.tone_error(0.5, 0))) < 0.1 * pred
    assert abs(_measured_rel_l2(E, f, 0) - pred) < 0.1 * pred


@pytest.mark.parametrize('extend', ['zero', 'edge', 'linear'])
def test_an_oscillating_field_at_the_grid_edge_under_each_extension(extend):
    """A tone running into the grid edge: every sample reproduced (edges
    included), and the values just past the edge finite and bounded."""
    j, i = np.meshgrid(np.arange(20.0), np.arange(24.0), indexing='ij')
    F = np.exp(1j * (1.0 * i + 0.4 * j))
    fs = FR.prepare_field_spline(F, dx=1.0, extend=extend,
                                 on_undersampled='ignore')
    assert np.max(np.abs(FR.sample_field_spline_index(fs, j, i) - F)) < 1e-12
    out = FR.sample_field_spline_index(fs, np.full(6, 5.0),
                                       np.array([-1.0, -0.5, -0.25,
                                                 23.25, 23.5, 24.0]))
    assert np.all(np.isfinite(out)) and np.max(np.abs(out)) < 2.0


@pytest.mark.parametrize('extend', ['zero', 'edge', 'linear'])
@pytest.mark.parametrize('order', [1, 3, 5])
def test_arrays_smaller_than_the_pad(extend, order):
    rng = np.random.default_rng(order)
    F = rng.standard_normal((5, 7)) + 1j * rng.standard_normal((5, 7))
    fs = FR.prepare_field_spline(F, dx=1.0, order=order, extend=extend,
                                 on_undersampled='ignore')
    j, i = np.meshgrid(np.arange(5.0), np.arange(7.0), indexing='ij')
    assert np.max(np.abs(FR.sample_field_spline_index(fs, j, i) - F)) < 1e-12


def test_centred_support_on_odd_lengths_drops_nothing():
    """'centred' leaves out the unpaired sample of an EVEN axis only; on odd
    lengths every sample (and so the sampled power) is kept."""
    rng = np.random.default_rng(5)
    F = rng.standard_normal((33, 21)) + 1j * rng.standard_normal((33, 21))
    fs = FR.prepare_field_spline(F, dx=1.0, support='centred',
                                 on_undersampled='ignore')
    j, i = np.meshgrid(np.arange(33.0), np.arange(21.0), indexing='ij')
    z = FR.sample_field_spline_index(fs, j, i)
    assert np.max(np.abs(z - F)) < 1e-12
    assert abs(np.sum(np.abs(z) ** 2) / np.sum(np.abs(F) ** 2) - 1.0) < 1e-12


def test_the_report_carries_extension_reference_and_disposition():
    """What the guard records with its verdict (``note_guard`` detail:
    extend, reference kind, order, support; disposition with the verdict)."""
    n = 64
    x = (np.arange(n) - n / 2) * 1e-6
    E = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / (10e-6) ** 2) + 0j
    fs = FR.prepare_field_spline(E, dx=1e-6, extend='edge',
                                 reference=FR.quadratic_reference(c1=1.0),
                                 on_undersampled='warn')
    assert fs.report['extend'] == 'edge'
    assert fs.report['reference'] == 'quadratic'
    assert fs.report['disposition'] == 'warn'
    with FR.policy_scope('ignore'):
        fs = FR.prepare_field_spline(E, dx=1e-6)
    assert fs.report['disposition'] == 'ignore'
    assert fs.report['reference'] == 'none'
    fs = FR.prepare_field_spline(E, dx=1e-6)
    assert fs.report['disposition'] == 'error'


def test_tangent_facet_pull_back_against_the_exact_field():
    """The tangent-facet remap's resample on a uniform walk of 0.3 / -0.2
    pixel: the output is the input field displaced exactly (a tilted
    Gaussian), so the kernel's de-chirp / spline / remodulation is checked
    against a closed form, not against itself."""
    from lumenairy.elements._lens_real import _tangent_facet_remap_apply
    n, dx = 96, 1e-6
    k0 = 2 * np.pi / 1e-6
    x = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(x, x)
    L = 0.9 / (k0 * dx)                         # 0.9 rad per pixel
    w = 12 * dx

    def g(xx, yy):
        return np.exp(-(xx ** 2 + yy ** 2) / w ** 2) * np.exp(1j * k0 * L * xx)
    E = g(X, Y)
    wx = np.full(E.shape, 0.3 * dx)
    wy = np.full(E.shape, -0.2 * dx)
    px = np.full(E.shape, L)
    py = np.zeros(E.shape)
    out, _, _ = _tangent_facet_remap_apply(E, wx, wy, px, py, dx, dx, k0, 3,
                                           np, 0)
    exact = g(X - 0.3 * dx, Y + 0.2 * dx)
    rel = np.linalg.norm(out - exact) / np.linalg.norm(exact)
    assert rel < 1e-5, rel


@pytest.mark.parametrize('order', [1, 3, 5])
@pytest.mark.parametrize('dtype', [np.complex64])
def test_resample_field_returns_the_input_complex_dtype(dtype, order):
    """``resample_field`` returns the input's complex dtype, as it did before
    stage 2 (the routed spline leg samples in double and returned complex128
    for a complex64 input at the first stage-2 head).  complex64 only: a
    complex128 input came back complex128 at every head, so it is no
    regression check."""
    from lumenairy.propagators.mft import resample_field
    n = 32
    i = np.arange(n) - n / 2
    E = np.exp(-(i[None, :] ** 2 + i[:, None] ** 2) / 64.0).astype(dtype)
    out, _ = resample_field(E, 1.0e-6, 0.9e-6, order=order,
                            on_resample='ignore')
    assert out.dtype == dtype


# ---------------------------------------------------------------------------
# round 3: the guard judges the predicted POWER DEFICIT for the actual
# targets, with an edge term
# ---------------------------------------------------------------------------
def _guard_records(fn):
    from lumenairy import _fingerprint as FP
    import lumenairy as la
    with la.recording_numerics() as recs:
        out = fn()
    g = []
    for r in recs:
        g += [q for q in FP.all_guards(r)
              if q['guard'] == 'resample:residual_step']
    return out, g


def test_targets_on_the_nodes_predict_exactly_zero():
    """A delta resampled onto its own nodes: the interpolant returns the
    samples, so the prediction is exactly zero and nothing refuses.  The
    round-2 guard judged the field at prepare time, whatever the targets,
    and refused this (resample_field at its own pitch) at a predicted
    relative L2 of 0.114."""
    from lumenairy.propagators.mft import resample_field
    E = np.zeros((32, 32), dtype=complex)
    E[16, 16] = 1.0
    out, dxo = resample_field(E, 1e-6, 1e-6)
    assert np.max(np.abs(out - E)) < 1e-14
    fs = FR.prepare_field_spline(E, dx=1.0, order=3, on_undersampled='error')
    j, i = np.meshgrid(np.arange(32.0), np.arange(32.0), indexing='ij')
    FR.sample_field_spline_index(fs, j, i)
    assert fs.report['rel_l2'] == 0.0 and fs.report['deficit'] == 0.0
    assert fs.report['fired'] is False


@pytest.mark.parametrize('walk, measured_round2', [(0.01, 3.6e-5),
                                                   (0.05, 1.8e-4)])
def test_a_small_uniform_walk_is_predicted_for_its_offsets(walk,
                                                           measured_round2):
    """Targets all a fixed 0.01 / 0.05 sample off the nodes: the prediction
    weighs the order's response at THAT offset, not averaged over all
    offsets.  Round 2 predicted 8.75e-4 for both (and refused); now the
    prediction is within a factor 2 of the measured error."""
    n = 128
    k = np.arange(n, dtype=float)
    X, Y = np.meshgrid(k, k)

    def f(x, y):
        return (np.exp(-((x - 64) ** 2 + (y - 64) ** 2) / 30.0 ** 2)
                * np.exp(1j * 1.0 * x))
    fs = FR.prepare_field_spline(f(X, Y), dx=1.0, on_undersampled='error')
    z = FR.sample_field_spline_index(fs, Y + walk, X + walk)
    ex = f(X + walk, Y + walk)
    meas = np.linalg.norm(z - ex) / np.linalg.norm(ex)
    pred = fs.report['rel_l2']
    assert 0.5 < pred / meas < 2.0, (pred, meas)
    assert fs.report['fired'] is False


def test_a_field_filling_its_grid_is_scored_at_the_edge():
    """A smooth plane wave filling a 128 grid: neither spectrum estimate sees
    the step the zero extension makes at the grid edge, where the quintic
    rings (1.12 of the edge value half a sample in); the edge term counts it
    for the targets that land there.  Predicted within a factor 2 of the
    measured error over the grid; the round-2 prediction was 4e-5 against a
    measured 1.7e-2.  The ringing overshoots: the change is a GAIN (signed
    negative), and the edge carries it."""
    n = 128
    k = np.arange(n, dtype=float)
    X, Y = np.meshgrid(k, k)
    rng = np.random.default_rng(0)
    r = rng.uniform(0, n - 1, 40000)
    c = rng.uniform(0, n - 1, 40000)
    for step in (0.3, 1.0):
        fs = FR.prepare_field_spline(np.exp(1j * step * X), dx=1.0,
                                     on_undersampled='ignore')
        z = FR.sample_field_spline_index(fs, r, c)
        ex = np.exp(1j * step * c)
        meas = np.linalg.norm(z - ex) / np.linalg.norm(ex)
        pred = fs.report['rel_l2']
        assert 0.5 < pred / meas < 2.0, (step, pred, meas)
        rep = fs.report
        assert rep['deficit'] < 0.0, (step, rep['deficit'])
        assert abs(rep['deficit_edge']) > 0.5 * abs(rep['deficit']), (
            step, rep['deficit_edge'], rep['deficit'])
        assert rep['fired'] is True


def test_the_message_names_the_cause_and_the_public_keyword():
    """Aliased samples (a hard disc), an interpolator loss (a fast tone well
    inside the grid) and a grid edge each get their own reading and cures;
    the public keyword is on_resample."""
    n = 96
    k = np.arange(n, dtype=float)
    X, Y = np.meshgrid(k, k)
    disc = (((X - 48) ** 2 + (Y - 48) ** 2) <= 20.0 ** 2) + 0j
    tone = (np.exp(-((X - 48) ** 2 + (Y - 48) ** 2) / 15.0 ** 2)
            * np.exp(2.2j * X))
    for F, want in ((disc, 'SAMPLES'), (tone, 'INTERPOLATOR')):
        with pytest.raises(ValueError) as ex:
            _judged(F, pol='error')
        msg = str(ex.value)
        assert want in msg and "on_resample=" in msg, msg
        assert 'on_undersampled' not in msg


def _past_the_edge(n, reach, m=200):
    """A rectilinear set of targets running ``reach`` samples past both ends
    of an ``n`` grid, off the nodes."""
    t = np.linspace(-reach + 0.013, n - 1 + reach - 0.017, m)
    return np.meshgrid(t, t, indexing='ij')


@pytest.mark.parametrize('order', [1, 3, 5])
def test_targets_outside_a_bright_edge_are_charged(order):
    """A field bright at its grid edge, read up to 2.5 samples past it: the
    targets outside read (nearly) 0 under the zero extension, and are charged
    against the nearest edge sample.  Predicted within a factor 2 of the
    measured deficit against the continued field, refused, and the message
    says how many targets lie outside and how bright the edge is there.  Up
    to round 3 the guard counted only targets inside the last sample."""
    n = 64
    k = np.arange(n, dtype=float)
    X, Y = np.meshgrid(k, k)
    w = 40.0
    F = np.exp(-((X - 31.5) ** 2 + (Y - 31.5) ** 2) / w ** 2) + 0j
    r, c = _past_the_edge(n, 2.5)
    fs = FR.prepare_field_spline(F, dx=1.0, order=order,
                                 on_undersampled='ignore')
    z = FR.sample_field_spline_index(fs, r, c)
    ex = np.exp(-((c - 31.5) ** 2 + (r - 31.5) ** 2) / w ** 2)
    meas = 1.0 - float(np.sum(np.abs(z) ** 2) / np.sum(ex ** 2))
    rep = fs.report
    assert rep['n_outside'] == int(np.sum((r < 0) | (r > n - 1) | (c < 0)
                                          | (c > n - 1)))
    assert meas > 1e-2                              # the fixture loses power
    assert 0.5 < rep['deficit'] / meas < 2.0, (rep['deficit'], meas)
    assert rep['deficit_outside'] > 0.5 * rep['deficit']
    assert rep['fired'] is True
    fs2 = FR.prepare_field_spline(F, dx=1.0, order=order,
                                  on_undersampled='error')
    with pytest.raises(ValueError) as exc:
        FR.sample_field_spline_index(fs2, r, c)
    msg = str(exc.value)
    assert f"{rep['n_outside']} targets lie outside the sampled field" in msg
    assert 'larger window' in msg and 'on_resample=' in msg


def test_a_dark_edge_costs_nothing_outside():
    """The same targets on a field dark at its grid edge (1e-30 of peak):
    nothing is charged for the targets outside, and the call passes."""
    n = 64
    k = np.arange(n, dtype=float)
    X, Y = np.meshgrid(k, k)
    F = np.exp(-((X - 31.5) ** 2 + (Y - 31.5) ** 2) / 4.0 ** 2) + 0j
    r, c = _past_the_edge(n, 2.5)
    fs = FR.prepare_field_spline(F, dx=1.0, on_undersampled='error')
    FR.sample_field_spline_index(fs, r, c)
    rep = fs.report
    assert rep['n_outside'] > 0
    assert rep['deficit_outside'] < 1e-20
    assert rep['fired'] is False


def test_keep_drops_the_discarded_targets_from_the_judgement():
    """A caller's own stop as the kernel's ``keep``: the targets it discards
    come back as exact zeros, are not judged (the result does not depend on
    them), and the kept ones are bit for bit the unmasked read."""
    n = 64
    k = np.arange(n, dtype=float)
    X, Y = np.meshgrid(k, k)
    F = np.exp(-((X - 31.5) ** 2 + (Y - 31.5) ** 2) / 40.0 ** 2) + 0j
    r, c = _past_the_edge(n, 2.5)
    keep = (r - 31.5) ** 2 + (c - 31.5) ** 2 <= 25.0 ** 2
    fs = FR.prepare_field_spline(F, dx=1.0, on_undersampled='error')
    z = FR.sample_field_spline_index(fs, r, c, keep=keep)
    assert fs.report['fired'] is False
    assert fs.report['n_targets'] == int(keep.sum())
    assert fs.report['n_outside'] == 0
    assert np.all(z[~keep] == 0)
    ref = FR.sample_field_spline_index(
        FR.prepare_field_spline(F, dx=1.0, on_undersampled='ignore'), r, c)
    assert np.array_equal(z[keep], ref[keep])


@pytest.mark.parametrize('extend', ['linear', 'edge'])
def test_a_continued_extension_reads_half_a_sample_out_and_zero_beyond(
        extend):
    """A continued extension is read up to half a sample past the last
    sample (that sample's own cell) and is exactly 0 beyond; the reads
    beyond are charged as reads outside the sampled field.  On a linear
    ramp the 'linear' extension continues the ramp exactly; 'edge' reads
    between the edge value and the ramp."""
    n = 32
    k = np.arange(n, dtype=float)
    X, Y = np.meshgrid(k, k)
    F = (1.0 + 0.01 * X) + 0j
    fs = FR.prepare_field_spline(F, dx=1.0, extend=extend,
                                 on_undersampled='ignore')
    rows = np.full(4, 15.0)
    cols = np.array([n - 1 + 0.3, n - 1 + 0.49, n - 1 + 0.51, n - 1 + 2.0])
    z = FR.sample_field_spline_index(fs, rows, cols)
    if extend == 'linear':
        assert np.max(np.abs(z[:2] - (1.0 + 0.01 * cols[:2]))) < 1e-12, z[:2]
    else:
        # the constant pad's spline: between the edge value and the ramp
        edge = 1.0 + 0.01 * (n - 1)
        assert np.all((z[:2].real >= edge - 1e-12)
                      & (z[:2].real <= 1.0 + 0.01 * cols[:2])), z[:2]
    assert np.all(z[2:] == 0)
    assert fs.report['n_outside'] == 2
    assert fs.report['deficit_outside'] > 0.0


def test_the_continued_extension_has_an_edge_term():
    """'linear' reproduces a line past the edge, so its error is led by the
    edge's second difference; the guard charges it through the
    interpolant's tabulated response.  A plane wave at 1.0 rad per sample
    filling a 96 grid, targets over the whole grid: measured power deficit
    1.3e-3, predicted within a factor 2, refused.  Up to round 3 the
    continued extensions had no edge term and predicted 1.2e-4 (passed)."""
    n = 96
    k = np.arange(n, dtype=float)
    X, Y = np.meshgrid(k, k)
    F = np.exp(1j * 1.0 * (X + 0.6 * Y))
    rng = np.random.default_rng(11)
    r = rng.uniform(0.0, n - 1.0, 60000)
    c = rng.uniform(0.0, n - 1.0, 60000)
    fs = FR.prepare_field_spline(F, dx=1.0, extend='linear',
                                 on_undersampled='ignore')
    z = FR.sample_field_spline_index(fs, r, c)
    ex = np.exp(1j * 1.0 * (c + 0.6 * r))
    meas = 1.0 - float(np.sum(np.abs(z) ** 2) / np.sum(np.abs(ex) ** 2))
    pred = fs.report['deficit']
    assert meas > FR.DEFICIT_BAR
    assert 0.5 < pred / meas < 2.0, (pred, meas)
    assert fs.report['fired'] is True


@pytest.mark.parametrize('extend', ['zero', 'linear'])
def test_the_threaded_pointwise_read_is_bitwise_the_single_one(extend,
                                                               monkeypatch):
    """A large pointwise read is split into contiguous target chunks in the
    library's row-thread pool; every target is independent, so the result
    must be bit-identical to the single-threaded read (chunks of uneven
    length, targets past the edge included)."""
    import lumenairy.propagators.carrier as car
    n = 64
    k = np.arange(n, dtype=float)
    X, Y = np.meshgrid(k, k)
    F = (np.exp(-((X - 31.5) ** 2 + (Y - 31.5) ** 2) / 20.0 ** 2)
         * np.exp(0.7j * X))
    rng = np.random.default_rng(2)
    r = rng.uniform(-2.0, n + 1.0, 100003)
    c = rng.uniform(-2.0, n + 1.0, 100003)

    def read(threads):
        monkeypatch.setattr(car, 'ROW_THREADS', threads)
        fs = FR.prepare_field_spline(F, dx=1.0, extend=extend,
                                     on_undersampled='ignore')
        return FR.sample_field_spline_index(fs, r, c)
    monkeypatch.setattr(FR, 'SAMPLE_THREADS_MIN_TARGETS', 1000)
    one = read(1)
    for nt in (2, 3, 8):
        assert np.array_equal(read(nt), one), nt


def test_the_guard_statistics_do_not_depend_on_the_thread_count(monkeypatch):
    """The guard's statistics -- the power passes, the cell spectra, the
    phase-step tiles, the strided weighting subset of a large read -- run on
    the row threads and are combined in a fixed order: the prepared state
    and every verdict are bitwise the single-threaded ones.  A non-square
    box bright at one edge (the tiles reflect past it), thresholds lowered
    so every threaded and subset path runs."""
    import lumenairy.propagators.carrier as car
    ny, nx = 330, 270
    X, Y = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float))
    F = (np.exp(-((X - 60.0) ** 2 + (Y - 170.0) ** 2) / 70.0 ** 2)
         * np.exp(1j * (0.9 * X + 0.002 * (Y - 170.0) ** 2)))
    rng = np.random.default_rng(8)
    r = rng.uniform(-1.0, ny, 60001)
    c = rng.uniform(-1.0, nx, 60001)
    monkeypatch.setattr(FR, '_LOCAL_THREADS_MIN_ELEMS', 1000)
    monkeypatch.setattr(FR, '_TILE_MIN_ELEMS', 1000)
    monkeypatch.setattr(FR, 'TILE', 64)
    monkeypatch.setattr(FR, 'WEIGHT_SUBSET', 5000)

    def run(threads):
        monkeypatch.setattr(car, 'ROW_THREADS', threads)
        fs = FR.prepare_field_spline(F, dx=1.0, on_undersampled='ignore')
        st = fs.state
        arrays = [st['pw']] + [st['fft'][k] for k in sorted(st['fft'])]
        FR.sample_field_spline_index(fs, r, c)
        point = dict(fs.report)
        FR.sample_field_spline_grid(fs, np.arange(ny) * 0.93 + 0.4,
                                    np.arange(nx) * 1.07 - 0.3)
        return dict(fs.base), arrays, point, dict(fs.report)
    base, arrays, point, grid = run(1)
    assert base['cells'] > 1 and base['tiled']
    for nt in (2, 3, 8):
        b, a, p, g = run(nt)
        assert b == base and p == point and g == grid, nt
        assert all(np.array_equal(u, v) for u, v in zip(a, arrays)), nt


def _spot_and_wing(x, y):
    """A focused spot tilted at 1.8 rad per pixel (lossy at order 5) and,
    far from it, the faint wing of a smooth beam."""
    spot = (np.exp(-((x - 207.0) ** 2 + (y - 207.0) ** 2) / (2 * 1.5 ** 2))
            * np.exp(1.8j * x))
    wing = 0.01 * np.exp(-((x - 60.0) ** 2 + (y - 60.0) ** 2) / 30.0 ** 2)
    return spot + wing


@pytest.mark.parametrize('kind', ['point', 'grid'])
def test_a_subset_that_misses_the_power_weights_every_target(monkeypatch,
                                                              kind):
    """A large read weights the cells on a strided subset of its targets
    only when the subset represents where the read's power is.  Here the
    power sits in a focused spot on fewer targets than the stride, next to
    many targets on a faint smooth wing: the subset sees the wing and not
    the spot, so weighting on it would judge the read by the wing and pass
    a resample that loses power at the spot.  The verdict must be the one
    the all-target weighting gives (refused), and the prediction within 10
    % of it: either the jittered subset lands on the spot and represents
    it, or it does not and every target weighs."""
    n = 256
    X, Y = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))
    F = _spot_and_wing(X, Y)
    rng = np.random.default_rng(11)
    if kind == 'point':
        m = 60000
        r = rng.uniform(25.0, 95.0, m)
        c = rng.uniform(25.0, 95.0, m)
        # ten targets on the spot, at indices the stride (31) steps over
        r[1:11] = 207.0 + rng.uniform(-1.0, 1.0, 10)
        c[1:11] = 207.0 + rng.uniform(-1.0, 1.0, 10)
    else:
        ax = np.arange(n) + 0.37

    def judged(subset):
        monkeypatch.setattr(FR, 'WEIGHT_SUBSET', subset)
        fs = FR.prepare_field_spline(F, dx=1.0, on_undersampled='ignore')
        if kind == 'point':
            assert FR._weight_stride(m) in (1, 31)
            FR.sample_field_spline_index(fs, r, c)
        else:
            FR.sample_field_spline_grid(fs, ax, ax)
        return fs.report
    every = judged(1 << 40)               # no subset: every target weighs
    sub = judged(2000)                    # stride 31 (point) / 7 (grid)
    assert every['fired'] is True, every['deficit']
    assert sub['fired'] is every['fired'], (sub['deficit'],
                                            every['deficit'])
    assert abs(sub['deficit'] / every['deficit'] - 1.0) < 0.1, (
        sub['deficit'], every['deficit'])


def _beams_128(x, y):
    """A smooth beam and a beam tilted at 1.45 rad per pixel, side by side
    on a 128 grid."""
    return (np.exp(-((x - 35) ** 2 + (y - 64) ** 2) / 14.0 ** 2)
            + np.exp(-((x - 95) ** 2 + (y - 64) ** 2) / 10.0 ** 2)
            * np.exp(1j * 1.45 * x))


def _beams_512(x, y):
    """A smooth beam and a weaker beam tilted at 1.4 rad per pixel on a 512
    grid."""
    return (np.exp(-((x - 140.0) ** 2 + (y - 256.0) ** 2) / 50.0 ** 2)
            + 0.6 * np.exp(-((x - 380.0) ** 2 + (y - 256.0) ** 2) / 40.0 ** 2)
            * np.exp(1j * 1.4 * x))


def _read_and_measure(fn, n, rows, cols):
    X, Y = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))
    fs = FR.prepare_field_spline(fn(X, Y), dx=1.0, on_undersampled='ignore')
    z = FR.sample_field_spline_index(fs, rows, cols)
    t = fn(cols, rows)
    return fs.report, 1.0 - np.sum(np.abs(z) ** 2) / np.sum(np.abs(t) ** 2)


@pytest.mark.parametrize('layout', ['128', '512'])
def test_the_weighting_subset_does_not_lock_onto_the_target_order(
        monkeypatch, layout):
    """A large read whose targets come in the order [smooth, tilted,
    tilted, tilted, tilted], repeating -- the period of the weighting
    subset's stride.  A fixed stride took only the smooth beam's targets
    and passed a read that loses power at the tilted one; the stratified,
    jittered subset represents both, so the verdict and the prediction are
    those of the all-target weighting, and the prediction is within 2x of
    the measured change."""
    rng = np.random.default_rng(13)
    m = 20000
    if layout == '128':
        fn, n = _beams_128, 128
        ra, ca = rng.uniform(44, 84, m), rng.uniform(15, 55, m)
        rb, cb = rng.uniform(44, 84, 4 * m), rng.uniform(80, 110, 4 * m)
    else:
        fn, n = _beams_512, 512
        ra, ca = rng.uniform(150, 360, m), rng.uniform(60, 220, m)
        rb, cb = rng.uniform(150, 360, 4 * m), rng.uniform(300, 460, 4 * m)
    rows = np.empty(5 * m)
    cols = np.empty(5 * m)
    rows[0::5], cols[0::5] = ra, ca
    for q in range(4):
        rows[q + 1::5] = rb[q * m:(q + 1) * m]
        cols[q + 1::5] = cb[q * m:(q + 1) * m]
    monkeypatch.setattr(FR, 'WEIGHT_SUBSET', 1 << 40)
    every, meas = _read_and_measure(fn, n, rows, cols)
    monkeypatch.setattr(FR, 'WEIGHT_SUBSET', m)
    assert FR._weight_stride(5 * m) == 5
    sub, _ = _read_and_measure(fn, n, rows, cols)
    assert every['fired'] is True, (every['deficit'], meas)
    assert 0.5 < every['deficit'] / meas < 2.0, (every['deficit'], meas)
    assert sub['fired'] is every['fired'], (sub['deficit'], every['deficit'])
    assert abs(sub['deficit'] / every['deficit'] - 1.0) < 0.1, (
        sub['deficit'], every['deficit'])


def test_the_weighting_rows_do_not_lock_onto_a_grating(monkeypatch):
    """A grid read of a field whose tilted part is a grating along y with
    the period of the subset's per-axis stride (absent on every 5th row),
    in cells of its own beside a smooth beam: rows taken at a fixed stride
    saw only the smooth beam's cells.  The jittered rows represent the
    grating; the verdict and the prediction are those of the all-target
    weighting."""
    n = 256
    X, Y = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))
    g = (np.mod(Y, 5) != 0).astype(float)
    F = (np.exp(-((X - 60.0) ** 2 + (Y - 128.0) ** 2) / 30.0 ** 2)
         + 0.8 * g * np.exp(-((X - 190.0) ** 2 + (Y - 128.0) ** 2)
                            / 30.0 ** 2) * np.exp(1.6j * X))
    rows = np.arange(n, dtype=float)              # on the nodes in y
    cols = np.arange(n, dtype=float) + 0.37

    def judged(subset):
        monkeypatch.setattr(FR, 'WEIGHT_SUBSET', subset)
        fs = FR.prepare_field_spline(F, dx=1.0, on_undersampled='ignore')
        FR.sample_field_spline_grid(fs, rows, cols)
        return fs.report
    every = judged(1 << 40)
    sub = judged(2900)
    assert FR._weight_stride(n * n, axes=2) == 5
    assert every['fired'] is True, every['deficit']
    assert sub['fired'] is every['fired'], (sub['deficit'], every['deficit'])
    assert abs(sub['deficit'] / every['deficit'] - 1.0) < 0.1, (
        sub['deficit'], every['deficit'])


@pytest.mark.parametrize('case', ['512 nodes + half', '128 x1 a1',
                                  '128 x1 a2', '128 x2 a1'])
def test_offsets_are_scored_where_the_targets_are(case):
    """A read whose sub-pixel offsets differ between regions -- what a
    distorting remap does: a smooth region read ON the nodes and a tilted
    one read half a sample off them.  Scored with the read's pooled
    offsets, the tilted region was charged at the smooth region's mostly
    zero offsets (predicted 1.6e-4 against a measured 4.5e-4).  Each cell
    is now scored at the offsets of its own targets: within 2x."""
    if case.startswith('512'):
        fn, n = _beams_512, 512
        r1, c1 = np.meshgrid(np.arange(150, 360.0), np.arange(60, 220.0),
                             indexing='ij')
        r2, c2 = np.meshgrid(np.arange(180, 330.0) + 0.5,
                             np.arange(320, 440.0) + 0.5, indexing='ij')
        rows = np.concatenate([r1.ravel(), r2.ravel()])
        cols = np.concatenate([c1.ravel(), c2.ravel()])
    else:
        rep, a = int(case[5]), float(case[-1])
        n = 128

        def fn(x, y, a=a):
            return (np.exp(-((x - 35) ** 2 + (y - 64) ** 2) / 14.0 ** 2)
                    + a * np.exp(-((x - 95) ** 2 + (y - 64) ** 2) / 10.0 ** 2)
                    * np.exp(1j * 1.45 * x))
        jj, ii = np.meshgrid(np.arange(48, 80), np.arange(85, 106),
                             indexing='ij')
        jn, i_n = np.meshgrid(np.arange(10, 118), np.arange(5, 60),
                              indexing='ij')
        rows = np.concatenate([(jj + 0.5).ravel(),
                               np.repeat(jn.ravel(), rep).astype(float)])
        cols = np.concatenate([(ii + 0.5).ravel(),
                               np.repeat(i_n.ravel(), rep).astype(float)])
    rep_, meas = _read_and_measure(fn, n, rows, cols)
    assert 0.5 < rep_['deficit'] / meas < 2.0, (rep_['deficit'], meas)


def test_a_read_inside_a_row_thread_worker_runs_single(monkeypatch):
    """A read made from inside a worker of the library's row-thread pool
    (``_rows_map``) takes the single call and opens no second pool; its bits
    are those of the single-threaded read.  The pool is
    ``lumenairy._row_pool`` (``carrier._rows_map`` is the same function);
    its count is still ``carrier.ROW_THREADS``."""
    import lumenairy._row_pool as rp
    import lumenairy.propagators.carrier as car
    assert car._rows_map is rp._rows_map
    n = 48
    k = np.arange(n, dtype=float)
    X, Y = np.meshgrid(k, k)
    F = np.exp(-((X - 23.5) ** 2 + (Y - 23.5) ** 2) / 15.0 ** 2) + 0j
    rng = np.random.default_rng(5)
    r = rng.uniform(0.0, n - 1.0, 50001)
    c = rng.uniform(0.0, n - 1.0, 50001)
    monkeypatch.setattr(FR, 'SAMPLE_THREADS_MIN_TARGETS', 1000)
    monkeypatch.setattr(car, 'ROW_THREADS', 1)
    fs = FR.prepare_field_spline(F, dx=1.0, on_undersampled='ignore')
    one = FR.sample_field_spline_index(fs, r, c)
    monkeypatch.setattr(car, 'ROW_THREADS', 4)
    calls = []
    orig = rp._rows_map

    def spy(fn, starts, max_threads=None):
        calls.append(len(list(starts)))
        return orig(fn, starts, max_threads)
    monkeypatch.setattr(rp, '_rows_map', spy)
    got = {}

    def worker(i):
        got[i] = FR.sample_field_spline_index(fs, r, c)
    orig(worker, [0, 1])          # two workers of the row-thread pool
    assert calls == [], calls     # neither read opened a pool of its own
    assert np.array_equal(got[0], one) and np.array_equal(got[1], one)
    # the control: from the main thread the same read does use the pool
    assert np.array_equal(FR.sample_field_spline_index(fs, r, c), one)
    assert calls, 'the spy did not see the threaded read'


def _two_beams(x, y):
    smooth = np.exp(-((x - 150.0) ** 2 + (y - 256.0) ** 2) / 60.0 ** 2)
    weak = (0.2 * np.exp(-((x - 400.0) ** 2 + (y - 256.0) ** 2) / 30.0 ** 2)
            * np.exp(1j * 1.5 * x))
    return smooth + weak


def test_the_guard_weighs_the_cells_its_targets_land_in():
    """A smooth beam beside a weak beam tilted at 1.5 rad/px.  The loss is
    confined to the weak beam, so a read whose targets lie only there (or a
    whole-field read whose ``keep`` is that half) loses 3.4e-3 of its
    power, while a whole-field read loses 3.4e-5.  Each read is predicted
    from the cells its own targets land in: within a factor 2 of its
    measured deficit, and the weak-beam reads refuse.  Until the local
    estimator every read was predicted 3.4e-5 (the whole box) and the
    weak-beam read was returned."""
    n = 512
    j, i = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float),
                       indexing='ij')
    F = _two_beams(i, j)
    rr, cc = np.meshgrid(np.arange(8, n - 8) + 0.37,
                         np.arange(8, n - 8) + 0.37, indexing='ij')
    r2, c2 = np.meshgrid(np.arange(196, 316) + 0.37,
                         np.arange(340, 460) + 0.37, indexing='ij')
    for rows, cols, keep in ((rr, cc, None), (r2, c2, None),
                             (rr, cc, cc > 300)):
        fs = FR.prepare_field_spline(F, dx=1.0, on_undersampled='ignore')
        S = FR.sample_field_spline_index(fs, rows, cols, keep=keep)
        T = _two_beams(cols, rows)
        if keep is not None:
            S, T = S[keep], T[keep]
        meas = 1.0 - float(np.sum(np.abs(S) ** 2) / np.sum(np.abs(T) ** 2))
        pred = fs.report['deficit']
        assert 0.5 < pred / meas < 2.0, (keep is None, pred, meas)
        assert fs.report['fired'] is (meas > FR.DEFICIT_BAR)
    fs = FR.prepare_field_spline(F, dx=1.0, on_undersampled='error')
    with pytest.raises(ValueError, match='under-resolved'):
        FR.sample_field_spline_index(fs, r2, c2)


def test_every_read_of_a_spline_is_judged():
    """Every sampling of a prepared spline is judged on its own targets:
    a first read on two nodes passes (exactly zero), a second read of the
    same spline over the weak tilted beam refuses.  Until now only the
    first sampling was judged, and the second came back."""
    n = 512
    j, i = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float),
                       indexing='ij')
    fs = FR.prepare_field_spline(_two_beams(i, j), dx=1.0,
                                 on_undersampled='error')
    FR.sample_field_spline_index(fs, np.array([256.0, 256.0]),
                                 np.array([150.0, 151.0]))
    assert fs.report['deficit'] == 0.0 and fs.report['fired'] is False
    r2, c2 = np.meshgrid(np.arange(196, 316) + 0.37,
                         np.arange(340, 460) + 0.37, indexing='ij')
    with pytest.raises(ValueError, match='under-resolved'):
        FR.sample_field_spline_index(fs, r2, c2)


def test_reads_that_split_one_logical_read_are_judged_together():
    """A site that splits one logical read into chunks (the row bands of a
    remap, the chunks of an integral) judges the union: inside
    ``one_logical_read`` the chunk over the weak tilted beam, which refuses
    on its own, is judged with the chunk over the bright smooth beam, and
    the union -- where the loss is a small share of the power -- passes,
    in either order.  The verdict is taken once, at the end, and recorded
    as one read.  An exception inside the block judges nothing and leaves
    no group behind."""
    n = 512
    j, i = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float),
                       indexing='ij')
    F = _two_beams(i, j)
    ra, ca = np.meshgrid(np.arange(196, 316) + 0.37,
                         np.arange(340, 460) + 0.37, indexing='ij')
    rb, cb = np.meshgrid(np.arange(156, 356) + 0.37,
                         np.arange(50, 250) + 0.37, indexing='ij')
    for order in ((ra, ca, rb, cb), (rb, cb, ra, ca)):
        fs = FR.prepare_field_spline(F, dx=1.0, on_undersampled='error')
        with FR.one_logical_read():
            FR.sample_field_spline_index(fs, order[0], order[1])
            FR.sample_field_spline_index(fs, order[2], order[3])
        rep = fs.report
        assert rep['fired'] is False, rep['deficit']
        assert rep['n_targets'] == ra.size + rb.size
    with pytest.raises(ValueError, match='under-resolved'):
        FR.sample_field_spline_index(fs, ra, ca)       # on its own: refused
    with pytest.raises(RuntimeError):
        with FR.one_logical_read():
            FR.sample_field_spline_index(fs, ra, ca)
            raise RuntimeError('inside the block')
    assert FR._READ_GROUPS.get() is None
    with pytest.raises(ValueError, match='under-resolved'):
        FR.sample_field_spline_index(fs, ra, ca)


@pytest.mark.parametrize('extend', ['zero', 'edge', 'linear'])
@pytest.mark.parametrize('w', [45.0, 32.0])
def test_targets_outside_follow_the_edge_decay(extend, w):
    """A Gaussian decaying through its grid edge (0.13 / 0.02 of its peak
    there), read on a grid 16 samples larger on each side: the light
    outside is charged along the edge's own decay, so the prediction is at
    or above the measured deficit and within a factor 2 of it.  Charged at
    the edge level it was 2.6-5x high (refusing resolved reads)."""
    n = 128
    j, i = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float),
                       indexing='ij')

    def f(x, y):
        return np.exp(-((x - 63.5) ** 2 + (y - 63.5) ** 2) / w ** 2) + 0j
    t = np.arange(-16, n + 16) + 0.37
    R, C = np.meshgrid(t, t, indexing='ij')
    fs = FR.prepare_field_spline(f(i, j), dx=1.0, extend=extend,
                                 on_undersampled='ignore')
    S = FR.sample_field_spline_index(fs, R, C)
    T = f(C, R)
    meas = 1.0 - float(np.sum(np.abs(S) ** 2) / np.sum(np.abs(T) ** 2))
    pred = fs.report['deficit']
    assert 1.0 <= pred / meas < 2.0, (pred, meas)
    assert fs.report['deficit_outside_unknown'] == 0.0


def test_a_power_gain_is_signed_and_named():
    """The quintic's ringing over a flat field's last samples (zero
    extension) RETURNS more power than the field carries there (measured
    -4.5e-2): the record carries the signed change and the message says
    GAIN; the disposition is on its magnitude."""
    n = 128
    rng = np.random.default_rng(5)
    band = np.concatenate([rng.uniform(0, 3, 4000),
                           rng.uniform(n - 4, n - 1, 4000)])
    other = rng.uniform(5, n - 6, 8000)
    fs = FR.prepare_field_spline(np.ones((n, n), complex), dx=1.0,
                                 on_undersampled='ignore')
    S = FR.sample_field_spline_index(fs, other, band)
    meas = 1.0 - float(np.mean(np.abs(S) ** 2))
    assert meas < -1e-2
    assert 0.5 < fs.report['deficit'] / meas < 2.0
    fs = FR.prepare_field_spline(np.ones((n, n), complex), dx=1.0,
                                 on_undersampled='error')
    with pytest.raises(ValueError, match='to GAIN'):
        FR.sample_field_spline_index(fs, other, band)


# ---------------------------------------------------------------------------
# the non-finite guard on a device array (the kernel calls it before anything
# else, so a device field it cannot read stops every device resample)
# ---------------------------------------------------------------------------
class _NoImplicit:
    """An array that, like a CuPy array, refuses implicit conversion to NumPy
    and has no ``__array_namespace__``."""

    def __init__(self, a):
        self._a = np.asarray(a)
        self.shape = self._a.shape
        self.size = self._a.size
        self.ndim = self._a.ndim

    def __array__(self, *args, **kwargs):
        raise TypeError('Implicit conversion to a NumPy array is not allowed.')

    def reshape(self, *shape):
        return _NoImplicit(self._a.reshape(*shape))


class _NoImplicitNS:
    """The namespace of :class:`_NoImplicit` (the guard's few operations)."""

    @staticmethod
    def isfinite(x):
        return _NoImplicit(np.isfinite(x._a))

    @staticmethod
    def count_nonzero(x):
        return np.count_nonzero(x._a)

    @staticmethod
    def argmin(x):
        return np.argmin(x._a)


def test_non_finite_guard_reads_an_array_that_refuses_implicit_conversion():
    """With its namespace given, the guard never converts the field to NumPy:
    a finite field passes, a NaN is refused with its index."""
    from lumenairy._guards import refuse_non_finite
    a = np.zeros((3, 4), complex)
    refuse_non_finite(_NoImplicit(a), 'probe', xp=_NoImplicitNS)
    a[1, 2] = np.nan
    with pytest.raises(ValueError, match=r'1 non-finite sample.*index \(1, 2\)'):
        refuse_non_finite(_NoImplicit(a), 'probe', xp=_NoImplicitNS)


def test_non_finite_guard_finds_the_namespace_through_the_library_detector(
        monkeypatch):
    """Without ``xp`` the guard asks the library's one array-module detector
    (``backend.array.array_namespace``), not ``__array_namespace__``."""
    from lumenairy._guards import refuse_non_finite
    from lumenairy.backend import array as _arr
    real = _arr.array_namespace
    monkeypatch.setattr(
        _arr, 'array_namespace',
        lambda *a: _NoImplicitNS if isinstance(a[0], _NoImplicit) else real(*a))
    a = np.ones((2, 2), complex)
    refuse_non_finite(_NoImplicit(a), 'probe')
    a[0, 1] = np.inf
    with pytest.raises(ValueError, match='non-finite'):
        refuse_non_finite(_NoImplicit(a), 'probe')


def test_non_finite_guard_lets_a_backend_failure_surface_as_itself():
    """A failure inside the array backend (on a device: a kernel that does not
    compile) is raised as itself, not turned into a refusal of the field."""
    from lumenairy._guards import refuse_non_finite

    class _Broken(_NoImplicitNS):
        @staticmethod
        def count_nonzero(x):
            raise RuntimeError('backend kernel failed')

    with pytest.raises(RuntimeError, match='backend kernel failed'):
        refuse_non_finite(_NoImplicit(np.ones((2, 2))), 'probe', xp=_Broken)


def _cupy_usable():
    try:
        import cupy as cp
        _ = cp.asnumpy(cp.arange(4.0) @ cp.arange(4.0))
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _cupy_usable(), reason='CuPy+GPU (cublas) unavailable')
def test_non_finite_guard_on_a_cupy_array():
    """A CuPy field is checked on the device: finite passes, NaN is refused
    (CuPy arrays refuse implicit conversion and, in CuPy 14, have no
    ``__array_namespace__``)."""
    import cupy as cp

    from lumenairy._guards import refuse_non_finite
    z = cp.zeros((4, 4), dtype=cp.complex128)
    refuse_non_finite(z, 'probe')
    z[2, 3] = cp.nan
    with pytest.raises(ValueError, match=r'index \(2, 3\)'):
        refuse_non_finite(z, 'probe')


#: Report fields that are counts, flags or names: equal on both backends.
_EXACT_FIELDS = ('n_targets', 'n_outside', 'node_fraction', 'order', 'cells',
                 'tiled', 'targets', 'disposition', 'support', 'extend',
                 'reference', 'dechirped', 'where', 'fired')

#: Relative bar for every other numeric report field, device against host.
#: Both estimators work in single precision with their own FFT and reduction
#: order; the device histogram takes atomic adds.  MEASURED over every case
#: of this file (CuPy 14.2): the largest relative difference was 9.6e-05, in
#: deficit_aliased (a power fraction of 1.7e-09, the high-frequency part of
#: the prediction); the next were hf_frac_deficit 7.3e-05, rel_l2 6.4e-05,
#: deficit 2.3e-05.  The bar is about five times the largest.  A field at
#: or below _ABS_FLOOR on both backends is not compared.
_DEVICE_REL_BAR = 5e-4
_ABS_FLOOR = 1e-12

#: Absolute floor for a phase step that is zero by construction.  The guard
#: takes the phase of complex64 samples (``xp.angle``, field_resample.py
#: :684-685), resolved to about eps32 x pi = 1.2e-7 x 3.1 = 4e-7 rad, and each
#: backend rounds it its own way: on a field flat along y the y step came out
#: 5.40e-08 rad per sample from NumPy and 4.82e-08 from CuPy.  1e-6 rad per
#: sample covers that rounding and nothing a real step could hide in.
_STEP_FLOOR = 1e-6


def _verdict(r):
    """The guard's verdict on a report: the predicted power change is over
    the bar (the test reads with on_undersampled='ignore', so the recorded
    disposition is only the policy)."""
    return not abs(float(r['deficit'])) <= FR.DEFICIT_BAR


def _reports_agree(rh, rd, steps_resolved):
    """Every field of the guard's report, device against host: counts,
    flags and names exactly; the phase steps to the relative bar where the
    field has a real step and to :data:`_STEP_FLOOR` where it is flat by
    construction; every other number to :data:`_DEVICE_REL_BAR`; and the
    verdict itself."""
    assert set(rh) == set(rd), sorted(set(rh) ^ set(rd))
    # no device value may reach the record: every field is a host scalar,
    # string or flag
    for k, v in rd.items():
        assert not hasattr(v, 'get') and not hasattr(v, '__cuda_array_interface__'), (
            k, type(v))
    if steps_resolved:
        # the fixture carries a real step along BOTH axes on both backends
        # (what makes a swap of x and y visible)
        for r in (rh, rd):
            for k in ('step_rms_x', 'step_rms_y'):
                assert float(r[k]) > 100 * _STEP_FLOOR, (k, r[k])
    for k in sorted(rh):
        a, b = rh[k], rd[k]
        num = (isinstance(a, (int, float, np.integer, np.floating))
               and not isinstance(a, (bool, np.bool_)))
        if k in _EXACT_FIELDS or not num:
            assert a == b, (k, a, b)
            continue
        a, b = float(a), float(b)
        if k.startswith('step_') and not steps_resolved:
            assert abs(a - b) <= _STEP_FLOOR, (k, a, b)
        elif max(abs(a), abs(b)) <= _ABS_FLOOR:
            continue
        else:
            # plus an absolute term a million times below the guard's bar:
            # signed fields that are differences (deficit_edge,
            # deficit_interpolator, a deficit near zero) can cancel to
            # +-1e-10 on the two backends, and a disagreement that far
            # below the bar cannot move a verdict
            assert abs(a - b) <= (_DEVICE_REL_BAR * max(abs(a), abs(b))
                                  + 1e-6 * FR.DEFICIT_BAR), (k, a, b)
    assert _verdict(rh) == _verdict(rd), (rh['deficit'], rd['deficit'])


def _device_field(ny, nx, dx, dy, ky):
    """A field tilted and curved along x, tilted along y by ``ky`` rad per
    sample (0 = flat along y), under a Gaussian envelope."""
    x0, y0 = -(nx / 2) * dx, -(ny / 2) * dy
    x = x0 + dx * np.arange(nx)
    y = y0 + dy * np.arange(ny)
    X, Y = np.meshgrid(x, y)
    c0, d0, c1 = 0.3 / dx, ky / dy, 2.0e-3 / (dx * dx)
    F = (np.exp(-(X ** 2 / (30 * dx) ** 2 + Y ** 2 / (20 * dy) ** 2))
         * np.exp(1j * (c0 * X + d0 * Y + 0.5 * c1 * X * X)))
    return F, x0, y0, FR.quadratic_reference(c0=c0, d0=d0, c1=c1)


def _device_case(order, extend, with_reference, n_point=4000, n_grid=(50, 60)):
    """Host and device reads of the same field and targets; every read's
    values and report compared.  Returns the host and device reports of the
    last (grid) read and of the pointwise read."""
    import cupy as cp
    ny, nx = 96, 128
    dx, dy = 1.0e-6, 1.5e-6
    F, x0, y0, reference = _device_field(ny, nx, dx, dy, ky=0.2)
    ref = reference if with_reference else None
    rng = np.random.default_rng(7)
    tx = x0 + (rng.random(n_point) * (nx + 2) - 1.5) * dx
    ty = y0 + (rng.random(n_point) * (ny + 2) - 1.5) * dy
    keep = (tx ** 2 + ty ** 2) < (45 * dx) ** 2
    kw = dict(dx=dx, dy=dy, x0=x0, y0=y0, reference=ref, order=order,
              extend=extend, on_undersampled='ignore', where='probe')
    resolved = not with_reference          # a de-chirped residual is flat
    fs_h = FR.prepare_field_spline(F, **kw)
    fs_d = FR.prepare_field_spline(cp.asarray(F), **kw)
    _reports_agree(fs_h.report, fs_d.report, resolved)
    h = FR.sample_field_spline(fs_h, tx, ty, keep=keep)
    d = FR.sample_field_spline(fs_d, cp.asarray(tx), cp.asarray(ty),
                               keep=cp.asarray(keep))
    assert isinstance(d, cp.ndarray)
    dh = cp.asnumpy(d)
    assert np.linalg.norm(dh - h) <= 1e-12 * np.linalg.norm(h)
    assert np.all(dh[~keep] == 0)
    _reports_agree(fs_h.report, fs_d.report, resolved)
    point = (dict(fs_h.report), dict(fs_d.report))
    # the index read and the rectilinear grid read
    r = rng.random(3000) * (ny - 1)
    c = rng.random(3000) * (nx - 1)
    a = FR.sample_field_spline_index(fs_h, r, c)
    b = FR.sample_field_spline_index(fs_d, cp.asarray(r), cp.asarray(c))
    assert np.linalg.norm(cp.asnumpy(b) - a) <= 1e-12 * np.linalg.norm(a)
    _reports_agree(fs_h.report, fs_d.report, resolved)
    rows = np.linspace(-2, ny + 1, n_grid[0])
    cols = np.linspace(-2, nx + 1, n_grid[1])
    g = FR.sample_field_spline_grid(fs_h, rows, cols)
    gd = FR.sample_field_spline_grid(fs_d, cp.asarray(rows), cp.asarray(cols))
    assert np.linalg.norm(cp.asnumpy(gd) - g) <= 1e-12 * np.linalg.norm(g)
    _reports_agree(fs_h.report, fs_d.report, resolved)
    return point, (dict(fs_h.report), dict(fs_d.report))


@pytest.mark.skipif(not _cupy_usable(), reason='CuPy+GPU (cublas) unavailable')
@pytest.mark.parametrize('order', [0, 1, 3, 5])
@pytest.mark.parametrize('extend', ['zero', 'edge', 'linear'])
@pytest.mark.parametrize('with_reference', [False, True])
def test_device_read_matches_the_numpy_read(order, extend, with_reference):
    """The kernel's CuPy twin returns the NumPy read (to rounding) and the
    same guard report and verdict, on a non-square grid with a non-square
    pitch, a field tilted along both axes (0.3 and 0.2 rad per sample, so x
    and y cannot be swapped unnoticed) and curved along x, targets inside,
    at and past the grid edge, and a keep mask; also the index and the grid
    reads (the grid reaching past the edges)."""
    _device_case(order, extend, with_reference)


@pytest.mark.skipif(not _cupy_usable(), reason='CuPy+GPU (cublas) unavailable')
@pytest.mark.parametrize('order,extend,with_reference',
                         [(5, 'linear', False), (5, 'zero', True),
                          (3, 'edge', False), (1, 'zero', False)])
def test_device_weighting_subset_matches_the_numpy_read(
        monkeypatch, order, extend, with_reference):
    """The production subset path (a read above WEIGHT_SUBSET targets
    weights the cells on a stratified subset, pointwise and per axis of a
    grid read), with the subset size lowered so these reads take it."""
    monkeypatch.setattr(FR, 'WEIGHT_SUBSET', 500)
    taken = []
    real = FR._subset_represents
    monkeypatch.setattr(FR, '_subset_represents',
                        lambda s, t: taken.append(real(s, t)) or taken[-1])
    _device_case(order, extend, with_reference, n_point=4000,
                 n_grid=(60, 70))
    # one decision per read, in host / device pairs (point, index, grid):
    # each device read took its host partner's branch, and the subset
    # branch was taken
    assert len(taken) == 6, taken
    assert taken[0::2] == taken[1::2], taken
    assert any(taken), 'the subset path was not taken'


@pytest.mark.skipif(not _cupy_usable(), reason='CuPy+GPU (cublas) unavailable')
def test_device_read_above_the_subset_size_matches_the_numpy_read():
    """One real pointwise read and one real grid read above 2**20 targets
    (the size of a GPU Maslov quadrature chunk's read), unpatched."""
    import cupy as cp
    n = 256
    F, x0, y0, _ref = _device_field(n, n, 1e-6, 1e-6, ky=0.2)
    kw = dict(dx=1e-6, x0=x0, y0=y0, extend='linear',
              on_undersampled='ignore', where='probe')
    fs_h = FR.prepare_field_spline(F, **kw)
    fs_d = FR.prepare_field_spline(cp.asarray(F), **kw)
    rng = np.random.default_rng(3)
    m = FR.WEIGHT_SUBSET + 200_000
    r = rng.random(m) * (n + 2) - 1.5
    c = rng.random(m) * (n + 2) - 1.5
    h = FR.sample_field_spline_index(fs_h, r, c)
    d = FR.sample_field_spline_index(fs_d, cp.asarray(r), cp.asarray(c))
    assert np.linalg.norm(cp.asnumpy(d) - h) <= 1e-12 * np.linalg.norm(h)
    _reports_agree(fs_h.report, fs_d.report, True)
    k = 1100                                   # 1.21e6 targets
    rows = np.linspace(-1, n, k)
    g = FR.sample_field_spline_grid(fs_h, rows, rows)
    gd = FR.sample_field_spline_grid(fs_d, cp.asarray(rows), cp.asarray(rows))
    assert np.linalg.norm(cp.asnumpy(gd) - g) <= 1e-12 * np.linalg.norm(g)
    _reports_agree(fs_h.report, fs_d.report, True)


@pytest.mark.skipif(not _cupy_usable(), reason='CuPy+GPU (cublas) unavailable')
@pytest.mark.parametrize('kind', ['unrepresentative', 'subset_on_nodes'])
def test_device_subset_fallbacks_match_the_numpy_read(monkeypatch, kind):
    """The two fallbacks of the subset path: a subset that does not
    represent the read's power (one bright target outside it), and a subset
    whose targets are all on nodes while the read's are not; both weight
    the read on every target, on both backends alike."""
    import cupy as cp
    monkeypatch.setattr(FR, 'WEIGHT_SUBSET', 500)
    taken = []
    real = FR._subset_represents
    monkeypatch.setattr(FR, '_subset_represents',
                        lambda s, t: taken.append(real(s, t)) or taken[-1])
    n = 64
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    m = 4000
    p = FR._weight_stride(m)
    S = set(FR._stratified_subset(m, p).tolist())
    j = next(i for i in range(m) if i not in S)       # not in the subset
    rng = np.random.default_rng(5)
    if kind == 'unrepresentative':
        # a narrow bright spot; every target in the dark but one, which is
        # outside the subset
        F = (np.exp(-((xx - 40) ** 2 + (yy - 40) ** 2) / 2.0)
             + 1e-6).astype(complex)
        r = rng.random(m) * 20 + 2
        c = rng.random(m) * 20 + 2
        r[j], c[j] = 40.25, 40.5
    else:
        # every target on a node except one, which is outside the subset
        F = np.exp(1j * (0.4 * xx + 0.25 * yy)) * np.exp(-((xx - 32) ** 2
                                              + (yy - 32) ** 2) / 300.0)
        r = rng.integers(8, 56, m).astype(float)
        c = rng.integers(8, 56, m).astype(float)
        r[j], c[j] = 30.5, 31.25
    kw = dict(dx=1.0, extend='linear', on_undersampled='ignore',
              where='probe')
    fs_h = FR.prepare_field_spline(F, **kw)
    fs_d = FR.prepare_field_spline(cp.asarray(F), **kw)
    h = FR.sample_field_spline_index(fs_h, r, c)
    d = FR.sample_field_spline_index(fs_d, cp.asarray(r), cp.asarray(c))
    assert np.linalg.norm(cp.asnumpy(d) - h) <= 1e-12 * np.linalg.norm(h)
    _reports_agree(fs_h.report, fs_d.report, kind != 'unrepresentative')
    if kind == 'unrepresentative':
        assert taken == [False, False], taken    # host and device fell back
    else:
        assert taken == [True, True], taken      # represented, all on nodes
        assert 0.0 < fs_h.report['node_fraction'] < 1.0


@pytest.mark.skipif(not _cupy_usable(), reason='CuPy+GPU (cublas) unavailable')
def test_device_grid_read_unrepresentative_fallback_matches_the_numpy_read(
        monkeypatch):
    """The grid read's fallback: its weighting rows and columns miss the one
    bright target (the grid row and column through a narrow spot are chosen
    outside the subsets), so the band is weighted on every target, on both
    backends alike."""
    import cupy as cp
    monkeypatch.setattr(FR, 'WEIGHT_SUBSET', 500)
    taken = []
    real = FR._subset_represents
    monkeypatch.setattr(FR, '_subset_represents',
                        lambda s, t: taken.append(real(s, t)) or taken[-1])
    n = 64
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    # one bright sample on a faint floor; the grid rows sit on nodes, so the
    # other rows read only the floor
    F = (np.exp(-((xx - 40) ** 2 + (yy - 40) ** 2) / 0.05)
         + 1e-6).astype(complex)
    k = 30                                     # 900 targets: stride 2 per axis
    p = FR._weight_stride(k * k, axes=2)
    assert p > 1
    sel_r = set(FR._stratified_subset(k, p).tolist())
    sel_c = set(FR._stratified_subset(k, p, salt=1).tolist())
    i0 = next(i for i in range(10, 20) if i not in sel_r)
    j0 = next(j for j in range(10, 20) if j not in sel_c)
    rows = 40.0 + (np.arange(k) - i0)          # row i0 through the spot
    cols = 40.5 + (np.arange(k) - j0)          # column j0 through the spot
    kw = dict(dx=1.0, extend='linear', on_undersampled='ignore',
              where='probe')
    fs_h = FR.prepare_field_spline(F, **kw)
    fs_d = FR.prepare_field_spline(cp.asarray(F), **kw)
    g = FR.sample_field_spline_grid(fs_h, rows, cols)
    gd = FR.sample_field_spline_grid(fs_d, cp.asarray(rows), cp.asarray(cols))
    assert np.linalg.norm(cp.asnumpy(gd) - g) <= 1e-12 * np.linalg.norm(g)
    _reports_agree(fs_h.report, fs_d.report, False)
    assert taken == [False, False], taken        # host and device fell back


@pytest.mark.skipif(not _cupy_usable(), reason='CuPy+GPU (cublas) unavailable')
def test_device_verdict_matches_on_both_sides_of_the_bar():
    """The verdict, not only the numbers: a read well over the bar (order 1,
    no reference, 0.3 rad per sample) and one well under it (order 5 against
    its reference) get the same verdict on both backends."""
    over, _ = _device_case(1, 'zero', False)
    under, _ = _device_case(5, 'linear', True)
    assert _verdict(over[0]) and _verdict(over[1])
    assert abs(over[0]['deficit']) > 10 * FR.DEFICIT_BAR
    assert not _verdict(under[0]) and not _verdict(under[1])
    assert abs(under[0]['deficit']) < 0.1 * FR.DEFICIT_BAR


@pytest.mark.skipif(not _cupy_usable(), reason='CuPy+GPU (cublas) unavailable')
def test_device_and_numpy_report_a_flat_axis_as_flat():
    """On a field flat along y both backends report a y step below the
    single-precision floor (each rounds the complex64 phase its own way)."""
    import cupy as cp
    ny, nx = 96, 128
    dx, dy = 1.0e-6, 1.5e-6
    F, x0, y0, _ref = _device_field(ny, nx, dx, dy, ky=0.0)
    kw = dict(dx=dx, dy=dy, x0=x0, y0=y0, extend='linear',
              on_undersampled='ignore', where='probe')
    fs_h = FR.prepare_field_spline(F, **kw)
    fs_d = FR.prepare_field_spline(cp.asarray(F), **kw)
    for fs in (fs_h, fs_d):
        assert fs.report['step_rms_y'] < _STEP_FLOOR, fs.report['step_rms_y']
        assert fs.report['step_rms_x'] > 100 * _STEP_FLOOR
