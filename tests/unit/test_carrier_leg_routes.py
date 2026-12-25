"""A carrier leg returns a field only where its own lattice can hold it.

THE DEFECTS.
* A hard-clipped beam near a focus: the Collins leg's sampling conditions
  read just over 1 (the clip's spectrum reaches the band edge), so it fell
  back to the transfer-function (Sziklas) step, whose co-moving window then
  wrapped the edge's diffraction: 2.8e-2 / 1.2e-2 off 1 / 3 Rayleigh ranges
  before a NA 0.01 focus (N 256, window 6.75 radii, clip 1.5 w), returned
  by the default public call without a word.
* The window law of the transfer-function step judged a flat-phase
  Gaussian only: a beam whose wavefront is 1 % off its carrier, an
  astigmatic, pointed, super-Gaussian, clipped or aberrated beam passed at
  errors up to 0.2 while it predicted 1e-5 .. 6e-4; two separated lobes were
  refused at errors of 1e-6; and a bridged leg was not judged at all, so the
  same input was refused 1 Rayleigh range before the focus and passed
  silently 0.1 - 0.5 before it.

The reading is now one phase-space law on the envelope's own measured
marginals and local spectrum (carrier._leg_wrap_reading); the references
here are independent: a direct Fresnel sum of each axis on the input read
as zero outside its window (Whittaker-Shannon), sharing no library code.
"""
import warnings

import numpy as np
import pytest
from scipy.signal import resample

import lumenairy as la
from lumenairy.propagators import carrier as C


def _ws(g, d, z, xo, R, lam, up=8, pad=4):
    """Direct-sum Fresnel quadrature of ``g(x) exp(i k x^2 / 2R)`` over
    ``z`` at ``xo``, ``g`` read as zero outside its window."""
    k = 2.0 * np.pi / lam
    n = g.size
    gp = np.zeros(pad * n, complex)
    gp[(pad - 1) * n // 2:(pad - 1) * n // 2 + n] = g
    gf = resample(gp, pad * n * up)
    df = d / up
    xf = (np.arange(pad * n * up) - pad * n * up / 2) * df
    ph = 0.5 * k * (xf[None, :] ** 2 * (1 / R + 1 / z)
                    - 2 * xo[:, None] * xf[None, :] / z + xo[:, None] ** 2 / z)
    return (np.exp(1j * ph) * gf[None, :]).sum(axis=1)


def _rel(F, ref):
    c = np.vdot(ref, F) / np.vdot(ref, ref)
    return float(np.linalg.norm(F - c * ref) / np.linalg.norm(c * ref))


def _err(cr, gx, gy, dx, z, R, lam):
    p = cr.dx
    dxo, dyo = (p if isinstance(p, tuple) else (p, p))
    n = gx.size
    xo = (np.arange(n) - n / 2) * float(dxo)
    yo = (np.arange(n) - n / 2) * float(dyo)
    ref = _ws(gy, dx, z, yo, R, lam)[:, None] * _ws(gx, dx, z, xo, R, lam)[None, :]
    F = np.asarray(la.carrier_referenced_reconstruct(cr.env, cr.R, lam,
                                                     float(dxo), float(dyo)))
    return _rel(F, ref)


# --- the hard-clipped beam on the default Collins leg ----------------------
LAM1, W1 = 1.31e-6, 2.1e-3
R1 = -W1 / 0.01
_A1 = np.pi * W1 * W1 / (LAM1 * abs(R1))
ZR1 = abs(R1) * _A1 / (1 + _A1 * _A1)


@pytest.mark.parametrize('n, fill, back', [(256, 6.75, 1.0), (256, 6.75, 3.0),
                                           (384, 3.5, 3.0)])
def test_a_hard_clipped_beam_near_a_focus_is_refused_by_default(n, fill,
                                                                back):
    """Clip 1.5 w, NA 0.01: the default public call refuses (released: it
    returned the wrapped fallback silently).  Run anyway ('warn'), the leg
    is off by more than the tolerance and by no more than predicted."""
    dx = 2 * fill * W1 / n
    x = (np.arange(n) - n / 2) * dx
    g = np.exp(-x ** 2 / W1 ** 2) * (np.abs(x) <= 1.5 * W1)
    env = (g[:, None] * g[None, :]).astype(complex)
    z = abs(R1) - back * ZR1
    with pytest.raises(RuntimeError, match='on_comoving_window') as ei:
        la.propagate_carrier_referenced(env, R1, z, LAM1, dx)
    assert 'Kelly' in str(ei.value) and 'apodised' in str(ei.value)
    assert 'governed by the keyword on_comoving_window' in str(ei.value)
    plan = C._collins_leg_plan(env, R1, z, LAM1, dx, dx)
    assert plan['route_refused'] and plan['route_reason'] == 'tf_wraps'
    with pytest.warns(RuntimeWarning, match='on_comoving_window'):
        cr = la.propagate_carrier_referenced(env, R1, z, LAM1, dx,
                                             gap_kernel='fresnel',
                                             on_comoving_window='warn',
                                             # 'ignore': graded against a paraxial direct Fresnel sum of the same input on purpose
                                             on_paraxial_carrier='ignore')
    e = _err(cr, g, g, dx, z, R1, LAM1)
    pred = plan['route_readings']['tf']['predicted']
    assert C._COMOVING_WINDOW_TOL < e <= pred, (e, pred)


@pytest.mark.parametrize('z, k1_min', [(5e-3, 1.0), (1e-3, 5.0)])
def test_a_fallback_that_holds_is_taken_unchanged(z, k1_min):
    """A collimated Gaussian whose chirp-Z is not representable (K1 1.12):
    the leg takes the fallback as before -- its reading, judged like any
    leg's, is far under the tolerance -- and the field is bitwise the
    transfer-function step's.  (The chirp-Z is not representable by Kelly's
    numbers alone; the refusal of a leg whose two routes both fail comes
    only from the fallback's own reading, never from K1 by itself.)"""
    lam, n, dx, w = 1.064e-6, 1024, 4e-6, 0.30e-3
    x = (np.arange(n) - n / 2) * dx
    env = (np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2)).astype(complex)
    plan = C._collins_leg_plan(env, np.inf, z, lam, dx, dx)
    assert plan['form'] == 'tf' and plan['k1'] > k1_min
    assert not plan['route_refused']
    rd = plan['route_readings']['tf']
    assert rd['judged'] == 'yes' and rd['predicted'] < C._COMOVING_WINDOW_TOL
    cr = la.propagate_carrier_referenced(env, np.inf, z, lam, dx)
    ref = la.propagate_carrier_referenced(env, np.inf, z, lam, dx,
                                          transport='sziklas')
    assert np.array_equal(np.asarray(cr.env), np.asarray(ref.env))


# --- the transfer-function step on an independent check's beams-------------------
LAM2, W2, R2, N2 = 1.0e-6, 3e-3, -0.1, 256
_W02 = LAM2 * abs(R2) / (np.pi * W2)
ZR2 = np.pi * _W02 * _W02 / LAM2
K2 = 2 * np.pi / LAM2


def _family(name, x):
    def G(xx, ww, x0=0.0):
        return np.exp(-((xx - x0) ** 2) / ww ** 2)

    def q(Rr):
        return np.exp(1j * K2 * x ** 2 / (2 * Rr))
    g = G(x, W2)
    return {
        'defocus 10 m': (g * q(10.0), g * q(10.0)),
        'astigmatic 10 m': (g * q(10.0), g),
        'pointed 0.3 mrad': (g * np.exp(1j * K2 * 3e-4 * x), g),
        'super-Gaussian p 8': (np.exp(-np.abs(x / W2) ** 8),) * 2,
        'clipped 1.5 w': (g * (np.abs(x) <= 1.5 * W2),) * 2,
        'spherical 0.25 wave': (g * np.exp(1j * 2 * np.pi * 0.25 * (x / W2) ** 4),) * 2,
        'two lobes': (G(x, 0.5 * W2, 1.2 * W2) + G(x, 0.5 * W2, -1.2 * W2), g),
    }[name]


def _sziklas_case(name, fill, c):
    dx = 2 * fill * W2 / N2
    x = (np.arange(N2) - N2 / 2) * dx
    gx, gy = _family(name, x)
    env = (np.asarray(gy)[:, None] * np.asarray(gx)[None, :]).astype(complex)
    z = abs(R2) - c * ZR2
    rd = C._comoving_window_reading(env, R2, z, LAM2, dx, dx)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        cr = la.propagate_carrier_referenced(env, R2, z, LAM2, dx,
                                             gap_kernel='fresnel',
                                             transport='sziklas',
                                             on_comoving_window='warn',
                                             # 'ignore': graded against a paraxial direct Fresnel sum of the same input on purpose
                                             on_paraxial_carrier='ignore')
    # run under 'warn' to measure it: the guard's verdict is asserted
    fired = [w for w in wl if 'on_comoving_window' in str(w.message)]
    assert bool(fired) == (rd['predicted'] > C._COMOVING_WINDOW_TOL), rd
    e = _err(cr, np.asarray(gx), np.asarray(gy), dx, z, R2, LAM2)
    return env, dx, z, e


@pytest.mark.parametrize('name', ['defocus 10 m', 'astigmatic 10 m',
                                  'pointed 0.3 mrad', 'super-Gaussian p 8',
                                  'clipped 1.5 w', 'spherical 0.25 wave'])
def test_the_reading_bounds_the_error_of_a_beam_with_residual_phase(name):
    """Window of 3 radii, 2 Rayleigh ranges before the focus: measured
    3.4e-2 .. 0.26 against the independent reference; an earlier law read
    1e-5 .. 6e-4 on such beams and the default step passed them.  The
    reading is at or above the error and the default step refuses."""
    env, dx, z, e = _sziklas_case(name, 3.0, 2.0)
    rd = C._comoving_window_reading(env, R2, z, LAM2, dx, dx)
    assert e > C._COMOVING_WINDOW_TOL
    assert rd['predicted'] >= e, (rd['predicted'], e)
    with pytest.raises(RuntimeError, match='on_comoving_window'):
        la.propagate_carrier_referenced(env, R2, z, LAM2, dx,
                                        transport='sziklas')


@pytest.mark.parametrize('c', [4.0, 8.0])
def test_two_separated_lobes_are_not_refused(c):
    """Two lobes at +-1.2 w (window 3.5 radii): measured 6.7e-6 / 2.6e-6;
    an earlier law refused such beams (it read their joint width as one
    beam's)."""
    env, dx, z, e = _sziklas_case('two lobes', 3.5, c)
    rd = C._comoving_window_reading(env, R2, z, LAM2, dx, dx)
    assert e < 1e-4
    assert e <= rd['predicted'] <= C._COMOVING_WINDOW_TOL, (e, rd)
    la.propagate_carrier_referenced(env, R2, z, LAM2, dx, transport='sziklas')


@pytest.mark.parametrize('fill', [1.8, 2.2])
def test_a_bridged_leg_is_judged_like_any_other(fill):
    """A round Gaussian on a tight window (1.8 / 2.2 radii): the step
    bridges the focus 0.1 / 0.5 Rayleigh ranges before it and runs the fast
    step 1 before it.  The same input is refused at all three (released:
    refused at 1, passed silently at 0.1 and 0.5)."""
    dx = 2 * fill * W2 / N2
    x = (np.arange(N2) - N2 / 2) * dx
    g = np.exp(-x ** 2 / W2 ** 2)
    env = (g[:, None] * g[None, :]).astype(complex)
    for c in (0.1, 0.5, 1.0):
        z = abs(R2) - c * ZR2
        rd = C._comoving_window_reading(env, R2, z, LAM2, dx, dx)
        assert rd['bridged'] == (c < 1.0), (c, rd)
        with pytest.raises(RuntimeError, match='on_comoving_window'):
            la.propagate_carrier_referenced(env, R2, z, LAM2, dx,
                                            transport='sziklas')


def test_the_bridge_honours_the_paraxial_kernel():
    """A bridged leg asked for gap_kernel='fresnel' is paraxial end to end:
    its step through the focal zone used the exact angular spectrum
    whatever the kernel (1.45e-3 against the Fresnel reference on this NA
    0.03 leg, about 3 NA^2 rad of quartic phase over the zone)."""
    fill = 3.5
    dx = 2 * fill * W2 / N2
    x = (np.arange(N2) - N2 / 2) * dx
    g = np.exp(-x ** 2 / W2 ** 2)
    env = (g[:, None] * g[None, :]).astype(complex)
    z = abs(R2) - 0.25 * ZR2
    C._bridge_ran(False)
    cr = la.propagate_carrier_referenced(env, R2, z, LAM2, dx,
                                         gap_kernel='fresnel',
                                         transport='sziklas',
                                         # 'ignore': graded against a paraxial direct Fresnel sum of the same input on purpose
                                         on_paraxial_carrier='ignore')
    assert C._bridge_ran()
    C._bridge_ran(False)
    assert _err(cr, g, g, dx, z, R2, LAM2) < 1e-4


# --- legs away from the focus (carrier._COMOVING_WINDOW_BAND, open) ---------
@pytest.mark.parametrize('fill, m', [(1.7, 0.35), (2.0, 0.9)])
def test_a_leg_away_from_the_focus_is_judged(fill, m):
    """A round Gaussian on a window of 1.7 / 2 radii landing at m = 0.35 /
    0.9, far from the focus.  Its transfer-function step wraps (measured
    1.3e-2 / 2.1e-3 against the independent reference); released it was
    not judged (only legs within 0.1 |R| of the focus were) and the default
    public call returned it silently.  The default call now refuses it; run
    anyway it is off by more than the tolerance and by no more than
    predicted."""
    dx = 2 * fill * W2 / N2
    x = (np.arange(N2) - N2 / 2) * dx
    g = np.exp(-x ** 2 / W2 ** 2)
    env = (g[:, None] * g[None, :]).astype(complex)
    z = R2 * (m - 1.0)
    rd = C._comoving_window_reading(env, R2, z, LAM2, dx, dx)
    assert rd['judged'] == 'yes'
    with pytest.raises(RuntimeError, match='on_comoving_window'):
        la.propagate_carrier_referenced(env, R2, z, LAM2, dx,
                                        gap_kernel='fresnel',
                                        transport='sziklas')
    with pytest.warns(RuntimeWarning, match='on_comoving_window'):
        cr = la.propagate_carrier_referenced(env, R2, z, LAM2, dx,
                                             gap_kernel='fresnel',
                                             transport='sziklas',
                                             on_comoving_window='warn',
                                             # 'ignore': graded against a paraxial direct Fresnel sum of the same input on purpose
                                             on_paraxial_carrier='ignore')
    e = _rel(np.asarray(cr.env), _far_ref(g, g, dx, z, R2, LAM2))
    assert C._COMOVING_WINDOW_TOL < e <= rd['predicted'], (e, rd['predicted'])


def _far_ref(gx, gy, d, z, R, lam, pad=8):
    """The output ENVELOPE of a leg away from the focus (``A = 1 + z/R >
    0``), from the Sziklas-Siegman identity: the input envelope propagated
    paraxially over the reduced distance ``z / A``, read as zero outside
    its window (zero-padded 8x, transfer function in numpy), on the input
    lattice (= the output lattice ``A d`` scaled back).  A direct Fresnel
    sum of the full field is not usable this far from the focus: its
    combined chirp is under-sampled."""
    A = 1.0 + z / R
    zp = z / A

    def one(g):
        n = g.size
        gp = np.zeros(pad * n, complex)
        o = (pad * n - n) // 2
        gp[o:o + n] = g
        f = np.fft.fftfreq(pad * n, d)
        u = np.fft.ifft(np.fft.fft(gp) * np.exp(-1j * np.pi * lam * zp * f * f))
        return u[o:o + n]
    return one(gy)[:, None] * one(gx)[None, :]


@pytest.mark.parametrize('off, fill', [(1.0, 5.0), (0.0, 5.0)])
def test_a_well_windowed_beam_is_not_refused(off, fill):
    """An earlier gross false refusal: a Gaussian decentred one radius on
    a window of five radii, 2 Rayleigh ranges before the focus, measured
    7e-7 off and was refused (read 1.65e-3: a local spectrum smoothed the
    phase space and read the far tail many times its size).  The reading
    is now the propagated power beyond the window, exact for the input read
    as zero outside it: at or above the error and far under the bar, and
    the default call returns."""
    dx = 2 * fill * W2 / N2
    x = (np.arange(N2) - N2 / 2) * dx
    gx = np.exp(-(x - off * W2) ** 2 / W2 ** 2)
    gy = np.exp(-x ** 2 / W2 ** 2)
    env = (gy[:, None] * gx[None, :]).astype(complex)
    z = abs(R2) - 2.0 * ZR2
    rd = C._comoving_window_reading(env, R2, z, LAM2, dx, dx)
    cr = la.propagate_carrier_referenced(env, R2, z, LAM2, dx,
                                         gap_kernel='fresnel',
                                         transport='sziklas',
                                         # 'ignore': graded against a paraxial direct Fresnel sum of the same input on purpose
                                         on_paraxial_carrier='ignore')
    e = _err(cr, gx, gy, dx, z, R2, LAM2)
    assert e < 1e-5 and rd['predicted'] < 1e-4, (e, rd['predicted'])
    assert e <= rd['predicted'] or e < 1e-8, (e, rd['predicted'])


def test_the_spill_is_the_propagated_power_beyond_the_window():
    """The reading's kernel (carrier._ps_spill) against an independent
    direct Fresnel sum of a hard-clipped row read as zero outside its
    window: the power the sum puts beyond the co-moving window, in both of
    the kernel's regimes (transfer function far from the focus, Fraunhofer
    form near it)."""
    n, fill = 256, 3.0
    dx = 2 * fill * W2 / n
    x = (np.arange(n) - n / 2) * dx
    g = np.exp(-x ** 2 / W2 ** 2) * (np.abs(x) <= 1.5 * W2)
    env = np.tile(g, (4, 1)).astype(complex)
    for c in (8.0, 0.5):
        z = abs(R2) - c * ZR2
        A = 1.0 + z / R2
        t = 0.5 * n * abs(A) * dx
        got = C._ps_spill(env, 1, dx, LAM2, A, z, t)
        # the direct sum's power INSIDE the window (dense lattice), against
        # the input's power (the Fresnel step is unitary): what lands beyond
        # is the rest, wherever it goes
        do = abs(A) * dx / 4
        xo = (np.arange(-2 * n, 2 * n) + 0.5) * do
        u = _ws(g, dx, z, xo, R2, LAM2)
        up = 8
        inside = float((np.abs(u) ** 2).sum()) * (dx / up) ** 2 * do / (
            LAM2 * abs(z))
        want = 1.0 - inside / float((np.abs(g) ** 2).sum() * dx)
        assert got == pytest.approx(want, rel=0.05, abs=1e-6), (c, got, want)


# --- the Collins route bar (carrier._COLLINS_ROUTE_K_BAR) -------------------
def _clipped_na01(n, clip, back, fill=3.5):
    dx = 2 * fill * W1 / n
    x = (np.arange(n) - n / 2) * dx
    g = np.exp(-x ** 2 / W1 ** 2) * (np.abs(x) <= clip * W1)
    return (g[:, None] * g[None, :]).astype(complex), g, dx, abs(R1) - back * ZR1


def test_the_exact_kernel_refinement_is_measured_on_the_beam():
    """Clip 1.7 w, N 256, 0.1 Rayleigh ranges before a NA 0.01 focus, the
    default call (Kelly K1 = K3 = 0.972, the one-step chirp-Z).  The default
    kernel's exact-kernel refinement (in the reduced frame z_eff = B/A) was
    trusted on the Gaussian departure law, which reads such a band-edge
    beam under tau; the change it makes to THIS spectrum is now measured
    (carrier._collins_exact_kernel_change), is far over tau, and the leg
    keeps the paraxial kernel: the quadrature then agrees with a direct
    paraxial Fresnel sum to 3.3e-6."""
    env, g, dx, z = _clipped_na01(256, 1.7, 0.1)
    plan = C._collins_leg_plan(env, R1, z, LAM1, dx, dx)
    assert plan['form'] == 'chirp-z' and plan['k1'] <= C._COLLINS_ROUTE_K_BAR
    S = np.fft.fft2(env)
    z_eff = plan['B'] / plan['Ax']
    th = max(C._collins_envelope_half_angle(S, dx, dx, LAM1))
    tau = float(C._GAP_KERNEL_ACCURACY_TAU)
    assert C._collins_exact_kernel_departure(z_eff, th, LAM1) <= tau
    assert C._collins_exact_kernel_change(S, z_eff, LAM1, dx, dx,
                                          (0.0, 0.0)) > 10 * tau
    st = {}
    cr = C._collins_carrier_leg(env, R1, z, LAM1, dx, dx, diag=st)
    assert st['collins_kernel'] == 'fresnel', st
    assert _err(cr, g, g, dx, z, R1, LAM1) < 1e-5


def test_a_chirp_z_over_the_bar_with_no_fallback_is_refused():
    """A band-edge leg of an independent check: clip 1.5 w, N 384, 0.1 Rayleigh ranges
    before a NA 0.01 focus, Kelly K1 = K3 = 0.991.  Released, the default
    call ran the chirp-Z and returned 1.3e-2 off the exact angular spectrum,
    silently.  Over the route bar the leg takes the fallback, which wraps
    here (2.0e-2): refused.  With its output pitch NAMED the fallback
    cannot honour the lattice, so the chirp-Z is the only route, and over
    the bar it is refused at defaults too (released: run with a Kelly
    warning at most).  'warn' runs it."""
    env, g, dx, z = _clipped_na01(384, 1.5, 0.1)
    plan = C._collins_leg_plan(env, R1, z, LAM1, dx, dx)
    assert plan['k1'] > C._COLLINS_ROUTE_K_BAR
    assert plan['form'] == 'tf' and plan['route_refused']
    with pytest.raises(RuntimeError, match='on_comoving_window') as ei:
        la.propagate_carrier_referenced(env, R1, z, LAM1, dx)
    assert 'neither of its two quadratures' in str(ei.value)
    with pytest.raises(RuntimeError, match='on_comoving_window') as ei:
        la.propagate_carrier_referenced(env, R1, z, LAM1, dx,
                                        dx_out=plan['dxo'])
    assert 'cannot honour this leg' in str(ei.value)
    with pytest.warns(RuntimeWarning, match='on_comoving_window'):
        la.propagate_carrier_referenced(env, R1, z, LAM1, dx,
                                        dx_out=plan['dxo'],
                                        on_comoving_window='warn')


# --- collimated and crossing legs are judged too ------------------------------
def _judged_leg(env, R, z, dx, err_of):
    """``(measured, reading, refused by default)`` of a Sziklas leg, run under
    'warn' where the guard fires (the verdict asserted)."""
    rd = C._comoving_window_reading(env, R, z, LAM2, dx, dx)
    assert rd['judged'] == 'yes'
    try:
        la.propagate_carrier_referenced(env, R, z, LAM2, dx,
                                        gap_kernel='fresnel',
                                        transport='sziklas')
        refused = False
    except RuntimeError as ex:
        assert 'on_comoving_window' in str(ex)
        refused = True
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        cr = la.propagate_carrier_referenced(env, R, z, LAM2, dx,
                                             gap_kernel='fresnel',
                                             transport='sziklas',
                                             on_comoving_window='warn',
                                             # 'ignore': graded against a paraxial direct Fresnel sum of the same input on purpose
                                             on_paraxial_carrier='ignore')
    assert refused == any('on_comoving_window' in str(w.message) for w in wl)
    return err_of(cr), rd['predicted'], refused


@pytest.mark.parametrize('fill, refused', [(4.0, False), (1.2, True)])
def test_a_collimated_leg_is_judged(fill, refused):
    """A collimated Gaussian (w 3 mm) over 20 m: on a window of 4 radii it
    holds (runs); on 1.2 radii its spread wraps and the default refuses.
    Each against the input propagated on a padded line (the reduced frame
    is the leg itself at A = 1)."""
    z = 20.0
    dx = 2 * fill * W2 / N2
    x = (np.arange(N2) - N2 / 2) * dx
    g = np.exp(-x ** 2 / W2 ** 2)
    env = (g[:, None] * g[None, :]).astype(complex)
    e, pred, ref = _judged_leg(
        env, np.inf, z, dx,
        lambda cr: _rel(np.asarray(cr.env), _far_ref(g, g, dx, z, np.inf,
                                                     LAM2)))
    assert ref is refused
    assert e <= pred, (e, pred)
    assert (e > C._COMOVING_WINDOW_TOL) is refused, e


@pytest.mark.parametrize('fill, refused', [(4.0, False), (1.8, True)])
def test_a_leg_crossing_the_focus_is_judged(fill, refused):
    """A round Gaussian on R -0.1 m carried 5 % past the focus (m = -0.05,
    the step's bridge): on a window of 4 radii it holds; on 1.8 the bridge's
    hand-off lattice cannot hold the beam and the default refuses.  Each
    against a direct Fresnel sum of the input read as zero outside its
    window."""
    m = -0.05
    dx = 2 * fill * W2 / N2
    x = (np.arange(N2) - N2 / 2) * dx
    g = np.exp(-x ** 2 / W2 ** 2)
    env = (g[:, None] * g[None, :]).astype(complex)
    z = R2 * (m - 1.0)
    e, pred, ref = _judged_leg(env, R2, z, dx,
                               lambda cr: _err(cr, g, g, dx, z, R2, LAM2))
    assert ref is refused
    assert e <= pred, (e, pred)
    assert (e > C._COMOVING_WINDOW_TOL) is refused, e
