"""propagate_traced_carrier_chain: the PLAIN final leg near, or past, the focus
of a converging carrier refuses by default (refactor 1b, reviewer finding a;
on_final_leg_focus).

Fixture: an equiconvex N-BK7 singlet (f = 8 mm, 4 mm aperture, N = 1024), a
collimated Gaussian of radius w (exit NA 0.060 / 0.096 / 0.113 for w = 0.50 /
0.80 / 0.95 mm).  Reference, with the LEG ISOLATED: the chain's own exit field
(final_distance = 0), its exact sphere divided out pointwise, the smooth
envelope FFT-interpolated x2, the exact sphere multiplied back, and the exact
angular spectrum onto the chain's own output lattice (the exit FULL field
aliases on the chain grid at these NAs and cannot seed the reference
directly).

Field error of the plain final leg against that reference, frac = the
fraction of the way to the focus (> 1: past it), and the route the leg took
('tf' = the Sziklas transfer-function fallback, 'chirp-z' = the one-step
Collins quadrature).  "Before" is before the OPL-upsample fix (1d31cbc6),
"now" after it:

    =====  ====  ===============  ===============  ===============
    w mm   frac  e before         e now            route before / now
    =====  ====  ===============  ===============  ===============
    0.50   0.5   5.09e-3          1.71e-4          tf / tf
    0.50   0.9   1.03e-2          1.35e-3          tf / chirp-z
    0.50   1.2   1.48e-2          1.15e-3          tf / chirp-z
    0.80   0.5   1.05e-2          6.50e-3          tf / tf
    0.80   0.9   3.91e-2          3.77e-2          tf / chirp-z
    0.80   1.2   1.307e-1         4.14e-2          tf / chirp-z
    0.95   0.5   2.25e-2          2.02e-2          tf / tf
    0.95   0.9   1.005e-1         9.76e-2          tf / chirp-z
    0.95   1.2   2.978e-1         1.106e-1         tf / chirp-z
    =====  ====  ===============  ===============  ===============

The named remedy (focus_readout + final_leg='exact') at w 0.95, frac 0.9:
2.02e-3 before, 2.03e-3 now.

WHY THE ROUTE MOVED.  The bilinear OPL upsample the element used before the
fix left a 4-pixel lattice phase ripple, 0.0103 rad rms, in the exit field.
Its spurs -- at lambda / (4 dx), 0.084 rad, and at Nyquist, -46 dB -- made the
angular box the leg measures on its input (the angle that holds all but 1e-6
of the power) read 0.168 rad, so K1 > 1 and the leg fell back to 'tf'.  With
the ripple gone the box reads 0.0216 rad at w 0.80 and the leg takes
'chirp-z' at frac 0.9 and 1.2.  The route, not the field, is what moved: held
on 'tf' the leg error is UNCHANGED (0.1307 / 0.1307 at w 0.80, frac 1.2;
0.2978 / 0.2977 at w 0.95, frac 1.2; 0.0148 / 0.0148 at w 0.50, frac 1.2).
The output pitch moves with the route (w 0.80, frac 1.2: 0.781 -> 1.061 um;
w 0.95, frac 0.9: 0.391 -> 1.204 um).

THE GUARD MODELS THE ROUTE (s1-final-leg-recal).  The guard's model
(``carrier._final_leg_focus_predicted``) is fitted per route on 4f4a5d3e (70
round-1 cells and 122 round-2 cells, see ``carrier._FINAL_LEG_FOCUS_TOL``),
and the guard resolves the route with the leg's own plan
(``carrier._collins_leg_plan``) before it judges it.  Past the focus a
chirp-z leg runs where it is measured right: w 0.80, frac 1.5 runs
(measured 2.13e-2, chirp-z model 2.07e-2; the tf model would say 1.43e-1),
w 0.80, frac 1.2 is refused (measured 4.14e-2, model 4.24e-2).  The tf model
past the focus is a function of the beam FILL of the leg's input grid (the
amplitude radius over the grid's half-width), not of the NA.  The route, the
beam fill, the angular-box theta, K1 with its space and angle terms, K3 and
the model applied are on the guard's value dict and on the last stage record
(``final_leg_*``):

    =====  ====  =======  =========  ======  ========  ========  =========
    w mm   frac  route    theta rad  K1      K1 space  K1 angle  model e
    =====  ====  =======  =========  ======  ========  ========  =========
    0.80   0.5   tf       0.021615   1.471   1.342     0.1289    6.36e-3
    0.80   0.9   chirp-z  0.021615   0.278   0.149     0.1289    3.30e-2
    0.80   1.2   chirp-z  0.021615   0.353   0.224     0.1289    4.24e-2
    0.80   1.5   chirp-z  0.021615   0.576   0.447     0.1289    2.07e-2
    0.50   1.2   chirp-z  0.005567   0.178   0.145     0.0332    1.51e-3
    =====  ====  =======  =========  ======  ========  ========  =========
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
import lumenairy.propagators.carrier as C

LAM = 1.31e-6
K0 = 2 * np.pi / LAM
N, SPAN, UP = 1024, 4.0e-3, 2
pytestmark = pytest.mark.slow


def _gauss(n, dx, w):
    x = (np.arange(n) - n // 2) * dx
    return (np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2)).astype(complex)


def _lens():
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 8e-3
    return la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=SPAN)


def _chain(w, fd, **kw):
    dx = SPAN / N
    # s1-gap-guard: a leg the final-leg focus guard is FORCED past ('warn' /
    # 'ignore', to measure that it is wrong) is also judged by the gap guards
    # (Q_eff 1.05 at 0.9 of the way here on the current head, 1.09 when the
    # error was measured: predicted field error ~0.2, measured 0.10; Q_eff
    # 0.27 at w 0.80 mm, frac 0.9); they take the same disposition so the
    # measurement can run.
    if kw.get('on_final_leg_focus') in ('warn', 'ignore'):
        for _k in ('on_gap_spread', 'on_gap_q_eff', 'on_gap_focus'):
            kw.setdefault(_k, kw['on_final_leg_focus'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return la.propagate_traced_carrier_chain(
            _gauss(N, dx, w), [{'prescription': _lens(), 'gap_before': 0.0}],
            LAM, dx, final_distance=fd, n_workers=1, **kw)


def _sphere(n, d, R):
    x = (np.arange(n) - n / 2) * d
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    return np.exp(1j * K0 * np.sign(R) * (np.sqrt(r2 + R * R) - abs(R)))


_EXIT = {}


def _exit(w):
    """(fine exact exit field, its pitch, the exit carrier R)."""
    if w not in _EXIT:
        r0 = _chain(w, 0.0)
        E0, dx0, R = np.asarray(r0.field), float(r0.dx), float(r0.R)
        env = E0 * np.conj(_sphere(E0.shape[0], dx0, R))
        n = env.shape[0]
        A = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(env)))
        B = np.zeros((n * UP, n * UP), dtype=complex)
        o = (n * UP - n) // 2
        B[o:o + n, o:o + n] = A
        Ef = (np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(B))) * UP * UP
              * _sphere(n * UP, dx0 / UP, R))
        _EXIT[w] = (Ef, dx0 / UP, R)
    return _EXIT[w]


def _err(w, run):
    res, fd = run
    # the reference below is built on ONE pitch
    assert res.dy == res.dx, (res.dx, res.dy)
    Ef, df, _R = _exit(w)
    F = np.asarray(res.field)
    ref = np.asarray(la.angular_spectrum_propagate_mft(
        Ef, fd, LAM, df, float(res.dx), F.shape[0], bandlimit=False))
    c = np.vdot(ref, F) / np.vdot(ref, ref)
    return float(np.linalg.norm(F - c * ref) / np.linalg.norm(F))


def _run(w, frac, **kw):
    zf = -_exit(w)[2]
    return _chain(w, frac * zf, **kw), frac * zf


def test_refuses_near_the_focus_and_the_leg_is_wrong_there():
    with pytest.raises(RuntimeError, match='on_final_leg_focus') as ei:
        _run(0.95e-3, 0.9)
    assert "final_leg='exact'" in str(ei.value) and 'focus_readout' in str(ei.value)
    e = _err(0.95e-3, _run(0.95e-3, 0.9, on_final_leg_focus='warn'))
    assert e > 2 * C._FINAL_LEG_FOCUS_TOL, e        # measured 9.76e-2


def test_runs_on_the_safe_side_and_the_leg_is_right_there():
    _exit(0.80e-3)                   # built OUTSIDE the record (its own chain call)
    with la.recording_numerics() as recs:
        run = _run(0.80e-3, 0.5)
    g = [x for x in recs[-1]['guards'] if x['guard'] == 'on_final_leg_focus']
    assert g and g[0]['fired'] is False
    assert g[0]['value']['predicted_field_err'] < C._FINAL_LEG_FOCUS_TOL
    assert _err(0.80e-3, run) < C._FINAL_LEG_FOCUS_TOL    # measured 6.50e-3


def test_past_the_focus_refuses_at_a_fast_na_and_runs_at_a_slow_one(
        monkeypatch):
    # NA 0.096 at frac 1.2 past the focus is refused on the chirp-z route it
    # takes.  The guard's model was calibrated on the leg WITHOUT the
    # landing-frame exact-transfer conversion (s1-landing-frame), on which the
    # refused leg is outside the tolerance (4.14e-2); with the conversion the
    # same leg reads 6.9e-3, so the refusal is now an over-refusal (known
    # limitation; the guard's recalibration is a ticket).
    with pytest.raises(RuntimeError, match="PAST the focus.*'chirp-z'"):
        _run(0.80e-3, 1.2)
    e_fast = _err(0.80e-3, _run(0.80e-3, 1.2, on_final_leg_focus='ignore'))
    monkeypatch.setattr(C, 'CHAIN_LANDING_FRAME_GATE_WAVELENGTHS', 0.0)
    e_fast_off = _err(0.80e-3,
                      _run(0.80e-3, 1.2, on_final_leg_focus='ignore'))
    monkeypatch.undo()
    assert e_fast_off > C._FINAL_LEG_FOCUS_TOL, e_fast_off   # measured 4.14e-2
    assert e_fast < e_fast_off / 4, (e_fast, e_fast_off)     # measured 6.88e-3
    # the strong control: NA 0.113 past the focus is far outside it (the
    # conversion does not act there: its output is not sampled for it)
    e_faster = _err(0.95e-3, _run(0.95e-3, 1.2, on_final_leg_focus='ignore'))
    assert e_faster > 2 * C._FINAL_LEG_FOCUS_TOL, e_faster    # measured 1.106e-1
    e_slow = _err(0.50e-3, _run(0.50e-3, 1.2))            # runs by default
    assert e_slow < C._FINAL_LEG_FOCUS_TOL, e_slow        # measured 1.76e-4 (1.15e-3 without the conversion)


def test_past_the_focus_a_chirp_z_leg_runs_where_it_is_measured_right():
    """NA 0.096 at frac 1.5: refused by the route-blind model, run now on the
    chirp-z model of the route it takes (2.07e-2), and the leg IS inside the
    tolerance there (measured 2.13e-2; the tf model would say 1.43e-1)."""
    w = 0.80e-3
    _exit(w)                         # built OUTSIDE the record (its own chain call)
    with la.recording_numerics() as recs:
        run = _run(w, 1.5)                                # runs by default
    g = [x for x in recs[-1]['guards'] if x['guard'] == 'on_final_leg_focus']
    assert g and g[0]['fired'] is False
    v = g[0]['value']
    assert v['route'] == 'chirp-z' and v['model'] == 'chirp-z'
    assert v['predicted_field_err'] == v['predicted_field_err_chirp_z']
    assert v['predicted_field_err_tf'] > C._FINAL_LEG_FOCUS_TOL
    assert _err(w, run) < C._FINAL_LEG_FOCUS_TOL          # measured 2.13e-2


_ROUTE_KEYS = ('final_leg_form', 'final_leg_transport', 'final_leg_theta',
               'final_leg_k1', 'final_leg_k1_space', 'final_leg_k1_angle',
               'final_leg_k3', 'final_leg_angle_saturated',
               'final_leg_focus_model', 'final_leg_focus_model_reason',
               'final_leg_focus_predicted_field_err',
               'final_leg_focus_prediction_extrapolated')


@pytest.mark.parametrize('frac, route', [(0.5, 'tf'), (0.9, 'chirp-z')])
def test_the_route_is_recorded_on_the_guard_and_the_stage(frac, route):
    """The guard's value dict and the last stage record carry the route the
    leg took, the angular-box theta, K1 with its space and angle terms, K3
    and the model applied; the two agree, and the route is the one K1 / K3
    select (tf iff either exceeds 1)."""
    w = 0.80e-3
    _exit(w)
    with la.recording_numerics() as recs, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = _run(w, frac, on_final_leg_focus='warn')[0]
    v = [x for x in recs[-1]['guards'] if x['guard'] == 'on_final_leg_focus'][0]['value']
    st = res.stages[-1]
    assert all(k in st for k in _ROUTE_KEYS), [k for k in _ROUTE_KEYS if k not in st]
    assert st['final_leg_form'] == v['route'] == route
    assert st['final_leg_transport'] == 'collins'
    assert st['final_leg_focus_model'] == v['model'] == route
    assert st['final_leg_focus_model_reason'] == v['model_reason'] == 'route'
    assert st['final_leg_focus_predicted_field_err'] == v['predicted_field_err']
    assert (st['final_leg_focus_prediction_extrapolated']
            == v['prediction_extrapolated'] is None)        # fill in range
    for k in ('theta', 'k1', 'k1_space', 'k1_angle', 'k3', 'angle_saturated'):
        assert st['final_leg_' + k] == v[k], k
    assert st['final_leg_angle_saturated'] is False
    # K1 = space term + angle term on the binding axis (one axis here)
    assert st['final_leg_k1'] == pytest.approx(
        st['final_leg_k1_space'] + st['final_leg_k1_angle'], rel=1e-12)
    assert (route == 'tf') == (st['final_leg_k1'] > 1.0 or st['final_leg_k3'] > 1.0)
    # measured: theta 0.021615 rad, K1 angle term 0.1289 at both fracs
    assert st['final_leg_k1_angle'] == pytest.approx(
        2 * (SPAN / N) * st['final_leg_theta'] / LAM, rel=0.05)


def test_a_saturated_angle_term_is_judged_by_both_models():
    """A chirp-z leg whose angular box reached the grid's outermost frequency
    bin (its angle term of K1 is the band edge, 1 for even N and (N-1)/N for
    odd N, not a measurement) is judged by the larger of the two models --
    decided on the explicit saturation condition, never on how K1 rounded.

    HELPER-LEVEL: this test drives the saturation predicate and the model
    selection directly.  At even N a saturated angle term is the whole of
    K1's budget, so any space term sends the leg to 'tf' and the 'max' model
    is reached end to end only at odd N -- see
    test_an_odd_n_saturated_chirp_z_leg_is_judged_by_both_models for the
    chain-level case."""
    for n in (1024, 255):
        d = SPAN / n
        edge = float(np.abs(np.fft.fftfreq(n, d)).max()) * LAM
        assert C._collins_angle_saturated(edge, n, d, LAM)
        assert not C._collins_angle_saturated(np.nextafter(edge, 0.0), n, d, LAM)
        # The band edge as an angle term: 1 at even N, (N-1)/N at odd N.
        # Compared with a few-ulp tolerance, not by float equality: the
        # value goes through fftfreq's 1/(n d) and two products, and nothing
        # decides on it -- the route and the model read the predicate above.
        want = 1.0 if n % 2 == 0 else (n - 1) / n
        assert 2.0 * d * edge / LAM == pytest.approx(want, rel=1e-14, abs=0.0)
    plan = {'angle_saturated': True, 'k1': 1.0, 'k3': 0.5}
    assert C._final_leg_focus_model('chirp-z', plan) == ('max', 'angle_saturated')
    plan = {'angle_saturated': False, 'k1': 1.2, 'k3': 0.5}
    assert C._final_leg_focus_model('chirp-z', plan) == ('max', 'chirp_z_unrepresentable')
    plan = {'angle_saturated': False, 'k1': 0.9, 'k3': 0.5}
    assert C._final_leg_focus_model('chirp-z', plan) == ('chirp-z', 'route')
    assert C._final_leg_focus_model('tf', dict(plan, angle_saturated=True)) == ('tf', 'route')
    P, R = C._final_leg_focus_predicted, 7.653e-3
    for na, fr in ((0.096, 1.5), (0.096, 0.8), (0.06, 1.02)):
        u = 2.0 * na * R / SPAN                # this singlet's beam fill
        assert P(na, fr, R, 'max', fill=u) == max(P(na, fr, R, 'tf', fill=u),
                                                  P(na, fr, R, 'chirp-z'))
    with pytest.raises(ValueError, match='unknown model'):
        P(0.096, 0.8, R, 'sziklas')


_NODD = 255                          # odd N: the saturated angle term is (N-1)/N


def _chain_odd(fd, noise=0.0, _seen=None, **kw):
    """The same singlet on an ODD grid (N = 255, same span), w = 0.50 mm,
    optionally with a white complex noise floor that fills the angular box
    to the grid's band edge."""
    dx = SPAN / _NODD
    g = _gauss(_NODD, dx, 0.50e-3)
    if noise:
        rng = np.random.default_rng(0)
        g = g + noise * (rng.standard_normal(g.shape)
                         + 1j * rng.standard_normal(g.shape))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        out = la.propagate_traced_carrier_chain(
            g, [{'prescription': _lens(), 'gap_before': 0.0}], LAM, dx,
            final_distance=fd, n_workers=1, **kw)
    if _seen is not None:
        _seen.extend(rec)
    return out


def test_an_odd_n_saturated_chirp_z_leg_is_judged_by_both_models():
    """CHAIN-LEVEL saturation.  A noise floor (1e-2 of the peak, complex
    white) fills the envelope's spectrum to the outermost bin, so the angle
    term of K1 is the band edge, (N-1)/N = 0.99608 at N = 255.  Close enough
    to the focus the space term falls below 1/N and the leg takes chirp-z on
    a saturated box; the guard must then judge it by the larger of the two
    models.  Measured: frac 0.9999, K1 0.99663 (space 5.5e-4), chirp-z,
    model 'max' 2.63e-2 (runs); at frac 0.999 the same box gives K1 1.0016
    and the leg takes tf."""
    from lumenairy._math.field_resample import policy_scope
    seen = []
    # the noise floor is aliased by construction; this test checks the model
    with policy_scope('warn'):
        R = float(_chain_odd(0.0, noise=1e-2, on_input_sampling='ignore',
                             _seen=seen).R)
    assert any(issubclass(m.category, RuntimeWarning)
               and 'in the SAMPLES themselves' in str(m.message) for m in seen)
    # at the Collins route bar (_COLLINS_ROUTE_K_BAR 0.98) a saturated box
    # cannot take the chirp-Z on this grid: its angle term alone is
    # (N-1)/N = 0.996.  Both legs take the fallback.
    for frac, route in ((0.999, 'tf'), (0.9999, 'tf')):
        with la.recording_numerics() as recs, policy_scope('warn'):
            # the noise floor near the focus also wraps on the 'tf' route,
            # which on_comoving_window refuses by default; warned here so
            # the final-leg model is what is checked
            st = _chain_odd(frac * -R, noise=1e-2, on_input_sampling='ignore',
                            on_final_leg_focus='warn',
                            on_comoving_window='warn').stages[-1]
        v = [x for x in recs[-1]['guards']
             if x['guard'] == 'on_final_leg_focus'][0]['value']
        assert st['final_leg_angle_saturated'] is True, frac
        assert st['final_leg_k1_angle'] == pytest.approx(
            (_NODD - 1) / _NODD, rel=1e-12), frac
        assert st['final_leg_form'] == v['route'] == route, frac
        if route == 'chirp-z':
            assert st['final_leg_k1'] < 1.0 and st['final_leg_k3'] <= 1.0
            assert v['model'] == st['final_leg_focus_model'] == 'max'
            assert v['model_reason'] == 'angle_saturated'
            assert v['predicted_field_err'] == max(
                v['predicted_field_err_tf'], v['predicted_field_err_chirp_z'])
        else:
            assert v['model'] == 'tf' and v['model_reason'] == 'route'


def test_a_leg_that_ends_on_the_focus_is_refused_with_its_own_reason():
    """final_distance equal to the carrier radius: the co-moving leg is a
    one-step Fraunhofer transform (chirp-z, A = 0), which neither per-route
    model covers.  Refused by default with its own reason and the focus
    readout named; under 'warn' the record carries inf and 'ends_on_focus'.

    Under 'ignore' the same leg RUNS with every gap knob at its default (the
    gap guards leave a leg on the focus to this guard) and returns the field
    the 'warn' run returns, bit for bit: measured 0.52 % in field / 0.37 % in
    intensity off the exact angular spectrum (CHANGELOG).  At 6941f633 the
    spread guard refused it against F = 0."""
    R = float(_chain_odd(0.0).R)
    with pytest.raises(RuntimeError, match='EXACTLY on the focus') as ei:
        _chain_odd(-R)
    assert 'focus_readout' in str(ei.value) and "'ends_on_focus'" in str(ei.value)
    with la.recording_numerics() as recs:
        res = _chain_odd(-R, on_final_leg_focus='warn')
    st = res.stages[-1]
    g = [x for x in recs[-1]['guards'] if x['guard'] == 'on_final_leg_focus'][0]
    assert g['fired'] is True
    assert st['final_leg_form'] == 'chirp-z'
    assert st['final_leg_focus_model_reason'] == 'ends_on_focus'
    assert st['final_leg_focus_predicted_field_err'] == float('inf')
    res_i = _chain_odd(-R, on_final_leg_focus='ignore')     # gap knobs default
    assert np.array_equal(np.asarray(res_i.field), np.asarray(res.field))
    fin = [x for x in la.numerics_fingerprint(res_i)['resolved']['gap_legs']
           if x['leg'] == 'final'][-1]
    assert fin['guards_applied'] is False and fin.get('refused_by') is None, fin


def test_a_leg_refuses_a_plan_taken_for_another_leg():
    """The plan a caller hands _collins_carrier_leg must be the one taken for
    that leg (shape, distance, carrier, pitches, overrides); a stale plan is
    refused, and the right plan gives the leg's own answer bit for bit."""
    r0 = _chain_odd(0.0)
    env, R, d = np.asarray(r0.field), float(r0.R), float(r0.dx)
    plan = C._collins_leg_plan(env, R, 0.5 * -R, LAM, d, d)
    for e_, R_, z_ in ((env, R, 0.6 * -R), (env, 1.01 * R, 0.5 * -R),
                       (env[:-1, :-1], R, 0.5 * -R)):
        with pytest.raises(ValueError, match='different leg'):
            C._collins_carrier_leg(e_, R_, z_, LAM, d, d, plan=plan)
    with pytest.raises(ValueError, match='different leg'):
        C._collins_carrier_leg(env, R, 0.5 * -R, LAM, d, d, dx_out=d, plan=plan)
    out = C._collins_carrier_leg(env, R, 0.5 * -R, LAM, d, d, plan=plan)
    ref = C._collins_carrier_leg(env, R, 0.5 * -R, LAM, d, d)
    assert np.array_equal(np.asarray(out[0]), np.asarray(ref[0]))
    assert out[1:] == ref[1:]


def test_the_leg_reads_the_beam_angle_not_the_ray_lattice():
    """THE MECHANISM PIN for the route change of the OPL-upsample fix.  The
    final leg chooses its quadrature from the angular box of the envelope it
    receives (``_collins_input_box`` at ``_COLLINS_TAIL_FRAC``), read here on
    that envelope -- the exit field at final_distance 0 with its exact sphere
    divided out -- and, since s1-final-leg-recal, also recorded on the last
    stage (``final_leg_theta``), which must read the same box.  At the chain's
    default ray spacing (4 px) it must read the SAME box as with a ray per
    pixel: the coarse ray lattice must leave no spur in the exit field's
    angular spectrum.  Before the OPL upsample fix the default spacing read
    0.168 rad here (the bilinear lattice ripple's spurs), against 0.0216 rad
    from the beam."""
    w = 0.80e-3
    th = {}
    for rs in (None, 1):                 # None: the chain's default (4)
        r0 = _chain(w, 0.0) if rs is None else _chain(w, 0.0, ray_subsample=rs)
        E0, dx0, R = np.asarray(r0.field), float(r0.dx), float(r0.R)
        env = E0 * np.conj(_sphere(E0.shape[0], dx0, R))
        th[rs] = np.array(C._collins_input_box(env, dx0, dx0, LAM, C._COLLINS_TAIL_FRAC)[2:])
    # measured: 0.021615 rad on both axes at both spacings (identical)
    bin_ = LAM / (N * dx0)               # one angular-spectrum bin
    assert np.all(np.abs(th[None] - th[1]) <= bin_), (th, bin_)
    st = _run(w, 0.5)[0].stages[-1]     # the leg's own reading, recorded
    assert abs(st['final_leg_theta'] - th[None].max()) <= bin_, (st['final_leg_theta'], th)


def test_warn_and_ignore_dispositions():
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        la.propagate_traced_carrier_chain(
            _gauss(N, SPAN / N, 0.95e-3), [{'prescription': _lens(),
                                            'gap_before': 0.0}],
            LAM, SPAN / N, final_distance=0.9 * -_exit(0.95e-3)[2], n_workers=1,
            # the gap guards judge this leg too: Q_eff 1.05 (refusal 0.15);
            # 'warn' so the on_final_leg_focus warning is what is read here
            on_final_leg_focus='warn', on_gap_q_eff='warn')
    assert [x for x in wl if 'on_final_leg_focus' in str(x.message)]
    _exit(0.95e-3)                   # built OUTSIDE the record (its own chain call)
    with la.recording_numerics() as recs:
        _run(0.95e-3, 0.9, on_final_leg_focus='ignore')
    assert not [x for r in recs for x in r['guards']
                if x['guard'] == 'on_final_leg_focus']
    with pytest.raises(ValueError, match='on_final_leg_focus'):
        _run(0.95e-3, 0.9, on_final_leg_focus='sometimes')


def test_the_named_remedy_is_right_where_the_leg_is_refused():
    w, frac = 0.95e-3, 0.9
    Ef, df, R = _exit(w)
    fd = frac * -R
    dxo = 0.2e-6
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rr = la.propagate_traced_carrier_chain(
            _gauss(N, SPAN / N, w), [{'prescription': _lens(), 'gap_before': 0.0}],
            LAM, SPAN / N, final_distance=fd, n_workers=1, final_leg='exact',
            focus_readout={'dx_out': dxo, 'N_out': 256})
    F = np.asarray(rr.field)
    ref = np.asarray(la.angular_spectrum_propagate_mft(
        Ef, fd, LAM, df, float(rr.dx), F.shape[0], bandlimit=False))
    c = np.vdot(ref, F) / np.vdot(ref, ref)
    e = float(np.linalg.norm(F - c * ref) / np.linalg.norm(F))
    assert e < C._FINAL_LEG_FOCUS_TOL, e                  # measured 2.03e-3


def test_the_predictor_is_the_calibrated_boundary():
    """Boundary at the 3e-2 tolerance on the f = 8 mm singlet (|R| = 7.65 mm),
    per route.  Before the focus: frac 0.989 / 0.861 / 0.622 on tf and
    0.984 / 0.882 / 0.647 on chirp-z for NA 0.079 / 0.096 / 0.113 (measured
    NA 0.079 chirp-z: 2.45e-2 at 0.98, 3.36e-2 at 0.985, 6.12e-2 at 0.99).
    Past it: tf refused from NA 0.069 at any frac; chirp-z runs from frac
    1.067 / 1.313 / 3.69 (measured NA 0.079: 3.9e-2 at 1.05, 1.0e-2 at 1.2;
    NA 0.096: 4.1e-2 at 1.2, 3.23e-2 at 1.28, 3.07e-2 at 1.30, 2.1e-2 at
    1.5; NA 0.113 is extrapolated past its last chirp-z cell).  Nothing is
    predicted for a diverging leg.  The other measured geometries sit on the
    right side too: the two f = 60 mm relays (|R| 46 mm, NA 0.10 / 0.11, 0.17
    of the way, tf; measured 2.2e-3 / 4.0e-3) run; the two-group system past
    its focus (|R| 14.8 mm, NA 0.054, beam fill 0.32, tf; measured 6.3e-2) is
    refused; on the f = 5 mm singlet (|R| 4.78 mm) the tf leg past the focus
    at NA 0.079 (fill 0.30; measured 4.2e-2 - 6.2e-2, the round-1 NA form
    read 1.8e-2) is refused; on the f = 16 mm singlet NA 0.050 (fill 0.19;
    measured 9.0e-3) and f = 25 mm NA 0.060 (fill 0.23; measured 1.6e-2) the
    tf leg past the focus runs.

    THIS TEST PINS A KNOWN OVER-REFUSAL (the last assert): the one
    over-refusal of the 192 calibrated cells, f = 5 mm (w 0.59 mm) NA 0.1135
    at frac 2.0, chirp-z, measured 2.8755e-2, predicted 3.108e-2, against the
    tolerance 3e-2 -- refused although it measures under the tolerance.  It
    is not a property the guard should keep: a better fit may remove it, and
    that assert should then go."""
    P, T, R = C._final_leg_focus_predicted, C._FINAL_LEG_FOCUS_TOL, 7.653e-3

    def u8(na):                          # beam fill on this singlet's grid
        return 2.0 * na * R / SPAN
    for m, lo, hi in (('tf', (0.85, 0.61), (0.87, 0.63)),
                      ('chirp-z', (0.87, 0.64), (0.89, 0.66))):
        assert P(0.096, lo[0], R, m) < T < P(0.096, hi[0], R, m), m
        assert P(0.113, lo[1], R, m) < T < P(0.113, hi[1], R, m), m
        assert P(0.079, 0.98, R, m) < T, m          # measured 2.45e-2: runs
    assert P(0.079, 0.985, R, 'chirp-z') > T        # measured 3.36e-2
    assert P(0.079, 0.99, R, 'chirp-z') > T         # measured 6.12e-2
    assert (P(0.060, 1.20, R, 'tf', fill=u8(0.060)) < T
            < P(0.079, 1.50, R, 'tf', fill=u8(0.079)))
    assert P(0.079, 1.05, R, 'chirp-z') > T > P(0.079, 1.2, R, 'chirp-z')
    assert P(0.096, 1.20, R, 'chirp-z') > T > P(0.096, 1.5, R, 'chirp-z')
    assert P(0.096, 1.28, R, 'chirp-z') > T         # measured 3.23e-2
    assert P(0.096, 1.30, R, 'chirp-z') > T         # measured 3.07e-2
    assert P(0.113, 1.50, R, 'chirp-z') > T         # measured 6.4e-2
    assert P(0.113, 1.0, R, 'chirp-z') == float('inf')
    for m in ('tf', 'chirp-z', 'max'):
        assert P(0.113, -0.5, R, m) == 0.0
    # the tf model past the focus needs the beam fill and says so
    with pytest.raises(ValueError, match='beam fill'):
        P(0.079, 1.5, R, 'tf')
    with pytest.raises(ValueError, match='beam fill'):
        P(0.079, 1.5, R, 'max')
    assert P(0.1035, 0.173, 46.207e-3) < T and P(0.1081, 0.173, 46.207e-3) < T
    assert P(0.0544, 1.483, 14.835e-3, 'tf', fill=0.3219) > T
    assert P(0.0790, 1.5, 4.783e-3, 'tf', fill=0.3023) > T
    assert P(0.0503, 1.5, 15.306e-3, 'tf', fill=0.1925) < T
    assert P(0.0599, 1.5, 23.916e-3, 'tf', fill=0.2292) < T
    assert P(0.1135, 2.0, 4.783e-3, 'chirp-z') > T  # the over-refusal


def test_a_prediction_outside_the_fitted_fill_range_is_flagged_not_quoted():
    """Condition B3: the tf model past the focus was fitted on beam fills
    0.046 - 0.434.  The d3 multiplexed fan's leg past its focus (NA ~0.008,
    |R| 20.3 mm, frac 2.46, fill 1.64) reads 2.7e2 there -- no field error can
    exceed 1 (it measures 1.00) -- so the record flags it and the message
    quotes no number above 1.  The decision is unchanged: far above the
    tolerance either way."""
    P, T = C._final_leg_focus_predicted, C._FINAL_LEG_FOCUS_TOL
    lo, hi = C._FINAL_LEG_POST_TF_FILL_FITTED
    assert (lo, hi) == (0.046, 0.434)
    X = C._final_leg_prediction_extrapolated
    na, fr, r = 0.00796, 2.4606, 20.3205e-3
    p_tf, p_cz = P(na, fr, r, 'tf', fill=1.638), P(na, fr, r, 'chirp-z')
    assert p_tf > 100.0 > T                       # 2.7e2 on fe6f0eda / now
    assert X(fr, 1.638, 'tf', p_tf, p_cz) == 'fill above the fitted range'
    assert X(fr, 1.638, 'max', p_tf, p_cz) == 'fill above the fitted range'
    assert X(fr, 0.30, 'tf', P(na, fr, r, 'tf', fill=0.30), p_cz) is None
    assert X(fr, 0.02, 'tf', P(na, fr, r, 'tf', fill=0.02), p_cz) \
        == 'fill below the fitted range'
    assert X(0.9, 1.638, 'tf', 1.0, 0.5) is None          # before the focus
    assert X(fr, 1.638, 'chirp-z', p_tf, p_cz) is None    # tf not quoted
    best = dict(predicted_field_err=p_tf, beam_fill=1.638,
                prediction_extrapolated='fill above the fitted range')
    txt = C._final_leg_predicted_text(best)
    assert txt.startswith('above 1') and 'outside the fitted 0.046-0.434' in txt
    assert '%.0f' % p_tf not in txt
    best = dict(predicted_field_err=0.25, beam_fill=0.5,
                prediction_extrapolated='fill above the fitted range')
    assert C._final_leg_predicted_text(best) == (
        '0.250 (EXTRAPOLATED: beam fill 0.500, outside the fitted 0.046-0.434)')
    best = dict(predicted_field_err=0.0042, beam_fill=0.138,
                prediction_extrapolated=None)
    assert C._final_leg_predicted_text(best, '.1e') == '4.2e-03'


def _chain_small(n, w, fd, **kw):
    """The singlet on a SMALLER grid (n pixels at this file's pitch), so a
    low-NA beam fills more of it."""
    dx = SPAN / N
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return la.propagate_traced_carrier_chain(
            _gauss(n, dx, w), [{'prescription': _lens(), 'gap_before': 0.0}],
            LAM, dx, final_distance=fd, n_workers=1, **kw)


def test_a_low_na_tf_leg_past_the_focus_is_refused_on_the_stated_rule():
    """Condition B1: a tf leg past the focus where the crossing bridge's
    hand-off cap binds (ratio h > 1) and the beam fills more than 0.10 of the
    grid's half-width is outside the calibrated envelope -- a relay's legs
    there measure up to 1.3e-1 while (fill, h) does not separate them from
    legs that are fine -- so it is refused on a stated rule, its own reason
    'tf_bridge_handoff_clipped', whatever the model reads.  Here (w 0.15 mm,
    NA 0.018, h 2.25, frac 1.5, transport='sziklas') the model reads 4.2e-3
    on a 512-px grid (fill 0.138): the RULE refuses it.  It is an
    over-refusal and stated as one: this leg measured 4.8e-4.  On the full
    1024-px grid (fill 0.069) the rule is silent and the leg runs (measured
    4.8e-4); on the default Collins transport it takes chirp-z and runs.
    (Both 4.8e-4 values -- 4.778e-4 on either grid, 1.404e-4 on Collins --
    are the field error against the exact angular spectrum of the chain's
    exit field, FFT-interpolated x2 and zero-padded x2; first read off an
    exploratory probe's console, then re-run on the integration head
    ac02e2c1 with the output stored: unchanged.)"""
    w = 0.15e-3
    R = float(_chain_small(512, w, 0.0).R)
    with pytest.raises(RuntimeError, match="'tf_bridge_handoff_clipped'") as ei:
        _chain_small(512, w, 1.5 * -R, transport='sziklas')
    assert "transport='collins'" in str(ei.value)
    with la.recording_numerics() as recs:
        st = _chain_small(512, w, 1.5 * -R, transport='sziklas',
                          on_final_leg_focus='warn').stages[-1]
    g = [x for x in recs[-1]['guards'] if x['guard'] == 'on_final_leg_focus'][0]
    v = g['value']
    assert g['fired'] is True and v['route'] == 'tf'
    assert st['final_leg_focus_model_reason'] == v['model_reason'] \
        == 'tf_bridge_handoff_clipped'
    assert v['predicted_field_err'] < C._FINAL_LEG_FOCUS_TOL   # the model runs it
    rule = v['bridge_rule']
    assert rule['bridge_handoff_ratio'] > C._FINAL_LEG_TF_BRIDGE_H_MAX
    assert rule['beam_fill'] > C._FINAL_LEG_TF_BRIDGE_FILL_MAX
    # the fill is the amplitude radius over the half-width of the input grid
    assert rule['beam_fill'] == pytest.approx(
        rule['na'] * rule['r_focus'] / (0.5 * 512 * SPAN / N), rel=1e-12)
    for n, kw in ((N, dict(transport='sziklas')), (512, {})):
        with la.recording_numerics() as recs:
            _chain_small(n, w, 1.5 * -R, **kw)                   # runs
        v = [x for x in recs[-1]['guards']
             if x['guard'] == 'on_final_leg_focus'][0]['value']
        assert v['model_reason'] == 'route' and 'bridge_rule' not in v, n
