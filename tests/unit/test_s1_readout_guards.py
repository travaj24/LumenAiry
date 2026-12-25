"""s1-readout-guards: the focus readouts' refusals and statements.

The defect these exist for, measured on the niche-D1 relay (a 46 mrad field on
an UNTILTED carrier, window centred on the true landing 1.783 mm off axis) on
the earlier commit 1d31cbc6: K1 read 1.0000000000000002 against a '<= 1' bar,
so the readout went to the Sziklas route; its co-moving grid contracted about
the AXIS (m = 0.0287, half-width 101.5 um) while the beam sat 1.73 mm off it,
so the stop plane was 0.99990 evanescent; the window then held no measured
sample and the chain returned an identically ZERO field -- with the
containment guard passing (1.033, measured on the wrapped alias), the
window-energy check one-sided, the paraxial estimate claiming 0.384 % of the
light lands in a tile the one-step readout fills with 86.8 % of it, and no
capture statement on the single chain.  On the base this package is measured
against, 94e073b8, that default call is refused by the measured-containment
guard (the alias no longer fits the co-moving grid); the direct Sziklas
readout with on_replica and on_focus_containment 'ignore' still returns an
all-zero field there.

BASE.  Every statement "on the base" below means 94e073b8.  Every test here
fails on it except three, which pass there BY DESIGN and are kept as
controls: ``test_fill_leaves_partial_and_faithful_windows_alone`` (the
refusal must not reach a partial or faithful window, whose handling is
unchanged) and both cases of
``test_the_two_routes_agree_by_profile_either_side_of_k1_one`` (the two
readouts the route chooses between return the same field either side of
K1 = 1, so the choice at the bar is harmless; neither readout is changed by
this package).  Most of the others fail on the base because the keyword,
record key or helper they read is new; the ones whose failure there is
BEHAVIOURAL say so in their own docstring.
"""
from __future__ import annotations

import ast
import inspect
import pathlib
import warnings

import numpy as np
import pytest

import lumenairy as la
import lumenairy.propagators.carrier as CA

# --- a direct-readout fixture (c3's): N 256, w 0.3 mm, R -40 mm ------------
WL = 1.064e-6
W_IN = 0.30e-3
R_CONV = -40.0e-3
N = 256
DX = 6.0 * W_IN / N


def _axis(n, d):
    return (np.arange(int(n), dtype=np.float64) - int(n) / 2.0) * float(d)


def _env(n=N, dx=DX, w=W_IN, tilt=0.0, wl=WL):
    x = _axis(n, dx)
    X, Y = np.meshgrid(x, x)
    e = np.exp(-(X ** 2 + Y ** 2) / (w * w)).astype(np.complex128)
    if tilt:
        e = e * np.exp(1j * 2.0 * np.pi / wl * tilt * X)
    return e


def _quiet(_call, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return _call(*a, **k)


# ===========================================================================
# (i)  a window with no measured sample is refused, whatever on_replica says
# ===========================================================================
@pytest.mark.parametrize('centre', [(1.0e-3, 0.0), (0.0, -1.0e-3)])
def test_fill_refuses_a_window_with_no_measured_sample(centre):
    """``fill='zero'`` on a window wholly outside +/-period/2 of the field's
    origin (on either axis) used to return an array of zeros -- the base
    returns ``faithful_samples`` with a 0 and an all-zero field."""
    E = np.ones((64, 64), complex)
    out = {}
    with pytest.raises(RuntimeError, match='NO measured sample') as ei:
        CA._fill_readout_replicas(E, (1e-4, 1e-4), 1e-7, 64, centre,
                                  fill='zero', out=out, fn='probe')
    msg = str(ei.value)
    ax = 'x' if centre[0] else 'y'
    assert f'|centre_out_{ax}| = 1.000000e-03' in msg
    assert 'period/2 = 5.000000e-05' in msg
    assert msg.startswith('probe:')
    assert 0 in out['faithful_samples']
    # 'repeat' is exempt: the caller asked for the periodic reconstruction
    assert CA._fill_readout_replicas(E, (1e-4, 1e-4), 1e-7, 64, centre,
                                     fill='repeat') is E


def test_fill_leaves_partial_and_faithful_windows_alone():
    """The refusal is the EMPTY window only: a partial window is still blanked
    outside the zone (unchanged), a faithful one returned by identity.  A
    CONTROL: it passes on the base too, and must."""
    E = np.ones((64, 64), complex)
    assert CA._fill_readout_replicas(E, (1e-4, 1e-4), 1e-7, 64, (0.0, 0.0),
                                     fill='zero') is E
    out = {}
    part = CA._fill_readout_replicas(E, (1e-4, 1e-4), 1e-7, 64,
                                     (4.99e-5, 0.0), fill='zero', out=out)
    nx, ny = out['faithful_samples']
    assert 0 < nx < 64 and ny == 64
    assert np.count_nonzero(part) == nx * 64


class _Unrelated(Exception):
    """An exception type the landing's message step does not handle."""


@pytest.mark.parametrize('exc', [ValueError, TypeError, IndexError,
                                 ZeroDivisionError, FloatingPointError,
                                 OverflowError])
def test_a_landing_that_cannot_be_formed_leaves_the_refusal_unchanged(exc):
    """The predicted landing (``beam_at``) only words the empty-window
    refusal.  When it cannot be formed -- an unparseable carrier
    (ValueError), a result that is not an (x, y) sequence or an envelope that
    is not 2-D (TypeError / IndexError), an overflow or division under a
    raising errstate (ArithmeticError) -- the refusal is the one a call
    without ``beam_at`` gets: same type, same text.  The clause catches
    exactly those types (it was a broad ``except Exception``); any other
    exception from the prediction passes through."""
    E = np.ones((64, 64), complex)

    def _bad():
        raise exc('no landing')
    kw = dict(fill='zero', fn='probe')
    with pytest.raises(CA._ReadoutWindowEmpty) as ref:
        CA._fill_readout_replicas(E, (1e-4, 1e-4), 1e-7, 64, (1e-3, 0.0),
                                  **kw)
    with pytest.raises(CA._ReadoutWindowEmpty) as ei:
        CA._fill_readout_replicas(E, (1e-4, 1e-4), 1e-7, 64, (1e-3, 0.0),
                                  beam_at=_bad, **kw)
    assert str(ei.value) == str(ref.value)
    assert 'Where the beam lands is not known to this check.' in str(ei.value)

    def _other():
        raise _Unrelated('not a message failure')
    with pytest.raises(_Unrelated):
        CA._fill_readout_replicas(E, (1e-4, 1e-4), 1e-7, 64, (1e-3, 0.0),
                                  beam_at=_other, **kw)


@pytest.mark.parametrize('transport', ['sziklas', 'collins'])
@pytest.mark.parametrize('on_replica', ['ignore', 'warn'])
def test_the_focus_readout_refuses_an_empty_window(transport, on_replica):
    """End to end through ``carrier_referenced_focus_readout`` on both stop
    legs: the period here is 1.8 mm, the window sits 2 mm off the origin.  On
    the base this returned zeros under ``on_replica='ignore'``."""
    with pytest.raises(RuntimeError, match='NO measured sample'):
        _quiet(CA.carrier_referenced_focus_readout, _env(), R_CONV, 40e-3,
               WL, DX, dx_out=0.5e-6, N_out=32, centre_out=(2e-3, 0.0),
               on_replica=on_replica, transport=transport)


def test_the_one_step_and_exact_readouts_refuse_an_empty_window():
    """The other two callers of the fill: the one-step (Collins) readout and
    the exact readout.  Both returned zeros on the base."""
    env = _env()
    with pytest.raises(RuntimeError, match='NO measured sample'):
        _quiet(CA._collins_focus_readout, env, R_CONV, 40e-3, WL, DX, DX,
               dx_out=0.5e-6, N_out=32, centre_out=(5e-3, 0.0),
               on_replica='ignore', fn='probe')
    E_full = CA.carrier_referenced_reconstruct(env, R_CONV, WL, DX)
    with pytest.raises(RuntimeError, match='NO measured sample'):
        _quiet(CA.carrier_referenced_exact_focus_readout, E_full, R_CONV,
               40e-3, WL, DX, dx_out=0.5e-6, N_out=32, centre_out=(5e-3, 0.0),
               on_replica='ignore', on_field_kind='ignore')


@pytest.mark.parametrize('transport', ['sziklas', 'collins'])
def test_the_empty_window_refusal_says_how_to_repair_the_call(transport):
    """The refusal carries what a caller needs to repair the call without
    the source: the window centre and half-width in the readout's frame,
    that centre_out is ABSOLUTE, the faithful half-period, and where the
    beam is predicted to land.  A beam 0.5 mrad off its carrier, read 40 mm
    on: predicted at z * 5e-4 = 20 um (input centroid 0)."""
    with pytest.raises(RuntimeError, match='NO measured sample') as ei:
        _quiet(CA.carrier_referenced_focus_readout, _env(tilt=5e-4), R_CONV,
               40e-3, WL, DX, dx_out=0.5e-6, N_out=32, centre_out=(2e-3, 0.0),
               on_replica='ignore', transport=transport)
    msg = str(ei.value)
    assert 'centred at (2.000000e-03, 0.000000e+00) m' in msg, msg
    assert 'half-width 8.000000e-06 m' in msg, msg
    assert 'ABSOLUTE position' in msg
    assert '|x| <= ' in msg and '(half the period per axis)' in msg
    bx = float(msg.split('The beam is predicted at (')[1].split(',')[0])
    assert bx == pytest.approx(20e-6, rel=0.02), bx


def test_a_tilted_chain_s_empty_window_refusal_names_the_chief_ray_landing():
    """Through the chain on a TiltedCarrier the readout works in the chief
    ray's frame, so the centre its own message quotes is centre_out minus
    the landing; the chain appends both.  The niche-D1 relay's 46 mrad
    congruence, window left on the axis: the landing quoted is the exact
    ray trace's."""
    import lumenairy as la
    from tests.support import niche_d1_relay as T
    gA, gB = T._relay_prescriptions()
    st = T._paraxial_state(gA, gB, T._TILT)
    x_exact = T._exact_chief_height(gA, gB, T._TILT, st['fd'])
    groups = [{'prescription': gA, 'gap_before': 0.0},
              {'prescription': gB, 'gap_before': T._GAP}]
    with pytest.raises(RuntimeError, match='NO measured sample') as ei:
        _quiet(CA.propagate_traced_carrier_chain, T._gauss_env(), groups,
               T._WL, T._DX, r_in=la.TiltedCarrier(np.inf, T._TILT, 0.0),
               ray_subsample=8, n_workers=1, final_distance=st['fd'],
               traced_kwargs=T._TKW, transport='sziklas',
               on_readout_clip='ignore',
               focus_readout=dict(dx_out=T._DXO, N_out=8,
                                  on_replica='ignore'))
    msg = str(ei.value)
    assert 'chain readout of a TiltedCarrier congruence' in msg, msg
    assert 'centre_out = (0.000000e+00, 0.000000e+00) m is an ABSOLUTE' in msg
    xt = float(msg.split('chief ray lands at (')[1].split(',')[0])
    assert xt == pytest.approx(x_exact, abs=1e-8), (xt, x_exact)


# ===========================================================================
# (iv)  the wrap witness on the stop plane
# ===========================================================================
def test_the_evanescent_fraction_reads_zero_on_a_beam_and_one_on_a_wrap(
        monkeypatch):
    """The witness itself, on fields whose answer is known: a Gaussian with
    no tilt and one tilted to sin 0.5 hold no evanescent power; tilted to sin
    2.0 (representable on a lambda/8 grid, impossible for a propagating beam)
    all of it is evanescent.  The per-axis marginal route (large grids) is a
    lower bound of the 2-D one and agrees on a single-axis tilt."""
    wl, d, n = 1.0e-6, 0.125e-6, 256
    x = _axis(n, d)
    X, Y = np.meshgrid(x, x)
    g = np.exp(-(X ** 2 + Y ** 2) / (4e-6) ** 2)
    for s, want in ((0.0, 0.0), (0.5, 0.0), (2.0, 1.0)):
        ev, nyq = CA._stop_plane_evanescent_fraction(
            g * np.exp(1j * 2 * np.pi / wl * s * X), d, d, wl)
        assert nyq == pytest.approx(4.0)
        assert ev == pytest.approx(want, abs=1e-6), (s, ev)
    monkeypatch.setattr(CA, '_WRAP_WITNESS_SPECTRAL_MAX_N', 64)   # marginal route
    ev_m, _ = CA._stop_plane_evanescent_fraction(
        g * np.exp(1j * 2 * np.pi / wl * 2.0 * X), d, d, wl)
    assert ev_m == pytest.approx(1.0, abs=1e-6)


def _wrap_case(tilt):
    """w 1 mm on R -20 mm, N 512 at 12 um: the default standoff contracts the
    co-moving grid to a 57 um half-period; a tilt moves the true landing to
    tilt * 20 mm."""
    wl, R = 1.064e-6, -20e-3
    env = _env(512, 12e-6, 1.0e-3, tilt=tilt, wl=wl)
    pd = {}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        F = CA.carrier_referenced_focus_readout(
            env, R, -R, wl, 12e-6, dx_out=0.25e-6, N_out=128,
            on_replica='ignore', transport='sziklas',
            on_focus_containment='warn', _period_out=pd)
    return F, pd, [str(r.message) for r in rec]


def test_a_wrapped_stop_plane_is_refused_and_its_containment_not_reported():
    """30 mrad: the true landing (0.6 mm) is 10 half-periods off the
    contracted grid.  Base: containment reported as a PASS on the
    alias and a quiet, wrong field.  Now: the witness reads ~1, the default
    refuses, and under 'warn' the containment is reported as None."""
    F, pd, msgs = _wrap_case(0.03)
    assert pd['stop_evanescent_frac'] > 0.99
    assert pd['containment_wrapped'] is True
    assert pd['containment'] is None and pd['containment_model'] is None
    assert any('WRAPPED' in m for m in msgs)
    with pytest.raises(RuntimeError, match='WRAPPED'):
        _quiet(CA.carrier_referenced_focus_readout,
               _env(512, 12e-6, 1.0e-3, tilt=0.03, wl=1.064e-6), -20e-3,
               20e-3, 1.064e-6, 12e-6, dx_out=0.25e-6, N_out=128,
               on_replica='ignore', transport='sziklas')


def test_an_unwrapped_stop_plane_reads_no_evanescent_power():
    """The same fixture on axis: witness ~1e-10, containment reported, the
    unwrapped centre on the grid."""
    F, pd, msgs = _wrap_case(0.0)
    assert pd['stop_evanescent_frac'] < 1e-8
    assert pd['containment_wrapped'] is False
    assert pd['containment'] is not None and pd['containment'] > 2.0
    assert pd['stop_centre_over_half'] < 0.01
    assert not any('WRAPPED' in m or 'OFF the stop-plane grid' in m
                   for m in msgs)


@pytest.mark.parametrize('tilt', [0.03, 0.0])
def test_under_ignore_the_witness_is_taken_and_vouches_for_the_containment(
        tilt):
    """Review F3 (r4).  No containment reading may be recorded without the
    witness that says whether it read the beam or its alias.  The witness is
    therefore taken under on_focus_containment='ignore' too, and the record
    is the one 'warn' writes, bit for bit: on the 30 mrad wrap the
    containment is None (wrapped True), on axis it is a number (wrapped
    False).  Nothing is disposed under 'ignore'.  FAILS on 6a5b5180, which
    skipped the witness under 'ignore' and recorded the 30 mrad stop plane's
    containment as a number read on the alias (wrapped None)."""
    wl, R = 1.064e-6, -20e-3
    env = _env(512, 12e-6, 1.0e-3, tilt=tilt, wl=wl)
    pds = {}
    for act in ('warn', 'ignore'):
        pds[act] = {}
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter('always')
            CA.carrier_referenced_focus_readout(
                env, R, -R, wl, 12e-6, dx_out=0.25e-6, N_out=128,
                on_replica='ignore', transport='sziklas',
                on_focus_containment=act, _period_out=pds[act])
        if act == 'ignore':
            assert not any('WRAPPED' in str(r.message) for r in rec)
    a, b = pds['ignore'], pds['warn']
    for k in ('stop_evanescent_frac', 'stop_nyquist_sin',
              'containment_wrapped', 'containment', 'containment_model'):
        assert a[k] == b[k], (k, a[k], b[k])
    if tilt:
        assert a['containment_wrapped'] is True
        assert a['containment'] is None and a['containment_model'] is None
    else:
        assert a['containment_wrapped'] is False
        assert a['containment'] is not None and a['containment'] > 2.0


def test_a_mild_wrap_is_warned_by_the_unwrapped_arm_and_not_refused():
    """(iv-b), record + warn only.  w 1 mm on R -20 mm, N 1024 at 12 um (a
    6.1-radius grid, so the containment floor is the absolute 1.0): 2 mrad
    moves the true landing 40 um, 1.57 half-widths off a 25 um stop
    half-width.  The witness reads 2.5e-6 and the measured containment passes
    ON THE ALIAS (1.82 against 1.0), so neither speaks; the centre predicted
    from the INPUT does, as a warning.  Read with the default (on-axis)
    window the leg RETURNS the folded spot and this warning is the only thing
    said -- the stated gap: between this arm and the 1e-2 witness a mild wrap
    is warned, not refused.  (On the narrower N 512 grid the 5 / 10 mrad
    cases read containment 2.05 / 1.11 under that grid's 2.39 relative floor
    and ARE refused -- by the PRE-EXISTING measured-containment guard,
    ``on_focus_containment``, identically on the base; this
    arm, which reads 1.71 / 3.42 there, only warns.)"""
    wl, R = 1.064e-6, -20e-3
    env = _env(1024, 12e-6, 1.0e-3, tilt=0.002, wl=wl)
    pd = {}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        CA.carrier_referenced_focus_readout(
            env, R, -R, wl, 12e-6, dx_out=0.25e-6, N_out=128,
            transport='sziklas', _period_out=pd)
    assert pd['stop_evanescent_frac'] < CA._FOCUS_READOUT_WRAP_WITNESS_TOL
    assert pd['containment'] > CA._FOCUS_READOUT_CONTAINMENT_MIN
    assert 1.3 < pd['stop_centre_over_half'] < 1.9, pd['stop_centre_over_half']
    assert any('OFF the stop-plane grid' in str(r.message) for r in rec)


def test_the_mild_wrap_was_silent_and_now_speaks_under_its_own_labels(
        monkeypatch):
    """The "was silent, now speaks" case.  w 1 mm on R -20 mm, N 1024 at
    12 um, 2 mrad off its carrier, every guard at its default.  Base: the
    call RETURNED with nothing said but the paraxial
    NOT-MEASURABLE note (containment 1.82 passing on the alias, window energy
    recorded and not disposed).  Now two record + warn arms speak, each under
    its OWN numerics-fingerprint label, and nothing refuses:
      * the unwrapped centre arm, 'focus_stop_centre_off_grid' (centre
        1.57 stop half-widths off the grid);
      * the low-side window-energy check, 'focus_window_energy_low' (the
        on-axis window holds ~4.4e-5 of the stop plane's power against the
        0.5 bar).
    Both stay silenced by the unchanged knob, on_focus_containment='ignore'."""
    notes = []
    real = CA._fpr.note_guard

    def spy(guard, *a, **k):
        notes.append(dict(guard=guard, fired=k.get('fired'),
                          disposition=k.get('disposition')))
        return real(guard, *a, **k)

    monkeypatch.setattr(CA._fpr, 'note_guard', spy)
    wl, R = 1.064e-6, -20e-3
    env = _env(1024, 12e-6, 1.0e-3, tilt=0.002, wl=wl)
    pd = {}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        F = CA.carrier_referenced_focus_readout(
            env, R, -R, wl, 12e-6, dx_out=0.25e-6, N_out=128,
            transport='sziklas', _period_out=pd)
    assert F is not None and np.all(np.isfinite(F))           # nothing refuses
    assert not [n for n in notes if n['fired'] and n['disposition'] == 'error']
    fired = {(n['guard'], n['disposition']) for n in notes if n['fired']}
    assert (CA._GUARD_LABEL_STOP_CENTRE_OFF_GRID, 'warn') in fired, fired
    assert (CA._GUARD_LABEL_WINDOW_ENERGY_LOW, 'warn') in fired, fired
    assert CA._GUARD_LABEL_STOP_CENTRE_OFF_GRID == 'focus_stop_centre_off_grid'
    assert CA._GUARD_LABEL_WINDOW_ENERGY_LOW == 'focus_window_energy_low'
    # A REGRESSION PIN, not a reference: 4.42e-5 is the value this code read
    # when the test was written.  No independent value exists for it -- the
    # ratio is taken on the stop plane this test is about, which is folded
    # (the beam sits 1.57 half-widths off the grid).  The assertion that
    # carries the physics is the next one: far below the 0.5 bar.
    assert pd['window_energy_frac'] == pytest.approx(4.42e-5, rel=0.05)
    assert pd['window_energy_frac'] < CA._FOCUS_READOUT_WINDOW_ENERGY_LOW
    msgs = [str(r.message) for r in rec]
    assert any('OFF the stop-plane grid' in m for m in msgs)
    assert any("of the stop plane's power (below" in m for m in msgs)
    # the knob is unchanged: 'ignore' silences both
    notes.clear()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        CA.carrier_referenced_focus_readout(
            env, R, -R, wl, 12e-6, dx_out=0.25e-6, N_out=128,
            transport='sziklas', on_focus_containment='ignore')
    assert not [n for n in notes if n['disposition'] == 'warn' and n['guard'] in (
        CA._GUARD_LABEL_STOP_CENTRE_OFF_GRID, CA._GUARD_LABEL_WINDOW_ENERGY_LOW)]
    assert not [r for r in rec if 'OFF the stop-plane grid' in str(r.message)
                or "of the stop plane's power (below" in str(r.message)]


# ===========================================================================
# (iii)  the window-energy check is two-sided
# ===========================================================================
def test_a_window_holding_almost_none_of_the_stop_plane_power_warns():
    """A 16 um window 30 um off a ~60 um spot holds 3.3 % of the stop
    plane's power; the base recorded the ratio and said nothing."""
    pd = {}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        CA.carrier_referenced_focus_readout(
            _env(), R_CONV, 40e-3, WL, DX, dx_out=0.5e-6, N_out=32,
            centre_out=(30e-6, 0.0), on_replica='ignore', _period_out=pd)
    assert pd['window_energy_frac'] < CA._FOCUS_READOUT_WINDOW_ENERGY_LOW
    assert any('holds only' in str(r.message) for r in rec)
    # ... a window on the spot does not
    pd = {}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        CA.carrier_referenced_focus_readout(
            _env(), R_CONV, 40e-3, WL, DX, dx_out=0.5e-6, N_out=128,
            _period_out=pd)
    assert pd['window_energy_frac'] > CA._FOCUS_READOUT_WINDOW_ENERGY_LOW
    assert not any('holds only' in str(r.message) for r in rec)


# ===========================================================================
# (vi)  the paraxial estimate has a validity range
# ===========================================================================
@pytest.mark.parametrize('frac, valid', [(0.3, True), (0.45, True),
                                         (0.6, False), (0.9, False)])
def test_the_paraxial_estimate_refuses_outside_its_validity_range(frac, valid):
    """The estimator reads directions from wrapped one-pixel increments; an
    envelope tilted to ``frac`` of the grid's Nyquist tilt is inside its
    range below _GAP_ENV_NYQUIST_FRAC and outside above it, where nothing is
    estimated (NaN, not measurable) instead of a folded landing fraction."""
    th = frac * WL / (2.0 * DX)
    m = CA._paraxial_readout_measure(_env(tilt=th), R_CONV, 40e-3, WL, DX, DX,
                                     window=(32e-6, 32e-6, th * 40e-3, 0.0))
    assert m['valid'] is valid
    # a uniform tilt puts EVERY increment at frac*pi: the power carried past
    # half Nyquist is all or nothing
    assert m['wrap_risk_frac'] == pytest.approx(0.0 if valid else 1.0,
                                                abs=1e-3)
    if valid:
        assert m['measurable'] and m['window_power_frac'] > 0.99
    else:
        assert not m['measurable'] and np.isnan(m['window_power_frac'])
        note = CA._paraxial_window_note('probe', m)
        assert 'Nyquist' in note and 'lands in' not in note


def test_the_window_note_says_it_is_an_estimate():
    """The pre-package text stated the estimate as a fact ("lands in the
    read-out tile (the tile holds almost only diffracted light)")."""
    m = CA._paraxial_readout_measure(_env(), R_CONV, 40e-3, WL, DX, DX,
                                     window=(4e-6, 4e-6, 200e-6, 0.0))
    assert not m['measurable'] and m['valid']
    note = CA._paraxial_window_note('probe', m)
    assert 'NOT MEASURABLE' in note and 'ESTIMATE' in note
    assert 'holds almost only diffracted light' not in note


def _out_of_range_read(action, pd=None):
    """The envelope tilted to 0.6 of the grid's Nyquist tilt (out of the
    estimator's range), read on its landing, every other guard 'ignore'."""
    th = 0.6 * WL / (2.0 * DX)
    return CA.carrier_referenced_focus_readout(
        _env(tilt=th), R_CONV, 40e-3, WL, DX, dx_out=0.5e-6, N_out=64,
        centre_out=(th * 40e-3, 0.0), on_paraxial_aberration=action,
        on_focus_containment='ignore', on_replica='ignore', _period_out=pd)


def test_an_estimate_out_of_its_range_is_refused_under_error_not_passed():
    """The envelope tilted to 0.6 of the grid's Nyquist tilt puts all of its
    power on one-pixel phase increments above 0.5 pi: outside the
    estimator's range.  With the range check alone (the previous head of
    this change) the predicted field error was NaN there, and ``NaN > tol``
    is False, so ``on_paraxial_aberration='error'`` returned as if the
    estimate had passed.  Now it refuses and says the estimate is OUT OF
    RANGE; under 'warn' the record carries None (never NaN) for every
    estimated quantity and the NOT MEASURABLE note is the warning.  The
    'warn' call is then refused by the empty-window check, and by nothing
    else: the beam lands 1.82 mm off axis against a 0.9 mm half-period, so
    the window holds no measured sample, and the refusal says that the
    predicted landing is itself outside the faithful zone and that the
    prediction is outside its own validity range (the same increments).

    THE BASE, executed (not derived): the base reads this field as IN range,
    a predicted field error of 4.33 % (power-weighted rms 0.0069 wave), so
    'error' refuses it as a paraxial aberration on that number, and 'warn'
    returns an all-zero field (its empty window was not refused)."""
    with pytest.raises(RuntimeError, match='OUT OF RANGE'):
        _quiet(_out_of_range_read, 'error')
    pd = {}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        with pytest.raises(RuntimeError, match='NO measured sample') as ei:
            _out_of_range_read('warn', pd)
    msg = str(ei.value)
    assert 'OUT OF RANGE' not in msg, msg
    assert 'itself OUTSIDE the faithful zone' in msg, msg
    assert 'OUTSIDE ITS VALIDITY RANGE' in msg, msg
    rp = pd['paraxial_readout']
    assert rp['valid'] is False
    for k in CA._PARAXIAL_ESTIMATE_KEYS:
        assert rp[k] is None, (k, rp[k])
    assert any('Nyquist' in str(r.message) and 'NOT MEASURABLE'
               in str(r.message) for r in rec)


# ===========================================================================
# (ii)  the single chain's capture statement
# ===========================================================================
_TKW = dict(on_undersample='silent', on_noncollimated='silent')


def _singlet():
    return {'name': 'p', 'aperture_diameter': 14e-3, 'thicknesses': [3e-3],
            'surfaces': [
                {'radius': 60e-3, 'glass_before': 'air',
                 'glass_after': 'N-BK7', 'conic': 0.0, 'radius_y': None,
                 'conic_y': None, 'aspheric_coeffs': None,
                 'aspheric_coeffs_y': None},
                {'radius': -60e-3, 'glass_before': 'N-BK7',
                 'glass_after': 'air', 'conic': 0.0, 'radius_y': None,
                 'conic_y': None, 'aspheric_coeffs': None,
                 'aspheric_coeffs_y': None}]}


def _chain(fr, **kw):
    """WP-B4's two-group relay (N 256, 60 um), read 8 mm after its exit."""
    x = _axis(256, 60e-6)
    X, Y = np.meshgrid(x, x)
    env = np.exp(-(X ** 2 + Y ** 2) / (4.5e-3) ** 2).astype(np.complex128)
    p = _singlet()
    groups = [{'prescription': p, 'gap_before': 20e-3},
              {'prescription': p, 'gap_before': 10e-3}]
    return _relay_wraps(lambda **k: CA.propagate_traced_carrier_chain(
        env, groups, 1.31e-6, 60e-6, r_in=60e-3, ray_subsample=16,
        n_workers=1, final_distance=8e-3, traced_kwargs=_TKW,
        final_leg='paraxial', focus_readout=fr, **k), **kw)


#: The relay's first gap (m 1.33, a window of 1.7 beam radii) wraps its
#: truncated edge: MEASURED 5.8e-3 .. 7.1e-3 against the input read as zero
#: outside its window, so on_comoving_window refuses the chain by default
#: (test_the_relay_is_refused_by_default).  The readout tests here are about
#: the readout's routing and records, not the field's accuracy, so they run
#: the relay under 'warn' with the warning and its reading asserted.
_RELAY_MEASURED = 5.8e-3


def _relay_wraps(call, **kw):
    kw.setdefault('on_comoving_window', 'warn')
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        r = call(**kw)
    hit = [w for w in wl if 'on_comoving_window' in str(w.message)]
    for w in wl:
        if w not in hit:
            warnings.warn_explicit(w.message, w.category, w.filename,
                                   w.lineno)
    if kw['on_comoving_window'] == 'warn':
        assert hit, 'the relay no longer wraps: retire _relay_wraps'
        reads = [g['wrap']['predicted'] for g in
                 la.numerics_fingerprint(r)['resolved']['gap_legs']
                 if g.get('wrap')]
        assert max(reads) >= _RELAY_MEASURED, reads
    return r


def test_the_relay_is_refused_by_default():
    """WP-B4's relay wraps at its first gap (5.8e-3 measured): the default
    chain refuses it, naming on_comoving_window."""
    with pytest.raises(RuntimeError, match='on_comoving_window'):
        _quiet(_chain, dict(dx_out=0.5e-6, N_out=64),
               on_comoving_window='error')


def test_the_single_chain_records_its_capture_and_warns_on_a_short_window():
    """The capture is recorded on EVERY readout and is the window power over
    the chain's exit power; a 32 um window on this ~mm beam holds 3e-5 of it
    and warns by default, 'error' refuses, 'ignore' is silent but records."""
    fr = dict(dx_out=0.5e-6, N_out=64)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        r = _chain(fr)
    s = r.stages[-1]
    p_out = float((np.abs(np.asarray(r.field)) ** 2).sum()) * 0.5e-6 ** 2
    p_exit = [st['power'] for st in r.stages if 'power' in st][-1]
    assert s['readout_power_out'] == pytest.approx(p_out, rel=1e-12)
    assert s['readout_power_exit'] == p_exit
    assert s['readout_capture'] == pytest.approx(p_out / p_exit, rel=1e-12)
    assert s['readout_capture'] < 1e-3
    assert any('readout window holds' in str(m.message) for m in rec)
    with pytest.raises(RuntimeError, match='readout window holds'):
        _quiet(_chain, fr, on_readout_clip='error')
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        r2 = _chain(fr, on_readout_clip='ignore')
    assert not any('readout window holds' in str(m.message) for m in rec)
    assert r2.stages[-1]['readout_capture'] == s['readout_capture']
    with pytest.raises(ValueError, match='readout_capture_tol'):
        _chain(fr, readout_capture_tol=0.0)


def test_single_and_multi_share_one_capture_statement():
    """A STRUCTURE CHECK (it reads signatures and the source's call graph;
    it runs no optics).  ONE implementation, same default and tolerance: both
    entry points' knobs default identically, both reach
    _readout_capture_verdict, and the multi tells its inner chains not to
    dispose the same ratio twice.  The behaviour of each entry point is
    checked by the tests that run them."""
    ps = inspect.signature(CA.propagate_traced_carrier_chain).parameters
    pm = inspect.signature(CA.propagate_traced_carrier_chain_multi).parameters
    for k in ('on_readout_clip', 'readout_capture_tol'):
        assert ps[k].default == pm[k].default, k
    src = pathlib.Path(CA.__file__).read_text(encoding='cp1252')
    funcs = {n.name: n for n in ast.walk(ast.parse(src))
             if isinstance(n, ast.FunctionDef)}

    def calls(fn):
        return {c.func.id for c in ast.walk(funcs[fn])
                if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
    assert '_readout_capture_verdict' in calls(
        'propagate_traced_carrier_chain_multi')
    assert '_readout_capture_verdict' in calls('_chain_readout_capture')
    assert '_chain_readout_capture' in calls('propagate_traced_carrier_chain')
    assert "on_readout_clip='ignore'" in ast.get_source_segment(
        src, funcs['propagate_traced_carrier_chain_multi'])


# ===========================================================================
# (v)  the K1 route bar, the saturated angle term, and the two routes'
#      agreement at the bar
# ===========================================================================
_ULP = float(np.nextafter(1.0, 2.0))


@pytest.mark.parametrize('k1, saturated, took, reason', [
    (0.5, False, True, 'representable'),
    (1.0, False, True, 'representable'),
    (_ULP, False, True, 'representable'),          # one ulp of rounding
    (1.0 + 1e-9, False, True, 'representable'),
    (1.0 + 3e-9, False, False, 'k1'),
    (0.5, True, False, 'angle_saturated'),         # odd N: edge below 1
    (1.0, True, False, 'angle_saturated'),         # even N at A == 0
    (_ULP, True, False, 'angle_saturated'),
    (1.0 + 3e-9, True, False, 'k1'),
    (41.4, True, False, 'k1'),                     # the relay: over, saturated
    (1.0 + 3e-9, None, False, 'k1'),               # not measured over the bar
])
def test_the_route_decision_table(k1, saturated, took, reason):
    """The one-step readout is taken only when K1 is within the bar's
    rounding tolerance (a tolerance for the float rounding of K1's two terms,
    ``_collins_k1_over_bar``) AND the angle term is not saturated.  A
    saturated angle term -- the measured angular support at the grid's
    Nyquist bin, true support unknown -- keeps the Sziklas readout under its
    own reason, whatever K1 reads; it is never decided by how K1 rounded.
    The Kelly sampling guard reads the same predicate (one definition)."""
    assert CA._collins_readout_route(k1, saturated) == (took, reason)
    assert CA._collins_k1_over_bar(k1) is (reason == 'k1')
    assert CA._COLLINS_READOUT_K1_BAR == 1.0
    assert CA._COLLINS_READOUT_K1_RTOL == 1e-9


@pytest.mark.parametrize('k1', [float('nan'), float('inf')])
def test_a_k1_that_is_not_a_number_is_over_the_bar(k1):
    """A NaN K1 is not a pass: the one predicate reads it as over the bar, so
    the route keeps the Sziklas readout under reason 'k1' and the Kelly guard
    reports it."""
    assert CA._collins_k1_over_bar(k1) is True
    assert CA._collins_readout_route(k1, False) == (False, 'k1')


def _relay_saturated_box(monkeypatch):
    """WP-B4's two-group relay at N 256 (the `_chain` fixture): its exit
    envelope's angular support is GRID-CLIPPED (verify-c3 pins its angle term
    at exactly 1.0).  Returns the exit array the chain hands the K1 reading,
    with its carrier, pitch and the measured angle term."""
    seen = {}
    real = CA._collins_readout_k1

    def _spy(env, R, z, wl, dx, dy):
        out = real(env, R, z, wl, dx, dy)
        seen.update(env=np.array(env), R=float(R), z=float(z), dx=float(dx),
                    wl=float(wl), k1=out)
        return out

    monkeypatch.setattr(CA, '_collins_readout_k1', _spy)
    r = _quiet(_chain, dict(dx_out=0.5e-6, N_out=64),
               on_collins_sampling='ignore', on_readout_clip='ignore')
    monkeypatch.setattr(CA, '_collins_readout_k1', real)
    seen['stage'] = r.stages[-1]
    _r, _r2, th_x, th_y = CA._collins_input_box(
        seen['env'], seen['dx'], seen['dx'], seen['wl'],
        CA._COLLINS_TAIL_FRAC)
    seen['angle'] = 2.0 * seen['dx'] * max(th_x, th_y) / seen['wl']
    seen['saturated'] = bool(
        CA._collins_angle_saturated(th_x, seen['env'].shape[-1], seen['dx'],
                                    seen['wl'])
        or CA._collins_angle_saturated(th_y, seen['env'].shape[-2],
                                       seen['dx'], seen['wl']))
    return seen


@pytest.mark.parametrize('k1', [1.0, _ULP, 1.0 + 1e-9])
def test_a_saturated_angle_term_at_the_bar_keeps_the_sziklas_readout(
        monkeypatch, k1):
    """K1 pinned AT the bar (exactly 1.0, one ulp over, the tolerance's
    edge) on a REAL grid-clipped exit envelope: the chain keeps the Sziklas
    readout and says why, 'angle_saturated'.  On the base (bar
    ``K1 <= 1.0``) K1 == 1.0 took the one-step readout -- the case this test
    FAILS on there behaviourally (run with the two keywords the base lacks
    removed); a K1 tolerance without the saturation condition would send all
    three there."""
    box = _relay_saturated_box(monkeypatch)
    assert box['saturated'] and box['angle'] == 1.0, box['angle']
    monkeypatch.setattr(CA, '_collins_readout_k1', lambda *a, **k: k1)
    r = _quiet(_chain, dict(dx_out=0.5e-6, N_out=64),
               on_collins_sampling='ignore', on_readout_clip='ignore')
    s = r.stages[-1]
    assert s['readout_route'] == 'sziklas', s['readout_route']
    assert s['readout_route_reason'] == 'angle_saturated', (
        s['readout_route_reason'])
    assert s['readout_route_k1'] == k1
    assert s['readout_route_angle_saturated'] is True


def test_k1_over_the_bar_keeps_its_reason_and_records_the_saturation(
        monkeypatch):
    """The relay unpatched: K1 far over the bar on a saturated box.  The
    reason stays 'k1' (a true statement: the true K1 can only be larger), and
    the saturation is recorded beside it, not lost."""
    box = _relay_saturated_box(monkeypatch)
    s = box['stage']
    assert box['saturated'] and box['angle'] == 1.0
    assert s['readout_route'] == 'sziklas'
    assert s['readout_route_reason'] == 'k1'
    assert s['readout_route_k1'] > 1.0 + 1e-9
    assert s['readout_route_angle_saturated'] is True


class _Routed(Exception):
    pass


def test_k1_exactly_one_from_a_saturated_box_at_the_focus_is_not_one_step(
        monkeypatch):
    """No spy on K1: the relay read at a final distance where ``A = 1 + z/R``
    is EXACTLY zero (the nearest float to -R whose ABCD A is 0.0), so the
    space term is exactly 0 and K1 is the saturated angle term, exactly 1.0
    on this even grid.  The readout the chain then calls is recorded and the
    call stopped there (the subject is the route, not the readout's own
    guards at the focus).  FAILS on the base behaviourally (run with the
    keywords the base lacks removed): its ``K1 <= 1.0`` sends this K1 to the
    one-step readout."""
    box = _relay_saturated_box(monkeypatch)
    assert box['saturated'] and box['angle'] == 1.0
    R = box['R']
    assert R < 0.0, R                                   # converging exit
    cands, up, down = [-R], -R, -R
    for _ in range(64):
        up, down = float(np.nextafter(up, np.inf)), float(
            np.nextafter(down, -np.inf))
        cands += [up, down]
    z = next((c for c in cands
              if CA._collins_envelope_abcd(R, c, np.inf)[0] == 0.0), None)
    assert z is not None, R
    called, k1s = [], []
    real_k1 = CA._collins_readout_k1

    def _k1(*a, **k):
        out = real_k1(*a, **k)
        k1s.append(out)
        return out

    def _one_step(*a, **k):
        called.append('collins')
        raise _Routed

    def _sziklas(*a, **k):
        called.append('sziklas')
        raise _Routed

    monkeypatch.setattr(CA, '_collins_readout_k1', _k1)
    monkeypatch.setattr(CA, '_collins_focus_readout', _one_step)
    monkeypatch.setattr(CA, 'carrier_referenced_focus_readout', _sziklas)
    x = _axis(256, 60e-6)
    X, Y = np.meshgrid(x, x)
    env = np.exp(-(X ** 2 + Y ** 2) / (4.5e-3) ** 2).astype(np.complex128)
    p = _singlet()
    # the relay wraps at its first gap (_RELAY_MEASURED): run under 'warn',
    # the warning asserted (the subject is the readout's route)
    with pytest.warns(RuntimeWarning, match='on_comoving_window'):
        with pytest.raises(_Routed):
            CA.propagate_traced_carrier_chain(
                env, [{'prescription': p, 'gap_before': 20e-3},
                      {'prescription': p, 'gap_before': 10e-3}],
                1.31e-6, 60e-6, r_in=60e-3, ray_subsample=16, n_workers=1,
                final_distance=z, traced_kwargs=_TKW, final_leg='paraxial',
                focus_readout=dict(dx_out=0.5e-6, N_out=64),
                on_collins_sampling='ignore', on_readout_clip='ignore',
                on_comoving_window='warn')
    assert k1s == [1.0], k1s
    assert called == ['sziklas'], called


# ---------------------------------------------------------------------------
# the Kelly K1 sampling guard: the same explicit condition
# ---------------------------------------------------------------------------
_R_P2 = -2.0 ** -5          # 1/R exact, so A = 1 + z/R is exactly 0 at z = -R
_DX_P2 = 2.0 ** -17         # 7.63 um: the Nyquist frequency 1/(2 dx) = 2^16 is
#                             exact, so the angle term 2 dx theta / lambda of a
#                             saturated box is exactly 1.0 (not 1 + 1 ulp)


def _rippled(n=N, dx=_DX_P2, w=W_IN, ripple=1e-2):
    """The Gaussian with a 1 % checkerboard ripple: a spectral line AT the
    grid's Nyquist bin on both axes, ~1e-4 of the power (above the 1e-6 tail
    the support is measured at), so the angle term is saturated."""
    i = np.arange(n)
    chk = np.where((i[:, None] + i[None, :]) % 2 == 0, 1.0, -1.0)
    return _env(n, dx, w) * (1.0 + ripple * chk)


def _kelly_read(env, action, notes=None, monkeypatch=None):
    if notes is not None:
        real = CA._fpr.note_guard

        def spy(guard, *a, **k):
            notes.append(dict(guard=guard, fired=k.get('fired'),
                              disposition=k.get('disposition')))
            return real(guard, *a, **k)
        monkeypatch.setattr(CA._fpr, 'note_guard', spy)
    return CA._collins_focus_readout(
        env, _R_P2, -_R_P2, WL, _DX_P2, _DX_P2, dx_out=1.0e-6, N_out=64,
        on_replica='ignore', on_collins_sampling=action, fn='probe')


def test_the_kelly_guard_does_not_pass_a_saturated_box_on_float_equality(
        monkeypatch):
    """At ``A = 0`` exactly the space term is 0 and K1 is the angle term; a
    rippled envelope's spectrum reaches the Nyquist bin, so on this even
    grid (power-of-two pitch) K1 reads EXACTLY 1.0 and ``K1 > 1`` passed it.  It is now a
    violation of its own kind ('angle_saturated' in the message, fingerprint
    label 'collins_angle_saturated' when it is the only one), disposed by the
    same on_collins_sampling.  An unsaturated Gaussian at the same A = 0 is
    silent.  FAILS on the base behaviourally (no refusal, no warning)."""
    env = _rippled()
    assert CA._collins_envelope_abcd(_R_P2, -_R_P2, np.inf)[0] == 0.0
    k1 = CA._collins_readout_k1(env, _R_P2, -_R_P2, WL, _DX_P2, _DX_P2)
    assert k1 == 1.0, k1
    th = CA._collins_input_box(env, _DX_P2, _DX_P2, WL,
                               CA._COLLINS_TAIL_FRAC)[2:]
    assert all(CA._collins_angle_saturated(t, N, _DX_P2, WL) for t in th)
    with pytest.raises(RuntimeError, match='angle_saturated'):
        _kelly_read(env, 'error')
    notes = []
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        F = _kelly_read(env, 'warn', notes, monkeypatch)
    assert np.all(np.isfinite(np.asarray(F)))
    assert any('SATURATED angle term' in str(m.message) for m in rec)
    fired = {(n['guard'], n['disposition']) for n in notes if n['fired']}
    assert (CA._GUARD_LABEL_COLLINS_ANGLE_SATURATED, 'warn') in fired, fired
    assert CA._GUARD_LABEL_COLLINS_ANGLE_SATURATED == 'collins_angle_saturated'
    # the control: unsaturated, same A = 0, silent under 'error'
    g = _env(N, _DX_P2, W_IN)
    assert CA._collins_readout_k1(g, _R_P2, -_R_P2, WL, _DX_P2, _DX_P2) < 0.5
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        _kelly_read(g, 'error')
    assert not [m for m in rec
                if 'chirp-Z stage is under-sampled' in str(m.message)]


def _gauss_q_field(x, R, w, z, wl):
    """Analytic Fresnel field of the Gaussian envelope ``exp(-r^2/w^2)`` on
    the carrier ``R`` after ``z`` (this library's q convention)."""
    k = 2.0 * np.pi / wl
    q0 = 1.0 / (1.0 / R - 2j / (k * w * w))
    q = q0 + z
    rr2 = x[None, :] ** 2 + x[:, None] ** 2
    return (q0 / q) * np.exp(-1j * k * rr2 / (2.0 * q))


@pytest.mark.parametrize('dx', [12.5e-6, 13.0e-6])
def test_the_two_routes_agree_by_profile_either_side_of_k1_one(dx):
    """A route switch at one ulp is harmless only if both sides return the
    same field.  w 0.4 mm on R -20 mm read 10 mm on, N 512: K1 = 0.977 at
    12.5 um and 1.018 at 13.0 um -- the bar between them.  The one-step
    (Collins) and the Sziklas readouts, called as the chain calls them, are
    compared with the ANALYTIC Gaussian and with each other by PROFILE: the
    |E| cut through the peak and the enclosed energy at 50-380 um.  Measured:
    |E| cut relL2 <= 1.6e-5 (Collins) / 5.9e-6 (Sziklas) against the oracle,
    enclosed energy within 5e-6, routes within 2.5e-5 of each other."""
    wl, R, w, z, n, no, dxo = 1.31e-6, -20e-3, 0.4e-3, 10e-3, 512, 512, 1.5e-6
    env = _env(n, dx, w, wl=wl)
    k1 = CA._collins_readout_k1(env, R, z, wl, dx, dx)
    assert (k1 < 1.0) == (dx < 12.8e-6), k1
    Fc = np.asarray(_quiet(CA._collins_focus_readout, env, R, z, wl, dx, dx,
                           dx_out=dxo, N_out=no, fn='probe'))
    Fs = np.asarray(_quiet(CA.carrier_referenced_focus_readout, env, R, z, wl,
                           dx, dx_out=dxo, N_out=no, transport='sziklas',
                           on_field_kind='ignore'))
    ax = _axis(no, dxo)
    ref = _gauss_q_field(ax, R, w, z, wl)
    iy = int(np.argmax(np.abs(ref).max(axis=1)))
    rr = np.hypot(*np.meshgrid(ax, ax))
    Ir = np.abs(ref) ** 2
    for F in (Fc, Fs):
        cut, cut_r = np.abs(F[iy]), np.abs(ref[iy])
        assert np.linalg.norm(cut - cut_r) / np.linalg.norm(cut_r) < 1e-4
        I = np.abs(F) ** 2
        for r_um in (50, 100, 200, 300, 380):
            m = rr <= r_um * 1e-6
            assert abs(I[m].sum() - Ir[m].sum()) / Ir.sum() < 1e-4, r_um
    a, b = np.abs(Fc), np.abs(Fs)
    assert np.linalg.norm(a - b) / np.linalg.norm(b) < 1e-4


# ===========================================================================
# (vii)  which arm of the niche-D1 relay is right: an INDEPENDENT reference
# ===========================================================================
#: on_gap_spread='warn' (s1-gap-guard) for the scalar arm's readout claims.
#: By default the gap guard refuses the free-space leg into gB (envelope-spread
#: fraction 0.93 against F(N_w) 0.39), and that refusal is true in outcome:
#: the leg measures 4.27 % in field against the exact leg.  The error comes
#: through the co-moving step's envelope law (unchanged at 4.27 % with the
#: envelope Fourier-upsampled x2), not through the sampling the spread guard
#: reads.  'warn' lets the chain reach the readout these tests are about.
#: ... and the window guard: the scalar arm's leg into gB reads 1.5e-3
#: (measured 6.3e-4, a near-bar refusal) and is refused by on_comoving_window
#: once the gap knob is at 'warn'; this arm's subject is the readout's
#: refusal, so it runs that leg under 'warn' too
_D1_GAP_SPREAD_WARN = {'on_gap_spread': 'warn', 'on_comoving_window': 'warn'}


def _assert_d1_gap_refusal(exc):
    """The default refusal of the D1 scalar arm: the gap guard, at the leg
    into gB, with a complete record of that leg."""
    msg = str(exc)
    assert 'free-space leg into groups[1] (gB)' in msg, msg[:300]
    legs = exc.numerics_fingerprint['resolved']['gap_legs']
    rec = [g for g in legs if g['where'].startswith('groups[1]')][-1]
    assert rec['refused_by'] == 'on_gap_spread', rec
    assert rec['verdict_spread'] == 'refuse', rec
    assert rec['env_nyq_frac'] > rec['spread_F'], rec


def _d1_ray_asm_reference(T, h=40e-6, d=3e-6, n_out=1024):
    """Exact real-surface ray trace of the 46 mrad Gaussian from the input
    plane to gB's back vertex (geometric optics inside the relay: the input
    beam's Rayleigh range pi w^2/lambda = 2.4 m is 77x the 31 mm relay), the
    exit-plane field from ray-tube flux conservation (|E|^2 N dA conserved)
    and the optical path (plane-wave seed k L x0), resampled onto a uniform
    grid (smooth residual phase OPL + distance-to-image interpolated, the
    converging sphere restored analytically), then ONE exact band-limited
    angular-spectrum step over fd onto the chain's readout tile.  No carrier,
    envelope, co-moving grid, traced element or readout of the chain is used.

    CONVERGENCE (measured once, 2026-12-09, by a development script that is
    not part of this repository; not asserted here): this setting (ray pitch
    40 um, grid 3 um) against 20 um / 2 um differs by 2.4e-4 (complex, scale
    fitted) and 2.9e-4 in |E|; the transform step agrees with a direct first
    Rayleigh-Sommerfeld sum on 17 cut points to 1.2e-7; exit-plane power /
    launched flux 0.99995."""
    from scipy.interpolate import LinearNDInterpolator
    from lumenairy.propagators.mft import angular_spectrum_propagate_mft
    from lumenairy.raytrace import RayBundle, trace
    gA, gB = T._relay_prescriptions()
    st = T._paraxial_state(gA, gB, T._TILT)
    fd = st['fd']
    x_img = T._exact_chief_height(gA, gB, T._TILT, fd)
    t = np.arange(-3.6 * T._W_IN, 3.6 * T._W_IN + 0.5 * h, h)
    X0, Y0 = np.meshgrid(t, t)
    n0 = X0.size
    N_in = np.sqrt(1.0 - T._TILT ** 2)
    rb = RayBundle(x=X0.ravel().copy(), y=Y0.ravel().copy(), z=np.zeros(n0),
                   L=np.full(n0, T._TILT), M=np.zeros(n0),
                   N=np.full(n0, N_in), wavelength=T._WL,
                   alive=np.ones(n0, bool), opd=T._TILT * X0.ravel().copy())
    ir = trace(rb, T._relay_surfaces(gA, gB, 0.0), T._WL,
               output_filter='last').image_rays
    xp = np.asarray(ir.x).reshape(X0.shape)
    yp = np.asarray(ir.y).reshape(X0.shape)
    Np = np.asarray(ir.N).reshape(X0.shape)
    opl = np.asarray(ir.opd).reshape(X0.shape)
    J = np.abs(np.gradient(xp, h, axis=1) * np.gradient(yp, h, axis=0)
               - np.gradient(xp, h, axis=0) * np.gradient(yp, h, axis=1))
    A_in = np.exp(-(X0 ** 2 + Y0 ** 2) / T._W_IN ** 2)
    ok = (np.asarray(ir.alive).reshape(X0.shape) & np.isfinite(xp)
          & np.isfinite(opl) & (A_in > 1e-7))
    A_P = A_in * np.sqrt(N_in / (Np * J))
    phi = T._K0 * (opl + np.sqrt((xp - x_img) ** 2 + yp ** 2 + fd ** 2))
    xg0 = float(np.round(np.sum(xp[ok] * A_in[ok] ** 2)
                         / np.sum(A_in[ok] ** 2) / d) * d)
    ng = int(2 * np.ceil(4.2e-3 / d))
    xg = (np.arange(ng) - ng // 2) * d
    XG, YG = np.meshgrid(xg + xg0, xg)
    ia = LinearNDInterpolator(np.column_stack([xp[ok], yp[ok]]), A_P[ok],
                              fill_value=0.0)
    ip = LinearNDInterpolator(ia.tri, phi[ok], fill_value=0.0)
    E_P = ia(XG, YG) * np.exp(1j * (ip(XG, YG) - T._K0 * np.sqrt(
        (XG - x_img) ** 2 + YG ** 2 + fd ** 2)))
    tile = angular_spectrum_propagate_mft(E_P, fd, T._WL, d, T._DXO, n_out,
                                          centre_out=(x_img - xg0, 0.0))
    return np.asarray(tile), x_img, fd


def test_the_d1_tilted_arm_matches_an_independent_reference_and_the_scalar_arm_is_refused(
        monkeypatch):
    """(vii).  The same 46 mrad Gaussian through the niche-D1 relay, read on
    the same 1024 x 0.4 um tile at the exact chief-ray landing, against the
    independent exact-ray + angular-spectrum reference above, BY PROFILE (the
    |E| cut through the reference peak, lobes included).

    * TILTED arm (TiltedCarrier, the chain's own fixture settings,
      ray_subsample 8): read by default, cut |E| relL2 <= 0.03, and its exit
      envelope's angle term is NOT saturated.
    * SCALAR arm (untilted carrier, historical remap_interp='phasor',
      ray_subsample 8):
      the exit envelope handed to the route condition has K1 = 1 + 1 ulp with
      a SATURATED angle term (its angular support reaches the grid's Nyquist
      bin), so the default readout is the Sziklas one, reason
      'angle_saturated', and that refuses a WRAPPED stop plane.  Nothing is
      returned.

    What the one-step form WOULD have returned, had a K1 tolerance without
    the saturation condition let it run, is read here by calling it directly on the very array
    the chain handed the route condition: against the reference it is wrong,
    cut |E| relL2 >= 0.2 with a lobe >= 0.15 of the peak 70 um EITHER side,
    where the reference has < 1e-3 (measured: relL2 0.326, peak 0.797, power
    0.861 of the reference's; EE at 25 um 0.764 against 0.991).  The direct
    read is the OBJECT under test here, not a reference for the scalar arm:
    the assertion is that the field the one-step route would have delivered
    differs from the independent reference, which holds whatever the cause.
    WHICH part -- the mis-referenced carrier or the read of a box whose angle
    term is clipped -- puts the lobes there is NOT asserted: that would need a
    faithful read of a saturated box, which this grid does not give (the
    earlier "the wrong carrier lays ghost lobes" attribution is withdrawn).

    The scalar arm is in two parts: with every default the chain is refused
    earlier, at the free-space leg into gB, by the gap guard
    (``on_gap_spread``; see ``_D1_GAP_SPREAD_WARN``); with that knob at
    ``'warn'`` it reaches the WRAPPED refusal above."""
    import lumenairy as la
    from tests.support import niche_d1_relay as T
    ref, x_img, fd = _d1_ray_asm_reference(T)
    gA, gB = T._relay_prescriptions()
    groups = [{'prescription': gA, 'gap_before': 0.0},
              {'prescription': gB, 'gap_before': T._GAP}]
    fr = dict(dx_out=T._DXO, N_out=1024, centre_out=(x_img, 0.0),
              on_replica='ignore')
    kw = dict(ray_subsample=8, n_workers=1, final_distance=fd,
              focus_readout=fr, on_readout_clip='ignore')
    tilted = _quiet(CA.propagate_traced_carrier_chain, T._gauss_env(), groups,
                    T._WL, T._DX, r_in=la.TiltedCarrier(np.inf, T._TILT, 0.0),
                    traced_kwargs=T._TKW, **kw)
    assert tilted.stages[-1]['readout_route_angle_saturated'] is False
    x = _axis(T._N, T._DX)
    scalar_in = T._gauss_env() * np.exp(1j * T._K0 * T._TILT * x[None, :])
    # (i) every default: refused at the leg into gB by the gap guard
    with pytest.raises(RuntimeError, match=r'\(on_gap_spread\)') as ei:
        _quiet(CA.propagate_traced_carrier_chain, scalar_in, groups, T._WL,
               T._DX, r_in=np.inf, traced_kwargs=T._TKW_SCALAR,
               on_multi_congruence='warn', **kw)
    _assert_d1_gap_refusal(ei.value)
    # (ii) the gap knob at 'warn': the readout refusal this test is about
    kw.update(_D1_GAP_SPREAD_WARN)
    seen = []
    real = CA._collins_readout_k1

    def _spy(env, R, z, wl, dx, dy):
        k1 = real(env, R, z, wl, dx, dy)
        seen.append((np.array(env), R, z, wl, dx, dy, k1))
        return k1
    monkeypatch.setattr(CA, '_collins_readout_k1', _spy)
    with pytest.raises(RuntimeError, match='WRAPPED') as ei:
        _quiet(CA.propagate_traced_carrier_chain, scalar_in,
               groups, T._WL, T._DX, r_in=np.inf,
               traced_kwargs=T._TKW_SCALAR, on_multi_congruence='warn',
               **kw)
    monkeypatch.setattr(CA, '_collins_readout_k1', real)
    assert "reason 'angle_saturated'" in str(ei.value)
    assert seen, 'the route condition never read K1'
    env, R, z, wl, dx, dy, k1 = seen[-1]
    assert 1.0 < k1 <= 1.0 + 1e-9, k1
    assert CA._collins_readout_angle_saturated(env, wl, dx, dy) is True
    scalar = _quiet(CA._collins_focus_readout, env, R, z, wl, dx, dy,
                    dx_out=T._DXO, N_out=1024, centre_out=(x_img, 0.0),
                    on_replica='ignore', on_collins_sampling='ignore',
                    fn='d1_one_step_direct')
    Ir = np.abs(ref) ** 2
    iy, ix = np.unravel_index(int(np.argmax(Ir)), Ir.shape)
    cut_r = np.abs(ref[iy])
    pk_r = float(cut_r.max())
    j70 = int(round(70e-6 / T._DXO))

    def lobes(cut):
        pk = float(cut.max())
        ip = int(np.argmax(cut))
        return [float(cut[max(j - 25, 0):j + 26].max()) / pk
                for j in (ip - j70, ip + j70)]

    def rel(cut):
        return float(np.linalg.norm(cut - cut_r) / np.linalg.norm(cut_r))
    assert max(lobes(cut_r)) < 1e-3, lobes(cut_r)
    cut_t = np.abs(np.asarray(tilted.field)[iy])
    cut_s = np.abs(np.asarray(scalar)[iy])
    assert rel(cut_t) <= 0.03, (rel(cut_t), lobes(cut_t), pk_r)
    assert rel(cut_s) >= 0.2, rel(cut_s)
    assert min(lobes(cut_s)) >= 0.15, lobes(cut_s)


# ===========================================================================
# the niche-D1 relay itself (three chain runs)
# ===========================================================================
def test_the_d1_scalar_arm_is_refused_with_its_route_reason_never_returned_empty():
    """The configuration that delivered an identically zero field.  It is now
    REFUSED on every route, and each refusal names why the one-step readout
    did not run (a refusal raises before the stage record is written, so the
    route facts the record would carry are appended to the message):

    * default: K1 = 1 + 1 ulp with a saturated angle term -> the Sziklas
      readout, reason 'angle_saturated'; its stop plane is 0.9999 evanescent
      and is refused as WRAPPED;
    * ``on_focus_containment='ignore'`` (a Sziklas-only key, so the reason is
      'sziklas_only_key'; the saturation is still measured and named): the
      wrap witness is the containment reading's, so the window is reached and
      holds NO measured sample -- refused;
    * ``transport='sziklas'``: refused as WRAPPED, and nothing is appended
      (the keyword chose the route; that transport's records and messages are
      unchanged).

    (Why the one-step form is not the answer either: see the test above --
    on this box it returns a field 0.326 off the independent reference.)

    With every default the chain does not reach the readout: the gap guard
    refuses the free-space leg into gB first (``on_gap_spread``; see
    ``_D1_GAP_SPREAD_WARN``).  The three readout refusals above run with that
    knob at ``'warn'``."""
    from tests.support import niche_d1_relay as T
    gA, gB = T._relay_prescriptions()
    st = T._paraxial_state(gA, gB, T._TILT)
    x_exact = T._exact_chief_height(gA, gB, T._TILT, st['fd'])
    groups = [{'prescription': gA, 'gap_before': 0.0},
              {'prescription': gB, 'gap_before': T._GAP}]
    x = _axis(T._N, T._DX)
    scalar_in = T._gauss_env() * np.exp(1j * T._K0 * T._TILT * x[None, :])
    fr = dict(dx_out=T._DXO, N_out=1024, centre_out=(x_exact, 0.0),
              on_replica='ignore')
    kw = dict(r_in=np.inf, ray_subsample=8, n_workers=1,
              final_distance=st['fd'], traced_kwargs=T._TKW_SCALAR,
              on_multi_congruence='warn', on_readout_clip='ignore')
    # every default: refused at the leg into gB by the gap guard
    with pytest.raises(RuntimeError, match=r'\(on_gap_spread\)') as ei:
        _quiet(CA.propagate_traced_carrier_chain, scalar_in, groups, T._WL,
               T._DX, focus_readout=fr, **kw)
    _assert_d1_gap_refusal(ei.value)
    kw.update(_D1_GAP_SPREAD_WARN)
    with pytest.raises(RuntimeError, match='WRAPPED') as ei:
        _quiet(CA.propagate_traced_carrier_chain, scalar_in, groups, T._WL,
               T._DX, focus_readout=fr, **kw)
    msg = str(ei.value)
    assert "readout route on transport='collins': Sziklas" in msg
    assert "reason 'angle_saturated'" in msg
    assert 'angle term saturated: True' in msg
    assert 'NOT taken because its K1 angle term is saturated' in msg
    k1 = float(msg.split('one-step K1 = ')[1].split(',')[0])
    assert 1.0 < k1 <= 1.0 + 1e-9, k1
    with pytest.raises(RuntimeError, match='NO measured sample') as ei:
        _quiet(CA.propagate_traced_carrier_chain, scalar_in, groups, T._WL,
               T._DX, focus_readout=dict(fr, on_focus_containment='ignore'),
               **kw)
    msg = str(ei.value)
    assert "reason 'sziklas_only_key'" in msg
    assert 'angle term saturated: True' in msg
    assert 'one-step K1' not in msg
    with pytest.raises(RuntimeError, match='WRAPPED') as ei:
        _quiet(CA.propagate_traced_carrier_chain, scalar_in, groups, T._WL,
               T._DX, focus_readout=fr, transport='sziklas', **kw)
    assert 'readout route on' not in str(ei.value)


# ===========================================================================
# r4: review F1 -- one empty window does not abort a call that reads several
# ===========================================================================
#: The 'far' congruence's tilt.  MEASURED (r4, 2026-12-11) on this relay at
#: its paraxial image plane, readout_tile=None: at the relay's own 46 mrad the
#: far chief ray lands 1.78 mm off the common centre, INSIDE the readout's
#: 1.92 mm half-period, so its window is measured (dark: power_out ~5e-23);
#: at 80 mrad it lands 3.10 mm off, 1.17 mm beyond the half-period, and the
#: window holds NO measured sample.  (At 120 mrad the beam no longer fits
#: the co-moving grid at the second group.)
_F1_FAR_TILT = 0.08


def _d1_multi_specs(which):
    """The niche-D1 relay read at its paraxial image plane: 'near' on an
    untilted carrier lands on the axis; 'far' on an 80 mrad TiltedCarrier
    lands 3.1 mm off it, beyond the readout's half-period from the common
    centre (see _F1_FAR_TILT)."""
    import lumenairy as la
    from tests.support import niche_d1_relay as T
    env = T._gauss_env()
    out = []
    if 'near' in which:
        out.append({'field': env, 'name': 'near', 'carrier': np.inf})
    if 'far' in which:
        out.append({'field': env, 'name': 'far',
                    'carrier': la.TiltedCarrier(np.inf, _F1_FAR_TILT, 0.0)})
    return out


def _d1_multi(which, **kw):
    import lumenairy as la
    from tests.support import niche_d1_relay as T
    gA, gB = T._relay_prescriptions()
    st = T._paraxial_state(gA, gB, T._TILT)
    groups = [{'prescription': gA, 'gap_before': 0.0},
              {'prescription': gB, 'gap_before': T._GAP}]
    kw.setdefault('readout_tile', None)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        res = la.propagate_traced_carrier_chain_multi(
            _d1_multi_specs(which), groups, T._WL, T._DX,
            output_grid=dict(dx_out=T._DXO, N_out=64),
            final_distance=st['fd'], ray_subsample=8, n_workers=1,
            traced_kwargs=T._TKW, final_leg='paraxial', on_replica='ignore',
            **kw)
    return res, [str(r.message) for r in rec]


@pytest.fixture(scope='module')
def _d1_near_alone():
    return _d1_multi(('near',))[0]


@pytest.mark.parametrize('tile', [None, 'auto'])
def test_one_empty_congruence_window_does_not_abort_the_multi_chain(
        _d1_near_alone, tile):
    """Review F1 (r4).  readout_tile=None, and 'auto' when the sized window
    stays the whole common grid, keep every congruence's window on the
    common grid's centre; the 'far' congruence's readout frame follows its
    chief ray 3.1 mm away, so its window holds NO measured sample.  That is
    the 'far' congruence's verdict, not the call's: it contributes nothing
    (the field is the 'near' congruence's alone, bit for bit), is reported
    clipped = 1 and NOT measured (None, never a zero that reads as a
    reading), and the clip warning names it.  FAILS on 6a5b5180, where the
    whole call raised the readout's refusal.  On the base (94e073b8) the
    call returned with the 'far' record holding zeros (power_out 0.0,
    capture 0.0, clipped 0.0), which read as a measurement of a dark tile."""
    res, msgs = _d1_multi(('near', 'far'), readout_tile=tile)
    near, far = res.congruences
    assert near['measured'] is True and far['measured'] is False
    assert far['clipped'] == 1.0
    for k in ('readout_period', 'power_exit', 'power_out', 'throughput',
              'capture', 'stages'):
        assert far[k] is None, (k, far[k])
    assert far['power_in'] > 0.0
    assert np.array_equal(np.asarray(res.field),
                          np.asarray(_d1_near_alone.field))
    assert near['power_out'] == _d1_near_alone.congruences[0]['power_out']
    hit = [m for m in msgs if "congruence 'far'" in m
           and 'NO measured sample' in m]
    assert hit and 'NOT MEASURED' in hit[0], msgs


def test_a_multi_call_with_no_measured_congruence_still_refuses():
    """If NO congruence is measured the common grid would be zeros that read
    as a dark measurement, so the readout's refusal stands (K == 1 keeps
    reducing to the single chain)."""
    with pytest.raises(RuntimeError, match='NO measured sample'):
        _d1_multi(('far',))


def test_the_worker_path_records_an_empty_congruence_like_the_serial_path(
        _d1_near_alone):
    """The same call through congruence_workers=2: the worker returns the
    refusal as a value and the parent records it exactly as the serial
    path does."""
    ser, _ = _d1_multi(('near', 'far'))
    par, _ = _d1_multi(('near', 'far'), congruence_workers=2,
                       congruence_worker_min_free_gb=0.0)
    assert np.array_equal(np.asarray(par.field), np.asarray(ser.field))
    for a, b in zip(par.congruences, ser.congruences):
        for k in ('measured', 'clipped', 'power_out', 'capture',
                  'readout_period'):
            assert a[k] == b[k], (k, a[k], b[k])


def test_one_empty_frame_does_not_abort_the_frames_call():
    """Review F1 (r4), the frames entry point: the window 5 mm off holds NO
    measured sample.  Its frame is None (not zeros), its period dict says
    measured False / clipped 1.0, a warning names it, and the on-axis frame
    and its dict are bit-identical to the per-window call's.  The per-window
    call still refuses.  FAILS on 6a5b5180 (the whole call raised); on the
    base the far frame came back as zeros."""
    env = _env()
    E_full = CA.carrier_referenced_reconstruct(env, R_CONV, WL, DX)
    kw = dict(dx_out=0.5e-6, N_out=32, on_replica='ignore',
              on_field_kind='ignore')
    pds = [{}, {}]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        Fs = CA.carrier_referenced_exact_focus_readout_frames(
            E_full, R_CONV, 40e-3, WL, DX, centres_out=[(0.0, 0.0),
                                                        (5e-3, 0.0)],
            _period_out=pds, **kw)
    assert Fs[1] is None
    assert pds[1]['measured'] is False and pds[1]['clipped'] == 1.0
    assert any('window 1' in str(r.message)
               and 'NO measured sample' in str(r.message) for r in rec)
    pd0 = {}
    F0 = _quiet(CA.carrier_referenced_exact_focus_readout, E_full, R_CONV,
                40e-3, WL, DX, centre_out=(0.0, 0.0), _period_out=pd0, **kw)
    assert np.array_equal(np.asarray(Fs[0]), np.asarray(F0))
    assert pds[0] == pd0
    with pytest.raises(RuntimeError, match='NO measured sample'):
        _quiet(CA.carrier_referenced_exact_focus_readout, E_full, R_CONV,
               40e-3, WL, DX, centre_out=(5e-3, 0.0), **kw)


# ===========================================================================
# r4: review F4 -- the empty-window message
# ===========================================================================
def test_an_off_axis_beam_on_an_untilted_carrier_is_not_told_to_centre_on_it():
    """Review F4 (r4).  30 mrad off its UNTILTED carrier, read 40 mm on: the
    beam lands 1.2 mm off axis, outside the Sziklas readout's 0.9 mm
    faithful half-period, so a window centred ON the beam is still empty.
    The message says the landing itself is outside the zone and points at a
    TiltedCarrier; it no longer says to centre the window on the beam.  The
    increments sit at 0.4 pi, inside the prediction's validity range, so no
    validity note.  6a5b5180 said "(centred on the beam)"."""
    th = 0.03
    with pytest.raises(RuntimeError, match='NO measured sample') as ei:
        _quiet(CA.carrier_referenced_focus_readout, _env(tilt=th), R_CONV,
               40e-3, WL, DX, dx_out=0.5e-6, N_out=32,
               centre_out=(th * 40e-3, 0.0), on_replica='ignore',
               transport='sziklas', on_focus_containment='ignore',
               on_paraxial_aberration='ignore')
    msg = str(ei.value)
    assert 'itself OUTSIDE the faithful zone' in msg, msg
    assert 'centred on the beam' not in msg
    assert 'own TiltedCarrier' in msg
    assert 'OUTSIDE ITS VALIDITY RANGE' not in msg
    bx = float(msg.split('The beam is predicted at (')[1].split(',')[0])
    assert bx == pytest.approx(th * 40e-3, rel=0.02), bx


def test_a_beam_inside_the_zone_is_named_as_the_place_for_the_window():
    """The one-step readout (period lambda z / dx = 6.05 mm): the beam lands
    20 um off axis, inside the zone; the window 5 mm off is empty, and the
    message says the predicted landing is inside the zone."""
    with pytest.raises(RuntimeError, match='NO measured sample') as ei:
        _quiet(CA._collins_focus_readout, _env(tilt=5e-4), R_CONV, 40e-3, WL,
               DX, DX, dx_out=0.5e-6, N_out=32, centre_out=(5e-3, 0.0),
               on_replica='ignore', fn='probe')
    msg = str(ei.value)
    assert 'INSIDE the faithful zone' in msg, msg
    assert '(the predicted landing above is inside it)' in msg
    assert 'centred on the beam' not in msg


def test_the_predicted_landing_runs_only_to_word_the_refusal(monkeypatch):
    """The Collins readout hands ``_fill_readout_replicas`` a LAZY landing
    (``beam_at``), which is why the landing and its readings
    (``_envelope_mean_direction``, ``_wrap_risk_frac``,
    ``_phase_increment_sums``) are host-side by design: a readout that
    returns never evaluates it.  With the landing made to raise, a returning
    readout completes and is bitwise the unpatched one; the empty window's
    refusal does evaluate it (and, with the landing unreadable, still
    refuses)."""
    args = (_env(tilt=5e-4), R_CONV, 40e-3, WL, DX, DX)
    kw = dict(dx_out=0.5e-6, N_out=32, on_replica='ignore', fn='probe')
    ref = np.asarray(_quiet(CA._collins_focus_readout, *args,
                            centre_out=(0.0, 0.0), **kw))
    calls = []

    def _boom(*a, **k):
        calls.append(a)
        # a ValueError: one of the types a landing that cannot be formed
        # raises, which the refusal's message step catches (s1-hygiene: the
        # step no longer catches every exception; an AssertionError here
        # would now propagate)
        raise ValueError('the predicted landing was evaluated')
    monkeypatch.setattr(CA, '_predicted_beam_landing', _boom)
    got = np.asarray(_quiet(CA._collins_focus_readout, *args,
                            centre_out=(0.0, 0.0), **kw))
    assert calls == []
    assert got.dtype == ref.dtype and np.array_equal(got, ref)
    # The refusal evaluates it once; a landing that cannot be read only
    # words the message (the refusal itself stands).
    with pytest.raises(RuntimeError, match='NO measured sample') as ei:
        _quiet(CA._collins_focus_readout, *args, centre_out=(5e-3, 0.0), **kw)
    assert len(calls) == 1
    assert 'Where the beam lands is not known to this check.' in str(ei.value)


def test_the_exact_readout_names_the_absolute_centre_and_the_residual():
    """The exact readout centres its fine grid on ``centre``, so the window
    centre the fill weighs is the RESIDUAL centre_out - centre.  6a5b5180
    printed that residual as "centred at" beside "centre_out is an ABSOLUTE
    position"; the message now quotes each under its own name."""
    E_full = CA.carrier_referenced_reconstruct(_env(), R_CONV, WL, DX)
    with pytest.raises(RuntimeError, match='NO measured sample') as ei:
        _quiet(CA.carrier_referenced_exact_focus_readout, E_full, R_CONV,
               40e-3, WL, DX, dx_out=0.5e-6, N_out=32,
               centre_out=(5e-3, 0.0), centre=(1e-4, 0.0),
               on_replica='ignore', on_field_kind='ignore')
    msg = str(ei.value)
    # r5: on a direct call the grid handed to the readout IS the caller's,
    # so these are the caller's own numbers; the label no longer says
    # ABSOLUTE (a chain may hand the readout a shifted grid).
    assert ('This readout was given centre_out = '
            '(5.000000e-03, 0.000000e+00) m and centre = '
            '(1.000000e-04, 0.000000e+00) m, both in the coordinates of the '
            'grid it was handed') in msg, msg
    assert 'ABSOLUTE' not in msg
    assert ('RESIDUAL centre_out - centre = (4.900000e-03, 0.000000e+00) m'
            in msg)
    assert 'The window is centred at' not in msg


def test_the_exact_final_leg_names_the_chief_ray_landing_too():
    """A TiltedCarrier congruence on the EXACT final leg, window 20 mm from
    its chief ray: the chain appends the same frame clause as on the
    paraxial leg (6a5b5180 appended it on the paraxial leg only), with the
    landing of the library's one chief-ray closure."""
    import lumenairy as la
    from tests.support import niche_d1_relay as T
    gA, gB = T._relay_prescriptions()
    groups = [{'prescription': gA, 'gap_before': 0.0},
              {'prescription': gB, 'gap_before': T._GAP}]
    tc = la.TiltedCarrier(np.inf, T._TILT, 0.0)
    fd = 20e-3
    x_t = CA._chain_chief_ray_at_target(groups, T._WL, tc, fd, 'probe')[0]
    c_abs = (x_t + 20e-3, 0.0)
    with pytest.raises(RuntimeError, match='NO measured sample') as ei:
        _quiet(CA.propagate_traced_carrier_chain, T._gauss_env(), groups,
               T._WL, T._DX, r_in=tc, ray_subsample=8, n_workers=1,
               final_distance=fd, traced_kwargs=T._TKW, final_leg='exact',
               on_tilt_exact_grid='warn', on_readout_clip='ignore',
               focus_readout=dict(dx_out=T._DXO, N_out=8, centre_out=c_abs,
                                  on_replica='ignore'))
    msg = str(ei.value)
    assert 'chain readout of a TiltedCarrier congruence' in msg, msg
    assert f'centre_out = ({c_abs[0]:.6e}, 0.000000e+00) m is an ABSOLUTE' \
        in msg
    xt = float(msg.split('chief ray lands at (')[1].split(',')[0])
    assert xt == pytest.approx(x_t, abs=1e-9), (xt, x_t)


def test_the_exact_final_leg_refusal_names_one_absolute_centre_out():
    """Review A1 (r5).  On the exact final leg (D9 path) the chain hands the
    readout a grid shifted to the returned field's origin, so the readout's
    own centre_out is ``centre_out - origin``.  177d4914 printed that
    shifted value as "the ABSOLUTE centre_out" while the chain's clause
    after it printed the true absolute value: one message, two different
    numbers under the same label.  Every value labelled ABSOLUTE in the
    message must be the caller's, and the readout's own clause (the
    residual) must still be there."""
    import re

    import lumenairy as la
    from tests.support import niche_d1_relay as T
    gA, gB = T._relay_prescriptions()
    groups = [{'prescription': gA, 'gap_before': 0.0},
              {'prescription': gB, 'gap_before': T._GAP}]
    tc = la.TiltedCarrier(np.inf, T._TILT, 0.0)
    fd = 20e-3
    x_t = CA._chain_chief_ray_at_target(groups, T._WL, tc, fd, 'probe')[0]
    c_abs = (x_t + 20e-3, 0.0)
    with pytest.raises(RuntimeError, match='NO measured sample') as ei:
        _quiet(CA.propagate_traced_carrier_chain, T._gauss_env(), groups,
               T._WL, T._DX, r_in=tc, ray_subsample=8, n_workers=1,
               final_distance=fd, traced_kwargs=T._TKW, final_leg='exact',
               on_tilt_exact_grid='warn', on_readout_clip='ignore',
               focus_readout=dict(dx_out=T._DXO, N_out=8, centre_out=c_abs,
                                  on_replica='ignore'))
    msg = str(ei.value)
    assert 'RESIDUAL centre_out - centre' in msg, msg
    labelled = (re.findall(r'ABSOLUTE centre_out = \(([^)]*)\)', msg)
                + re.findall(r'centre_out = \(([^)]*)\) m is an ABSOLUTE',
                             msg))
    want = f'{c_abs[0]:.6e}, 0.000000e+00'
    assert labelled and set(labelled) == {want}, (labelled, want, msg)


# ===========================================================================
# r4: review F2 / F5 -- one K1 predicate, two K1s; a NaN on either axis
# ===========================================================================
def test_an_astigmatic_carrier_reads_two_k1s_under_one_predicate():
    """Review F2 (r4): the route and the Kelly guard apply ONE predicate
    (_collins_k1_over_bar) to DIFFERENT K1s.  Astigmatic carrier Rx = -10 mm,
    Ry = -20 mm, read 10 mm on: Ax = 0, Ay = 0.5.  The route reads each axis
    with its own |A| (x: angle term only), the guard reads max(|Ax|, |Ay|)
    = 0.5 on both, so a beam wide in x is representable to the route and
    over the bar to the guard: under on_collins_sampling='error' the
    one-step readout the route would choose is refused by its own guard.
    This pins that behaviour; it is not a claim that it is right."""
    wl, dx, n = 1.0e-6, 10e-6, 512
    x = _axis(n, dx)
    X, Y = np.meshgrid(x, x)
    env = np.exp(-(X / 0.6e-3) ** 2 - (Y / 0.2e-3) ** 2).astype(complex)
    R, z = (-10e-3, -20e-3), 10e-3
    k1_route = CA._collins_readout_k1(env, R, z, wl, dx, dx)
    assert CA._collins_readout_route(k1_route, False) == (True,
                                                          'representable')
    r_x, r_y, th_x, th_y = CA._collins_input_box(env, dx, dx, wl,
                                                 CA._COLLINS_TAIL_FRAC)
    k1x_guard = 2.0 * dx * (0.5 * r_x / z + th_x) / wl
    assert k1_route < 1.0 < k1x_guard, (k1_route, k1x_guard)
    pd = {}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        CA._collins_focus_readout(env, R, z, wl, dx, dx, dx_out=0.5e-6,
                                  N_out=32, on_replica='ignore',
                                  on_collins_sampling='warn', fn='probe',
                                  _period_out=pd)
    assert pd['k1'][0] == pytest.approx(k1x_guard, rel=1e-12), pd['k1']
    assert any('K1 (input)' in str(r.message) for r in rec)
    with pytest.raises(RuntimeError, match=r'K1 \(input\)'):
        _quiet(CA._collins_focus_readout, env, R, z, wl, dx, dx,
               dx_out=0.5e-6, N_out=32, on_replica='ignore',
               on_collins_sampling='error', fn='probe')


_NAN = float('nan')


@pytest.mark.parametrize('k1', [(_NAN, 0.5), (0.5, _NAN), (_NAN, _NAN)])
def test_a_nan_k1_on_either_axis_is_over_the_bar_in_the_kelly_guard(k1):
    """Review F5 (r4): max(0.5, nan) is 0.5, so 6a5b5180 passed a NaN in
    k1y beside a finite k1x.  Any non-finite axis is now over the bar."""
    st = CA._collins_sampling_stats(0.5, 1e-2, 0.0, 1.0, 1e-5, 1e-5, 1e-4,
                                    1e-4, 1e-3, 1e-3, 1e-6, 1e-6, 8, 8,
                                    (0.0, 0.0), 1e-6)
    CA._check_collins_sampling('probe', 'error', dict(st, k1=(0.5, 0.5)))
    with pytest.raises(RuntimeError, match=r'K1 \(input\) nan'):
        CA._check_collins_sampling('probe', 'error', dict(st, k1=k1))
    assert CA._collins_k1_over_bar(CA._collins_k1_worst(*k1)) is True


@pytest.mark.parametrize('axis', ['x', 'y', 'both'])
def test_a_nan_k1_on_either_axis_is_over_the_bar_on_the_route(
        monkeypatch, axis):
    """Review F5 (r4), the route's site: a NaN angle support on one axis
    makes that axis's K1 NaN, and the route reads it as over the bar
    (reason 'k1') whatever the other axis reads."""
    env = _env()
    box = CA._collins_input_box(env, DX, DX, WL, CA._COLLINS_TAIL_FRAC)
    th_x = _NAN if axis in ('x', 'both') else box[2]
    th_y = _NAN if axis in ('y', 'both') else box[3]
    monkeypatch.setattr(CA, '_collins_input_box',
                        lambda *a, **k: (box[0], box[1], th_x, th_y))
    k1 = CA._collins_readout_k1(env, R_CONV, 40e-3, WL, DX, DX)
    assert k1 != k1, k1
    assert CA._collins_readout_route(k1, False) == (False, 'k1')


# ===========================================================================
# r4: review F6 -- the wrap-risk reading is back on its calibrated weight
# ===========================================================================
def _e34_wrap_risk(E, st, frac):
    """The wrap-risk reading as e34e9dda computed it, with its own loop:
    pair-minimum |E|^2 weight, rows then columns, the worse axis."""
    ny, nx = E.shape
    risk = 0.0
    for M in (E[np.arange(0, ny, st), :], E[:, np.arange(0, nx, st)].T):
        if M.shape[-1] < 2:
            continue
        inc = np.abs(np.angle(M[:, 1:] * np.conj(M[:, :-1])))
        wt = np.minimum(np.abs(M[:, 1:]), np.abs(M[:, :-1])) ** 2
        den = float(wt.sum())
        if den > 0.0:
            risk = max(risk, float(wt[inc > np.pi * frac].sum()) / den)
    return risk


@pytest.mark.parametrize('case', ['random300x260', 'two_beams', 'tilt_0p5',
                                  'odd255'])
def test_the_wrap_risk_reads_what_it_read_before_the_kernel(case):
    """Review F6 (r4): the paraxial estimate's wrap risk goes through the
    kernel's 'min_power' weight and reads the e34e9dda formula (the weight
    its 1 % bar was calibrated under) to within summation rounding.
    6a5b5180 read it under the product weight, which moves the reading by
    4e-4 relative (random300x260: 0.49769 against 0.49750).

    WHY NOT BITWISE.  Both sides form the same per-pair weights and
    increments bit for bit, but each sums them with a NumPy reduction, and
    NumPy does not fix the summation order of a reduction: the kernel sums
    the y pairs on a transposed (F-ordered) view, the formula on a
    C-ordered copy, and the two orders agree bitwise on NumPy 2.4 / 2.5 and
    differ by 2 ulp on NumPy 2.2 (random300x260, y-axis denominator).  For
    n non-negative summands any order is within (n - 1) * u of the exact
    sum (u = eps / 2), so each ratio is within 2 (n - 1) u + u of the exact
    ratio and the two readings within twice that of each other; the max
    over the two axes is 1-Lipschitz and keeps the bound.  That bound is
    ~2e-11 relative at these sizes, seven decades under the product-weight
    change it exists to catch.  The two library consumers of the reading
    run the SAME kernel on the same input and stay bitwise equal."""
    rng = np.random.default_rng(7)
    if case == 'random300x260':
        E = (rng.standard_normal((300, 260))
             + 1j * rng.standard_normal((300, 260)))
    elif case == 'two_beams':
        E = _env(tilt=0.3 * WL / (2 * DX)) + 0.05 * _env(
            tilt=0.8 * WL / (2 * DX))
    elif case == 'tilt_0p5':
        E = _env(tilt=0.5 * WL / (2 * DX)) * (
            1.0 + 1e-3 * rng.standard_normal((N, N)))
    else:
        E = _env(255, DX) * np.exp(1j * rng.uniform(0, 2.2, (255, 255)))
    st = int(max(1, int(np.ceil(max(E.shape)
                                / float(CA._PARAXIAL_MEASURE_MAX_SIDE)))))
    want = _e34_wrap_risk(E, st, CA._GAP_ENV_NYQUIST_FRAC)
    ny, nx = E.shape
    n_pairs = max(len(range(0, ny, st)) * (nx - 1),
                  len(range(0, nx, st)) * (ny - 1))
    u = np.finfo(np.float64).eps / 2.0
    rel = 2.0 * (2.0 * (n_pairs - 1) * u + u)
    got = CA._wrap_risk_frac(E, st)
    assert got == pytest.approx(want, rel=rel, abs=0.0), (got, want, rel)
    m = CA._paraxial_readout_measure(E, R_CONV, 40e-3, WL, DX, DX)
    assert m['wrap_risk_frac'] == got


# ===========================================================================
# r4: review N2 -- an odd-N chain readout with a grid-clipped exit spectrum
# ===========================================================================
def test_an_odd_n_chain_readout_with_a_clipped_exit_spectrum_keeps_sziklas(
        monkeypatch):
    """The two-group relay at N = 255, read at the float final distance where
    A = 1 + z/R is exactly 0: the exit spectrum reaches the grid's outermost
    bin, whose angle term on an ODD grid is 1 - 1/N (0.996), under the bar,
    so K1 reads below 1 -- and the readout still keeps the Sziklas route,
    reason 'angle_saturated', and returns a finite field.  On the base the
    same call took the one-step readout (K1 <= 1)."""
    n = 255
    x = _axis(n, 60e-6)
    X, Y = np.meshgrid(x, x)
    env = np.exp(-(X ** 2 + Y ** 2) / (4.5e-3) ** 2).astype(np.complex128)
    p = _singlet()
    groups = [{'prescription': p, 'gap_before': 20e-3},
              {'prescription': p, 'gap_before': 10e-3}]
    seen = {}
    real = CA._collins_readout_k1

    def _spy(e, R, z, wl, dx, dy):
        out = real(e, R, z, wl, dx, dy)
        seen.update(env=np.array(e), R=float(R), k1=out)
        return out

    monkeypatch.setattr(CA, '_collins_readout_k1', _spy)
    kw = dict(r_in=60e-3, ray_subsample=16, n_workers=1,
              traced_kwargs=_TKW, final_leg='paraxial',
              focus_readout=dict(dx_out=0.5e-6, N_out=64),
              on_collins_sampling='ignore', on_readout_clip='ignore')
    _quiet(_relay_wraps, lambda **k: CA.propagate_traced_carrier_chain(
        env, groups, 1.31e-6, 60e-6, **k), final_distance=8e-3, **kw)
    R = seen['R']
    cands, up, down = [-R], -R, -R
    for _ in range(64):
        up = float(np.nextafter(up, np.inf))
        down = float(np.nextafter(down, -np.inf))
        cands += [up, down]
    z0 = next((c for c in cands
               if CA._collins_envelope_abcd(R, c, np.inf)[0] == 0.0), None)
    assert z0 is not None, R
    r = _quiet(_relay_wraps, lambda **k: CA.propagate_traced_carrier_chain(
        env, groups, 1.31e-6, 60e-6, **k), final_distance=z0, **kw)
    s = r.stages[-1]
    assert seen['k1'] < 1.0, seen['k1']
    assert s['readout_route'] == 'sziklas'
    assert s['readout_route_reason'] == 'angle_saturated'
    assert s['readout_route_angle_saturated'] is True
    F = np.asarray(r.field)
    assert np.all(np.isfinite(F)) and float(np.abs(F).max()) > 0.0
