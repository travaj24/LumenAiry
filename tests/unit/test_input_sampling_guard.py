"""The input-sampling entry guard (refactor 1b, ``on_input_sampling``).

The traced element reads the input's phase off its samples.  An input whose
phase advances by a large fraction of pi per pixel (after the carrier the
element divides out, and the field's own global tilt, are removed) is read as
a different field, and the element used to return it with no refusal: the
gap-frame observable fixture (Gaussian w0 1.5 mm, phase k * 2e7 * r^4, 1024 x
4 um) came back with a 75 % exit field error (89 % in intensity).

The reading is the smaller of two estimates of the power fraction at phase
advances >= ``step_frac * pi`` rad/px: the power-weighted nearest-neighbour
phase steps (over-read by the ~pi phase jump at every interference node of
resolved beams) and the per-axis 1-D spectra (over-read by the periodic edge
jump of a beam that is not small at the grid edge).  On a single smooth
wavefront they agree (to 1-1.5 % near the limit).

Calibration: that input, the quartic 2e7 scaled by s, through one traced
singlet (``_RELAY[0]`` of the gap-frame test), against the same input on a 4x
finer grid through the same element, compared at coincident samples (complex
scale fitted out).  P = the guard's reading at the given multiple of pi;
field / intensity = relative L2; row I = centre-row intensity cut, max |diff|
/ peak; row phase = centre-row phase rms (rad) where I > 1e-2 peak; out =
reference power outside the coarse grid's band:

    s       P(.25pi) P(.5pi)  field    intens.  row I    row ph.  out
    0       0        0        2.3e-4   1.1e-4   2.0e-4   2.1e-4   7e-8
    0.05    0.0011   0        1.6e-3   7.1e-4   8.3e-4   2.1e-3   1.3e-6
    0.1     0.027    0.0011   3.8e-3   1.7e-3   2.5e-3   3.9e-3   5.9e-6
    0.125   0.045    0.0049   5.6e-3   2.4e-3   3.4e-3   5.6e-3   1.5e-5
    0.1375  0.054    0.0081   8.7e-3   3.0e-3   3.8e-3   6.0e-3   4.7e-5
    ---- limit: 1 % of the power at advances >= 0.5 pi ----------------
    0.15    0.064    0.0116   1.45e-2  4.1e-3   5.1e-3   7.1e-3   1.4e-4
    0.2     0.100    0.0275   5.4e-2   1.5e-2   9.3e-3   1.2e-2   1.8e-3
    0.25    0.134    0.045    1.2e-1   4.8e-2   4.2e-2   4.4e-2   8.0e-3
    0.35    0.192    0.079    2.5e-1   1.5e-1   1.9e-1   2.2e-1   3.2e-2
    0.5     0.257    0.118    4.0e-1   3.0e-1   3.6e-1   4.5e-1   6.9e-2
    1.0     0.387    0.208    7.5e-1   8.9e-1   8.8e-1   8.5e-1   2.0e-1

A defocused input on the same grid (exp(i k r^2 / 2R), R = 25 mm) reads 0 at
0.5 pi but 17 % at 0.25 pi, and its exit field is 4.0e-3 off: a 0.25 pi bar
would refuse a resolved input, so the bar is 0.5 pi.
The defocus family is conservative at the 1 % limit: R = 22 / 20 mm read
1.0 % / 2.3 % and are refused at field 4.7e-3 / 5.4e-3 (a defocus is what
``carrier=`` / ``r_in=`` divides out exactly).
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators import carrier as C
from lumenairy.propagators.carrier import (
    _input_phase_step_power_fraction as F, _input_sampling_readings as RD)

from lumenairy._math.field_resample import policy_scope

from . import test_niche_gap_frame_observable as G

# The complex resampler's verdict at the traced element's read: site and cause.
_UNDER = r'^apply_real_lens_traced: the complex residual is under-resolved(?s:.*)Most of it is '

N, DX, W0, K, WL = G._N, G._DX, G._W0, G._K, G._WL
PRESC = G._RELAY[0]['prescription']


def _quartic(a, n=N, dx=DX):
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    r2 = X ** 2 + Y ** 2
    return (np.exp(-r2 / W0 ** 2) * np.exp(1j * K * a * r2 ** 2)).astype(
        np.complex128)


_ALIASED = 2e7          # the gap-frame fixture as it was
_RESOLVED = 2e6         # scale 0.1: the arm-C fixture now


def _guards(recs, name='on_input_sampling'):
    return [g for r in recs for g in r['guards'] if g['guard'] == name]


# ===========================================================================
# The measurement
# ===========================================================================
def test_a_steep_plane_tilt_reads_zero():
    """A plane wave the grid represents exactly is resolved however steep it
    is: the global (power-weighted circular mean) step is removed first."""
    x = (np.arange(256) - 128) * DX
    X, Y = np.meshgrid(x, x)
    g = np.exp(-(X ** 2 + Y ** 2) / (60 * DX) ** 2)
    E = g * np.exp(1j * np.pi * (0.9 * X / DX - 0.6 * Y / DX))
    frac, (tx, ty) = F(E, 0.25)
    assert frac < 1e-6
    assert tx == pytest.approx(0.9 * np.pi, abs=1e-9)
    assert ty == pytest.approx(-0.6 * np.pi, abs=1e-9)


def test_a_divided_out_sphere_reads_zero():
    """A sphere too steep for the grid at its rim reads large raw, and zero
    once the same eikonal is divided out through ``phase=``."""
    x = (np.arange(N) - N / 2) * DX
    X, Y = np.meshgrid(x, x)
    r2 = X ** 2 + Y ** 2
    W = np.sqrt(r2 + 0.01 ** 2) - 0.01
    E = np.exp(-r2 / W0 ** 2) * np.exp(1j * K * W)
    assert F(E, C._INPUT_SAMPLING_STEP_FRAC)[0] > 0.05
    assert F(E, C._INPUT_SAMPLING_STEP_FRAC, phase=K * W)[0] < 1e-6


def test_the_block_size_does_not_change_the_value():
    E = _quartic(_ALIASED)
    ref = RD(E, 0.5)
    for rows in (1, 7, 255, 4096):
        r = RD(E, 0.5, rows=rows)
        for key in ('step', 'spectral'):
            assert r[key] == pytest.approx(ref[key], rel=1e-12, abs=1e-15)


def test_the_fixture_values_and_the_two_readings_agree_on_them():
    """The aliased gap-frame input and the resolved one that replaces it; on a
    single smooth wavefront the two readings agree (0.2 % apart here, 7 % at
    the resolved input's small reading, 1-1.5 % near the limit)."""
    a, r = RD(_quartic(_ALIASED), 0.5), RD(_quartic(_RESOLVED), 0.5)
    assert a['step'] == pytest.approx(0.2085, abs=2e-4)
    assert a['spectral'] == pytest.approx(0.2090, abs=2e-4)
    assert r['step'] == pytest.approx(0.00107, abs=2e-5)
    assert r['spectral'] == pytest.approx(0.00115, abs=2e-5)
    for q in (a, r):
        assert abs(q['spectral'] - q['step']) < 0.08 * q['step']
    assert F(_quartic(_ALIASED), 0.5)[0] == min(a['step'], a['spectral'])
    assert F(_quartic(_RESOLVED), 0.25)[0] == pytest.approx(0.0275, abs=2e-4)


def _two_beams(n=448, dx=102e-6, th=2.85e-3, w=6e-3, x0=1.5e-3):
    """The remap-linearity fixture: two Gaussians at +-2.85 mrad, 4.5 samples
    per residual fringe each, overlapping."""
    x = (np.arange(n) - n // 2) * dx
    gy = np.exp(-(x ** 2) / w ** 2)
    E = 0.0
    for L, c in ((th, -x0), (-th, x0)):
        E = E + gy[:, None] * (np.exp(-((x - c) ** 2) / w ** 2)
                               * np.exp(1j * K * L * x))[None, :]
    return E.astype(np.complex128)


def test_resolved_beams_that_interfere_read_zero():
    """The phase of a SUM of resolved beams jumps by ~pi at every interference
    node, and the step reading counts the nodes (16.1 %: alone it refused the
    traced element's own linearity fixture); the spectral reading sees only
    the beams' own frequencies.  Each beam advances 0.44 pi rad/px: a bar
    below that does see them."""
    E = _two_beams()
    r = RD(E, 0.5)
    assert r['step'] == pytest.approx(0.161, abs=1e-3)
    assert r['spectral'] < 1e-4 and F(E, 0.5)[0] < 1e-4
    # x carries both beams' power, y none: pooled over the two axes ~0.5
    assert RD(E, 0.4)['spectral'] > 0.4


def test_a_beam_cut_by_the_grid_edge_reads_zero():
    """The periodic spectra count the edge jump of a beam that is not small at
    the grid edge (the grid-origin fixture: a beam about a chief ray at (128,
    76) px on a 160-pixel axis-centred grid reads 3.1 %); the steps do not.
    The phase there is resolved: a smooth carrier plus a small residual."""
    x = (np.arange(160) - 80) * 4e-6
    X, Y = np.meshgrid(x, x)
    u, v = X - 128 * 4e-6, Y - 76 * 4e-6
    w = 0.10e-3
    E = (np.exp(-(u ** 2 + v ** 2) / w ** 2)
         * np.exp(1j * K * 2e-8 * ((u / w) ** 3 + 0.6 * (u / w) * (v / w) ** 2)))
    r = RD(E, 0.5)
    assert r['spectral'] > 2 * C._INPUT_SAMPLING_POWER_FRAC, r
    assert r['step'] < 1e-6 and F(E, 0.5)[0] < 1e-6, r


def test_a_powerless_or_degenerate_field_reads_zero():
    assert F(np.zeros((16, 16), complex), 0.5) == (0.0, (0.0, 0.0))
    assert F(np.ones((1, 16), complex), 0.5) == (0.0, (0.0, 0.0))
    with pytest.raises(ValueError, match='phase shape'):
        F(np.ones((8, 8), complex), 0.5, phase=np.zeros((4, 4)))


# ===========================================================================
# Refusal at every entry point
# ===========================================================================
def _run(label, **kw):
    E = _quartic(kw.pop('a', _ALIASED))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        warnings.filterwarnings('always', message='.*the complex residual is under-resolved')
        # the window guard's warning reaches the caller, who asserts it
        warnings.filterwarnings('always', message='.*on_comoving_window')
        if label == 'element':
            return la.apply_real_lens_traced(
                E, prescription=PRESC, wavelength=WL, dx=DX, ray_subsample=4,
                n_workers=1, parallel_amp=False,
                on_multi_congruence='ignore', **kw)
        if label == 'multi_prepared':
            return la.apply_real_lens_traced_multi(
                [E], prescription=PRESC, wavelength=WL, dx=DX, carriers=None,
                ray_subsample=4, n_workers=1, **kw)
        if label == 'multi_per_emitter':
            return la.apply_real_lens_traced_multi(
                [E], prescription=PRESC, wavelength=WL, dx=DX, carriers='auto',
                ray_subsample=4, n_workers=1, on_multi_congruence='ignore',
                **kw)
        if label == 'chain':
            # s1-gap-guard: the quartic input also trips the chain's gap
            # guards on the relay's gap (resolved: Q_eff 0.161, spread
            # fraction 0.682 against F 0.303; aliased: Q_eff 0.556, spread
            # 1.31 against F 0.303; both guards refuse both); this file is
            # about the input-sampling guard, so the gap guards record only.
            # (The gap does not cross a focus; on_gap_focus runs at default.)
            for _k in ('on_gap_spread', 'on_gap_q_eff'):
                kw.setdefault(_k, 'ignore')
            return la.propagate_traced_carrier_chain(
                E, G._RELAY, WL, DX, r_in=np.inf, ray_subsample=4, n_workers=1,
                traced_kwargs=dict(parallel_amp=False), final_distance=0.0,
                on_multi_congruence='ignore', **kw)
        if label == 'chain_multi':
            return la.propagate_traced_carrier_chain_multi(
                [{'field': E, 'name': 'c0', 'carrier': np.inf}], G._RELAY, WL,
                DX, output_grid=dict(dx_out=DX, N_out=256), ray_subsample=4,
                n_workers=1, traced_kwargs=dict(parallel_amp=False),
                final_distance=10e-3, on_multi_congruence='ignore', **kw)
    raise AssertionError(label)


def _on_sphere(n, dx, s, w=0.8e-3):
    """A Gaussian on the element's float-carrier eikonal for conjugate ``s``
    (its residual is the Gaussian itself)."""
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    r2 = X ** 2 + Y ** 2
    W = np.sign(s) * (np.sqrt(r2 + s * s) - abs(s))
    return (np.exp(-r2 / w ** 2) * np.exp(1j * K * W)).astype(np.complex128), W


def test_the_prepared_path_judges_the_field_not_its_placeholder():
    """``prepare_real_lens_traced`` builds its screen on a flat ``ones`` field;
    against a fast carrier that placeholder is the conjugate sphere, which
    the grid aliases.  It is not an input, so it is not judged; the
    multi-emitter prepared path judges each real field against the carrier
    instead (raw field aliased, residual resolved -> runs)."""
    n, dx, s = 512, 6e-6, -0.015
    E, W = _on_sphere(n, dx, s)
    lim = C._INPUT_SAMPLING_POWER_FRAC
    assert F(E, 0.5)[0] > 2 * lim               # the raw field is refused
    assert F(E, 0.5, phase=K * W)[0] < 1e-4     # its residual is resolved
    # ... and the placeholder, ``ones`` with the carrier divided out, is not
    assert F(np.ones((n, n), complex), 0.5, phase=K * W)[0] > 2 * lim
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        la.prepare_real_lens_traced(prescription=PRESC, wavelength=WL, dx=dx,
                                    N=n, carrier=s, ray_subsample=4)
        with la.recording_numerics() as recs:
            out = la.apply_real_lens_traced_multi(
                [E], prescription=PRESC, wavelength=WL, dx=dx, carriers=[s],
                ray_subsample=4, n_workers=1)
    assert np.all(np.isfinite(np.asarray(out)))
    g = [x for x in _guards(recs) if x['value'] is not None]
    assert len(g) == 1 and g[0]['fired'] is False, g
    assert g[0]['detail']['where'].endswith('emitter field 0')
    assert g[0]['value'] < 1e-4


def test_interfering_resolved_beams_run_through_the_element():
    """The traced element's linear chain configuration on two overlapping
    resolved beams (its own linearity fixture) runs by default."""
    n, dx = 448, 102e-6
    nb = float(la.get_glass_index('N-BK7', WL))
    lens = la.make_singlet(2 * (nb - 1) * 0.2, -2 * (nb - 1) * 0.2, 6e-3,
                           'N-BK7', aperture=50e-3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        # the linearity file's own fixture (4.5 samples per residual fringe); the resampler warns on it
        with la.recording_numerics() as recs, pytest.warns(
                RuntimeWarning, match=_UNDER + 'lost by the INTERPOLATOR'):
            out = la.apply_real_lens_traced(
                _two_beams(n, dx), prescription=lens, wavelength=WL, dx=dx,
                carrier=la.TiltedCarrier(np.inf, 0.0, 0.0),
                amplitude_model='ray_density', preserve_input_phase='remap',
                remap_sampling='full', ray_subsample=1,
                on_noncollimated='ignore', on_resample='warn')
    assert np.all(np.isfinite(np.asarray(out)))
    g = [x for x in _guards(recs) if x['value'] is not None]
    assert len(g) == 1 and g[0]['fired'] is False and g[0]['value'] < 1e-4


@pytest.mark.parametrize('label, where', [
    ('element', 'apply_real_lens_traced: the input is not resolved'),
    ('multi_prepared', 'emitter field 0 is not resolved'),
    ('multi_per_emitter', 'the input (carrier divided out) is not resolved'),
    ('chain', 'envelope at groups[0] (g1) front vertex is not resolved'),
    ('chain_multi', 'envelope at groups[0] (g1) front vertex is not resolved'),
])
def test_the_aliased_fixture_is_refused_at_every_entry_point(label, where):
    with pytest.raises(ValueError, match='on_input_sampling') as ei:
        _run(label)
    assert where in str(ei.value), str(ei.value)[:300]


# ===========================================================================
# Dispositions, vocabulary, record
# ===========================================================================
@pytest.mark.slow
def test_warn_runs_and_records_and_ignore_skips():
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        with la.recording_numerics() as recs:
            out = la.apply_real_lens_traced(
                _quartic(_ALIASED), prescription=PRESC, wavelength=WL, dx=DX,
                ray_subsample=4, n_workers=1, parallel_amp=False,
                on_multi_congruence='ignore', on_input_sampling='warn')
    assert np.all(np.isfinite(np.asarray(out)))
    assert [w for w in wl if 'on_input_sampling' in str(w.message)]
    g = _guards(recs)
    # the measurement (value, threshold, where) and the disposition record
    meas = [x for x in g if x['value'] is not None]
    assert len(meas) == 1 and meas[0]['fired'] is True, g
    assert meas[0]['disposition'] == 'warn'
    assert meas[0]['value'] == pytest.approx(0.2085, abs=2e-4)
    d = meas[0]['detail']
    assert meas[0]['value'] == min(d['step_reading'], d['spectral_reading'])
    assert d['spectral_reading'] == pytest.approx(0.2090, abs=2e-4)
    assert meas[0]['threshold'] == {
        'step_frac_pi': C._INPUT_SAMPLING_STEP_FRAC,
        'power_frac': C._INPUT_SAMPLING_POWER_FRAC}
    assert meas[0]['detail']['where'] == 'apply_real_lens_traced: input'
    assert [x for x in g if x['value'] is None and x['fired'] is True
            and 'on_input_sampling' in x['message']]
    # 'ignore' (and the element's alias 'silent') skip the measurement; the
    # aliased input then runs (refused by nothing else here)
    for pol in ('ignore', 'silent'):
        with la.recording_numerics() as recs:
            _run('element', on_input_sampling=pol)
        assert not _guards(recs)
    # the subject is the input-sampling guard; the resampler's verdict on the aliased chain input only warns
    # on_comoving_window='warn' (2026-12-16): the relay's gap wraps on
    # this input (window reading 3.2, a fraction 0.82 of the power beyond
    # the transfer-function window) and the default chain refuses it there
    # (test_the_relay_gap_is_refused_by_the_window_guard_by_default); the
    # subject is the input-sampling record, so the gap runs under 'warn',
    # its warning and reading asserted
    with la.recording_numerics() as recs, policy_scope('warn'), pytest.warns(
            RuntimeWarning, match=_UNDER + 'content above(?s:.*)in the SAMPLES themselves') as wc:
        _run('chain', on_input_sampling='ignore', on_comoving_window='warn')
    assert not _guards(recs)
    reads = _window_reads(wc)
    assert reads and 1e-3 < max(reads) < 6.4, reads


@pytest.mark.parametrize('label', ['element', 'multi_prepared', 'chain',
                                   'chain_multi'])
def test_a_bad_policy_is_refused(label):
    with pytest.raises(ValueError, match='on_input_sampling') as ei:
        _run(label, a=0.0, on_input_sampling='sometimes')
    assert "'sometimes'" in str(ei.value)


# ===========================================================================
# Both sides of the boundary, against the same input on a finer grid
# ===========================================================================
def _element(a, n=N, dx=DX, sub=4, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.asarray(la.apply_real_lens_traced(
            _quartic(a, n, dx), prescription=PRESC, wavelength=WL, dx=dx,
            ray_subsample=sub, n_workers=1, parallel_amp=False,
            on_poly_fit_residual='ignore', **kw))


def _against_x2(out, a):
    """(field relative L2, centre-row intensity max |diff| / peak) of ``out``
    against the same input on a 2x finer grid (same rays per metre), compared
    at coincident samples, complex scale fitted out."""
    ref = _element(a, 2 * N, DX / 2, 8, on_input_sampling='ignore')[::2, ::2]
    c = np.vdot(ref, out) / np.vdot(ref, ref)
    ref = c * ref
    e = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
    Ir, Io = np.abs(ref[N // 2]) ** 2, np.abs(out[N // 2]) ** 2
    return e, float(np.max(np.abs(Io - Ir)) / Ir.max())


@pytest.mark.slow
def test_resolved_side_runs_and_is_right():
    """Quartic 2e6 (scale 0.1): 0.11 % of the power at >= 0.5 pi rad/px, runs
    by default; against the x4 grid the exit field is 3.8e-3 off (intensity
    cut 2.5e-3), against the x2 grid 3.7e-3."""
    with la.recording_numerics() as recs:
        out = _element(_RESOLVED)
    g = _guards(recs)
    assert len(g) == 1 and g[0]['fired'] is False, g
    assert g[0]['value'] < C._INPUT_SAMPLING_POWER_FRAC
    e, ei = _against_x2(out, _RESOLVED)
    assert e < 1e-2 and ei < 1e-2, (e, ei)


@pytest.mark.slow
def test_refused_side_is_refused_and_is_wrong():
    """Quartic 4e6 (scale 0.2): 2.7 % of the power at >= 0.5 pi rad/px, refused;
    run anyway, the exit field is 5.4e-2 off the x4 grid's (intensity 1.5e-2,
    centre-row phase 1.2e-2 rad rms, out-of-band power 1.8e-3)."""
    with pytest.raises(ValueError, match='on_input_sampling'):
        _element(4e6)
    out = _element(4e6, on_input_sampling='warn')
    e, _ = _against_x2(out, 4e6)
    assert e > 2e-2, e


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


def test_the_relay_gap_is_refused_by_the_window_guard_by_default():
    """The relay's gap wraps on the resolved quartic input (reading 1.7, a
    fraction 0.23 of the power beyond the transfer-function window): the
    default chain refuses it, naming on_comoving_window."""
    with policy_scope('warn'), pytest.raises(RuntimeError,
                                             match='on_comoving_window'):
        _run('chain', a=_RESOLVED)


def test_the_aliased_relay_gap_is_refused_by_the_window_guard_by_default():
    """The relay's gap on the NON-resolved quartic input (reading 3.2, a
    fraction 0.82 of the power beyond the transfer-function window) is
    refused by the window guard at its default.  At every default the
    input-sampling guard refuses this input first, at the chain's entry
    (test_the_aliased_fixture_is_refused_at_every_entry_point[chain]); here
    it is set aside, as in test_warn_runs_and_records_and_ignore_skips, so
    the call reaches the gap."""
    with policy_scope('warn'), pytest.raises(RuntimeError,
                                             match='on_comoving_window'):
        _run('chain', on_input_sampling='ignore')


def test_the_chain_records_every_group_front_and_skips_the_element_copy():
    # the subject is the guard's per-group record; the resampler's outside charge only warns
    # on_comoving_window='warn' (2026-12-16): the relay's gap wraps (reading
    # 1.7) and is refused by default (test_the_relay_gap_is_refused_by_the_
    # window_guard_by_default); the record is the subject, so the gap runs
    # under 'warn', its warning and reading asserted
    with la.recording_numerics() as recs, policy_scope('warn'), pytest.warns(
            RuntimeWarning, match=_UNDER + 'OUTSIDE THE SAMPLED FIELD') as wc:
        _run('chain', a=_RESOLVED, on_comoving_window='warn')
    reads = _window_reads(wc)
    assert reads and 1e-3 < max(reads) < 3.4, reads
    g = _guards(recs)
    wh = [x['detail']['where'] for x in g]
    assert len(g) == 2, wh
    assert 'groups[0] (g1) front vertex' in wh[0]
    assert 'groups[1] (g2) front vertex' in wh[1]
    assert all(x['fired'] is False and x['disposition'] == 'error' for x in g)
