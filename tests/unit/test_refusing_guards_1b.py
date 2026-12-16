"""Refactor 1b: guards that now refuse, announce or can be made fatal.

Census H5 (fine-retrace cap), H12 (pipeline weakening), H13 (guards that
could not be fatal), H15 ('real_lens' element dropping keys), H16
(ChainSpec.params ignored).  Each guard: the bad case refuses (or is
announced and recorded), a good case still runs.  Where the guard protects a
NUMBER, the good case is checked on the field, not only on its power.
"""
import json
import os
import sys
import warnings

import numpy as np
import pytest

import lumenairy as la

LAM = 1.31e-6


def _gauss(n, dx, w, tilt=0.0):
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    return (np.exp(-(X ** 2 + Y ** 2) / w ** 2)
            * np.exp(1j * 2 * np.pi / LAM * tilt * X)).astype(complex)


# ---------------------------------------------------------------------------
# H13 -- on_aliased can refuse, and does by default
# ---------------------------------------------------------------------------
def test_on_aliased_refuses_by_default_and_accepts_the_vocabulary():
    n, dx = 256, 2e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    R = 0.4e-3                     # phase step far beyond pi/px at the edge
    E = np.exp(-(X ** 2 + Y ** 2) / (150e-6) ** 2) * np.exp(
        1j * np.pi / LAM * (X ** 2 + Y ** 2) / R)
    with pytest.raises(ValueError, match='may be unreliable'):
        la.carrier_referenced_fit_radius(E, LAM, dx)
    with pytest.warns(RuntimeWarning, match='may be unreliable'):
        la.carrier_referenced_fit_radius(E, LAM, dx, on_aliased='warn')
    for quiet in ('ignore', 'silent', 'off'):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            la.carrier_referenced_fit_radius(E, LAM, dx, on_aliased=quiet)
    with pytest.raises(ValueError, match='not a valid guard policy'):
        la.carrier_referenced_fit_radius(E, LAM, dx, on_aliased='Error')
    # a well-sampled field passes the default and returns its radius
    Eg = np.exp(-(X ** 2 + Y ** 2) / (150e-6) ** 2) * np.exp(
        1j * np.pi / LAM * (X ** 2 + Y ** 2) / 0.2)
    r = la.carrier_referenced_fit_radius(Eg, LAM, dx, estimator='increment')
    assert r == pytest.approx(0.2, rel=0.02)


def test_on_aliased_on_a_gaussian_refuses_where_the_fit_is_off_by_1e_3():
    """The refusal backed by a measured wrong answer, and the acceptance by a
    measured right one -- on the Gaussian beams the bar is calibrated on.
    The docstring's fixed field (Gaussian w 200 um on a parabolic R = -2 mm,
    1.6 mm window, 1.31 um), only the pitch swept; the guard reads the
    fraction of the bright support with a phase step >= 0.7 pi / px (limit
    5 %), counting only pairs that carry a direction.  Measured, default
    estimator (refactor stage 2: the increment reading), R_fit / R:

        dx um  h rad/px  refused  R_fit / R
        2.0    0.96      no       1.0000000047
        2.5    1.20      no       1.0000086
        2.919  1.40      no       1.00029300
        3.127  1.50      yes      1.00102963
        6.25   3.00      yes      1.53749
        12.5   6.00      yes      -37.12017 (aliased)

    History: this test was "test_on_aliased_refuses_where_the_default_
    estimate_is_measured_wrong" (rows 2.0 / 2.5 / 3.125 / 12.5, value pins
    1.00000 / 1.00001 / 1.00104 / -37.12017, kept here at the same pitches
    where they still apply) and, in round 2, "..._where_the_default_fit_is_
    off_by_more_than_1e_3".  The step was 0.5 pi, which refused from dx
    2.5 um, where the former 'gradient' default was 19.7 % off but the
    increment estimate (the default since stage 2) is right to 1e-5.  The
    bar is NOT a 1e-3 promise for other beams: see the two strict xfails
    below.  Round 5 left out every pair more than a quarter turn from the
    field's mean step and moved these pins (1.0 / 1.0000000000002 /
    1.0000000012 / 1.000000023 / 1.112 / 33.78); round 6 leaves out only a
    pair that jumps against its own neighbours, which a Gaussian has none
    of, and the pins are back at the values above."""
    w, R, span = 200e-6, -2e-3, 1.6e-3
    rows = [(2.0e-6, False, 1.0000000047), (2.5e-6, False, 1.0000086),
            (2.919e-6, False, 1.00029300), (3.127e-6, True, 1.00102963),
            (6.25e-6, True, 1.53749), (12.5e-6, True, -37.12017)]
    for dx, refused, value in rows:
        n = int(round(span / dx))
        n += n % 2
        x = (np.arange(n) - n / 2) * dx
        X, Y = np.meshgrid(x, x)
        r2 = X ** 2 + Y ** 2
        E = (np.exp(-r2 / w ** 2)
             * np.exp(1j * np.pi / LAM * r2 / R)).astype(complex)
        if refused:
            with pytest.raises(ValueError, match='may be unreliable'):
                la.carrier_referenced_fit_radius(E, LAM, dx)
        else:
            r_def = la.carrier_referenced_fit_radius(E, LAM, dx)
            assert abs(r_def / R - 1.0) <= 1e-3, (dx, r_def / R)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            rw = la.carrier_referenced_fit_radius(E, LAM, dx,
                                                  on_aliased='warn')
            ri = la.carrier_referenced_fit_radius(E, LAM, dx,
                                                  on_aliased='warn',
                                                  estimator='increment')
        assert rw / R == pytest.approx(value, rel=1e-4), (dx, rw / R)
        assert rw == ri
        err = abs(rw / R - 1.0)
        assert (err > 1e-3) == refused, (dx, err, refused)


def test_on_aliased_accepts_a_resolved_real_two_beam_field():
    """Two beams at +-50 mrad (0.63 rad per pixel each) make a REAL field
    whose sign-less pi steps sit at the fringe nulls.  The fit gives them no
    weight and correctly returns inf; the refusal used to count them as
    aliased steps and refused this field (until refactor stage 2 round 3)."""
    n, dx, lam = 192, 2e-6, 1.0e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    G = np.exp(-(X ** 2 + Y ** 2) / (100e-6) ** 2)
    k0 = 2 * np.pi / lam
    E = G * np.exp(1j * k0 * 0.05 * X) + G * np.exp(-1j * k0 * 0.05 * X)
    assert np.isinf(la.carrier_referenced_fit_radius(E, lam, dx))


def _fit_family(kind, h):
    k = 2 * np.pi / LAM
    R, w = -2e-3, (100e-6 if kind == 'pedestal' else 120e-6)
    dx = h / (k * w / abs(R))
    n = int(round(1.2e-3 / dx))
    n += n % 2
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    r2 = X ** 2 + Y ** 2
    A = (np.exp(-r2 / w ** 2) + 0.03 if kind == 'pedestal'
         else np.exp(-(r2 / w ** 2) ** 2))
    return A * np.exp(1j * k * r2 / (2 * R)), dx, R


def _refused_as_unreliable(E, dx):
    """True when the default call refuses with the curvature-fit refusal;
    any other ValueError is re-raised (it is not the limit recorded here, so
    the strict xfail must not absorb it)."""
    try:
        la.carrier_referenced_fit_radius(E, LAM, dx)
    except ValueError as exc:
        if 'may be unreliable' not in str(exc):
            raise
        return True
    return False


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    'KNOWN LIMIT (refactor stage 2 round 3): the on_aliased bar is '
    'calibrated on Gaussian beams.  A Gaussian on a 3 % amplitude pedestal '
    'is ACCEPTED at 0.8 rad per pixel with R_fit / R = 6.66 (measured): the '
    'pedestal is below the 5 % bright mask and carries the moment.'))
def test_on_aliased_refuses_a_pedestal_dominated_wrong_fit():
    E, dx, R = _fit_family('pedestal', 0.8)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = la.carrier_referenced_fit_radius(E, LAM, dx, on_aliased='ignore')
    # the premise, outside what the xfail accepts: the fit is badly wrong
    if not abs(r / R - 1.0) > 1.0:
        pytest.fail('premise: the pedestal fit must be badly wrong, got '
                    f'R_fit / R = {r / R}')
    assert _refused_as_unreliable(E, dx)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    'KNOWN LIMIT (refactor stage 2 round 3): a super-Gaussian (order 2, '
    'w 120 um, R -2 mm) is REFUSED at 2.0 rad per pixel at w where the fit '
    'is right to 2.4e-6 (measured).'))
def test_on_aliased_does_not_refuse_a_right_super_gaussian_fit():
    E, dx, R = _fit_family('supergauss', 2.0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = la.carrier_referenced_fit_radius(E, LAM, dx, on_aliased='ignore')
    # the premise, outside what the xfail accepts: the fit is right
    if not abs(r / R - 1.0) < 1e-5:
        pytest.fail('premise: the super-Gaussian fit must be right, got '
                    f'R_fit / R = {r / R}')
    assert not _refused_as_unreliable(E, dx)


# ---------------------------------------------------------------------------
# H13 -- on_aperture_beam can be made fatal
# ---------------------------------------------------------------------------
def test_on_aperture_beam_error_refuses_and_silent_is_an_alias():
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=1.8e-3)
    E = _gauss(256, 8e-6, 0.2e-3)
    kw = dict(prescription=presc, wavelength=LAM, dx=8e-6, ray_subsample=2,
              n_workers=1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='aperture:beam ratio'):
            la.apply_real_lens_traced(E, on_aperture_beam='error', **kw)
        a = la.apply_real_lens_traced(E, on_aperture_beam='silent', **kw)
        b = la.apply_real_lens_traced(E, on_aperture_beam='ignore', **kw)
    assert np.array_equal(a, b)


# ---------------------------------------------------------------------------
# H15 -- the 'real_lens' element forwards every keyword and refuses typos
# ---------------------------------------------------------------------------
def test_real_lens_element_forwards_surface_model_and_refuses_unknown():
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=1.8e-3)
    E = _gauss(256, 8e-6, 0.3e-3)
    direct_tf = la.apply_real_lens(E, prescription=presc, wavelength=LAM,
                                   dx=8e-6, surface_model='tangent_facet')
    direct_thin = la.apply_real_lens(E, prescription=presc, wavelength=LAM,
                                     dx=8e-6)
    els = [{'type': 'real_lens', 'prescription': presc,
            'surface_model': 'tangent_facet'}]
    walk = la.propagate_through_system(E, els, LAM, 8e-6)
    walk = walk[0] if isinstance(walk, tuple) else walk
    assert np.array_equal(np.asarray(walk), direct_tf)   # forwarded
    assert not np.array_equal(direct_tf, direct_thin)    # and it matters
    with pytest.raises(ValueError, match='unrecognised key'):
        la.propagate_through_system(
            E, [{'type': 'real_lens', 'prescription': presc,
                 'surface_modle': 'tangent_facet'}], LAM, 8e-6)


# ---------------------------------------------------------------------------
# H5 -- the fine-retrace cap is announced; an exact size is honoured
# ---------------------------------------------------------------------------
def _exact_chain(**fr):
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=2.0e-3)
    focus = {'dx_out': 1e-6, 'N_out': 128}
    focus.update(fr)
    return la.propagate_traced_carrier_chain(
        _gauss(256, 8e-6, 0.3e-3), [presc], LAM, 8e-6, ray_subsample=2,
        n_workers=1, final_distance=36e-3, final_leg='exact',
        focus_readout=focus)


def _fine(res):
    for c in la.numerics_fingerprint(res)['children'] or []:
        pass
    return la.numerics_fingerprint(res)['resolved']['fine_retrace']


def test_fine_retrace_cap_is_announced_and_exact_size_is_used():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ref = _exact_chain(n_fine_cap=16384)
    fr0 = _fine(ref)
    req, win, nyq = (fr0['n_fine_requested'], fr0['window'],
                     fr0['nyquist_dx'])
    n_bare = win / nyq
    between = int(2 * np.ceil(1.1 * n_bare / 2))
    assert n_bare < between < req, (n_bare, between, req)
    # (a) a binding cap ABOVE bare Nyquist: announced (was silent) + recorded
    with pytest.warns(RuntimeWarning, match='binds the fine retrace'):
        res = _exact_chain(n_fine_cap=between)
    g = [x for x in la.numerics_fingerprint(res)['guards']
         if x['guard'] == 'n_fine_cap:measurement']
    assert g and g[0]['fired'] and g[0]['value'] == between
    # (b) the exact size is the size that ran, with no announcement, and it
    #     is the same field as the capped run (same grid, same physics)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        ex = _exact_chain(n_fine_cap=between, n_fine_retrace=between)
    assert not [r for r in rec if 'binds the fine retrace' in str(r.message)]
    assert _fine(ex)['n_fine'] == between
    assert np.array_equal(np.asarray(ex.field), np.asarray(res.field))
    # (c) BELOW bare Nyquist the on-axis retrace now refuses like the tilted
    below = int(2 * np.floor(0.8 * n_bare / 2))
    with pytest.raises(RuntimeError, match='coarser than the exit'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            _exact_chain(n_fine_cap=below)


def test_on_axis_retrace_below_nyquist_is_refused_where_it_is_measured_wrong():
    """Review condition 3: the on-axis twin of the tilted refusal, backed by
    a measured wrong answer.  The fixture above with a beam that fills the
    2 mm aperture (w 0.6 mm), read out by the exact focus read-out; the
    reference is the same chain at the requested retrace size (256).
    Measured against it (field relative L2, power ratio), by retrace size
    as a fraction of the bare-Nyquist count 62.5:

        fraction  n_fine  field L2  power
        0.60      36      0.353     0.700
        0.80      50      0.160     0.911    <- pinned here
        0.99      60      0.087     0.976
        1.05      66      0.052     0.990    (above Nyquist: runs, warned
        1.30      82      0.0056    0.999     when n_fine_cap binds)

    CONSERVATIVE where the beam does not fill the window: the w 0.3 mm beam
    of the test above reads 3.9e-3 at 0.80 and is refused all the same
    (on_tilt_exact_grid='warn' runs it)."""
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=2.0e-3)

    def run(n_fine_cap, policy='error'):
        return la.propagate_traced_carrier_chain(
            _gauss(256, 8e-6, 0.6e-3), [presc], LAM, 8e-6, ray_subsample=2,
            n_workers=1, final_distance=36e-3, final_leg='exact',
            focus_readout={'dx_out': 1e-6, 'N_out': 128,
                           'n_fine_cap': n_fine_cap},
            on_tilt_exact_grid=policy)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ref = run(16384)
        fr0 = _fine(ref)
        n_bare = fr0['window'] / fr0['nyquist_dx']
        below = int(2 * np.floor(0.8 * n_bare / 2))
        assert below == 50, (n_bare, below)
        with pytest.raises(RuntimeError, match='coarser than the exit'):
            run(below)
        got = np.asarray(run(below, 'warn').field)
    Er = np.asarray(ref.field)
    c = np.vdot(Er, got) / np.vdot(Er, Er)
    l2 = float(np.linalg.norm(got - c * Er) / np.linalg.norm(got))
    p = float((np.abs(got) ** 2).sum() / (np.abs(Er) ** 2).sum())
    assert l2 == pytest.approx(0.1595, abs=5e-3), l2
    assert p == pytest.approx(0.9106, abs=5e-3), p


# ---------------------------------------------------------------------------
# audit (census 4.5 "y divided by dx"): the residual-spread detector on an
# anamorphic grid -- reachable through the chain's per-group gate after an
# astigmatic leg.  On main the y tilt read dy/dx times too large.
# ---------------------------------------------------------------------------
def test_residual_spread_uses_dy_for_the_y_increments():
    from lumenairy.elements._lens_traced import _carrier_residual_rms
    n, dx, dy, th = 256, 2e-6, 4e-6, 5e-3
    x = (np.arange(n) - n / 2) * dx
    y = (np.arange(n) - n / 2) * dy
    X, Y = np.meshgrid(x, y)
    E = np.exp(-(X ** 2 + Y ** 2) / (150e-6) ** 2
               + 1j * 2 * np.pi / LAM * th * Y)
    assert _carrier_residual_rms(E, None, LAM, dx, dy) == pytest.approx(
        th, rel=1e-3)
    # Stage 2 (one local-direction estimator): the y pitch is REQUIRED
    # (it used to default to dx and read the y tilt dy/dx too large).
    with pytest.raises(TypeError):
        _carrier_residual_rms(E, None, LAM, dx)


# ---------------------------------------------------------------------------
# H12 / H16 -- the pipeline no longer weakens guards or ignores params
# ---------------------------------------------------------------------------
def _pipeline():
    here = os.path.dirname(os.path.abspath(__file__))
    pipe = os.path.abspath(os.path.join(here, '..', '..', 'validation'))
    if not os.path.isdir(os.path.join(pipe, 'pipeline')):
        pytest.skip('validation/pipeline not present')
    if pipe not in sys.path:
        sys.path.insert(0, pipe)
    import pipeline.sources as S
    import pipeline.spec as SP
    return S, SP


def test_pipeline_leg_guards_default_to_the_library_refusal():
    _S, SP = _pipeline()
    leg = SP.LegSpec(distance=1e-3)
    assert leg.on_replica == 'error' and leg.on_readout_window == 'error'
    agg = SP.AggregateSpec(dx_common=1e-6, n_common=64)
    assert agg.on_source_window == 'error' and agg.pad_source is False


def test_traced_runner_refuses_params_it_does_not_read():
    S, SP = _pipeline()
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.join(here, '..', '..', 'validation', 'pipeline', 'specs',
                     'd_willow_32order.json')
    with open(p) as fh:
        d = json.load(fh)
    d['chain']['kind'] = 'traced'
    d['chain']['params'] = {'ray_subsample': 4}
    spec = SP.PipelineSpec.from_dict(d)
    beam = S.Beam(key='b0', label='b0', index=0, weight=1.0 + 0j,
                  frame_centre=(0.0, 0.0),
                  payload={'tilt': [0.0, 0.0], 'R_doe': 1.0})
    with pytest.raises(SP.SpecError, match='reads no params'):
        S.run_chain_traced(beam, {}, spec)


# ---------------------------------------------------------------------------
# review N1: the multi-chain worker clamp prices the fine grid the chains
# really build, not n_fine_cap
# ---------------------------------------------------------------------------
def test_worker_clamp_prices_the_probe_measured_fine_grid(monkeypatch):
    """A 128^2 two-congruence multi with the default n_fine_cap (16384) was
    priced at ~105 GB per worker and forced serial on a 12 GB box.  The probe
    pass measures the fine grids each chain builds; the clamp must price
    THAT (and say which grid it priced)."""
    from lumenairy.propagators import carrier as C
    seen = {}
    real = C._multi_resolve_workers

    def spy(requested, K, shape0, min_free_gb, fn, n_fine_cap=None,
            n_fine_source=None):
        seen['n_fine_cap'] = n_fine_cap
        seen['source'] = n_fine_source
        return real(requested, K, shape0, min_free_gb, fn,
                    n_fine_cap=n_fine_cap, n_fine_source=n_fine_source)

    monkeypatch.setattr(C, '_multi_resolve_workers', spy)
    n, dx = 128, 12e-6
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=1.2e-3)
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E0 = np.exp(-(X ** 2 + Y ** 2) / (0.2e-3) ** 2).astype(complex)
    E1 = np.exp(-((X - 2e-3) ** 2 + Y ** 2) / (0.2e-3) ** 2).astype(complex)
    congr = [{'field': E0, 'carrier': float('inf'), 'name': 'c0'},
             {'field': E1, 'carrier': float('inf'), 'name': 'c1'}]
    from lumenairy._math.field_resample import policy_scope
    # the beams are read outside the element grid; this test checks the clamp pricing
    with warnings.catch_warnings(record=True) as w, policy_scope('warn'):
        warnings.simplefilter('always')
        res = la.propagate_traced_carrier_chain_multi(
            congr, [presc], 1.31e-6, dx,
            output_grid=dict(dx_out=1e-6, N_out=64),       # default cap
            final_distance=36e-3, ray_subsample=2, n_workers=1,
            final_leg='exact', on_multi_congruence='ignore',
            congruence_workers=None)
    assert any(issubclass(x.category, RuntimeWarning)
               and 'OUTSIDE THE SAMPLED FIELD' in str(x.message) for x in w)
    assert res is not None
    # serial call: the clamp is still consulted, with the MEASURED size
    assert seen['n_fine_cap'] is not None
    assert 0 < seen['n_fine_cap'] <= 2048 < C._FINE_GRID_DEFAULT_CAP
    assert 'probe pass measured' in seen['source']
    per_worker = C._fine_grid_peak_bytes(seen['n_fine_cap'], n_px=n * n)
    assert per_worker < 3e9, per_worker        # was ~105 GB at the cap
    assert not [x for x in w if 'would need' in str(x.message)]


def test_worker_clamp_message_names_the_priced_grid(monkeypatch):
    from lumenairy.propagators import carrier as C

    class _VM:
        available = int(4e9)

    import psutil
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: _VM())
    with pytest.warns(RuntimeWarning, match=r'16384\^2 fine grid \(n_fine_cap'):
        got = C._multi_resolve_workers(
            2, 2, (128, 128), 0.0, 'f', n_fine_cap=16384,
            n_fine_source='n_fine_cap, the most the exact leg may build')
    assert got == 1


# ---------------------------------------------------------------------------
# conventions audit #11 (odd N) and #16 (dy)
# ---------------------------------------------------------------------------
# Re-recorded at stage 2 (the remap resamples through the library's one
# complex resampler, lumenairy._math.field_resample): 6.05e-5 / 5.35e-5 /
# 4.31e-5 / 4.10e-5 -> 2.462e-5 / 2.461e-5 / 2.463e-5 / 2.462e-5.  Cause,
# measured: the former resample prefiltered with the MIRROR boundary but
# sampled as if the field were zero outside, so it missed the samples near
# the grid edge; this decentred beam is still 5.3e-4 of its peak at the
# nearest edge (N 128), and that edge error was most of the old l2.  The
# zero-extended spline removes it, leaving the models' own difference, now
# the same on both parities to 0.03 %.
@pytest.mark.parametrize('n, dx, want_l2', [
    (128, 8e-6, 2.462e-5), (129, 8e-6, 2.461e-5),
    (256, 4e-6, 2.463e-5), (257, 4e-6, 2.462e-5)])
def test_tangent_facet_remap_is_as_accurate_on_an_odd_grid(n, dx, want_l2):
    """Review condition 3 (no refusal without a measured error).  1b refused
    odd grids here on the argument that the pull-back's (i - N//2) d axes
    and the screens' (i - N/2) d put pixel centres half a pixel apart.  The
    pull-back runs in pixel-index space and the (i - N//2) d frame is used
    only to fit and re-apply the demodulating quadratic in one frame, so the
    offset cancels.  Measured on a decentred beam (the reviewer's e7 probe):
    remap against tangent_facet on the same field, field relative L2 and
    centroid shift, are the same on both parities -- a half-pixel shift
    would read 0.5 px and a field difference of order 1e-1."""
    presc = la.make_singlet(R1=20e-3, R2=-20e-3, d=3e-3, glass='N-BK7',
                            aperture=1.6e-3)
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-((X - 0.1e-3) ** 2 + (Y + 0.05e-3) ** 2)
               / (0.15e-3) ** 2).astype(complex)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for m in ('tangent_facet', 'tangent_facet_remap'):
            out[m] = np.asarray(la.apply_real_lens(
                E, prescription=presc, wavelength=LAM, dx=dx,
                surface_model=m))
    a, b = out['tangent_facet'], out['tangent_facet_remap']
    c = np.vdot(a, b) / np.vdot(a, a)
    l2 = float(np.linalg.norm(b - c * a) / np.linalg.norm(b))
    Ia, Ib = np.abs(a) ** 2, np.abs(b) ** 2
    sx = float(((Ib * X).sum() / Ib.sum() - (Ia * X).sum() / Ia.sum()) / dx)
    sy = float(((Ib * Y).sum() / Ib.sum() - (Ia * Y).sum() / Ia.sum()) / dx)
    assert l2 == pytest.approx(want_l2, rel=0.02), l2
    # measured -1.45e-4 / +7.3e-5 px (N 128 / 129), -2.91e-4 / +1.45e-4 px
    # (N 256 / 257): equal on both parities
    assert abs(sx) < 5e-4 and abs(sy) < 5e-4, (sx, sy)


def test_gbd_sampling_honours_dy():
    """recommend_gbd_sampling divided the y gradient by dx whatever the grid.
    The same physical field (an elliptical Gaussian) sampled at dy = 2 dx
    must get the recommendation of the square grid; the old reading of the
    anisotropic grid halved the step."""
    from lumenairy.propagators.gbd import recommend_gbd_sampling
    n, dx, w = 128, 2e-6, 60e-6
    xs = (np.arange(n) - n / 2) * dx

    def field(ysc):
        y = (np.arange(n) - n / 2) * dx * ysc
        return np.exp(-(xs[None, :] / w) ** 2
                      - (y[:, None] / (w / 3)) ** 2).astype(complex)

    a = recommend_gbd_sampling(field(1), dx, oversample=1.0)
    b = recommend_gbd_sampling(field(2), dx, oversample=1.0, dy=2 * dx)
    c = recommend_gbd_sampling(field(2), dx, oversample=1.0)   # old reading
    assert b['sample_step'] == a['sample_step'] == 10
    assert c['sample_step'] == 5


# ---------------------------------------------------------------------------
# conventions audit #2: every chain result states where its array is
# ---------------------------------------------------------------------------
def test_chain_result_states_grid_centre_and_frame_on_every_path():
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=1.2e-3)
    n, dx, lam = 128, 12e-6, 1.31e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / (0.25e-3) ** 2).astype(complex)
    kw = dict(ray_subsample=2, n_workers=1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        # untilted, no readout: lab frame at the axis
        r0 = la.propagate_traced_carrier_chain(E, [presc], lam, dx, **kw)
        # decentred carrier, no readout: chief-ray frame at the chief ray
        car = la.TiltedCarrier(float('inf'), 0.0, 0.0, 0.3e-3, -0.1e-3)
        r1 = la.propagate_traced_carrier_chain(E, [presc], lam, dx,
                                               r_in=car, **kw)
        # focus readout: lab frame at the window centre
        r2 = la.propagate_traced_carrier_chain(
            E, [presc], lam, dx, final_distance=36e-3,
            focus_readout=dict(dx_out=1e-6, N_out=64,
                               centre_out=(2e-6, -1e-6)), **kw)
    assert (r0.frame, r0.grid_centre) == ('lab', (0.0, 0.0))
    assert r1.frame == 'chief_ray'
    xc = [s for s in r1.stages if s.get('target')][-1]
    assert r1.grid_centre == pytest.approx((xc['x_c'], xc['y_c']))
    assert (r2.frame, r2.grid_centre) == ('lab', (2e-6, -1e-6))
    fp = la.numerics_fingerprint(r1)
    assert fp['resolved']['result_frame'] == 'chief_ray'


# ---------------------------------------------------------------------------
# D8a / conventions audit #1 on apply_real_lens_traced_multi(carriers=...)
# ---------------------------------------------------------------------------
def test_traced_multi_checks_each_emitter_against_its_own_carrier():
    """Each emitter field rides its own carrier, so a decentred carrier names
    that beam's position (element convention: the field sits at its real
    offset).  A field built in the CHAIN's convention (beam centred on the
    grid) with the offset carrier is refused -- on the reuse path too, where
    the element's own check cannot run."""
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=2.4e-3)
    n, dx, lam = 128, 12e-6, 1.31e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    off = (0.24e-3, 0.0)

    def beam(cx):
        return np.exp(-((X - cx) ** 2 + Y ** 2) / (0.15e-3) ** 2).astype(
            complex)

    car = la.TiltedCarrier(float('inf'), 0.0, 0.0, *off)
    good = [beam(off[0]), beam(-off[0])]
    cars = [car, la.TiltedCarrier(float('inf'), 0.0, 0.0, -off[0], 0.0)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for reuse in (True, False):
            la.apply_real_lens_traced_multi(
                good, prescription=presc, wavelength=lam, dx=dx,
                carriers=cars, reuse_prepared=reuse, ray_subsample=2,
                n_workers=1)
            wrong = [beam(0.0), beam(-off[0])]        # chain convention
            with pytest.raises(ValueError):
                la.apply_real_lens_traced_multi(
                    wrong, prescription=presc, wavelength=lam, dx=dx,
                    carriers=cars, reuse_prepared=reuse, ray_subsample=2,
                    n_workers=1)


def test_traced_multi_frame_check_is_dispositionable_on_both_paths():
    """The per-emitter check's keywords belong to THIS function's check, which
    runs on both paths.  They used to be read only after the prepared-screen
    keyword screen, which refused ``on_carrier_frame`` as a keyword
    ``prepare_real_lens_traced`` cannot take -- so on the DEFAULT reuse path
    the guard could not be dispositioned at all.  Now: the refusal names the
    emitter, 'warn' runs with that warning, 'ignore' runs silently, and the
    reuse and per-emitter paths agree."""
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=2.4e-3)
    n, dx, lam = 128, 12e-6, 1.31e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    off = 0.24e-3
    wrong = [np.exp(-((X - c) ** 2 + Y ** 2) / (0.15e-3) ** 2).astype(complex)
             for c in (0.0, -off)]                  # field 0 not at its carrier
    cars = [la.TiltedCarrier(float('inf'), 0.0, 0.0, off, 0.0),
            la.TiltedCarrier(float('inf'), 0.0, 0.0, -off, 0.0)]
    kw = dict(prescription=presc, wavelength=lam, dx=dx, carriers=cars,
              ray_subsample=2, n_workers=1, on_undersample='silent')
    out = {}
    for reuse in (True, False):
        with pytest.raises(ValueError, match='at emitter field 0'):
            la.apply_real_lens_traced_multi(wrong, reuse_prepared=reuse, **kw)
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter('always')
            la.apply_real_lens_traced_multi(wrong, reuse_prepared=reuse,
                                            on_carrier_frame='warn', **kw)
        assert [w for w in wl if 'at emitter field 0' in str(w.message)]
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter('always')
            out[reuse] = np.asarray(la.apply_real_lens_traced_multi(
                wrong, reuse_prepared=reuse, on_carrier_frame='ignore', **kw))
        assert not [w for w in wl if 'emitter field' in str(w.message)]
    scale = float(np.max(np.abs(out[False])))
    assert scale > 0.0
    assert np.max(np.abs(out[True] - out[False])) <= 1e-6 * scale


# ---------------------------------------------------------------------------
# resource defect (audit plate study): the ray-fit design matrix is bounded
# ---------------------------------------------------------------------------
def test_ray_fit_design_matrix_beyond_the_ram_budget_is_refused():
    """A decentred carrier with a 25.4 mm aperture at N = 4096 asked for a
    48.2 GiB design matrix in the decentred-fit arbiter with no clamp (a
    silent process death).  The construction now refuses above half the RAM
    budget, naming the size; here the budget is pinned small so a modest
    call crosses it."""
    from lumenairy.elements import _lens_traced as LT
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=1.2e-3)
    n, dx = 128, 12e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / (0.25e-3) ** 2).astype(complex)
    LT._cheb_design_memory_check(1000, 28)                  # small: passes
    with la.override(max_ram=2_000_000):                     # 2 MB budget
        with pytest.raises(MemoryError, match='design matrix'):
            LT._cheb_design_memory_check(101 * 101, 28)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(MemoryError, match='ray_subsample'):
                la.apply_real_lens_traced(
                    E, prescription=presc, wavelength=1.31e-6, dx=dx,
                    ray_subsample=1, n_workers=1)


def test_ray_fit_peak_beyond_the_ram_budget_is_refused_before_allocating():
    """The design matrix is not the peak.  A weighted decentred fit holds the
    matrix, its retained-row copy and the QR step-down's working copies at
    once: measured 4.81x the matrix (the b5411554 reviewer's case, N-BK7
    f ~ 10 mm, beam at x0 1.2 mm, -35 mrad; at N 1536 that is 8.7 GiB of
    matrix and 42 GiB of peak, and the reviewer's box died allocating the
    8.00 GiB (6969755, 154) LAPACK copy).  Before: the guard priced the matrix
    alone against half the budget, so any budget between 2x and 4.8x the
    matrix passed it and the solve then over-ran the budget.  Here the budget
    sits in that window; the construction must refuse, naming the predicted
    peak, BEFORE the matrix is allocated."""
    import tracemalloc

    from lumenairy.elements import _lens_traced as LT
    n, order = 64, 16                                  # 4096 samples, 153 terms
    xs = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    vals = 0.3 * X ** 2 + 0.1 * X * Y - 0.2 * Y ** 3
    wts = np.exp(-((X - 0.5) ** 2 + Y ** 2) / 0.3)
    wts[wts < 1e-3] = 0.0                              # rows dropped -> a copy
    n_terms = (order + 1) * (order + 2) // 2
    design = n * n * n_terms * 8
    n_kept = int(np.count_nonzero(wts > 0))
    peak = LT._cheb_fit_peak_bytes(n * n, n_terms, n_kept=n_kept, order=order)
    assert peak > 4.0 * design                         # 4.78x on this lattice
    budget = int(2.2 * design)
    assert design <= 0.5 * budget < peak               # the matrix-only rule
    with la.override(max_ram=budget):                  # passed this budget
        tracemalloc.start()
        try:
            with pytest.raises(MemoryError, match='predicted peak'):
                LT._Cheb2DEvaluator(xs, xs, vals, order=order, weights=wts)
            used = tracemalloc.get_traced_memory()[1]       # peak
        finally:
            tracemalloc.stop()
    assert used < 0.25 * design, used                  # refused before A_full
    # with the budget above the predicted peak the same fit builds
    with la.override(max_ram=int(1.05 * peak)):
        LT._Cheb2DEvaluator(xs, xs, vals, order=order, weights=wts)
    # and through the element, on the reviewer's geometry at N 128 (matrix
    # 0.061 GiB, predicted peak 0.293 GiB, measured 0.293): a 0.2 GiB budget
    # passes the matrix rule and refuses on the peak
    lam = 1.55e-6
    nb = float(la.get_glass_index('N-BK7', lam))
    rr = 2 * (nb - 1) * 10e-3
    lens = la.make_singlet(rr, -rr, 2.5e-3, 'N-BK7', aperture=6e-3)
    N, span, x0, th, w = 128, 5.0e-3, 1.2e-3, -0.035, 0.25e-3
    dx = span / N
    x = (np.arange(N) - N // 2) * dx
    XX, YY = np.meshgrid(x, x)
    car = la.TiltedCarrier(np.inf, float(np.sin(th)), 0.0, x0, 0.0)
    E = (np.exp(-((XX - x0) ** 2 + YY ** 2) / w ** 2)
         * np.exp(1j * 2 * np.pi / lam * car.L * XX)).astype(complex)
    with la.override(max_ram=int(0.2 * 2 ** 30)):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with pytest.raises(MemoryError, match='predicted peak'):
                la.apply_real_lens_traced(
                    E, prescription=lens, wavelength=lam, dx=dx, carrier=car,
                    n_workers=1, preserve_input_phase='remap',
                    amplitude_model='ray_density', remap_sampling='full',
                    ray_subsample=1, fit_radius_beam_factor=2.0)


# ---------------------------------------------------------------------------
# review condition 6: non-finite input, and the multi element's frame check
# on a dy != dx grid (the reviewer's e3 fixtures)
# ---------------------------------------------------------------------------
def _e3(n=256, dx=8e-6, dy=None):
    dy = dx if dy is None else dy
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=3.0e-3)
    x = (np.arange(n) - n / 2) * dx
    y = (np.arange(n) - n / 2) * dy
    X, Y = np.meshgrid(x, y)
    w, x0, y0 = 0.15e-3, 0.2e-3, 0.4e-3
    E = np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / w ** 2).astype(complex)
    return presc, E, la.TiltedCarrier(np.inf, 0.0, 0.0, x0, y0)


@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_non_finite_input_is_refused_at_the_chain_entry(bad):
    """The reviewer's case: the 'offset applied twice' mistake (field at
    (x0, y0) on the chain's tracking grid plus a decentred carrier) with ONE
    non-finite pixel.  The NaN made the beam-position guard read "no power"
    and pass, and the chain returned an all-NaN field (on the base too); it
    is now refused at the entry, before any guard, with the count and the
    first index."""
    presc, E, car = _e3()
    E[3, 5] = bad
    E[7, 1] = bad
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match=r'2 non-finite sample\(s\)') as ei:
            la.propagate_traced_carrier_chain(
                E, [presc], LAM, 8e-6, r_in=car, ray_subsample=2,
                n_workers=1, final_distance=0.0)
    assert 'propagate_traced_carrier_chain' in str(ei.value)
    assert 'the first at index (3, 5)' in str(ei.value)
    g = [x for x in ei.value.numerics_fingerprint['guards']
         if x['guard'] == 'non_finite_input']
    assert g and g[0]['fired'] and g[0]['value'] == 2, g


def test_non_finite_input_is_refused_by_the_element_and_the_multi_element():
    presc, E, car = _e3()
    E[0, 0] = np.nan
    kw = dict(prescription=presc, wavelength=LAM, dx=8e-6, ray_subsample=2,
              n_workers=1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match=r'1 non-finite sample\(s\) .*'
                           r'the first at index \(0, 0\)'):
            la.apply_real_lens_traced(E, carrier=car, **kw)
        # the prepared (reuse) path of the multi element does not pass
        # through the element's entry: checked per emitter
        good = _e3()[1]
        with pytest.raises(ValueError, match='emitter field 1 holds 1 '
                                             'non-finite'):
            la.apply_real_lens_traced_multi(
                [good, E], carriers=[np.inf, np.inf], **kw)


def test_multi_frame_check_reads_y_with_dy():
    """On a dy = 2 dx grid the per-emitter frame check read the y centroid
    with dx and refused a correctly placed field with a FALSE frame
    diagnosis ("... beam radii ... from where the carrier puts it"); the
    real reason the call cannot run is that the traced element needs square
    pixels, which is what it now says."""
    presc, E, car = _e3(dy=16e-6)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError) as ei:
            la.apply_real_lens_traced_multi(
                [E], carriers=[car], reuse_prepared=False, dy=16e-6,
                prescription=presc, wavelength=LAM, dx=8e-6,
                ray_subsample=2, n_workers=1)
    msg = str(ei.value)
    assert 'requires square pixels' in msg, msg[:300]
    assert 'beam radii' not in msg, msg[:300]


def test_changelog_lists_every_reviewed_default_change():
    """Review condition 5: every change of default behaviour the review
    counted (its section A, items 1-25, plus 2a / 2b) is named in the
    CHANGELOG's Unreleased block, in one list, including the ones it found
    named nowhere (2a, 17, 25) or only in passing (13, 14, 22, ...)."""
    import pathlib
    import re
    text = (pathlib.Path(la.__file__).resolve().parents[1]
            / 'CHANGELOG.md').read_text(encoding='utf-8')
    unreleased = text.split('## [Unreleased]', 1)[1].split('\n## [', 1)[0]
    head = "### Changed -- the refusing-guards package's default changes"
    assert head in unreleased
    block = unreleased.split(head, 1)[1].split('\n### ', 1)[0]
    flat = ' '.join(block.split())
    nums = [int(m) for m in re.findall(r'(?m)^(\d+)\. ', block)]
    assert nums == list(range(1, 27)), nums
    for needle in ('2a. Consequence', '2b. Consequence', 'GAP-FOCUS',
                   "on_poly_fit_residual='auto'", 'on_undersample',
                   'on_aliased', 'n_fine_retrace', 'on_aperture_beam',
                   'stationary_phase_launch', 'pyFFTW', '(i - N/2) d',
                   '_carrier_residual_rms(dy=)', 'no common refusal base',
                   'no longer written into the environment',
                   'ANY unknown key',
                   'converge_gbd_sampling', 'grid_centre',
                   'Non-finite input'):
        assert needle in flat, needle


# ---------------------------------------------------------------------------
# 1b review (conditions check 3a35b27d..d197e4e9): non-finite CARRIER
# parameters.  carrier=nan / TiltedCarrier(R=nan) were taken for a plane wave
# in silence by both elements (bitwise equal to carrier=inf, on the base too);
# the chain refused r_in=nan but blamed the (finite) input field.
# ---------------------------------------------------------------------------
_E3_KW = dict(wavelength=LAM, dx=8e-6, ray_subsample=2, n_workers=1)


@pytest.mark.parametrize('car, param', [
    (np.nan, 'R=nan'),
    (la.TiltedCarrier(np.nan, 0.0, 0.0), 'R=nan'),
    (la.TiltedCarrier(np.inf, np.nan, 0.0), 'L=nan'),          # direction
    (la.TiltedCarrier(-0.5, 0.0, 0.0, np.inf, 0.0), 'x0=inf'),  # offset
], ids=['scalar_nan', 'tilted_R_nan', 'tilted_L_nan', 'tilted_x0_inf'])
def test_a_non_finite_carrier_is_refused_by_the_element(car, param):
    presc, E, _ = _e3()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='is not finite where it must '
                                             'be') as ei:
            la.apply_real_lens_traced(E, prescription=presc, carrier=car,
                                      **_E3_KW)
    assert param in str(ei.value) and 'apply_real_lens_traced' in str(
        ei.value), str(ei.value)[:300]


def test_a_nan_carrier_is_refused_by_the_multi_element():
    presc, E, _ = _e3()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match=r'carrier of emitter 1 .*R=nan'):
            la.apply_real_lens_traced_multi(
                [E, E], carriers=[np.inf, np.nan], prescription=presc,
                **_E3_KW)


def test_the_chain_names_a_nan_carrier_not_the_field():
    presc, E, _ = _e3()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError) as ei:
            la.propagate_traced_carrier_chain(
                E, [presc], LAM, 8e-6, r_in=np.nan, ray_subsample=2,
                n_workers=1, final_distance=0.0)
    msg = str(ei.value)
    assert 'carrier r_in' in msg and 'R=nan' in msg, msg[:300]
    assert 'input field' not in msg, msg[:300]


def test_plane_wave_carriers_stay_legal_and_agree():
    """R = +inf and -inf are the collimated (plane-wave) carrier: they run,
    bitwise equal to each other and to the plain plane-wave call (no
    carrier); a genuinely non-finite FIELD keeps its own message."""
    presc, _E, _ = _e3()
    x = (np.arange(256) - 128) * 8e-6
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / (0.15e-3) ** 2).astype(complex)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = {c: np.asarray(la.apply_real_lens_traced(
            E, prescription=presc, carrier=c, **_E3_KW))
            for c in (np.inf, -np.inf)}
        plain = np.asarray(la.apply_real_lens_traced(
            E, prescription=presc, **_E3_KW))
        assert np.array_equal(out[np.inf], out[-np.inf])
        assert np.array_equal(out[np.inf], plain)
        En = E.copy()
        En[2, 3] = np.nan
        with pytest.raises(ValueError, match=r'the input field holds 1 '
                           r'non-finite sample\(s\) .* first at index '
                           r'\(2, 3\)'):
            la.apply_real_lens_traced(En, prescription=presc, carrier=np.inf,
                                      **_E3_KW)
