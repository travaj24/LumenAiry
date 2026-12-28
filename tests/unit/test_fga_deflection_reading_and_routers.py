"""The FGA deflection reading is a property of the input field and the lens,
and the routers do not raise a refusal of a member they chose.

The reading D is the power-weighted mean squared change of slope the
prescription gives the input field's own rays.  It does not depend on the
beamlet width or the output distance, so an accurate call read far past a
lens is not flagged for its distance.  It does not order the error across
lenses either, so it warns by default (``on_ray_bending='warn'``) and does
not refuse.  The routers (``apply_real_lens_auto`` /
``apply_real_lens_universal``), when a member they chose refuses the field,
send it to another member with a warning.

References: the split-step element plus the exact angular spectrum on a
grid zero-padded 4x (2x agrees to 1e-6 or better on these fixtures).
Every error is asserted in a band around its measured value.

ASCII only.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators import fga

LAM = 1e-6


def _gb(n, dx, w, x0=0.0, tx=0.0):
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    return (np.exp(-((X - x0) ** 2 + Y ** 2) / w ** 2)
            * np.exp(1j * 2 * np.pi / LAM * tx * X)).astype(complex)


def _ref(E, p, dx, z, q=4):
    n = E.shape[0]
    pad = (q - 1) * n // 2
    a = np.asarray(la.apply_real_lens(np.pad(E, pad), prescription=p,
                                      wavelength=LAM, dx=dx))
    if z:
        a = np.asarray(la.angular_spectrum_propagate(a, z, LAM, dx))
    return a[pad:pad + n, pad:pad + n]


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _rec():
    return (la.last_numerics_fingerprint() or {}).get('resolved', {})


def _run(call):
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        out = call()
    return out, [str(w.message) for w in wl
                 if issubclass(w.category, RuntimeWarning)]


def _fast():
    return la.make_singlet(R1=0.004, R2=-0.004, d=1.5e-3, glass='N-BK7',
                           aperture=2.4e-3)


def test_the_reading_does_not_depend_on_the_output_distance():
    """R +-8 mm singlet, w 60 um, 128 x 4 um: the same D at every plane
    (the beamlet width grows from 46 to 127 um between 2 and 24 mm)."""
    p = la.make_singlet(R1=0.008, R2=-0.008, d=2e-3, glass='N-BK7',
                        aperture=1.5e-3)
    E = _gb(128, 4e-6, 60e-6)
    D = []
    for z in (2e-3, 24e-3):
        D.append(fga._input_deflection(E, 4e-6, 4e-6, p, LAM)[0])
    assert D[0] == D[1]
    assert 2.4e-5 < D[0] < 2.9e-5, D[0]           # measured 2.66e-5


def test_an_accurate_far_plane_call_is_neither_refused_nor_warned():
    """The same beam read 16 mm past that singlet (beamlet width 105 um):
    the published-width-independent reading stays at 2.7e-5, under a tenth
    of its bar, and the call is accurate (measured 5.6e-4)."""
    p = la.make_singlet(R1=0.008, R2=-0.008, d=2e-3, glass='N-BK7',
                        aperture=1.5e-3)
    E = _gb(128, 4e-6, 60e-6)
    out, msgs = _run(lambda: np.asarray(la.apply_real_lens_fga(
        E, prescription=p, wavelength=LAM, dx=4e-6,
        output_plane_distance=16e-3)))
    assert not [m for m in msgs if 'apply_real_lens_fga' in m], msgs
    assert _rec()['fga_bend_D'] < fga._FGA_BEND_BAR / 5
    err = _rel(out, _ref(E, p, 4e-6, 16e-3))
    assert 3e-4 < err < 1.1e-3, err


def test_an_accurate_fast_lens_call_runs_silently():
    """A w 40 um beam 1 mm past an R +-4 mm singlet (NA 0.33): D 4.5e-5, a
    quarter of the bar; measured 8.5e-4."""
    E = _gb(128, 4e-6, 40e-6)
    out, msgs = _run(lambda: np.asarray(la.apply_real_lens_fga(
        E, prescription=_fast(), wavelength=LAM, dx=4e-6,
        output_plane_distance=1e-3)))
    assert not [m for m in msgs if 'apply_real_lens_fga' in m], msgs
    assert _rec()['fga_bend_D'] < fga._FGA_BEND_BAR / 2
    err = _rel(out, _ref(E, _fast(), 4e-6, 1e-3))
    assert 4e-4 < err < 1.7e-3, err


def test_a_strongly_bending_call_warns_and_runs_by_default():
    """A w 60 um beam 120 um off the axis of that singlet: D 9.2e-4, five
    times the bar.  The default call warns and runs (measured 4.8e-3);
    on_ray_bending='error' refuses it before the transport."""
    E = _gb(128, 4e-6, 60e-6, x0=120e-6)
    kw = dict(prescription=_fast(), wavelength=LAM, dx=4e-6,
              output_plane_distance=1e-3)
    out, msgs = _run(lambda: np.asarray(la.apply_real_lens_fga(E, **kw)))
    assert any('changes the direction of the input field' in m for m in msgs), msgs
    assert _rec()['fga_bend_D'] > 2 * fga._FGA_BEND_BAR
    err = _rel(out, _ref(E, _fast(), 4e-6, 1e-3))
    assert 3.5e-3 < err < 6.5e-3, err
    with pytest.raises(ValueError, match='changes the direction'):
        la.apply_real_lens_fga(E, on_ray_bending='error', **kw)
    assert _rec()['fga_transport_readings'].startswith('not evaluated')


def _cut_pair():
    """Two w 70 um beams at +-50 mrad (the routers read them multi-valued
    and send them to FGA) on a 128 x 2 um grid that cuts them at its edge:
    the FGA grid-edge reading refuses the field before its transport."""
    E = _gb(128, 2e-6, 70e-6, tx=50e-3) + _gb(128, 2e-6, 70e-6, tx=-50e-3)
    return E, _fast()


@pytest.mark.parametrize('router', ['universal', 'auto'])
def test_a_router_sends_a_field_its_member_refuses_to_the_split_step_element(router):
    E, p = _cut_pair()
    entry = (la.apply_real_lens_universal if router == 'universal'
             else la.apply_real_lens_auto)
    kw = dict(prescription=p, wavelength=LAM, dx=2e-6,
              output_plane_distance=1e-3)
    with pytest.raises(ValueError, match='cut by its own grid edge'):
        la.apply_real_lens_fga(E, **kw)
    (out, method), msgs = _run(lambda: entry(E, return_method=True, **kw))
    assert method == 'phase_screen', method
    assert any("member refuses this field" in m and 'grid edge' in m
               for m in msgs), msgs
    assert any("The padding's convergence is not checked" in m for m in msgs), msgs
    assert not any('Use apply_real_lens_universal' in m for m in msgs), msgs
    # the member it went to is the split-step element plus the exact angular
    # spectrum on a grid zero-padded 4x, computed as the reference here is
    # (on the caller's own grid it wraps what reaches the edge: 0.256 off)
    assert _rel(np.asarray(out), _ref(E, p, 2e-6, 1e-3)) < 1e-12


def test_a_forced_member_still_raises_its_own_refusal():
    E, p = _cut_pair()
    with pytest.raises(ValueError, match='cut by its own grid edge'):
        la.apply_real_lens_universal(E, prescription=p, wavelength=LAM, dx=2e-6,
                                     output_plane_distance=1e-3, method='fga')


@pytest.mark.slow
@pytest.mark.parametrize('router', ['universal', 'auto'])
def test_the_routers_return_the_crossing_pair_within_the_target(router):
    """Two w 50 um beams at +-50 mrad through the R +-4 mm singlet (128 x 2
    um, 1 mm): the routers send them to FGA, which now runs (D 7.1e-5) at
    7.9e-4; the published routers returned 1.24e-2 there."""
    E = _gb(128, 2e-6, 50e-6, tx=50e-3) + _gb(128, 2e-6, 50e-6, tx=-50e-3)
    entry = (la.apply_real_lens_universal if router == 'universal'
             else la.apply_real_lens_auto)
    (out, method), msgs = _run(lambda: entry(
        E, prescription=_fast(), wavelength=LAM, dx=2e-6,
        output_plane_distance=1e-3, return_method=True))
    assert method == 'fga', method
    err = _rel(np.asarray(out), _ref(E, _fast(), 2e-6, 1e-3))
    assert 5e-4 < err < 1.6e-3, err


def test_auto_sends_a_multi_valued_field_fga_refuses_to_the_split_step_element():
    """A pair of w 150 um beams at +-8 mrad through an R +-25 mm singlet with
    a 0.5 mm stop (128 x 8 um, 5 mm), read multi-valued by the router: FGA's
    stop reading refuses it, and apply_real_lens_auto takes the split-step
    element on a grid zero-padded 4x, not GBD (which returned it 4.43e-2 off,
    power 0.92).  Measured 5.4e-5 off a reference zero-padded 16x (8x
    against 16x: 1.1e-5)."""
    E = _gb(128, 8e-6, 150e-6, tx=8e-3) + _gb(128, 8e-6, 150e-6, tx=-8e-3)
    p = la.make_singlet(R1=0.025, R2=-0.025, d=2.5e-3, glass='N-BK7',
                        aperture=0.5e-3)
    kw = dict(prescription=p, wavelength=LAM, dx=8e-6, output_plane_distance=5e-3)
    (out, method), msgs = _run(lambda: la.apply_real_lens_auto(
        E, return_method=True, **kw))
    assert method == 'phase_screen', method
    assert any("'fga' member refuses this field" in m for m in msgs), msgs
    assert not any('apply_real_lens_gbd' in m for m in msgs), msgs
    assert _rel(np.asarray(out), _ref(E, p, 8e-6, 5e-3, q=8)) < 5e-4


@pytest.mark.parametrize('router', ['universal', 'auto'])
def test_a_multi_valued_field_no_member_takes_is_refused_by_the_router(router):
    """A pair of w 450 um beams at +-50 mrad through the R +-4 mm singlet
    (448 x 4 um, 1 mm): read multi-valued, FGA refuses it (grid edge 0.02)
    and the prescription is outside the split-step element's aberration
    budget (3.2 rad).  Measured: the split-step element (zero-padded 4x) is
    0.39 off the traced element run on each beam and summed (2x against 4x:
    1.7e-3), so the router refuses.  Its message names only overrides this
    entry point accepts, and not the entry point itself as a remedy."""
    x = (np.arange(448) - 224) * 4e-6
    X, Y = np.meshgrid(x, x)
    g = np.exp(-(X ** 2 + Y ** 2) / (450e-6) ** 2)
    E = (g * (np.exp(1j * 2 * np.pi / LAM * 0.05 * X)
              + np.exp(-1j * 2 * np.pi / LAM * 0.05 * X))).astype(complex)
    entry = (la.apply_real_lens_universal if router == 'universal'
             else la.apply_real_lens_auto)
    name = entry.__name__
    from lumenairy._guards import GuardRefusal
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(GuardRefusal, match='no member takes this field') as ei:
            entry(E, prescription=_fast(), wavelength=LAM, dx=4e-6,
                  output_plane_distance=1e-3)
    msg = str(ei.value)
    assert msg.startswith(name + ':') and msg.count(name) == 1, msg
    if router == 'auto':
        assert "method='gbd'" in msg and 'phase_screen' not in msg, msg
        # the GBD override is named with the keyword that lets it run on a
        # field its crossing-beam guard refuses
        assert "on_multi_congruence='warn' in gbd_kwargs" in msg, msg
    else:
        assert "'phase_screen' or 'traced'" in msg and 'gbd' not in msg, msg


def test_the_split_step_re_route_takes_the_callers_method_kwargs():
    """The universal router's re-route runs the split-step element with the
    caller's method_kwargs['phase_screen'] (here fresnel=True, the surface
    transmission losses), on a grid
    zero-padded 4x."""
    E, p = _cut_pair()
    kw = dict(prescription=p, wavelength=LAM, dx=2e-6, output_plane_distance=1e-3)
    (out, method), _ = _run(lambda: la.apply_real_lens_universal(
        E, return_method=True, method_kwargs={'phase_screen': {'fresnel': True}},
        **kw))
    assert method == 'phase_screen', method
    pad = 3 * 128 // 2
    a = np.asarray(la.apply_real_lens(np.pad(E, pad), prescription=p, wavelength=LAM,
                                      dx=2e-6, fresnel=True))
    ref = np.asarray(la.angular_spectrum_propagate(a, 1e-3, LAM, 2e-6))[pad:pad + 128,
                                                                         pad:pad + 128]
    assert _rel(np.asarray(out), ref) < 1e-12
    assert _rel(np.asarray(out), _ref(E, p, 2e-6, 1e-3)) > 1e-9   # the kwarg took effect


def _form_error_lens():
    p = _fast()
    x = (np.arange(128) - 64) * 2e-6
    X, Y = np.meshgrid(x, x)
    # on the LAST surface: there the field has spread into the pad, so the
    # map's values in the pad act (on the first surface the field is zero
    # there and any continuation gives the same answer)
    s1 = dict(p['surfaces'][-1])
    s1['form_error'] = 20e-9 * np.cos(2 * np.pi * X / 60e-6) * np.cos(2 * np.pi * Y / 90e-6)
    return dict(p, surfaces=[dict(s) for s in p['surfaces'][:-1]] + [s1])


@pytest.mark.parametrize('router', ['universal', 'auto'])
def test_the_re_route_continues_a_form_error_map_into_its_pad(router):
    """A surface's form_error map (a sag on the caller's grid) is continued
    into the padded re-route by edge replication; the result equals a padded
    split-step run built here with the map padded the same way."""
    E, _ = _cut_pair()
    p = _form_error_lens()
    entry = (la.apply_real_lens_universal if router == 'universal'
             else la.apply_real_lens_auto)
    (out, method), _ = _run(lambda: entry(
        E, prescription=p, wavelength=LAM, dx=2e-6, output_plane_distance=1e-3,
        return_method=True))
    assert method == 'phase_screen', method
    pad = 3 * 128 // 2

    def padded_run(mode):
        s1 = dict(p['surfaces'][-1])
        s1['form_error'] = np.pad(s1['form_error'], pad, mode=mode)
        pp = dict(p, surfaces=list(p['surfaces'][:-1]) + [s1])
        a = np.asarray(la.apply_real_lens(np.pad(E, pad), prescription=pp,
                                          wavelength=LAM, dx=2e-6))
        return np.asarray(la.angular_spectrum_propagate(
            a, 1e-3, LAM, 2e-6))[pad:pad + 128, pad:pad + 128]

    ref = padded_run('edge')
    assert _rel(np.asarray(out), ref) < 1e-12
    # the convention is visible here: a map continued by zeros gives another
    # field (measured 8.5e-4)
    assert _rel(padded_run('constant'), ref) > 4e-4
    assert _rel(np.asarray(out), _ref(E, _fast(), 2e-6, 1e-3)) > 1e-4   # the map acts


@pytest.mark.parametrize('kw', ['carrier', 'conjugate'])
def test_the_re_route_refuses_a_grid_tied_array_keyword_by_name(kw):
    E, p = _cut_pair()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match=kw + " as an array tied to the caller's grid"):
            la.apply_real_lens_universal(
                E, prescription=p, wavelength=LAM, dx=2e-6, output_plane_distance=1e-3,
                method_kwargs={'phase_screen': {kw: np.zeros((128, 128))}})


def test_the_padded_re_route_is_not_converged_for_an_edge_cut_aberrated_beam():
    """Known limit, pinned at its measured value: a w 100 um beam with two
    waves of (r / w)^4 on 192 x 2 um, which its grid edge cuts (FGA refuses
    it) and the router reads multi-valued, through an R +-25 mm singlet (3
    mm aperture), read 5 mm past it: apply_real_lens_auto's re-route
    (split-step, zero-padded 4x) is 4.7e-3 off the same run zero-padded 16x
    (8x against 16x: 1.4e-4), with only the re-route warning."""
    x = (np.arange(192) - 96) * 2e-6
    X, Y = np.meshgrid(x, x)
    r2 = (X ** 2 + Y ** 2) / (100e-6) ** 2
    E = (np.exp(-r2) * np.exp(1j * 2 * np.pi * 2.0 * r2 ** 2)).astype(complex)
    p = la.make_singlet(R1=0.025, R2=-0.025, d=2.5e-3, glass='N-BK7', aperture=3e-3)
    (out, method), msgs = _run(lambda: la.apply_real_lens_auto(
        E, prescription=p, wavelength=LAM, dx=2e-6, output_plane_distance=5e-3,
        return_method=True))
    assert method == 'phase_screen', method
    assert len(msgs) == 1 and "'fga' member refuses this field" in msgs[0], msgs
    assert "The padding's convergence is not checked" in msgs[0], msgs
    assert "7.6e-3 off the same run zero-padded 16x" in msgs[0], msgs
    err = _rel(np.asarray(out), _ref(E, p, 2e-6, 5e-3, q=16))
    assert 4.2e-3 < err < 5.2e-3, err
