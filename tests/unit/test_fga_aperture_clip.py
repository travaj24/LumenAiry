"""The FGA element judges every stop and the input grid edge before it runs.

A frozen Gaussian beamlet cannot carry a hard edge: a W 400 um beam through
a 0.9 mm stop came back 6.9e-2 to 0.13 relative L2 off the split-step element
whatever the beamlet width, and a W 150 um beam decentred 150 um toward the
stop 3.6e-3 to 1.6e-2 -- silently, the power balance passing.  The guard reads
T, the share of the beamlet weight whose frozen footprint lies beyond a stop
(each at its own surface, paraxial heights) or beyond the input grid, and
refuses above a bar set from those measurements (``on_aperture_clip``); a
field its own grid edge cuts is refused by a second reading, its amplitude on
the outermost pixel ring.  The element applies no surface
clear aperture itself, so a beam one cuts is refused too.  The lattice of
beamlet centres is extended 3 w0 beyond the grid when the field is not dark
at its grid edge.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators import fga

LAM = 1e-6


def _grid(n, dx):
    x = (np.arange(n) - n / 2) * dx
    return np.meshgrid(x, x)


def _beam(n, dx, w=150e-6, x0=0.0):
    X, Y = _grid(n, dx)
    return np.exp(-((X - x0) ** 2 + Y ** 2) / w ** 2).astype(complex)


def _low_na(ap=0.9e-3):
    return la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7',
                           aperture=ap)


def _two_singlets(second_clear=0.3e-3):
    a = la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7',
                        aperture=2e-3)
    s2 = [dict(s) for s in a['surfaces']]
    s2[0]['clear_aperture'] = second_clear
    return {'name': 'two', 'aperture_diameter': 2e-3,
            'surfaces': [dict(s) for s in a['surfaces']] + s2,
            'thicknesses': [2e-3, 3e-3, 2e-3]}


def _ref(E, p, dx, z):
    a = np.asarray(la.apply_real_lens(E, prescription=p, wavelength=LAM, dx=dx))
    return np.asarray(la.angular_spectrum_propagate(a, z, LAM, dx)) if z else a


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _rec():
    return (la.last_numerics_fingerprint() or {}).get('resolved', {})


def _warned(call, *texts, allowed=()):
    """Run ``call`` recording every warning; each text in ``texts`` must be
    warned, and no RuntimeWarning outside ``texts + allowed`` may be.
    Returns the result."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        out = call()
    msgs = [str(w.message) for w in rec if issubclass(w.category, RuntimeWarning)]
    for t in texts:
        assert any(t in m for m in msgs), (t, [m[:120] for m in msgs])
    assert all(any(t in m for t in texts + tuple(allowed)) for m in msgs), \
        [m[:120] for m in msgs]
    return out


def test_a_surface_clear_aperture_that_cuts_the_beam_is_refused():
    """The second singlet's first surface (surface 2) carries a 0.3 mm clear
    aperture inside a W 150 um beam.  The element does not apply it; the
    refusal names it, and under 'warn' the answer is indeed off."""
    n, dx, z = 128, 8e-6, 5e-3
    E, p = _beam(n, dx), _two_singlets()
    kw = dict(prescription=p, wavelength=LAM, dx=dx, output_plane_distance=z)
    with pytest.raises(ValueError) as ei:
        la.apply_real_lens_fga(E, **kw)
    assert 'clear aperture of surface 2' in str(ei.value)
    # the power balance passes on its default (measured 0.9988); the clip
    # warns.  The deflection reads 8.9e-5 (bar 2.2e-4), silent, pinned to its
    # measured band
    out = np.asarray(_warned(lambda: la.apply_real_lens_fga(
        E, on_aperture_clip='warn', **kw), 'clear aperture of surface 2'))
    T = max(r['T'] for r in _rec()['fga_clip_readings'])
    assert 0.1 < T < 0.3, T                     # measured 0.18
    assert 7e-5 < _rec()['fga_bend_D'] < 1.1e-4, _rec()['fga_bend_D']
    assert _rel(out, _ref(E, p, dx, z)) > 3e-3


def test_a_beam_decentred_toward_the_stop_is_refused_at_its_default_width():
    """W 150 um decentred 150 um toward the 0.9 mm stop, exit plane (measured
    4.2e-3 at the matched width): T at the matched width is above the bar."""
    n, dx = 128, 8e-6
    E = _beam(n, dx, x0=150e-6)
    kw = dict(prescription=_low_na(), wavelength=LAM, dx=dx)
    with pytest.raises(ValueError, match='cuts the beam'):
        la.apply_real_lens_fga(E, **kw)
    # refused before the transport; every reading of the input (the
    # deflection with it) is taken before it
    rec = _rec()
    assert rec['fga_transport_readings'].startswith('not evaluated')
    assert rec['fga_bend_D'] < fga._FGA_BEND_BAR / 2, rec['fga_bend_D']
    # the power balance passes on its default (measured 0.9996 against the
    # 0.9998 the stop passes): only the clip warns
    _warned(lambda: la.apply_real_lens_fga(E, on_aperture_clip='warn', **kw),
            'the entrance aperture cuts the beam')
    T = max(r['T'] for r in _rec()['fga_clip_readings'])
    assert 2 * fga._FGA_CLIP_BAR <= T < 1e-3, T  # measured 1.6e-4


def test_an_unclipped_default_call_runs_and_records_its_readings():
    n, dx = 128, 8e-6
    E = _beam(n, dx)
    la.apply_real_lens_fga(E, prescription=_low_na(), wavelength=LAM, dx=dx,
                           output_plane_distance=5e-3)
    rec = _rec()
    rd = rec['fga_clip_readings']
    assert 'the entrance aperture' in {r['where'] for r in rd}
    assert max(r['T'] for r in rd) < 1e-5
    assert rec['fga_grid_edge_amplitude'] < fga._FGA_EDGE_NEGLIGIBLE


def test_the_paraxial_stop_heights_follow_the_traced_rays():
    """Surface 2 of the two-singlet prescription: the paraxial height the
    guard uses against a real traced ray, to within a small fraction of a
    beamlet width (60 um).  The heights are per axis; on these round
    singlets the two axes agree."""
    p = _two_singlets()
    hts = fga._paraxial_heights(p, LAM)
    (A, B), (Ay, By) = hts[2]
    assert (Ay, By) == (A, B)
    surfs = la.raytrace.surfaces_from_prescription(p)
    for q, u in ((0.1e-3, 0.0), (0.3e-3, 0.0), (0.2e-3, 0.01)):
        ray = la.raytrace.make_ray(x=q, L=u / np.sqrt(1 + u * u),
                                   wavelength=LAM)
        res = la.raytrace.trace(ray, surfs, LAM)
        x2 = float(np.asarray(res.rays_at(2).x).ravel()[0])
        assert abs((A * q + B * u) - x2) < 0.05 * 60e-6, (q, u, A * q + B * u, x2)


@pytest.mark.parametrize('case', ['floor', 'matched', 'matched-tilted',
                                  'just-under'])
def test_the_lattice_extension_leaves_an_edge_dark_field_bitwise(case,
                                                                monkeypatch):
    """A field dark at its grid edge gets no extension: bitwise the call with
    the extension switched off.  'just-under' puts the edge at 0.9 of the
    stated negligible level."""
    if case == 'floor':
        n, dx, z = 128, 8e-6, 0.0
        E = _beam(n, dx)
    elif case == 'matched':
        n, dx, z = 128, 8e-6, 5e-3
        E = _beam(n, dx)
    elif case == 'matched-tilted':
        n, dx, z = 128, 8e-6, 5e-3
        X, _ = _grid(n, dx)
        E = _beam(n, dx) * np.exp(1j * 2 * np.pi / LAM * 0.005 * X)
    else:
        n, dx, z = 128, 8e-6, 5e-3
        X, Y = _grid(n, dx)
        r_edge = float(X[0, -1])        # the nearer edge, (n/2 - 1) dx
        w = r_edge / np.sqrt(-np.log(0.9 * fga._FGA_EDGE_NEGLIGIBLE))
        E = np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(complex)
    # every guard on its default (power ratios measured within 1.3e-4 of 1)
    kw = dict(prescription=_low_na(2e-3), wavelength=LAM, dx=dx,
              output_plane_distance=z)
    a = np.asarray(la.apply_real_lens_fga(E, **kw))
    assert _rec()['fga_lattice_margin_px'] == 0
    monkeypatch.setattr(fga, '_lattice_margin', lambda *a_, **k_: 0)
    b = np.asarray(la.apply_real_lens_fga(E, **kw))
    assert np.array_equal(a, b)


def test_a_field_lit_at_its_grid_edge_gets_the_extension_and_is_judged():
    """A w 60 um beam 0.38 of the grid width from the centre (its edge reaches
    the grid edge), 5 mm past a 3 mm-stop singlet: extended, refused by the
    grid-edge reading at the default, and under 'warn' closer to the
    split-step element than without the extension (measured 3.6e-2 -> 3.8e-3
    on 256 x 4 um; here 3.6e-2 -> 3.7e-3 against a reference zero-padded
    4x, 3.6e-2 -> 4.9e-3 against the same-grid one the test uses)."""
    n, dx, z = 128, 8e-6, 5e-3
    E = _beam(n, dx, w=60e-6, x0=0.38 * n * dx)
    p = _low_na(3e-3)
    kw = dict(prescription=p, wavelength=LAM, dx=dx, output_plane_distance=z)
    with pytest.raises(ValueError, match='cut by its own grid edge'):
        la.apply_real_lens_fga(E, **kw)
    # under 'warn' the grid edge warns (measured 0.026 against the bar); the
    # deflection the off-axis beam picks up (D measured 3.8e-4, bar 2.2e-4)
    # warns too (its default), and is bounded; the power balance passes on
    # its default (measured 0.9998)
    edge, bend = 'cut by its own grid edge', 'changes the direction'
    pol = dict(on_aperture_clip='warn', on_ray_bending='warn')
    ext = np.asarray(_warned(lambda: la.apply_real_lens_fga(E, **pol, **kw),
                             edge, allowed=(bend,)))
    rec = _rec()
    assert rec['fga_lattice_margin_px'] > 0
    assert 2 * fga._FGA_GRID_EDGE_BAR <= rec['fga_grid_edge_amplitude'] < 0.05
    assert rec['fga_bend_D'] < 8e-4, rec['fga_bend_D']
    orig = fga._lattice_margin
    try:
        # without the extension the swarm also loses power (measured 0.989 of
        # what the geometry passes, at the 0.99 bar): the comparison call puts
        # the power balance on 'warn' too and bounds its reading
        fga._lattice_margin = lambda *a_, **k_: 0
        plain = np.asarray(_warned(
            lambda: la.apply_real_lens_fga(E, on_power_gain='warn', **pol, **kw),
            edge, allowed=(bend, 'the unscaled output carries')))
        rec = _rec()
        assert rec['fga_bend_D'] < 8e-4, rec['fga_bend_D']
        assert 0.95 < rec['power_ratio_unscaled'] < 1.01, rec['power_ratio_unscaled']
    finally:
        fga._lattice_margin = orig
    ref = _ref(E, p, dx, z)
    assert _rel(ext, ref) < _rel(plain, ref)


def test_the_memory_estimate_counts_the_extended_lattice():
    n, dx = 128, 8e-6
    E = _beam(n, dx, w=60e-6, x0=0.38 * n * dx)
    kw = dict(E_in=E, output_plane_distance=5e-3, prune_frac=0.0)
    ext = la.fga_memory_estimate(n, dx, _low_na(3e-3), LAM, **kw)
    dark = la.fga_memory_estimate(n, dx, _low_na(3e-3), LAM,
                                  **dict(kw, E_in=_beam(n, dx, w=60e-6)))
    assert ext['Nq_full'] > dark['Nq_full']


def test_an_automatic_width_is_narrowed_to_clear_a_stop_and_stays_accurate():
    """A w 150 um beam with a stop of radius 2.5 w (R +-20 mm singlet,
    128 x 8 um, 5 mm): at the matched 63.5 um the stop reading is 1.0e-4
    (bar 4.7e-5); the automatic width is narrowed to the largest that clears
    it (53.5 um, Rayleigh-range ratio 1.42) and the call runs 2.40e-3 off the
    split-step element plus the exact angular spectrum (zero-padded 4x); the
    published code gave 1.72e-3 at its 40 um width."""
    n, dx, z, w = 128, 8e-6, 5e-3, 150e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(complex)
    p = la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7',
                        aperture=2 * 2.5 * w)
    out = np.asarray(la.apply_real_lens_fga(E, prescription=p, wavelength=1e-6,
                                            dx=dx, output_plane_distance=z))
    rec = la.last_numerics_fingerprint()['resolved']
    assert rec['fga_w0_source'] == 'stop-limited'
    assert rec['fga_w0'] < rec['fga_w0_unlimited']
    # An invariant of the rule, not a measured margin: the narrowed width is
    # chosen so that its stop reading is at or under the bar (recorded to 4
    # significant digits; the judgement uses the exact value).
    assert max(c['T'] for c in rec['fga_clip_readings']) <= 4.7e-5
    pad = 3 * n // 2
    a = np.asarray(la.apply_real_lens(np.pad(E, pad), prescription=p,
                                      wavelength=1e-6, dx=dx))
    ref = np.asarray(la.angular_spectrum_propagate(a, z, 1e-6, dx))[pad:pad + n,
                                                                    pad:pad + n]
    err = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
    # In a band around the measured 2.40e-3 (the 3e-3 target is only 1.25x
    # above it): a failure means the width rule or the transport changed.
    assert 2.15e-3 < err < 2.65e-3, err


def test_a_stop_no_admissible_width_clears_is_still_refused():
    """A beam 200 um off axis in front of a 0.9 mm stop: even the narrowest
    width the Rayleigh-range bar allows leaves the stop reading over its bar,
    so the call is refused by the stop, and the record says why."""
    n, dx = 128, 8e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-((X - 200e-6) ** 2 + Y ** 2) / (150e-6) ** 2).astype(complex)
    p = la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7', aperture=0.9e-3)
    with pytest.raises(ValueError, match='cuts the beam'):
        la.apply_real_lens_fga(E, prescription=p, wavelength=1e-6, dx=dx,
                               output_plane_distance=5e-3)
    assert 'clears the stop' in la.last_numerics_fingerprint()['resolved'][
        'fga_w0_stop_limited']
