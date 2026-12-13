"""on_poly_fit_residual='spline' builds its fallback spline from the FULL
traced map (2026-12-05).

With a concentric HARD-masked fit disc (``fit_radius_beam_factor``) the
forward-map arrays the residual guard sees are NaN outside the disc.  The
fallback used to build its spline from them, filling those nodes from their
nearest live neighbour -- a flat map outside the disc's image, i.e. a ghost
where Newton lands on the flat part and no light where it cannot.  It now
builds from every alive ray, exactly as an explicit ``newton_fit='spline'``.

Fixture: the real-geometry plate (f = 8 mm N-BK7 singlet via exact
``apply_real_lens``, 2 mm angular-spectrum gap, 3.2 mm N-BK7 plate through the
traced element with the chain's leg kwargs, N = 1024).  The guard does not fire
here on its own (the polynomial matches the rays to 0.0006 wave), so it is
forced (``POLY_FIT_OPL_TOL_WAVES = 0``) to exercise the fallback's
construction.  Scored on PROFILES against the inverse-characteristic path.

Measured (fallback vs inverse map):

                       field     off-beam max|E|   radial cut max |dB|
    full map (fixed)   9.4e-04   4.82e-02 (= ref)  0.06 dB
    masked (before)    2.10e-01  1.55              no light at 0.69 mm (ref -48 dB)
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
import lumenairy.elements._lens_traced as LT

LAM = 1.31e-6
N = 1024
CARRIER = -5.653e-3


@pytest.fixture(scope='module')
def case():
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 8e-3
    lens = la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=4e-3)
    plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
    dx = 4e-3 / N
    x = (np.arange(N) - N // 2) * dx
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        El = np.asarray(la.apply_real_lens(
            np.exp(-r2 / 0.8e-3 ** 2).astype(complex), prescription=lens,
            wavelength=LAM, dx=dx, surface_model='tangent_facet',
            on_screen_obliquity='silent'))
        Eg = np.asarray(la.angular_spectrum_propagate(El, 2e-3, LAM, dx))
    I = np.abs(Eg) ** 2
    w_in = float(np.sqrt(2 * np.sum(r2 * I) / np.sum(I)))
    return plate, dx, Eg, np.sqrt(r2), w_in


def _run(case, **kw):
    plate, dx, Eg, _rr, _w = case
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        Eo = np.asarray(la.apply_real_lens_traced(
            Eg, prescription=plate, wavelength=LAM, dx=dx, carrier=CARRIER,
            ray_subsample=4, n_workers=1, amplitude_model='ray_density',
            preserve_input_phase='remap', fit_radius_beam_factor=2.0,
            remap_sampling='full', **kw))
    fired = any('Rebuilt with newton_fit' in str(w.message) for w in wl)
    return Eo, fired


def _radial_db(E, rr, edges):
    I = np.abs(E) ** 2
    ia = np.digitize(rr.ravel(), edges)
    m = np.array([I.ravel()[ia == i].mean() for i in range(1, edges.size)])
    return 10.0 * np.log10(np.maximum(m, 1e-300))


def test_spline_fallback_matches_the_traced_map_reference(case, monkeypatch):
    _p, _dx, _Eg, rr, w_in = case
    ref, _ = _run(case)                                   # inverse map
    monkeypatch.setattr(LT, 'POLY_FIT_OPL_TOL_WAVES', 0.0)
    # refactor 1b: the policy is a per-call argument (the module switch
    # POLY_FIT_RESIDUAL_ACTION is removed).
    fb, fired = _run(case, inverse_map=False,
                     on_poly_fit_residual='spline')
    assert fired, 'the forced residual guard did not take the fallback'
    c = np.vdot(fb, ref) / np.vdot(fb, fb)
    fb = c * fb
    err = float(np.linalg.norm(fb - ref) / np.linalg.norm(ref))
    pk = float(np.abs(ref).max())
    off = rr > 1.5 * w_in
    ghost = float(np.abs(fb[off]).max() / pk)
    ghost_ref = float(np.abs(ref[off]).max() / pk)
    edges = np.arange(0.0, 1.9e-3, 25e-6)
    a = _radial_db(fb, rr, edges) - 20 * np.log10(pk)
    b = _radial_db(ref, rr, edges) - 20 * np.log10(pk)
    live = b > -60.0
    ddb = float(np.max(np.abs(a[live] - b[live])))
    # measured 9.4e-4 / 4.82e-2 (= ref) / 0.06 dB; before: 0.21 / 1.55 / no light
    assert err < 5e-3, err
    assert ghost < 1.5 * ghost_ref, (ghost, ghost_ref)
    assert ddb < 0.5, ddb


def test_spline_fallback_equals_the_explicit_spline(case, monkeypatch):
    """One spline, two routes: the fallback is the explicit full-map spline
    (bit for bit on this fixture)."""
    spl, _ = _run(case, inverse_map=False, newton_fit='spline')
    monkeypatch.setattr(LT, 'POLY_FIT_OPL_TOL_WAVES', 0.0)
    # refactor 1b: the policy is a per-call argument (the module switch
    # POLY_FIT_RESIDUAL_ACTION is removed).
    fb, fired = _run(case, inverse_map=False,
                     on_poly_fit_residual='spline')
    assert fired
    rel = float(np.linalg.norm(fb - spl) / np.linalg.norm(spl))
    assert rel < 1e-12, rel
