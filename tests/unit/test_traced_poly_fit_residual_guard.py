"""apply_real_lens_traced MEASURES its polynomial ray-map fit where the beam
is, publishes the number, records it in the numerics fingerprint and acts on
it per the per-call guard ``on_poly_fit_residual``.

Before 2026-12-05 the element built a global Chebyshev fit of the traced
entrance->exit map over the whole launch box and never looked at how well it
fitted the samples the INPUT BEAM illuminates.  On a multi-group relay a
small decentred converging order through a flat window was fitted badly where
the light was (a coma-like flare the spline and an exact reference do not
have) while nothing reported it.

The residual is the intensity-weighted rms of (fit - traced sample) over the
illuminated launch nodes: OPL in waves (piston removed) and exit position in
pixels.  On this fixture (a f~60 mm singlet, 14 mm aperture, 4.5 mm beam,
N=256, 60 um pitch, ray_subsample 16) it tracks the returned field's error
against newton_fit='spline' (measured 2026-12-05):

    order  OPL rms (waves)  relL2 vs spline
      4       0.0992           0.33
      6       0.0108           0.056
      8       7.9e-4           4.7e-3
     14       1.8e-7           5.9e-5

so the 0.01-wave tolerance sits at a few-percent field error.  Refactor 1b:
a condition that means "this answer is wrong" does not default to a warning,
so the default ``'auto'`` rebuilds with the spline where the spline is valid
and refuses past the aperture:beam cliff, where it is not (it ignores the
fit-domain weights and can return an all-zero field there).
See validation/probe_fastpath_field_curvature/polyfit_guard_relevance.py.
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
import lumenairy.elements._lens_traced as LT

LAM = 1.31e-6
_MSG = 'polynomial ray-map fit misses'


def _fixture():
    from tests.unit.test_audit2609_b4_collins_transport import _chain_fixture
    env, dx, _r_in, groups = _chain_fixture()
    return env, dx, groups[0]['prescription']


def _T(nf, order, policy=None, presc=None, **extra):
    env, dx, presc0 = _fixture()
    presc = presc0 if presc is None else presc
    kw = {} if policy is None else {'on_poly_fit_residual': policy}
    kw.update(extra)
    diag = {}
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        with la.recording_numerics() as recs:
            out = np.asarray(la.apply_real_lens_traced(
                env, prescription=presc, wavelength=LAM, dx=dx,
                ray_subsample=16, newton_fit=nf, newton_poly_order=order,
                _remap_launch_out=diag, on_undersample='silent',
                on_noncollimated='off', on_aperture_beam='ignore',
                on_fit_domain_basis='silent', **kw))
    msgs = [str(w.message) for w in wl if _MSG in str(w.message)]
    g = [x for x in recs[0]['guards']
         if x['guard'] == 'traced:poly_fit_residual']
    _T.last_diag = diag
    return out, diag.get('poly_fit_residual'), msgs, g, recs[0]


def _rel(a, b):
    c = np.vdot(a, b)
    a = a * c / abs(c)                  # a global phase is not an error
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@pytest.fixture(scope='module')
def spline_ref():
    return _T('spline', 6)[0]


def test_low_order_fit_is_measured_and_warned(spline_ref):
    out, pf, msgs, g, _ = _T('polynomial', 4, 'warn')
    assert pf is not None and pf['n_samples'] >= 100
    assert pf['opl_rms_waves'] > 5 * LT.POLY_FIT_OPL_TOL_WAVES, pf
    assert len(msgs) == 1 and 'newton_fit=' in msgs[0]
    assert g and g[0]['fired'] and g[0]['disposition'] == 'warn'
    # and the number is not cosmetic: the returned field IS that wrong
    assert _rel(out, spline_ref) > 0.1


def test_adequate_fit_is_silent_and_recorded(spline_ref):
    out, pf, msgs, g, _ = _T('polynomial', 14)
    assert pf['opl_rms_waves'] < 1e-2 * LT.POLY_FIT_OPL_TOL_WAVES, pf
    assert pf['pos_rms_px'] < 1e-2 * LT.POLY_FIT_POS_TOL_PX, pf
    assert msgs == []
    assert g and g[0]['fired'] is False and g[0]['disposition'] == 'none'
    assert g[0]['value']['opl_rms_waves'] == pf['opl_rms_waves']
    assert _rel(out, spline_ref) < 1e-3


@pytest.mark.parametrize('policy', [None, 'auto', 'spline'])
def test_default_and_spline_policy_return_the_spline_answer(policy,
                                                            spline_ref):
    """The DEFAULT ('auto') takes the spline where it is valid: the returned
    field is the spline's, and the record says the fit was replaced."""
    out, pf, msgs, g, rec = _T('polynomial', 4, policy)
    assert len(msgs) == 1 and 'Rebuilt with' in msgs[0]
    assert g[0]['fired'] and g[0]['disposition'] == 'spline'
    assert g[0]['detail']['policy'] == (policy or 'auto')
    assert rec['resolved']['newton_fit_after_fit_check'] == 'spline'
    assert _rel(out, spline_ref) < 1e-10


def test_error_policy_raises():
    with pytest.raises(ValueError, match=_MSG):
        _T('polynomial', 4, 'error')


def test_ignore_policy_records_only():
    _out, pf, msgs, g, _ = _T('polynomial', 4, 'ignore')
    assert msgs == [] and pf['opl_rms_waves'] > LT.POLY_FIT_OPL_TOL_WAVES
    assert g[0]['fired'] and g[0]['disposition'] == 'ignore'


def test_past_the_aperture_beam_cliff_the_spline_fallback_is_right():
    """Decided explicitly: past the aperture:beam cliff the spline fallback
    IS valid once dead nodes are filled rather than NaN-masked.  With the
    aperture at 3x the fixture's (4.7x the beam's 1/e^2 diameter) the
    unrestricted polynomial is wrong by relative L2 ~1.4 against the
    beam-restricted order-14 fit; the default fallback lands within 1e-4."""
    env, dx, presc = _fixture()
    big = dict(presc)
    big['aperture_diameter'] = 3.0 * presc['aperture_diameter']
    ref = _T('polynomial', 14, 'ignore', presc=big,
             fit_radius_beam_factor=2.0)[0]
    bad, pf, _m, _g, _r = _T('polynomial', 14, 'ignore', presc=big)
    assert pf['opl_rms_waves'] > 1.0 and _rel(bad, ref) > 1.0
    out, _pf, msgs, g, _ = _T('polynomial', 14, None, presc=big)
    assert g[0]['disposition'] == 'spline' and len(msgs) == 1
    assert _rel(out, ref) < 1e-4
    assert np.abs(out).max() > 0.5 * np.abs(ref).max()     # not all-zero


@pytest.mark.parametrize('policy', [None, 'spline'])
def test_dead_nodes_under_the_beam_refuse_the_spline(policy, monkeypatch):
    """Where illuminated launch nodes carry no traced value (here: the rear
    surface vignettes inside the beam), the spline would interpolate a fill,
    so the fallback refuses -- for the default and for an explicit
    'spline'.  Vignetting confines the polynomial to the live nodes and fits
    them well (1.4e-3 waves here), so the tolerance is lowered to make this
    call's fit count as a miss and reach the validity decision."""
    monkeypatch.setattr(LT, 'POLY_FIT_OPL_TOL_WAVES', 1e-6)
    env, dx, presc = _fixture()
    vig = dict(presc)
    vig['surfaces'] = [dict(s) for s in presc['surfaces']]
    w = LT._input_beam_amp_radius(env, dx, dx, centre=None,
                                  origin=(0.0, 0.0))
    vig['surfaces'][-1]['semi_diameter'] = 1.6 * w
    out = pytest.raises(ValueError, _T, 'polynomial', 4, policy,
                        presc=vig)
    assert 'NOT valid here' in str(out.value)
    assert 'carry no traced value' in str(out.value)


@pytest.mark.parametrize('frbf', [1.3, 1.5])
def test_fit_disc_masked_nodes_do_not_refuse_the_spline(frbf, monkeypatch):
    """FALSE POSITIVE FIXED: a node the polynomial's ray-fit disc masks is
    NOT dead -- its ray was traced -- and an explicit newton_fit='spline'
    call never applies the disc to its forward arrays.  The fallback used to
    count those nodes as "carry no traced value" and refuse (95-996 masked
    nodes and NONE dead on the covering-array, dx-flatness and grid-origin
    fixtures); it also built its spline on nearest-live FILL there instead of
    the traced values.  Now it reads the traced arrays: no refusal, and the
    answer is the explicit spline's.  The disc confines the order-4 fit and
    it fits well inside it (9.5e-4 / 3.5e-4 waves), so, as in the dead-node
    test above, the tolerance is lowered to reach the validity decision."""
    monkeypatch.setattr(LT, 'POLY_FIT_OPL_TOL_WAVES', 1e-5)
    ref = _T('spline', 4, fit_radius_beam_factor=frbf)[0]
    out, pf, msgs, g, rec = _T('polynomial', 4, None,
                               fit_radius_beam_factor=frbf)
    d = g[0]['detail']
    assert pf['opl_rms_waves'] > LT.POLY_FIT_OPL_TOL_WAVES, pf
    assert d['fit_disc_masked_illuminated_nodes'] > 0, d   # in the domain
    assert d['unlive_illuminated_nodes'] == 0, d
    assert g[0]['disposition'] == 'spline' and len(msgs) == 1
    assert rec['resolved']['newton_fit_after_fit_check'] == 'spline'
    assert _rel(out, ref) < 1e-10


def test_the_deferred_spline_disarms_the_forward_ring(monkeypatch):
    """The forward ring (REMAP_FORWARD_RING_FILL) is armed for the
    polynomial's RESTRICTED samples.  When the inverse map refuses and the
    deferred fallback swaps in the spline -- built on the full traced map,
    which covers that band itself -- the ring is disarmed, exactly as on the
    explicit-spline route where it is never engaged; the answer is the
    explicit spline's to round-off."""
    monkeypatch.setattr(LT, 'POLY_FIT_OPL_TOL_WAVES', 1e-5)
    ref = _T('spline', 4, fit_radius_beam_factor=1.3)[0]
    assert _T.last_diag['forward_ring']['engaged'] is False
    out, _pf, _m, g, _r = _T('polynomial', 4, None,
                             fit_radius_beam_factor=1.3)
    assert g[0]['disposition'] == 'spline'
    assert g[0]['detail']['consumed_model'] == 'forward_polynomial'
    assert _T.last_diag['forward_ring']['engaged'] is False
    assert _T.last_diag['forward_ring']['n_ring'] == 0
    assert float(np.max(np.abs(out - ref))) <= 1e-12 * float(
        np.max(np.abs(ref)))


def test_the_inverse_map_route_is_judged_on_the_map_it_consumes():
    """Coordinator rule: on the inverse-map route the guard judges the
    inverse map (G8's absolute off-lattice errors), not the forward fit.  On
    this fixture the inverse map refuses (G7), so the forward fit IS
    consumed and the record says so -- and the deferred spline fallback is
    the explicit spline, as the policy test above pins (< 1e-10)."""
    io = {}
    _out, _pf, _m, g, _r = _T('polynomial', 4, None, _imap_out=io)
    assert io.get('engaged') is False and io.get('refused')
    d = g[0]['detail']
    assert d['judged_model'] == 'forward_polynomial'
    assert d['consumed_model'] == 'forward_polynomial'
    assert d['inverse_map_refused'] == io['refused']
    assert g[0]['disposition'] == 'spline'


def test_a_bad_inverse_map_is_refused_not_returned(monkeypatch):
    """(c) G8 is COMPARATIVE: it accepts an inverse map no worse than the
    forward fit.  Beside a polynomial that misses by 6.63 waves rms (the
    stigmatic NA 0.20 singlet of the level-gap test), an exit-degree-6 map is
    accepted by G8 while it misses the element's own trace by 0.0241 waves
    rms of OPL and 2.88 px rms of entrance position, intensity-weighted over
    the 99 illuminated of G8's 788 off-lattice probes (tolerances 0.01 / 0.1;
    G8's unweighted figures 0.0141 / 1.44).  The default refuses it.  PROFILE
    EVIDENCE that
    the refusal is right: the answer 'warn' returns is 0.444 rad off the exact
    sphere at r = w, against 2.6e-05 rad from the shipped degree-14 map (and
    3.2e-02 from GBD)."""
    import lumenairy.elements._lens_imap as IM
    from tests.unit import test_niche_d5_dx_flatness_gate as D5
    D5._need_ram(2.5)
    E_in, kw, resid_at_w, e_gbd = D5._level_gap_case()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        e_good = resid_at_w(la.apply_real_lens_traced(E_in, **kw))
    monkeypatch.setattr(IM, '_IMAP_EXIT_DEGREE', 6)
    with pytest.raises(ValueError,
                       match='inverse-characteristic map this call consumes'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            la.apply_real_lens_traced(E_in, **kw)
    io = {}
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        with la.recording_numerics() as recs:
            E_bad = la.apply_real_lens_traced(E_in, on_poly_fit_residual='warn',
                                              _imap_out=io, **kw)
    assert io['engaged'] is True                 # G8 alone accepted it
    g = [x for x in recs[0]['guards']
         if x['guard'] == 'traced:poly_fit_residual']
    assert g[0]['detail']['judged_model'] == 'inverse_map'
    assert g[0]['fired'] is True and g[0]['disposition'] == 'warn'
    assert g[0]['value']['pos_rms_px'] > LT.POLY_FIT_POS_TOL_PX
    assert [w for w in wl if 'consumes misses' in str(w.message)]
    e_bad = resid_at_w(E_bad)
    assert e_good < 1e-3, e_good                 # measured 2.6e-05 rad
    assert e_bad > 0.2, e_bad                    # measured 0.444 rad
    assert e_bad > 5.0 * e_gbd, (e_bad, e_gbd)


def test_the_policy_is_a_call_argument_not_a_module_switch():
    assert not hasattr(LT, 'POLY_FIT_RESIDUAL_ACTION')
    with pytest.raises(ValueError, match='on_poly_fit_residual'):
        _T('polynomial', 14, 'sometimes')
