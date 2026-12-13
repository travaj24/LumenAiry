"""The two focus readouts refuse the wrong KIND of field (conventions audit #4).

``carrier_referenced_focus_readout`` takes the ENVELOPE (carrier divided
out); ``carrier_referenced_exact_focus_readout`` takes the FULL field; the
positional signature is the same.  Before refactor 1b the wrong kind gave a
peak 36x too low and a window power 6 % of the correct value with ZERO
warnings (``conventions\\c02_grid_sign_readouts.py``).  The guard
compares the input's own fitted curvature with the carrier's.
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators import carrier as C

LAM, N, DX, W, RABS = 1.0e-6, 512, 2.0e-6, 200e-6, 20e-3
R = -RABS
KW = dict(dx_out=0.5e-6, N_out=128)


@pytest.fixture(scope='module')
def fields():
    x = (np.arange(N) - N / 2) * DX
    X, Y = x[None, :], x[:, None]
    env = np.exp(-(X ** 2 + Y ** 2) / W ** 2).astype(np.complex128)
    full = C.carrier_referenced_reconstruct(env, R, LAM, DX)
    return env, full


def _run(fn, arg, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with la.recording_numerics() as recs:
            out = fn(arg, R, RABS, LAM, DX, **KW, **kw)
    return np.asarray(out), recs[0]


def test_correct_kinds_pass_and_are_recorded(fields):
    env, full = fields
    a, ra = _run(C.carrier_referenced_focus_readout, env)
    b, rb = _run(C.carrier_referenced_exact_focus_readout, full)
    for rec, name in ((ra, 'carrier_referenced_focus_readout'),
                      (rb, 'carrier_referenced_exact_focus_readout')):
        g = [x for x in rec['guards'] if x['guard'] == 'field_kind:' + name]
        assert g and g[0]['fired'] is False
    # the two correct calls agree on the spot (the guard changed nothing)
    assert np.max(np.abs(a)) == pytest.approx(np.max(np.abs(b)), rel=0.05)


def test_full_field_to_the_envelope_readout_is_refused(fields):
    _env, full = fields
    with pytest.raises(ValueError, match='looks like a FULL field'):
        _run(C.carrier_referenced_focus_readout, full)


def test_envelope_to_the_full_field_readout_is_refused(fields):
    env, _full = fields
    with pytest.raises(ValueError, match='looks like an ENVELOPE'):
        _run(C.carrier_referenced_exact_focus_readout, env)


def test_warn_returns_the_historical_wrong_answer_and_records_it(fields):
    env, full = fields
    good, _ = _run(C.carrier_referenced_focus_readout, env)
    with pytest.warns(RuntimeWarning, match='looks like a FULL field'):
        bad = C.carrier_referenced_focus_readout(full, R, RABS, LAM, DX,
                                                 on_field_kind='warn', **KW)
    assert np.max(np.abs(bad)) ** 2 < 0.2 * np.max(np.abs(good)) ** 2


def _aliased_sphere(n=512, dx=3.0e-6, w=0.30e-3, r=-1.0e-3, lam=1.31e-6):
    """NA 0.30 converging FULL field with an exact sphere the grid aliases
    (k * NA * dx = 4.3 rad/px) -- the regime the exact readout exists for."""
    x = (np.arange(n) - n / 2) * dx
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    s = np.sign(r) * (np.sqrt(r2 + r * r) - abs(r))
    return (np.exp(-r2 / w ** 2) * np.exp(2j * np.pi / lam * s)), dx, r, lam


def test_an_aliased_full_field_is_not_mistaken_for_an_envelope():
    """FALSE POSITIVE FIXED: the curvature fit of an ALIASED full field is
    meaningless (this one reads 1/R_fit = -106.8 1/m against the carrier's
    -1000 1/m, i.e. "an envelope"), and the exact readout's own tests -- an
    NA 0.30-0.46 sphere on a coarse grid -- were refused.  The guard now asks
    which form is aliased: the full field reads 0.52 of its bright support
    aliased as given and 0.000 with the sphere divided out."""
    full, dx, r, lam = _aliased_sphere()
    r_fit = C.carrier_referenced_fit_radius(full, lam, dx, on_aliased='ignore')
    assert abs(1.0 / r_fit - 1.0 / r) > abs(1.0 / r_fit), \
        'fixture must fool the curvature rule (the 1b reading)'
    fn = 'carrier_referenced_exact_focus_readout'
    with la.recording_numerics() as recs:
        C._fpr.records_numerics(C._check_field_kind)(
            full, r, lam, dx, expect='full', fn=fn, action='error')
    g = [x for x in recs[0]['guards'] if x['guard'] == 'field_kind:' + fn]
    assert g and g[0]['fired'] is False and g[0]['detail']['basis'] == 'alias'
    assert g[0]['value']['alias_fraction_as_given'] > 0.3
    assert g[0]['value']['alias_fraction_carrier_removed'] < 0.01
    # and the guard keeps its teeth in the same regime, both ways round
    env = C.carrier_referenced_envelope(full, r, lam, dx)
    with pytest.raises(ValueError, match='looks like an ENVELOPE'):
        C._check_field_kind(env, r, lam, dx, expect='full', fn=fn,
                            action='error')
    with pytest.raises(ValueError, match='looks like a FULL field'):
        C._check_field_kind(full, r, lam, dx, expect='envelope',
                            fn='carrier_referenced_focus_readout',
                            action='error')
    C._check_field_kind(env, r, lam, dx, expect='envelope',
                        fn='carrier_referenced_focus_readout', action='error')


def test_weak_carrier_is_not_measured():
    """Below one radian of carrier phase over the beam the two kinds are the
    same field; the guard records that it did not measure."""
    x = (np.arange(128) - 64) * DX
    X, Y = x[None, :], x[:, None]
    env = np.exp(-(X ** 2 + Y ** 2) / (20e-6) ** 2).astype(complex)
    with la.recording_numerics() as recs:
        C.carrier_referenced_focus_readout(env, -1.0, 1.0, LAM, DX,
                                           dx_out=DX, N_out=64)
    g = [x for x in recs[0]['guards']
         if x['guard'] == 'field_kind:carrier_referenced_focus_readout']
    assert g and g[0]['fired'] is None
