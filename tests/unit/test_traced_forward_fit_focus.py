"""Audit D2 (2026-12-05): Newton on the default order-6 polynomial forward
fit (ray_subsample = 1, or inverse_map=False) puts a singlet's focus tens of
microns off when the launch square is much larger than the beam (the
polynomial is fitted over the whole square, and the marginal rays alias into
its low orders).  The element's polynomial-fit residual guard measures it
where the beam is; acting on it (``on_poly_fit_residual='spline'``, and the
default ``'auto'`` since refactor 1b) gives the exact answer.

Measured on the audit's f/8 singlet (N = 1024): fit residual 0.028 waves
(aperture inside the grid) and 0.17 waves (aperture larger than the grid),
focus +30 / +195 um, focal intensity error 3.4e-2 / 6.8e-1; with the guard
acting: 3.2e-4, EE1 0.8091 against 0.8090
(validation/probe_fastpath_field_curvature/d2_forward_fit_guard.py).  Here
that f/8 singlet with the aperture larger than the grid, two pitches,
scored on focal PROFILES against the exact ray-trace oracle.  (On the f/16
singlet the same fit misses by only 1.5e-3 waves: its 35 um focus shift is
inside a 2.7 mm depth of focus, below the guard's 0.01-wave bar and not a
profile error -- so the f/8 case is the test.)
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
import lumenairy.elements._lens_traced as LT
from tests.unit import _exact_ray_oracle as O

W, SPAN = 15e-3 / 16, 5.2e-3          # the audit's f/8 case 's8A'


def _s8A():
    nb = float(la.get_glass_index('N-BK7', O.LAM))
    R = 2 * (nb - 1) * 15e-3
    return la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=6.0e-3)


def _run(N, action, **kw):
    dx = SPAN / N
    E = O.gauss(N, dx, W)
    presc = _s8A()
    if action is not None:
        kw['on_poly_fit_residual'] = action
    d = {}
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        out = np.asarray(la.apply_real_lens_traced(
            E, prescription=presc, wavelength=O.LAM, dx=dx,
            _remap_launch_out=d, **kw))
    lat = O.oracle(presc, W)
    ref = O.oracle_field(lat, N, dx)
    P = float(np.sum(np.abs(E) ** 2) * dx * dx)
    fired = any('polynomial ray-map fit misses' in str(m.message) for m in wl)
    return O.profile_scores(out, ref, dx, lat, P), d.get('poly_fit_residual'), fired


@pytest.mark.parametrize('N', [768, 1024])
@pytest.mark.parametrize('kw', [dict(ray_subsample=1), dict(inverse_map=False)],
                         ids=['rs1', 'no_imap'])
def test_guard_sees_the_bad_fit_and_the_spline_answer_is_exact(N, kw):
    s_bad, pf, fired = _run(N, 'warn', **kw)
    assert pf is not None and pf['opl_rms_waves'] > LT.POLY_FIT_OPL_TOL_WAVES, pf
    assert fired
    s, _pf, _f = _run(N, None, **kw)        # the DEFAULT ('auto')
    s_spl, _pf2, _f2 = _run(N, 'spline', **kw)
    assert s_spl['I_err'] == pytest.approx(s['I_err'], rel=1e-9)
    assert s['I_err'] < 5e-3, s        # default fit: 3.4e-2 .. 7e-1
    assert abs(s['EE1'] - s['EE1_ref']) < 5e-3, s      # default fit: 0.30-0.51 off
    assert abs(s['wing_dB'] - s['wing_dB_ref']) < 2.5, s
    assert s['point'] < 0.02, s
    # and the default polynomial answer really was worse
    assert s_bad['I_err'] > 3 * s['I_err'], (s_bad, s)
