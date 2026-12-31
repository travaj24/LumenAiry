"""The Maslov element's readings of its chart and of its integrators.

Every call records, from the inputs and before any ray is traced, the pupil
chart's reach in Fresnel widths ``sqrt(wavelength / |B|)`` of the element's
own kernel at the output plane (``B`` the paraxial ABCD element plus the
output leg) and the share of the input's angular-spectrum power beyond the
chart; a CPU stationary-phase evaluation records the size of the first
neglected term of its expansion; a uniform quadrature records its v2
sample count against the count its chart needs.  By default the chart
reading warns at a stated count (whose chart the field sizes) and records
at an automatic one (whose chart is widened), the stationary-phase reading
records ('record'), and the under-resolved count warns as it always did;
'warn' and 'error' act on a reading over its bar, and the refusal is a
``GuardRefusal``.

Fixture: f = 49.6 mm N-BK7 singlet (R +-50 mm, 2 mm), 64 x 8 um grid,
1 um, Gaussian w 128 um or 61 um.  At the exit plane the field-sized chart
of the w 128 um beam reaches 0.0094, 0.34 Fresnel widths (B 1.33 mm, about
the glass thickness over its index; that call returned 0.65 of the power,
0.19 off the split-step element in relative L2 with the global phase free,
measured).  A chart that narrow is now widened when the v2 count is
automatic; the narrow-chart readings are taken with a stated count.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy._guards import GuardRefusal

LAM = 1e-6
N, DX = 64, 8e-6


def _gauss(w):
    x = (np.arange(N) - N / 2) * DX
    X, Y = np.meshgrid(x, x)
    return np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(complex)


def _call(E, **kw):
    presc = la.make_singlet(R1=0.05, R2=-0.05, d=2e-3, glass='N-BK7',
                            aperture=0.8 * N * DX)
    out = np.asarray(la.apply_real_lens_maslov(
        E, prescription=presc, wavelength=LAM, dx=DX, **kw))
    fp = la.last_numerics_fingerprint() or {}
    guards = {g['guard']: g for g in fp.get('guards', [])}
    return out, fp.get('resolved', {}), guards


def _silent(E, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        res = _call(E, **kw)
    return res, [str(w.message) for w in rec
                 if issubclass(w.category, RuntimeWarning)]


#: a stated v2 count keeps the field-sized chart (the default widens a chart
#: narrower than four Fresnel widths of the kernel); the narrow-chart
#: readings below are taken on it
_FIELD_SIZED = dict(n_v2=48, on_under_resolved_quadrature='ignore',
                    on_power_gain='ignore')


def test_every_call_records_the_chart_reading_and_a_stated_count_warns():
    (out, res, guards), warned = _silent(_gauss(128e-6), **_FIELD_SIZED)
    assert 1.30e-3 < res['maslov_paraxial_b'] < 1.35e-3
    assert res['maslov_fresnel_width'] == pytest.approx(
        np.sqrt(LAM / res['maslov_paraxial_b']), rel=1e-12)
    assert res['maslov_chart_fresnel_widths'] == pytest.approx(
        res['maslov_chart_na'] / res['maslov_fresnel_width'], rel=1e-12)
    assert 0.2 < res['maslov_chart_fresnel_widths'] < 0.5      # 0.34
    assert res['maslov_chart_rule'] == "sized from the field's angular spectrum"
    assert 0.0 <= res['maslov_input_power_beyond_chart'] < 1e-3
    assert res['maslov_integrator'] == 'quadrature'
    g = guards['maslov:chart_width']
    assert g['fired'] is True and g['disposition'] == 'warn'
    assert len([m for m in warned if 'Fresnel widths' in m]) == 1
    (_, _, guards), warned = _silent(_gauss(128e-6), on_chart_width='record',
                                     **_FIELD_SIZED)
    assert guards['maslov:chart_width']['disposition'] == 'record'
    assert not [m for m in warned if 'Fresnel widths' in m]


def test_the_default_chart_reaches_four_fresnel_widths():
    """With the v2 count left automatic the same call's chart is widened to
    four Fresnel widths of the kernel (it read 0.34 sized from the field)."""
    (_, res, guards), _ = _silent(_gauss(128e-6))
    assert res['maslov_chart_fresnel_widths'] == pytest.approx(4.0, rel=1e-9)
    assert res['maslov_chart_rule'] == 'widened to 4 Fresnel widths'
    assert guards['maslov:chart_width']['fired'] is False


def test_recording_does_not_change_the_field():
    E = _gauss(128e-6)
    a = _call(E, **_FIELD_SIZED)[0]
    b = _call(E, on_chart_width='ignore', on_stationary_phase_error='ignore',
              **_FIELD_SIZED)[0]
    assert np.array_equal(a, b)


def test_the_chart_reading_warns_or_refuses_when_asked():
    E = _gauss(128e-6)
    with pytest.warns(RuntimeWarning, match='Fresnel widths'):
        _call(E, on_chart_width='warn', **_FIELD_SIZED)
    with pytest.raises(GuardRefusal, match='Fresnel widths'):
        _call(E, on_chart_width='error', **_FIELD_SIZED)


def test_the_chart_reading_is_judged_only_for_integrators_cut_by_it():
    (out, res, guards), _ = _silent(
        _gauss(61.44e-6), integration_method='stationary_phase',
        on_chart_width='error', on_power_gain='ignore')
    assert guards['maslov:chart_width']['fired'] is None


def test_a_downstream_plane_reads_a_wider_chart():
    (_, res, guards), _ = _silent(_gauss(61.44e-6), output_plane_distance=20e-3,
                                  **_FIELD_SIZED)
    assert 1.8 < res['maslov_chart_fresnel_widths'] < 2.6       # 2.19
    (_, res0, _), _ = _silent(_gauss(61.44e-6), **_FIELD_SIZED)
    assert res['maslov_chart_fresnel_widths'] > 3 * res0[
        'maslov_chart_fresnel_widths']                           # 0.55


def test_explicit_stationary_phase_records_its_first_neglected_term():
    """At the exit plane the leading-order evaluator is 0.080 off the
    split-step element (relative L2, measured) and its first neglected
    term reads 0.078."""
    (_, res, guards), warned = _silent(
        _gauss(61.44e-6), integration_method='stationary_phase')
    eps = res['maslov_stationary_phase_first_correction']
    assert 0.04 < eps < 0.15
    g = guards['maslov:stationary_phase_error']
    assert g['fired'] is True and g['disposition'] == 'record'
    assert not [m for m in warned if 'first neglected term' in m]


def test_the_stationary_phase_reading_warns_or_refuses_when_asked():
    """The 'warn' path runs (a function-local ``import warnings`` in the
    entry would make it raise UnboundLocalError) and returns the field."""
    E = _gauss(61.44e-6)
    with pytest.warns(RuntimeWarning, match='first neglected term'):
        out = _call(E, integration_method='stationary_phase',
                    on_stationary_phase_error='warn')[0]
    assert np.all(np.isfinite(out)) and out.any()
    with pytest.raises(GuardRefusal, match='first neglected term'):
        _call(E, integration_method='stationary_phase',
              on_stationary_phase_error='error')


def test_the_quadrature_count_reading_keeps_its_released_warning():
    E = _gauss(61.44e-6)
    kw = dict(integration_method='quadrature', n_v2=16,
              output_plane_distance=20e-3, on_power_gain='ignore')
    with pytest.warns(RuntimeWarning, match='under-resolved'):
        _, _, guards = _call(E, **kw)
    g = guards['maslov:quadrature_resolution']
    assert g['fired'] is True and g['value'] == 16
    assert g['detail']['n_v2_needed'] > 32                       # 52
    (_, _, _), warned = _silent(E, on_under_resolved_quadrature='record', **kw)
    assert not [m for m in warned if 'under-resolved' in m]
    with pytest.raises(GuardRefusal, match='under-resolved'):
        _call(E, on_under_resolved_quadrature='error', **kw)


def test_the_entry_has_no_function_local_warnings_import():
    """A function-local ``import warnings`` anywhere in the entry makes
    ``warnings`` a local name for the whole function, and every
    ``warnings.warn`` not preceded by it raises UnboundLocalError."""
    import ast
    import inspect
    import textwrap

    from lumenairy.elements import lenses_maslov as LM
    tree = ast.parse(textwrap.dedent(inspect.getsource(
        LM.apply_real_lens_maslov.__wrapped__
        if hasattr(LM.apply_real_lens_maslov, '__wrapped__')
        else LM.apply_real_lens_maslov)))
    local = [n.lineno for n in ast.walk(tree)
             if isinstance(n, ast.Import)
             and any(a.name == 'warnings' and a.asname is None
                     for a in n.names)]
    assert not local, local


@pytest.mark.parametrize('name', ['on_chart_width',
                                  'on_stationary_phase_error',
                                  'on_under_resolved_quadrature'])
def test_an_unknown_policy_is_refused_by_name(name):
    with pytest.raises(ValueError, match=name):
        _call(_gauss(61.44e-6), **{name: 'bogus'})
