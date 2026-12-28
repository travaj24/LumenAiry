"""Every public entry of the beamlet (GBD) and frozen-Gaussian (FGA) modules
refuses a NaN / infinite float argument, naming it -- enumerated from the
signatures, so a new entry or argument is covered or this file fails.

Released behaviour (measured): propagate_gbd_thin_lens with wavelength=nan
returned NaN on 1600 of 2304 samples and with z_to_lens, z_lens_to_output or
focal_length = nan an all-zero field; apply_real_lens_gbd with waist_factor
nan or inf, and output_centre=(nan, 0) at the free-space and prescription
entries, returned all-zero fields; decompose_field_adaptive returned a
finite bundle from a NaN field; a NaN conic in a prescription gave an
all-zero field.  None of these warned.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

import lumenairy as la
from lumenairy.elements import lenses_gbd
from lumenairy.propagators import fga, gbd

#: entries that take no float argument a caller could poison, or whose
#: float inputs are per-beamlet arrays rather than scalars
_NOT_SCALAR_ENTRIES = {'match_global_phase', 'clear_coarse_trace_cache',
                       'csp_beamlet_field', 'gbd_ghost_analysis'}
_FIELDS = ('E_in', 'E_vec', 'E_ref')
_ALWAYS_NUMERIC = ('wavelengths', 'Zf', 'z', 'N',
                   # integer knobs and per-wavelength weights: a NaN / inf
                   # used to fail with a conversion error or pass silently
                   'sample_step', 'n_p', 'dq_step', 'chunk', 'coarse_stride',
                   'beamlets_per_aperture', 'chunk_beamlets', 'weights',
                   'output_subsample')


def _entries():
    out = []
    for mod in (gbd, fga, lenses_gbd):
        for name, fn in vars(mod).items():
            if (name.startswith('_') or not inspect.isfunction(fn)
                    or fn.__module__ != mod.__name__
                    or name in _NOT_SCALAR_ENTRIES):
                continue
            out.append((name, fn))
    return out


def _numeric_params(fn):
    sig = inspect.signature(fn)
    out = []
    for p in sig.parameters.values():
        ann = str(p.annotation)
        if p.name in _FIELDS:
            continue
        if 'float' in ann or p.name in _ALWAYS_NUMERIC:
            out.append(p.name)
    return out


def _dummy(name):
    """A finite stand-in for a required argument: the refusal runs before
    the argument is used."""
    E = np.ones((16, 16), complex)
    return {'E_in': E, 'E_ref': E, 'E_vec': np.stack([E, 0 * E]),
            'dx': 1e-5, 'dy': 1e-5, 'wavelength': 1e-6, 'wavelengths': [1e-6],
            'z': 1e-2, 'z_distance': 1e-2, 'test_distance': 1e-2,
            'z_to_lens': 1e-2, 'z_lens_to_output': 1e-2,
            'focal_length': 1e-2, 'prescription': la.make_singlet(
                0.05, -0.05, 2e-3, 'N-BK7', aperture=1e-4),
            'beamlets': None, 'bundle': None, 'bundle_x': None,
            'bundle_y': None, 'Ny': 16, 'Nx': 16, 'N': 16,
            'A': 1.0, 'B': 0.0, 'C': 0.0, 'D': 1.0,
            'semi_diameter': 1e-4}[name]


def _call(fn, bad_name, bad_value):
    kw = {}
    for p in inspect.signature(fn).parameters.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if p.name == bad_name:
            kw[p.name] = bad_value
        elif p.default is p.empty:
            kw[p.name] = _dummy(p.name)
    return fn(**kw)


_CASES = [(name, fn, prm) for name, fn in _entries()
          for prm in _numeric_params(fn)]


def test_the_enumeration_is_not_empty():
    names = {c[0] for c in _CASES}
    for must in ('apply_real_lens_gbd', 'apply_real_lens_fga',
                 'propagate_gbd_thin_lens', 'propagate_gbd_freespace',
                 'propagate_gbd_through_prescription',
                 'decompose_field_adaptive', 'apply_real_lens_auto',
                 'apply_real_lens_universal'):
        assert must in names


@pytest.mark.parametrize('name,fn,param', _CASES,
                         ids=[f'{c[0]}-{c[2]}' for c in _CASES])
@pytest.mark.parametrize('bad', [float('nan'), float('inf')])
def test_every_float_argument_is_refused_when_non_finite(name, fn, param,
                                                         bad):
    sig = inspect.signature(fn).parameters[param]
    value = bad
    if 'Tuple' in str(sig.annotation) or isinstance(sig.default, tuple):
        value = (bad, 0.0)
    elif param in ('wavelengths', 'weights'):
        value = [bad]
    from lumenairy._guards import _INF_MEANS_SOMETHING
    if np.isinf(bad) and param in _INF_MEANS_SOMETHING:
        # an infinity with a published meaning (no lens, open aperture, no
        # window, no budget) is kept: the guard does not refuse it (the dummy
        # call may still fail for its own, unrelated reasons)
        try:
            _call(fn, param, value)
        except Exception as exc:  # noqa: BLE001 -- any non-guard outcome
            assert 'non-finite argument' not in str(exc), str(exc)[:200]
            # kept by the guard, so it must not then die converting itself
            assert not isinstance(exc, OverflowError), (name, param, str(exc)[:200])
        return
    with pytest.raises(ValueError, match=rf'{param}='):
        _call(fn, param, value)


def _bundle():
    n, dx = 64, 10e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / (150e-6) ** 2).astype(complex)
    return E, dx, gbd.decompose_field_to_beamlets(E, dx, wavelength=1e-6)


def _field(b, dx, **kw):
    return np.asarray(gbd.reconstruct_field_from_beamlets(b, Ny=64, Nx=64, dx=dx,
                                                          wavelength=1e-6, **kw))


@pytest.mark.parametrize('f', [float('inf'), -float('inf')])
def test_an_infinite_focal_length_is_no_lens(f):
    E, dx, b = _bundle()
    out = gbd.apply_thin_lens_to_beamlets(b, f, 1e-6)
    assert np.array_equal(_field(out, dx), _field(b, dx))
    with pytest.raises(ValueError, match='focal_length='):
        gbd.apply_thin_lens_to_beamlets(b, float('nan'), 1e-6)


def test_an_infinite_semi_diameter_is_an_open_aperture():
    E, dx, b = _bundle()
    out = gbd.apply_aperture_to_beamlets(b, float('inf'))
    assert np.array_equal(_field(out, dx), _field(b, dx))
    with pytest.raises(ValueError, match='semi_diameter='):
        gbd.apply_aperture_to_beamlets(b, float('nan'))


def test_an_infinite_window_is_no_window():
    E, dx, b = _bundle()
    out = _field(b, dx, window=float('inf'))
    assert np.all(np.isfinite(out)) and np.any(out != 0)
    with pytest.raises(ValueError, match='window='):
        _field(b, dx, window=float('nan'))


def test_the_thin_lens_entry_keeps_no_lens_and_an_open_aperture():
    E, dx, _ = _bundle()
    kw = dict(z_to_lens=1e-3, z_lens_to_output=2e-3, wavelength=1e-6)
    no_lens = np.asarray(gbd.propagate_gbd_thin_lens(E, dx, focal_length=float('inf'), **kw))
    assert np.all(np.isfinite(no_lens)) and np.any(no_lens != 0)
    lens = np.asarray(gbd.propagate_gbd_thin_lens(E, dx, focal_length=0.05, **kw))
    opened = np.asarray(gbd.propagate_gbd_thin_lens(
        E, dx, focal_length=0.05, aperture_semi_diameter=float('inf'), **kw))
    assert np.array_equal(opened, lens)
    for name in ('focal_length', 'aperture_semi_diameter'):
        bad = dict(focal_length=0.05)
        bad[name] = float('nan')
        with pytest.raises(ValueError, match=f'{name}='):
            gbd.propagate_gbd_thin_lens(E, dx, **bad, **kw)


_FIELD_CASES = [(name, fn, f) for name, fn in _entries()
                for f in _FIELDS if f in inspect.signature(fn).parameters]


@pytest.mark.parametrize('name,fn,field', _FIELD_CASES,
                         ids=[f'{c[0]}-{c[2]}' for c in _FIELD_CASES])
def test_every_field_argument_is_refused_when_non_finite(name, fn, field):
    E = np.ones((16, 16), complex)
    E[3, 4] = np.nan
    bad = np.stack([E, 0 * E]) if field == 'E_vec' else E
    with pytest.raises(ValueError, match='non-finite'):
        _call(fn, field, bad)


@pytest.mark.parametrize('key,value', [
    ('conic', float('nan')), ('conic', float('inf')),
    ('aspheric_coeffs', {4: float('nan')}),
    ('decenter', (float('nan'), 0.0)),
    ('aspheric_coeffs', [float('nan')]),
    ('form_error', np.full((16, 16), np.nan)),
    ('xy_coeffs', {(2, 0): float('nan')}),
    ('zernike_coeffs', [0.0, float('nan')]),
])
def test_a_non_finite_surface_field_is_refused(key, value):
    p = la.make_singlet(0.05, -0.05, 2e-3, 'N-BK7', aperture=1e-4)
    p = dict(p)
    p['surfaces'] = [dict(s) for s in p['surfaces']]
    p['surfaces'][0][key] = value
    with pytest.raises(ValueError, match=key):
        la.raytrace.validate_prescription(p, strict=True)


def test_a_flat_surface_radius_stays_allowed():
    p = la.make_singlet(0.05, -0.05, 2e-3, 'N-BK7', aperture=1e-4)
    p = dict(p)
    p['surfaces'] = [dict(s) for s in p['surfaces']]
    p['surfaces'][1]['radius'] = float('inf')
    la.raytrace.validate_prescription(p, strict=True)


@pytest.mark.parametrize('entry', ['gbd', 'fga', 'gbd_through_prescription'])
@pytest.mark.parametrize('key,value', [
    ('form_error', 'nan-map'), ('aspheric_coeffs', [float('nan')]),
    ('freeform', {'freeform_type': 'zernike', 'zernike_coeffs': [0.0, float('nan')],
                  'norm_radius': 1e-3}),
])
def test_the_elements_refuse_a_non_finite_surface_map_or_coefficient(entry, key, value):
    """An all-NaN form_error map and NaN aspheric / freeform coefficients
    returned a finite field (or an unrelated AttributeError) at the beamlet
    and frozen-Gaussian elements; they are refused by name."""
    n, dx = 32, 10e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / (60e-6) ** 2).astype(complex)
    p = la.make_singlet(0.05, -0.05, 2e-3, 'N-BK7', aperture=2e-3)
    p = dict(p)
    p['surfaces'] = [dict(s) for s in p['surfaces']]
    p['surfaces'][0][key] = np.full((n, n), np.nan) if value == 'nan-map' else value
    with pytest.raises(ValueError, match=key):
        if entry == 'gbd':
            la.apply_real_lens_gbd(E, prescription=p, wavelength=1e-6, dx=dx)
        elif entry == 'fga':
            la.apply_real_lens_fga(E, prescription=p, wavelength=1e-6, dx=dx)
        else:
            gbd.propagate_gbd_through_prescription(E, dx, prescription=p,
                                                   wavelength=1e-6)


# --- infinite budgets and windows: honoured where they mean something,
# refused by name where they do not (an OverflowError is neither)

def _fga_case():
    n, dx = 128, 8e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / (150e-6) ** 2).astype(complex)
    p = la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7', aperture=0.9e-3)
    return E, dict(prescription=p, wavelength=1e-6, dx=dx, output_plane_distance=5e-3)


def test_an_infinite_memory_budget_is_no_budget():
    """inf is the unbounded budget: bit for bit a budget too large to bind.
    (It died with OverflowError on the published code.)"""
    E, kw = _fga_case()
    a = np.asarray(la.apply_real_lens_fga(E, mem_budget_mb=float('inf'), **kw))
    b = np.asarray(la.apply_real_lens_fga(E, mem_budget_mb=1e12, **kw))
    assert np.array_equal(a, b)
    Ev = np.stack([E, 0 * E])
    a = np.asarray(la.apply_real_lens_fga_vector(Ev, mem_budget_mb=float('inf'), **kw))
    b = np.asarray(la.apply_real_lens_fga_vector(Ev, mem_budget_mb=1e12, **kw))
    assert np.array_equal(a, b)
    est = la.fga_memory_estimate(128, 8e-6, kw['prescription'], 1e-6,
                                 mem_budget_mb=float('inf'))
    assert est['Nq_full'] > 0
    Eg, dx, bnd = _bundle()
    kwg = dict(prescription=kw['prescription'], wavelength=1e-6, dx=dx,
               output_plane_distance=5e-3)
    a = np.asarray(la.apply_real_lens_gbd(Eg, mem_budget_mb=float('inf'), **kwg))
    b = np.asarray(la.apply_real_lens_gbd(Eg, mem_budget_mb=1e12, **kwg))
    assert np.array_equal(a, b)
    # the dense reconstruction: inf is the no-budget path (as 0 already was)
    assert np.array_equal(_field(bnd, dx, mem_budget_mb=float('inf')),
                          _field(bnd, dx, mem_budget_mb=0.0))


def test_a_negative_infinite_memory_budget():
    """-inf: refused by name where a non-positive budget is refused (FGA);
    the published non-positive meaning where there is one (GBD: one
    beamlet at a time on the windowed path, no budget on the dense one)."""
    E, kw = _fga_case()
    for call in (lambda: la.apply_real_lens_fga(E, mem_budget_mb=-float('inf'), **kw),
                 lambda: la.apply_real_lens_fga_vector(np.stack([E, 0 * E]),
                                                       mem_budget_mb=-float('inf'), **kw),
                 lambda: la.fga_memory_estimate(128, 8e-6, kw['prescription'], 1e-6,
                                                mem_budget_mb=-float('inf'))):
        with pytest.raises(ValueError, match='mem_budget_mb=-inf'):
            call()
    Eg, dx, bnd = _bundle()
    kwg = dict(prescription=kw['prescription'], wavelength=1e-6, dx=dx,
               output_plane_distance=5e-3)
    a = np.asarray(la.apply_real_lens_gbd(Eg, mem_budget_mb=-float('inf'), **kwg))
    b = np.asarray(la.apply_real_lens_gbd(Eg, mem_budget_mb=-1.0, **kwg))
    assert np.array_equal(a, b)
    assert np.array_equal(_field(bnd, dx, mem_budget_mb=-float('inf')),
                          _field(bnd, dx, mem_budget_mb=0.0))


def test_the_free_space_csp_window():
    """inf is the full sum (window=None), bit for bit; -inf is refused by
    name (both died with OverflowError on the published code)."""
    E, dx, _ = _bundle()
    kw = dict(z=5e-3, wavelength=1e-6, sample_step=4)
    a = np.asarray(gbd.propagate_gbd_freespace_csp(E, dx, window=float('inf'), **kw))
    b = np.asarray(gbd.propagate_gbd_freespace_csp(E, dx, window=None, **kw))
    assert np.array_equal(a, b)
    with pytest.raises(ValueError, match='window=-inf'):
        gbd.propagate_gbd_freespace_csp(E, dx, window=-float('inf'), **kw)


def test_signed_infinities_that_meant_open_still_do():
    """-inf behaves as +inf where the published code gave it that meaning
    (measured equal outputs on the published tree): a window, a
    semi-diameter, an aperture semi-diameter, a surface's semi_diameter."""
    E, dx, b = _bundle()
    assert np.array_equal(_field(b, dx, window=-float('inf')),
                          _field(b, dx, window=float('inf')))
    assert np.array_equal(_field(gbd.apply_aperture_to_beamlets(b, -float('inf')), dx),
                          _field(gbd.apply_aperture_to_beamlets(b, float('inf')), dx))
    kw = dict(z_to_lens=1e-3, z_lens_to_output=2e-3, wavelength=1e-6, focal_length=0.05)
    assert np.array_equal(
        np.asarray(gbd.propagate_gbd_thin_lens(E, dx, aperture_semi_diameter=-float('inf'), **kw)),
        np.asarray(gbd.propagate_gbd_thin_lens(E, dx, aperture_semi_diameter=float('inf'), **kw)))
    p = la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7', aperture=0.9e-3)
    outs = []
    for v in (float('inf'), -float('inf')):
        q = dict(p)
        q['surfaces'] = [dict(s) for s in p['surfaces']]
        q['surfaces'][0]['semi_diameter'] = v
        outs.append(np.asarray(la.apply_real_lens_gbd(E, prescription=q, wavelength=1e-6,
                                                      dx=dx, output_plane_distance=5e-3)))
    assert np.array_equal(outs[0], outs[1])


def test_the_gbd_output_subsample_is_refused_by_name_when_non_finite():
    E, dx, _ = _bundle()
    p = la.make_singlet(R1=0.02, R2=-0.02, d=2e-3, glass='N-BK7', aperture=0.9e-3)
    for v in (float('nan'), float('inf')):
        with pytest.raises(ValueError, match='output_subsample='):
            la.apply_real_lens_gbd(E, prescription=p, wavelength=1e-6, dx=dx,
                                   output_plane_distance=5e-3, output_subsample=v)
