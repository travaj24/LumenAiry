"""No power rescaling by default (conventions audit item 9, options census H3).

``normalize_output`` defaults to ``'none'`` on every method that has it; a
caller who wants the output rescaled to the input power asks for it.  Before
this change ``apply_real_lens_maslov`` (and its vector wrapper) defaulted to
``'power'``, which made "power kept" 1 by construction and hid evaluator
failures (measured with the exact-ray reference, f/32 singlet, N = 256:
``collimated_input=True`` raw power 0.08 reported as 1; the stationary-phase
evaluator at 15 mrad tilt P 0.915 and focal intensity-profile error 8.6e-2
reported as P 1 and 3.9e-3).  Those two cases are strict expected failures in
the propagation known-defect tests; this file pins the default itself.

ASCII only.
"""
from __future__ import annotations

import ast
import inspect
import warnings
from pathlib import Path

import numpy as np
import pytest

import lumenairy as la

_ROOT = Path(__file__).resolve().parents[2]


def _tiny(method='stationary_phase'):
    """A small, fast Maslov call (coarse chart) on a Gaussian.

    RE-RECORDED with the passivity guard: this fixture used uniform
    quadrature, whose unscaled output on this small chart carries 2.64x the
    input power (converged in n_v2; review finding 2) -- a result the guard
    now refuses.  The stationary-phase evaluator keeps 0.998 here, so the
    default-behaviour tests run on it; ``method='quadrature'`` is the
    refusal fixture."""
    N, dx = 48, 4.0e-6
    x = (np.arange(N) - N / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / (40e-6) ** 2).astype(np.complex128)
    rx = la.make_singlet(6e-3, -6e-3, 0.7e-3, 'N-BK7', aperture=1.5e-4)
    kw = dict(prescription=rx, wavelength=1.0e-6, dx=dx,
              integration_method=method, n_v2=16, poly_order=3,
              ray_field_samples=8, ray_pupil_samples=8)
    return E, kw


def _public_callables_with_normalize_output():
    seen = {}
    for name in dir(la):
        obj = getattr(la, name, None)
        if not callable(obj):
            continue
        try:
            sig = inspect.signature(obj)
        except (TypeError, ValueError):
            continue
        p = sig.parameters.get('normalize_output')
        if p is not None:
            seen[name] = p.default
    return seen


def test_every_public_normalize_output_defaults_to_none():
    """Every public entry point with the keyword defaults to no rescale.

    The set found today is apply_real_lens_maslov, apply_real_lens_gbd,
    apply_real_lens_fga (and the FGA free-space / vector siblings); the test
    enumerates the package instead of listing them, so a new method with a
    rescaling default is caught."""
    seen = _public_callables_with_normalize_output()
    assert 'apply_real_lens_maslov' in seen, sorted(seen)
    assert 'apply_real_lens_gbd' in seen and 'apply_real_lens_fga' in seen, sorted(seen)
    bad = {k: v for k, v in seen.items() if v not in ('none', None)}
    assert not bad, f'normalize_output must default to no rescaling: {bad}'


def test_maslov_default_is_the_raw_integral_bitwise():
    """The default call IS the explicit ``'none'`` call, bit for bit, and
    differs from an explicit ``'power'`` request by exactly the rescale."""
    E, kw = _tiny()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        d = np.asarray(la.apply_real_lens_maslov(E, **kw))
        n = np.asarray(la.apply_real_lens_maslov(E, normalize_output='none', **kw))
        p = np.asarray(la.apply_real_lens_maslov(E, normalize_output='power', **kw))
    assert np.array_equal(d, n)
    p_in = float(np.sum(np.abs(E) ** 2))
    p_d = float(np.sum(np.abs(d) ** 2))
    p_p = float(np.sum(np.abs(p) ** 2))
    assert abs(p_p / p_in - 1.0) < 1e-12           # rescaling only on request
    s = np.sqrt(p_in / p_d)
    assert np.allclose(p, d * s, rtol=1e-12, atol=0.0)


def test_maslov_vector_default_is_the_raw_integral_bitwise():
    """The vector wrapper's default (popped from ``**maslov_kwargs``) is also
    ``'none'``: equal to the explicit call bit for bit."""
    E, kw = _tiny()
    Ev = np.stack([E, 0.5 * E])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        d = np.asarray(la.apply_real_lens_maslov_vector(Ev, **kw))
        n = np.asarray(la.apply_real_lens_maslov_vector(Ev, normalize_output='none', **kw))
    assert np.array_equal(d, n)


def test_maslov_roi_default_does_not_warn():
    """With the default no longer a global rescale, an ``roi=`` call has
    nothing to fall back from and must not warn about normalisation."""
    E, kw = _tiny()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        la.apply_real_lens_maslov(E, roi=(0.0, 0.0, 20e-6), **kw)
    msgs = [str(c.message) for c in caught if 'normalize_output' in str(c.message)]
    assert not msgs, msgs


def test_ui_dialog_maslov_normalisation_default_and_choices():
    """The options dialog forwards only values that DIFFER from its displayed
    default (lens_options_dialog.py, ``if val != default``), so the displayed
    default must equal the library's: with the old displayed ``'power'`` and
    the library's new ``'none'``, a user who picked 'power' would silently
    get no rescale.  It must also offer only values the function accepts (it
    used to offer ``'amplitude'``, which raises).  Read from the source so
    the test needs no Qt."""
    src = (_ROOT / 'lumenairy' / 'ui' / 'lens_options_dialog.py').read_text(encoding='utf-8')
    found = []
    for node in ast.walk(ast.parse(src)):
        if (isinstance(node, ast.Tuple) and len(node.elts) == 4
                and isinstance(node.elts[0], ast.Constant)
                and node.elts[0].value == 'normalize_output'):
            default = ast.literal_eval(node.elts[2])
            opts = ast.literal_eval(node.elts[3])
            found.append((default, opts['choices']))
    assert len(found) == 1, found
    default, choices = found[0]
    assert default == 'none'
    assert set(choices) <= {'none', 'power', 'peak'}, choices


@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason='Maslov on an identity leg (one air/air flat surface, e.g. a dummy '
           'surface after a fold) returns raw power ~2e-23 of the input; the old '
           "default normalize_output='power' scaled the residue back to P = 1 "
           '(intensity profile 17 % off the input).  Found by this package: the '
           'fold_split test in test_v5_21_maslov_jax_caustic.py passed only '
           'through that rescale.  Refusal or fix: the Maslov domain package.')
def test_maslov_identity_leg_keeps_its_power():
    """An air/air flat surface is the identity: the output must be the input.
    MEASURED: raw P_out/P_in = 1.87e-23 (N = 80, dx = 5 um, w = 2 mm,
    integration_method='auto'); with 'power' the intensity relative L2
    against the input is 0.168."""
    N, dx = 80, 5e-6
    x = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / (2.0e-3) ** 2).astype(np.complex128)
    rx = {'surfaces': [{'radius': np.inf, 'conic': 0.0, 'glass_before': 'air',
                        'glass_after': 'air'}],
          'thicknesses': [], 'aperture_diameter': 8e-3, 'name': 'identity'}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = np.asarray(la.apply_real_lens_maslov(
            E, prescription=rx, wavelength=0.633e-6, dx=dx, integration_method='auto'))
    I0, I1 = np.abs(E) ** 2, np.abs(out) ** 2
    ratio = float(I1.sum() / I0.sum())
    prof = float(np.linalg.norm(I1 - I0) / np.linalg.norm(I0))
    assert abs(ratio - 1.0) < 1e-2 and prof < 1e-2, (
        f'identity leg: P_out/P_in = {ratio:.3e}, intensity relL2 = {prof:.3e}')


def _sound():
    """The tiny fixture on the stationary-phase evaluator: unscaled P/Pin
    0.998 (physically sound; uniform quadrature on this chart returns 2.64x,
    see the known-defect tests)."""
    return _tiny('stationary_phase')


def _resolved():
    return (la.last_numerics_fingerprint() or {}).get('resolved', {})


def test_record_says_what_normalisation_was_applied():
    """C3 (review): the applied mode, the unscaled P_out/P_in and the scale
    are recorded on every call; 'power' is exactly the unscaled field times
    the recorded scale."""
    E, kw = _sound()
    p_in = float(np.sum(np.abs(E) ** 2))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        n = np.asarray(la.apply_real_lens_maslov(E, **kw))
        rn = dict(_resolved())
        p = np.asarray(la.apply_real_lens_maslov(E, normalize_output='power', **kw))
        rp = dict(_resolved())
        la.apply_real_lens_maslov(E, normalize_output=0.5, **kw)
        rs = dict(_resolved())
    ratio = float(np.sum(np.abs(n) ** 2)) / p_in
    assert rn['normalize_output_applied'] == 'none' and rn['normalize_scale'] == 1.0
    assert rn['power_ratio_unscaled'] == pytest.approx(ratio, rel=1e-12)
    assert rp['normalize_output_applied'] == 'power'
    assert rp['power_ratio_unscaled'] == pytest.approx(ratio, rel=1e-12)
    assert rp['normalize_scale'] == pytest.approx(ratio ** -0.5, rel=1e-12)
    np.testing.assert_allclose(p, n * rp['normalize_scale'], rtol=1e-12, atol=0.0)
    assert rs['normalize_output_applied'] == 'scalar' and rs['normalize_scale'] == 0.5


def test_roi_fallback_records_the_applied_mode():
    """roi= with an explicit 'power' warns and applies 'none'; the record used
    to say 'power' with nothing resolved."""
    E, kw = _sound()
    with pytest.warns(UserWarning, match='cannot honour'):
        la.apply_real_lens_maslov(E, normalize_output='power', roi=(0.0, 0.0, 20e-6), **kw)
    r = _resolved()
    assert r['normalize_output_applied'] == 'none'
    assert r['normalize_output_roi_fallback'] == 'power'


def test_vector_record_says_what_normalisation_was_applied():
    """The vector wrapper had no normalize_output entry at all on a default
    call (the keyword lives in **maslov_kwargs)."""
    E, kw = _sound()
    Ev = np.stack([E, 0.5 * E])
    p_in = float(np.sum(np.abs(Ev) ** 2))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        d = np.asarray(la.apply_real_lens_maslov_vector(Ev, **kw))
        rd = dict(_resolved())
        p = np.asarray(la.apply_real_lens_maslov_vector(Ev, normalize_output='power', **kw))
        rp = dict(_resolved())
    assert rd['normalize_output_applied'] == 'none' and rd['normalize_scale'] == 1.0
    assert rd['power_ratio_unscaled'] == pytest.approx(
        float(np.sum(np.abs(d) ** 2)) / p_in, rel=1e-12)
    assert 0.0 < rd['power_ratio_unscaled'] <= rd['power_ratio_unscaled_post_fresnel']
    assert rp['normalize_output_applied'] == 'power'
    np.testing.assert_allclose(p, d * rp['normalize_scale'], rtol=1e-6, atol=0.0)


@pytest.mark.parametrize('mode', ['amplitude', 'Power'])
def test_maslov_unknown_mode_still_refused(mode):
    E, kw = _tiny()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='normalize_output'):
            la.apply_real_lens_maslov(E, normalize_output=mode, **kw)
