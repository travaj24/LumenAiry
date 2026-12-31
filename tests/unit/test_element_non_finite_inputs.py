"""Non-finite input fields at the beamlet / phase-space lens elements.

Measured on the released code (one NaN sample in the DARK TAIL of a tilted,
converging Gaussian, outside the entrance aperture): ``apply_real_lens_gbd``
and ``apply_real_lens_auto`` returned an ALL-ZERO field with no warning (the
beamlet pruning compared every amplitude against a NaN peak and kept none);
``apply_real_lens_fga`` died with an unrelated "zero-size array to reduction
operation maximum"; and the whole-field reductions the routers and guards
read (mean tilt, angular spread, multi-valuedness score, residual angular
spread, the Maslov chart-sizing statistic) returned 0 -- "collimated,
single-valued" -- for a non-finite field.  ``apply_real_lens_maslov``
refused a NaN sample only after its ray trace and fit, and a NaN wavelength
or output-plane distance died inside the trace or the least-squares fit
with an unrelated message; its JAX twin returned a finite field when the
NaN sample fell outside the aperture.

Every public entry now refuses such a field through the library's one guard
(``lumenairy._guards.refuse_non_finite``), naming the count and the first
index, and the reductions return NaN instead of 0 (a dark field still reads
0).  Each test below fails on the released code.
"""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest

import lumenairy as la

LAM = 1e-6
K = 2 * np.pi / LAM


def _field(n=64, dx=3e-6, bad=(2, 3), value=np.nan):
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = (np.exp(-(X ** 2 + Y ** 2) / (30e-6) ** 2)
         * np.exp(1j * K * (0.01 * X + (X ** 2 + Y ** 2) / (2 * -0.05))))
    E = E.astype(complex)
    F = E.copy()
    if bad is not None:
        F[bad] = value
    return E, F, dx


def _lens():
    # the aperture (0.15 mm) leaves the bad sample at (2, 3) OUTSIDE the
    # entrance stop, the case the released code answered with zeros
    return la.make_singlet(1.2e-3, -1.2e-3, 0.8e-3, 'N-BK7', aperture=0.15e-3)


def _entries(dx):
    presc = _lens()
    kw = dict(prescription=presc, wavelength=LAM, dx=dx)
    return {
        'apply_real_lens_gbd': lambda G: la.apply_real_lens_gbd(
            G, output_plane_distance=0.5e-3, **kw),
        'apply_real_lens_fga': lambda G: la.apply_real_lens_fga(
            G, output_plane_distance=0.5e-3, **kw),
        'apply_real_lens_auto': lambda G: la.apply_real_lens_auto(
            G, output_plane_distance=0.5e-3, **kw),
        'apply_real_lens_universal': lambda G: la.apply_real_lens_universal(
            G, output_plane_distance=0.5e-3, **kw),
        'apply_real_lens_maslov': lambda G: la.apply_real_lens_maslov(
            G, output_plane_distance=0.5e-3, **kw),
        'propagate_gbd_through_prescription':
            lambda G: la.propagate_gbd_through_prescription(
                G, dx, presc, wavelength=LAM),
    }


_NAMES = ('apply_real_lens_gbd', 'apply_real_lens_fga', 'apply_real_lens_auto',
          'apply_real_lens_universal', 'apply_real_lens_maslov',
          'propagate_gbd_through_prescription')


@pytest.mark.parametrize('name', _NAMES)
@pytest.mark.parametrize('value', [np.nan, np.inf])
def test_entry_refuses_non_finite_sample_naming_its_index(name, value):
    _E, F, dx = _field(value=value)
    with pytest.raises(ValueError) as ei:
        _entries(dx)[name](F)
    msg = str(ei.value)
    assert name in msg
    assert 'non-finite' in msg
    assert '(2, 3)' in msg          # the first bad index is named


@pytest.mark.parametrize('name', ['apply_real_lens_fga_vector',
                                  'apply_real_lens_maslov_vector'])
def test_vector_entry_refuses_non_finite_jones_field(name):
    _E, F, dx = _field()
    Ev = np.stack([F, np.zeros_like(F)])
    fn = getattr(la, name)
    with pytest.raises(ValueError, match='non-finite'):
        fn(Ev, prescription=_lens(), wavelength=LAM, dx=dx)


def test_gbd_vector_through_prescription_refuses_non_finite():
    _E, F, dx = _field()
    Ev = np.stack([np.zeros_like(F), F])
    with pytest.raises(ValueError, match='non-finite'):
        la.propagate_gbd_vector_through_prescription(
            Ev, dx, _lens(), wavelength=LAM)


def test_reductions_return_nan_not_zero_for_a_non_finite_field():
    from lumenairy.elements._lens_traced import _carrier_residual_rms
    from lumenairy.elements.lenses_maslov import _measured_input_na
    from lumenairy.propagators import fga, gbd
    E, F, dx = _field()
    n = E.shape[0]
    finite = {
        'gbd mean tilt': gbd._mean_input_tilt(E, dx, dx, LAM),
        'gbd angular spread': gbd._input_angular_spread(E, dx, dx, LAM),
        'fga mean tilt x': fga._global_mean_tilt(E, dx, dx, LAM)[0],
        'fga multi-valuedness': fga._tilt_dispersion(E, dx, dx, LAM, 1.0),
        'traced residual rms': _carrier_residual_rms(E, None, LAM, dx, dx),
        'maslov chart NA': _measured_input_na(E, LAM, dx, dx, n)[0],
    }
    # the readings of the finite field are real numbers, so a NaN below is
    # the non-finite sample and nothing else
    assert all(np.isfinite(v) and v > 0 for v in finite.values()), finite
    bad = {
        'gbd mean tilt': gbd._mean_input_tilt(F, dx, dx, LAM),
        'gbd angular spread': gbd._input_angular_spread(F, dx, dx, LAM),
        'fga mean tilt x': fga._global_mean_tilt(F, dx, dx, LAM)[0],
        'fga mean tilt y': fga._global_mean_tilt(F, dx, dx, LAM)[1],
        'fga multi-valuedness': fga._tilt_dispersion(F, dx, dx, LAM, 1.0),
        'traced residual rms': _carrier_residual_rms(F, None, LAM, dx, dx),
        'maslov chart NA': _measured_input_na(F, LAM, dx, dx, n)[0],
    }
    assert all(np.isnan(v) for v in bad.values()), bad


def test_reductions_still_read_zero_on_a_dark_field():
    from lumenairy.elements._lens_traced import _carrier_residual_rms
    from lumenairy.elements.lenses_maslov import _measured_input_na
    from lumenairy.propagators import fga, gbd
    Z = np.zeros((32, 32), complex)
    dx = 3e-6
    assert gbd._mean_input_tilt(Z, dx, dx, LAM) == 0.0
    assert gbd._input_angular_spread(Z, dx, dx, LAM) == 0.0
    assert fga._global_mean_tilt(Z, dx, dx, LAM) == (0.0, 0.0)
    assert fga._tilt_dispersion(Z, dx, dx, LAM, 1.0) == 0.0
    assert _carrier_residual_rms(Z, None, LAM, dx, dx) == 0.0
    assert _measured_input_na(Z, LAM, dx, dx, 32) == (0.0, 0.0)


def test_gbd_pruning_keeps_a_nan_amplitude_visible():
    """Defence in depth behind the entry guard: a bundle whose amplitudes
    hold a NaN is returned unpruned (the NaN reaches the output, where it is
    seen), not emptied (which reconstructed an all-zero field)."""
    from lumenairy.elements.lenses_gbd import _prune_zero_beamlets
    from lumenairy.propagators.gbd import decompose_field_to_beamlets
    import dataclasses
    E, F, dx = _field(n=16)
    with pytest.raises(ValueError, match='non-finite'):
        decompose_field_to_beamlets(F, dx, wavelength=LAM)   # refused first
    b = decompose_field_to_beamlets(E, dx, wavelength=LAM)
    amp = np.array(b.amplitude, dtype=complex)
    amp.flat[3] = np.nan
    b = dataclasses.replace(b, amplitude=amp)
    kept, n_kept = _prune_zero_beamlets(b)
    assert n_kept == amp.size
    assert np.isnan(np.asarray(kept.amplitude)).any()


_HAVE_JAX = importlib.util.find_spec('jax') is not None


@pytest.mark.skipif(not _HAVE_JAX, reason='jax not installed')
@pytest.mark.parametrize('name', ['apply_real_lens_traced_jax',
                                  'apply_real_lens_maslov_jax'])
def test_jax_twin_refuses_concrete_non_finite_and_keeps_jit(name):
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp

    from lumenairy.elements import _lens_jax
    fn = getattr(_lens_jax, name)
    E, F, dx = _field(n=32, bad=(1, 2))
    presc = la.make_singlet(0.05, -0.05, 2e-3, 'N-BK7', aperture=0.08e-3)
    with pytest.raises(ValueError, match=r'non-finite.*\(1, 2\)'):
        fn(jnp.asarray(F), prescription=presc, wavelength=LAM, dx=dx)
    # inside jax.jit the field has no values: the check is skipped, the twin
    # still traces and runs
    out = jax.jit(lambda a: fn(a, prescription=presc, wavelength=LAM,
                               dx=dx))(jnp.asarray(E))
    assert bool(jnp.all(jnp.isfinite(out)))
    # under jax.grad the values are concrete: the check runs and passes
    g = jax.grad(lambda s: jnp.sum(jnp.abs(fn(
        s * jnp.asarray(E), prescription=presc, wavelength=LAM,
        dx=dx)) ** 2))(1.0)
    assert bool(jnp.isfinite(g))


@pytest.mark.skipif(not _HAVE_JAX, reason='jax not installed')
@pytest.mark.parametrize('name', ['apply_real_lens_traced_jax',
                                  'apply_real_lens_maslov_jax'])
def test_jax_twin_poisons_a_non_finite_input_inside_jit_and_vmap(name):
    """Where the Python check cannot read the field (jax.jit, jax.vmap) a
    NaN input sample makes the whole output NaN in-graph; it used to be
    dropped when it fell outside the aperture, leaving a finite output."""
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp

    from lumenairy.elements import _lens_jax
    fn = getattr(_lens_jax, name)
    E, F, dx = _field(n=32, bad=(1, 2))
    presc = la.make_singlet(0.05, -0.05, 2e-3, 'N-BK7', aperture=0.08e-3)

    def call(a):
        return fn(a, prescription=presc, wavelength=LAM, dx=dx)
    out_bad = jax.jit(call)(jnp.asarray(F))
    assert bool(jnp.all(jnp.isnan(out_bad)))
    out_ok = jax.jit(call)(jnp.asarray(E))
    assert bool(jnp.all(jnp.isfinite(out_ok)))
    both = jax.vmap(call)(jnp.stack([jnp.asarray(E), jnp.asarray(F)]))
    assert bool(jnp.all(jnp.isfinite(both[0])))
    assert bool(jnp.all(jnp.isnan(both[1])))


@pytest.mark.parametrize('name', ['propagate_gbd_freespace',
                                  'propagate_gbd_thin_lens',
                                  'propagate_gbd_freespace_csp'])
def test_gbd_free_space_entries_refuse_non_finite(name):
    from lumenairy.propagators import gbd
    _E, F, dx = _field(n=32, bad=(1, 2))
    fn = getattr(gbd, name)
    kw = dict(z=1e-3, wavelength=LAM)
    if name == 'propagate_gbd_thin_lens':
        kw = dict(z_to_lens=1e-3, focal_length=10e-3, z_lens_to_output=1e-3,
                  wavelength=LAM)
    with pytest.raises(ValueError, match=r'non-finite.*\(1, 2\)'):
        fn(F, dx, **kw)


@pytest.mark.parametrize('name', ['apply_real_lens_gbd', 'apply_real_lens_fga',
                                  'apply_real_lens_auto',
                                  'apply_real_lens_universal',
                                  'apply_real_lens_maslov'])
@pytest.mark.parametrize('arg', ['output_plane_distance', 'dx'])
def test_entry_refuses_a_non_finite_scalar(name, arg):
    """output_plane_distance=nan or dx=nan gave an ALL-ZERO field at the
    beamlet elements, silently."""
    E, _F, dx = _field()
    kw = dict(prescription=_lens(), wavelength=LAM, dx=dx)
    if arg == 'dx':
        kw['dx'] = float('nan')
    else:
        kw['output_plane_distance'] = float('nan')
    with pytest.raises(ValueError, match=arg):
        getattr(la, name)(E, **kw)


def test_split_step_element_and_validator_refuse_non_finite():
    E, F, dx = _field(bad=(32, 32))
    with pytest.raises(ValueError, match='non-finite'):
        la.apply_real_lens(F, prescription=_lens(), wavelength=LAM, dx=dx)
    p = _lens()
    p['thicknesses'] = [float('nan')]
    with pytest.raises(ValueError, match='thicknesses'):
        la.apply_real_lens_gbd(E, prescription=p, wavelength=LAM, dx=dx)


@pytest.mark.parametrize('kw', [dict(wavelength=float('nan')),
                                dict(dy=float('inf')),
                                dict(output_plane_distance=float('inf')),
                                dict(output_plane_n=float('nan')),
                                dict(E=None)],
                         ids=['wavelength', 'dy', 'distance-inf', 'output-n',
                              'sample'])
def test_maslov_refuses_before_any_ray_is_traced(monkeypatch, kw):
    """The Maslov element judges these from the inputs: the trace is never
    reached (a trace raises here, so a refusal that reaches the caller was
    made before it)."""
    from lumenairy.elements import lenses_maslov as LM

    def _boom(*a, **k):
        raise AssertionError('the element traced rays before refusing')
    monkeypatch.setattr(LM.rt, 'trace', _boom)
    E, F, dx = _field()
    kw = dict(kw)
    field = F if kw.pop('E', 0) is None else E
    args = dict(prescription=_lens(), wavelength=LAM, dx=dx)
    args.update(kw)
    with pytest.raises(ValueError, match='non-finite'):
        la.apply_real_lens_maslov(field, **args)
