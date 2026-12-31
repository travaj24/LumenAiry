"""The Maslov element's pupil chart and its automatic integrator.

Fixture: f = 49.6 mm N-BK7 singlet (R +-50 mm, 2 mm, stop 0.41 mm), 64 x
8 um grid, 1 um, w 61 um Gaussian.  Reference: the split-step element plus
the exact angular spectrum, computed on a grid twice as fine and twice as
wide (input Fourier-interpolated and zero-padded, output cropped and brought
back by cropping its spectrum); each test asserts that this reference agrees
with one four times as fine and four times as wide.  Errors are relative L2
with the global phase free.

Measured on the published code, against this reference:

* the exit plane: the chart sized from the field reached 0.55 Fresnel widths
  of the element's kernel and the call returned 1.92 of the input power
  (refused by the power guard); now the chart is widened to four widths:
  1.06e-3;
* ``collimated_input=True`` 20 mm past the lens: the lens term alone, a
  point chart, returned 0.67 of the power, 0.66 off; now the lens NA plus
  four widths: 2.2e-4;
* 'auto' falling to the stationary-phase evaluation (forced here on a small
  case by lowering the automatic count limit): 0.95 off; now the quadrature
  is raised to the count the chart needs: 2.2e-4;
* explicit local quadrature 47 mm past the lens (about 2.6 mm before the
  focus): the saddle point was found on 2-3 % of the pixels and the call
  returned 0.0000 of the power; now it is refused.
"""
from __future__ import annotations

import functools
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy._guards import GuardRefusal
from lumenairy.elements import lenses_maslov as LM

LAM = 1e-6
K = 2 * np.pi / LAM
N, DX = 64, 8e-6


def _grid(n=N, dx=DX):
    x = (np.arange(n) - n / 2) * dx
    return np.meshgrid(x, x)


def _gauss(w=61.44e-6, tilt=0.0):
    X, Y = _grid()
    return (np.exp(-(X ** 2 + Y ** 2) / w ** 2)
            * np.exp(1j * K * tilt * X)).astype(complex)


def _lens():
    return la.make_singlet(R1=0.05, R2=-0.05, d=2e-3, glass='N-BK7',
                           aperture=0.8 * N * DX)


def _call(E, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        out = np.asarray(la.apply_real_lens_maslov(
            E, prescription=_lens(), wavelength=LAM, dx=DX, **kw))
    res = (la.last_numerics_fingerprint() or {}).get('resolved', {})
    return out, res, [str(w.message) for w in rec
                      if issubclass(w.category, RuntimeWarning)]


def _reference(E, z, q, pad):
    n0 = E.shape[0]
    S = np.fft.fftshift(np.fft.fft2(E))
    F = np.zeros((n0 * q, n0 * q), complex)
    o = (n0 * q - n0) // 2
    F[o:o + n0, o:o + n0] = S
    Ef = np.fft.ifft2(np.fft.ifftshift(F)) * (q * q)
    P = np.zeros((n0 * q * pad, n0 * q * pad), complex)
    o2 = (n0 * q * pad - n0 * q) // 2
    P[o2:o2 + n0 * q, o2:o2 + n0 * q] = Ef
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        A = np.asarray(la.apply_real_lens(P, prescription=_lens(),
                                          wavelength=LAM, dx=DX / q))
        if z:
            A = np.asarray(la.angular_spectrum_propagate(A, z, LAM, DX / q))
    A = A[o2:o2 + n0 * q, o2:o2 + n0 * q]
    S = np.fft.fftshift(np.fft.fft2(A))
    return np.fft.ifft2(np.fft.ifftshift(S[o:o + n0, o:o + n0])) / (q * q)


def _resolved_reference(E, z):
    r2 = _reference(E, z, 2, 2)
    r4 = _reference(E, z, 4, 4)
    assert _relg(r2, r4) < 1e-4        # the reference is resolved
    return r2


def _relg(a, b):
    c = np.vdot(a, b)
    ph = c / abs(c) if abs(c) > 0 else 1.0
    return float(np.linalg.norm(a * ph - b) / np.linalg.norm(b))


def _row(a, b):
    n = N // 2
    return float(np.linalg.norm(np.abs(a[n]) ** 2 - np.abs(b[n]) ** 2)
                 / np.linalg.norm(np.abs(b[n]) ** 2))


def test_the_exit_plane_runs_on_a_chart_of_four_fresnel_widths():
    E = _gauss()
    out, res, _ = _call(E)
    ref = _resolved_reference(E, 0.0)
    assert res['maslov_chart_rule'] == 'widened to 4 Fresnel widths'
    assert res['maslov_chart_fresnel_widths'] == pytest.approx(4.0, rel=1e-9)
    assert _relg(out, ref) < 2.1e-3                    # measured 1.06e-3
    assert _row(out, ref) < 4.5e-4                     # measured 2.3e-4
    assert abs(np.sum(np.abs(out) ** 2) / np.sum(np.abs(E) ** 2) - 1) < 2e-3


def test_a_stated_count_keeps_the_field_sized_chart():
    _, res, _ = _call(_gauss(), output_plane_distance=20e-3, n_v2=48)
    assert res['maslov_chart_rule'] == "sized from the field's angular spectrum"
    assert res['maslov_chart_fresnel_widths'] < 3.0                # 2.19


def test_a_collimated_call_uses_the_lens_na_plus_four_widths():
    E = _gauss()
    z = 20e-3
    out, res, _ = _call(E, output_plane_distance=z, collimated_input=True)
    assert res['maslov_chart_rule'] == ('collimated: lens NA plus 4 Fresnel '
                                        'widths')
    assert _relg(out, _resolved_reference(E, z)) < 4.5e-4      # 2.2e-4


def test_auto_raises_the_quadrature_when_the_saddle_reads_over_its_bar(
        monkeypatch):
    """The automatic count limit is lowered so a small case takes the
    branch the released limit (256) reaches on large charts."""
    monkeypatch.setattr(LM, '_N_V2_AUTO_MAX', 8)
    E = _gauss()
    z = 20e-3
    out, res, warned = _call(E, output_plane_distance=z)
    assert res['maslov_auto_choice'] == 'quadrature'
    assert res['maslov_stationary_phase_first_correction'] > 0.5     # 2.08
    n = res['maslov_n_v2']
    assert n == res['maslov_auto_n_v2_needed'] and n > 8
    assert res['maslov_quadrature_evaluations'] == pytest.approx(
        float(N) ** 2 * n ** 2)
    assert _relg(out, _resolved_reference(E, z)) < 4.5e-4      # 2.2e-4
    assert not [m for m in warned if 'stationary-phase' in m]
    # 7.5e7 predicted evaluations, under the notice budget: silent
    assert not [m for m in warned if 'integrand evaluations' in m]


def test_above_its_cap_auto_keeps_the_saddle_and_names_the_cap(monkeypatch):
    monkeypatch.setattr(LM, '_N_V2_AUTO_MAX', 8)
    _, res, warned = _call(_gauss(), output_plane_distance=20e-3,
                           n_v2_auto_cap=4)
    assert res['maslov_auto_choice'] == 'stationary_phase'
    assert res['maslov_auto_reason'] == 'count needed over n_v2_auto_cap'
    hits = [m for m in warned if 'n_v2_auto_cap=' in m]
    assert hits and 'apply_real_lens_maslov(' not in hits[0]


@pytest.mark.parametrize('method', ['local_quadrature', 'stationary_phase'])
def test_an_evaluation_whose_saddle_is_mostly_unfound_is_refused(method):
    E = _gauss()
    with pytest.raises(GuardRefusal, match='saddle point'):
        _call(E, output_plane_distance=47e-3, integration_method=method,
              on_power_gain='ignore')
    _, res, warned = _call(E, output_plane_distance=47e-3,
                           integration_method=method, on_power_gain='ignore',
                           on_saddle_unconverged='warn')
    assert res['maslov_saddle_converged_fraction'] < 0.25          # 0.02-0.03
    assert [m for m in warned if 'saddle point' in m]


def test_auto_judges_a_kept_saddle_as_an_explicit_one(monkeypatch):
    """47 mm past the lens, with the count over the cap, 'auto' keeps the
    saddle; it was found on 3.0 % of the pixels (the field returned 7.1
    times the input power), so it is refused as the explicit evaluation
    is."""
    monkeypatch.setattr(LM, '_N_V2_AUTO_MAX', 8)
    with pytest.raises(GuardRefusal, match='saddle point'):
        _call(_gauss(), output_plane_distance=47e-3, n_v2_auto_cap=4,
              on_power_gain='ignore')


def test_auto_keeps_a_stated_count(monkeypatch):
    """Over its bar the saddle is replaced by the quadrature at the count
    the caller stated, not raised past it."""
    monkeypatch.setattr(LM, '_N_V2_AUTO_MAX', 8)
    _, res, _ = _call(_gauss(), output_plane_distance=20e-3, n_v2=48)
    assert res['maslov_auto_choice'] == 'quadrature'
    assert res['maslov_auto_reason'].endswith('quadrature at the stated count')
    assert res['maslov_n_v2'] == 48
    assert res['maslov_quadrature_evaluations'] == pytest.approx(
        float(N) ** 2 * 48 ** 2)


def test_a_long_raise_announces_its_work_before_it_starts(monkeypatch):
    """With the notice budget lowered under this raise (64^2 output pixels
    times 135^2 samples), the notice names the count, how it arose and the
    predicted work; made an error here, it stops the call before the
    quadrature runs."""
    monkeypatch.setattr(LM, '_N_V2_AUTO_MAX', 8)
    monkeypatch.setattr(LM, '_LONG_WORK_EVALUATIONS', 1e6)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        warnings.filterwarnings('error', message='.*integrand evaluations',
                                category=RuntimeWarning)
        with pytest.raises(RuntimeWarning, match=(
                r'about 7\.46e\+07 integrand evaluations \(64\^2 output '
                r'pixels at output_subsample=1 times 135\^2 v2 samples; '
                r"integration_method='auto' raised the count from its "
                r'stationary-phase candidate, n_v2_auto_cap=512\)')):
            la.apply_real_lens_maslov(_gauss(), prescription=_lens(),
                                      wavelength=LAM, dx=DX,
                                      output_plane_distance=20e-3)


def test_the_chart_warning_names_only_measured_remedies():
    """A stated count keeps the field-sized chart: 0.87 widths 2 mm past
    the lens, under the bar of 2.08.  The reading warns, naming the
    remedies measured better (as what was measured on calibration calls,
    not as a statement about this call); with the chart itself stated
    (``input_na``) only the chart remedy is named."""
    # the narrow chart also returns more power than it is given (refused
    # by the power guard by default); the subject here is the warning text
    _, res, warned = _call(_gauss(), output_plane_distance=2e-3, n_v2=48,
                           on_chart_width='warn', on_power_gain='ignore')
    assert 0.78 < res['maslov_chart_fresnel_widths'] < 0.96        # 0.87
    hits = [m for m in warned if 'Fresnel widths of the element' in m]
    assert len(hits) == 1
    assert 'Leaving n_v2 automatic' in hits[0] and 'input_na=' in hits[0]
    assert 'apply_real_lens_maslov(' not in hits[0]
    assert 'on four calibration calls' in hits[0]
    _, _, warned2 = _call(_gauss(), output_plane_distance=2e-3, n_v2=48,
                          input_na=res['maslov_input_na'],
                          on_chart_width='warn', on_power_gain='ignore')
    hits2 = [m for m in warned2 if 'Fresnel widths of the element' in m]
    assert len(hits2) == 1 and 'Leaving n_v2' not in hits2[0]
    assert 'input_na=' in hits2[0]


def test_a_chart_widened_past_the_horizon_names_the_kernel():
    """A 10 um plate at its exit plane: the kernel's Fresnel width is 0.39
    in direction cosine, so four widths pass the horizon; the warning says
    the reach came from the kernel, not from the input's estimate."""
    p = la.make_singlet(R1=np.inf, R2=np.inf, d=10e-6, glass='N-BK7',
                        aperture=0.8 * N * DX)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        warnings.filterwarnings('error', message='.*NA proxy',
                                category=RuntimeWarning)
        with pytest.raises(RuntimeWarning) as info:
            la.apply_real_lens_maslov(_gauss(), prescription=p,
                                      wavelength=LAM, dx=DX)
    msg = str(info.value)
    assert "sized from the element's kernel" in msg
    assert 'inflated' not in msg


@functools.lru_cache(maxsize=None)
def _identity_leg():
    """One air/air flat and 0.1 mm of air (1.31 um, w 0.25 mm, 32 x 80 um)
    at defaults, the power guard set to warn; reference the exact angular
    spectrum on a grid padded twice (shown resolved against four times)."""
    n, dx, lam, z = 32, 80e-6, 1.31e-6, 1e-4
    x = (np.arange(n) - n // 2) * dx
    E = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2)
               / 0.25e-3 ** 2).astype(complex)
    rx = {'surfaces': [{'radius': np.inf, 'conic': 0.0,
                        'glass_before': 'air', 'glass_after': 'air'}],
          'thicknesses': [], 'aperture_diameter': 8e-3, 'name': 'identity'}

    def ref(pad):
        P = np.zeros((n * pad, n * pad), complex)
        o = (n * pad - n) // 2
        P[o:o + n, o:o + n] = E
        return np.asarray(la.angular_spectrum_propagate(
            P, z, lam, dx))[o:o + n, o:o + n]
    r2 = ref(2)
    assert _relg(r2, ref(4)) < 1e-10
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        out = np.asarray(la.apply_real_lens_maslov(
            E, prescription=rx, wavelength=lam, dx=dx,
            output_plane_distance=z, on_power_gain='warn'))
    fp = la.last_numerics_fingerprint() or {}
    gain = [g for g in fp.get('guards', [])
            if g.get('guard') == 'maslov:power_gain']
    return out, r2, fp.get('resolved', {}), gain, [str(w.message)
                                                  for w in rec]


def test_the_identity_leg_is_caught_by_the_power_guard_only():
    """At defaults the chart is widened to four widths and the call
    returns 1.038 of the input power: the power guard (bar 1.01) refuses it
    by default; the chart, window and band readings do not fire."""
    _, _, res, gain, _ = _identity_leg()
    assert gain and gain[-1]['fired']
    assert 1.03 < gain[-1]['value'] < 1.05                        # 1.038
    assert res['maslov_chart_fresnel_widths'] == pytest.approx(4.0)
    assert res['maslov_predicted_window_fraction'] > 0.999
    assert res['maslov_predicted_band_fraction'] > 0.999


@pytest.mark.xfail(strict=True, reason=(
    'known defect: on an identity leg (one air/air flat, 0.1 mm behind it) '
    'the default chart of four widths returns 1.038 of the power and a '
    'field 1.9e-2 off the exact angular spectrum; three widths gave 6.0e-3'))
def test_known_defect_the_identity_leg_field_at_the_default_chart():
    out, ref, _, _, _ = _identity_leg()
    assert _relg(out, ref) < 3e-3


def _identity_leg_stated():
    """The identity leg with its automatic count and chart stated (n_v2 and
    input_na as the default call recorded them)."""
    _, ref, res, _, _ = _identity_leg()
    n, dx, lam, z = 32, 80e-6, 1.31e-6, 1e-4
    x = (np.arange(n) - n // 2) * dx
    E = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2)
               / 0.25e-3 ** 2).astype(complex)
    rx = {'surfaces': [{'radius': np.inf, 'conic': 0.0,
                        'glass_before': 'air', 'glass_after': 'air'}],
          'thicknesses': [], 'aperture_diameter': 8e-3, 'name': 'identity'}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        out = np.asarray(la.apply_real_lens_maslov(
            E, prescription=rx, wavelength=lam, dx=dx,
            output_plane_distance=z, on_power_gain='warn',
            n_v2=int(res['maslov_n_v2']),
            input_na=float(res['maslov_input_na'])))
    cw = [g for g in (la.last_numerics_fingerprint() or {}).get('guards', [])
          if g.get('guard') == 'maslov:chart_width']
    return out, ref, cw, [str(w.message) for w in rec]


def test_a_stated_count_on_an_identity_leg_gives_no_chart_warning():
    """At a stated count the chart reading warns by default, but only under
    its bar (2.08 widths): the identity leg's stated chart reaches 4 widths, so no
    chart warning is given, and the field is 1.9e-2 off (the reading's
    absence is not a guarantee)."""
    out, ref, cw, msgs = _identity_leg_stated()
    assert cw and cw[-1]['disposition'] == 'warn' and not cw[-1]['fired']
    assert not [m for m in msgs if 'Fresnel widths of the element' in m]
    assert 9.5e-3 < _relg(out, ref) < 3.8e-2                       # 1.9e-2


@pytest.mark.xfail(strict=True, reason=(
    'known limitation: a chart at or above the reading bar can still be '
    'inaccurate; on the identity leg at its stated count and chart the field '
    'is 1.9e-2 off and no chart warning is given'))
def test_known_defect_no_chart_warning_is_not_a_guarantee():
    out, ref, _, _ = _identity_leg_stated()
    assert _relg(out, ref) < 3e-3


def _gpu_available():
    try:
        import cupy as cp
        _ = cp.asnumpy(cp.arange(4.0) @ cp.arange(4.0))
        return True
    except Exception:
        return False


_gpu_skip = pytest.mark.skipif(not _gpu_available(),
                               reason='CuPy+GPU (cublas) unavailable')


@_gpu_skip
def test_on_the_device_a_saddle_found_on_few_pixels_is_refused():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(GuardRefusal, match='saddle point'):
            la.apply_real_lens_maslov(
                _gauss(), prescription=_lens(), wavelength=LAM, dx=DX,
                output_plane_distance=47e-3,
                integration_method='stationary_phase', on_power_gain='ignore',
                use_gpu=True)


@_gpu_skip
def test_on_the_device_auto_raises_the_quadrature_as_on_the_host(
        monkeypatch):
    """The candidate and its reading are evaluated on the host on both
    paths; the raised quadrature runs on the device and matches the host."""
    import cupy as cp
    monkeypatch.setattr(LM, '_N_V2_AUTO_MAX', 8)
    cpu, rc, _ = _call(_gauss(), output_plane_distance=20e-3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gpu = cp.asnumpy(la.apply_real_lens_maslov(
            _gauss(), prescription=_lens(), wavelength=LAM, dx=DX,
            output_plane_distance=20e-3, use_gpu=True))
    rg = (la.last_numerics_fingerprint() or {}).get('resolved', {})
    assert rg['maslov_auto_choice'] == 'quadrature'
    assert rg['maslov_n_v2'] == rc['maslov_n_v2']
    assert _relg(gpu, cpu) < 1e-5


def test_the_predicted_window_fraction_reads_the_power_left_in_the_window():
    """47 mm past the lens the beam outgrows the 0.51 mm window: the share
    predicted from the input's moments carried through the paraxial matrix
    reads 0.928 / 0.872 (centred / 2 mrad tilt) where the call keeps 0.925
    / 0.861 of the power."""
    for tilt in (0.0, 2e-3):
        E = _gauss(tilt=tilt)
        out, res, _ = _call(E, output_plane_distance=47e-3)
        P = float(np.sum(np.abs(out) ** 2) / np.sum(np.abs(E) ** 2))
        assert 0.75 < P < 0.97
        assert abs(res['maslov_predicted_window_fraction'] - P) < 0.025
        assert res['maslov_predicted_band_fraction'] > 0.999


@pytest.mark.xfail(strict=True, reason=(
    'known defect: a beam that leaves the output window near focus (2 mrad '
    'tilt, 47 mm, 14 % of the power outside the window) is 2.6e-2 off the '
    'windowed reference; no reading separates such calls'))
def test_known_defect_a_beam_leaving_the_window_near_focus():
    E = _gauss(tilt=2e-3)
    z = 47e-3
    out, _, _ = _call(E, output_plane_distance=z)
    ref = _reference(E, z, 2, 8)
    assert _relg(out, ref) < 3e-3


@pytest.mark.xfail(strict=True, reason=(
    'known defect: on a 1 mm beam through a 4 mm R +-100 mm singlet, 3 mm '
    'past it, the Maslov field differs from the traced element by 8.6e-3 '
    '(intensity 9e-4, so in phase) while the traced and split-step elements '
    'agree to 1.1e-3; the fit order (4-8) and ray count do not change it'))
def test_known_defect_a_wide_beam_differs_in_phase_from_the_traced_element():
    n, dx = 256, 24e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / 1e-3 ** 2).astype(complex)
    p = la.make_singlet(R1=0.1, R2=-0.1, d=4e-3, glass='N-BK7', aperture=6e-3)
    z = 3e-3
    S = np.fft.fftshift(np.fft.fft2(E))
    F = np.zeros((2 * n, 2 * n), complex)
    F[n // 2:n // 2 + n, n // 2:n // 2 + n] = S
    Ef = np.fft.ifft2(np.fft.ifftshift(F)) * 4
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        A = np.asarray(la.apply_real_lens_traced(Ef, prescription=p,
                                                 wavelength=LAM, dx=dx / 2))
        P = np.zeros((4 * n, 4 * n), complex)
        P[n:3 * n, n:3 * n] = A
        A = np.asarray(la.angular_spectrum_propagate(P, z, LAM, dx / 2))
        A = A[n:3 * n, n:3 * n]
        Sa = np.fft.fftshift(np.fft.fft2(A))
        traced = np.fft.ifft2(np.fft.ifftshift(
            Sa[n // 2:n // 2 + n, n // 2:n // 2 + n])) / 4
        out = np.asarray(la.apply_real_lens_maslov(
            E, prescription=p, wavelength=LAM, dx=dx, output_plane_distance=z,
            integration_method='stationary_phase'))
    assert _relg(out, traced) < 3e-3


def _two_beams():
    """A w 61 um Gaussian plus a w 16 um one 40 um off axis: the narrow
    beam's own angular spread is wider than four Fresnel widths 10 mm past
    the lens, so its chart stays sized from the field."""
    X, Y = _grid()
    E1 = np.exp(-(X ** 2 + Y ** 2) / (61.44e-6) ** 2).astype(complex)
    E2 = np.exp(-((X - 40e-6) ** 2 + Y ** 2) / (16e-6) ** 2).astype(complex)
    return E1, E2, 0.6 - 0.5j


@functools.lru_cache(maxsize=None)
def _nonlinearity(z, sub=1):
    """The departure from linearity at a stated output sampling (``sub``;
    the automatic one may choose differently for each field)."""
    E1, E2, a = _two_beams()
    kw = dict(output_plane_distance=z, on_power_gain='ignore',
              output_subsample=sub)
    s = _call(E1 + a * E2, **kw)[0]
    return float(np.linalg.norm(_call(E1, **kw)[0] + a * _call(E2, **kw)[0]
                                - s) / np.linalg.norm(s))


def test_the_kernel_sized_chart_is_linear_in_the_field():
    """At the exit plane every chart here is the kernel's (four widths), so
    the element is linear to rounding (measured 5.7e-16; the published code,
    with charts sized from each field, was 0.23 off linear on a similar
    pair)."""
    assert _nonlinearity(0.0) < 1e-12


def test_a_field_sized_chart_leaves_a_small_measured_nonlinearity():
    """10 mm past the lens the narrow beam's chart reads 4.9 widths: the
    element departs from linearity by 2.0e-5 (measured; 3.5e-5 at 20 mm,
    6.7 widths), far inside the accuracy target; pinned below twice that."""
    assert _nonlinearity(10e-3) < 4e-5


@pytest.mark.xfail(strict=True, reason=(
    'known limitation: where a component of the field has an angular spread '
    'wider than four Fresnel widths its chart is sized from the field, so the '
    'element is not exactly linear (2.0e-5 measured on this pair at 10 mm)'))
def test_known_defect_the_field_sized_chart_is_not_exactly_linear():
    assert _nonlinearity(10e-3) < 1e-12


def _auto_nonlinearity():
    E1, E2, a = _two_beams()
    ks, outs = [], []
    for E in (E1 + a * E2, E1, E2):
        out, res, _ = _call(E, on_power_gain='ignore')
        ks.append(res['maslov_output_subsample'])
        outs.append(out)
    s, o1, o2 = outs
    return ks, float(np.linalg.norm(o1 + a * o2 - s) / np.linalg.norm(s))


def test_the_automatic_output_sampling_departs_from_linearity_where_it_differs():
    """At the exit plane the automatic sampling does not choose the same
    value for the pair and its two beams; the sum then departs from
    linearity by 6.5e-5 (measured), far inside the
    accuracy target; pinned inside a band about the measured value."""
    ks, nl = _auto_nonlinearity()
    assert len(set(ks)) > 1
    assert 3.2e-5 < nl < 1.3e-4                                    # 6.5e-5
