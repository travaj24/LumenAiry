"""The Maslov element's automatic output sampling and its long-work notice;
the measured limit of a beam that fills most of its entrance stop.

``output_subsample='auto'`` (the default for the uniform quadrature)
chooses, from the inputs and before any ray is traced, the largest of 3 and
2 whose predicted change of the upsample is at most 2.5e-4, else 1.  The
predicted change combines the in-band interpolation error of the coarse
samples with the input's spectral power above the coarse band.  Fixture:
f = 49.6 mm N-BK7 singlet (R +-50 mm, 2 mm), 64 x 8 um, 1 um, w 61 um
Gaussian at the exit plane.  Measured: a flat input reads an upsample loss
of 1.6e-5 and a change of 8.9e-5 at 3; a diverging input of wavefront
radius 5 mm reads a loss of 1.2e-2 at 3 and 6.5e-4 at 2, where the upsample
check after the transport reads 1.1e-2 and 6.4e-4 and refuses both.
"""
from __future__ import annotations

import functools
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.elements import lenses_maslov as LM

LAM = 1e-6
N, DX = 64, 8e-6


def _gauss(R=None, n=N, dx=DX, w=61.44e-6, lam=LAM):
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(complex)
    if R is not None:
        E = E * np.exp(-1j * (2 * np.pi / lam) * (X ** 2 + Y ** 2) / (2 * R))
    return E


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


def test_a_flat_input_is_evaluated_on_every_third_pixel():
    out, res, _ = _call(_gauss())
    assert res['maslov_output_subsample'] == 3
    assert res['maslov_output_subsample_rule'] == 'auto'
    pred = res['maslov_predicted_upsample']['3']
    assert 0.8e-5 < pred['deficit'] < 3.2e-5                       # 1.6e-5
    assert pred['change'] < 1.25e-4                     # 8.9e-5; bar 2.5e-4
    assert pred['out_of_band'] < 1e-9                              # 3.4e-11
    explicit, _, _ = _call(_gauss(), output_subsample=3)
    assert np.array_equal(out, explicit)


def test_a_change_over_the_bar_at_3_keeps_every_second_pixel():
    """5 mm past the lens, wavefront radius 2 cm: the predicted change reads
    5.8e-4 at 3 and 2.4e-5 at 2 (bar 2.5e-4), so 2 is chosen; the field
    there is within 2.7e-5 of the full-grid field."""
    kw = dict(output_plane_distance=5e-3)
    out, res, _ = _call(_gauss(R=-0.02), **kw)
    pred = res['maslov_predicted_upsample']
    assert res['maslov_output_subsample'] == 2
    assert 3e-4 < pred['3']['change'] < 1.2e-3                     # 5.8e-4
    assert pred['2']['change'] < 1.25e-4                           # 2.4e-5
    full, _, _ = _call(_gauss(R=-0.02), output_subsample=1, **kw)
    assert _relg(out, full) < 1.1e-4                               # 2.7e-5


def _choice_only(E, p, lam, dx, monkeypatch, **kw):
    """The automatic choice and its readings, from the record of a call
    stopped by its long-work notice (made an error) before the transport."""
    monkeypatch.setattr(LM, '_LONG_WORK_EVALUATIONS', 1e3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        warnings.filterwarnings('error', message='.*integrand evaluations',
                                category=RuntimeWarning)
        with pytest.raises(RuntimeWarning) as exc:
            la.apply_real_lens_maslov(E, prescription=p, wavelength=lam,
                                      dx=dx, **kw)
    return exc.value.numerics_fingerprint['resolved']


def test_content_above_the_coarse_band_keeps_the_full_grid(monkeypatch):
    """An N-SF11 biconvex singlet (R +-25 mm, 4 mm, 0.5 mm stop; f about
    16 mm), w 100 um Gaussian, 64 x 8 um, exit plane.  The coarse samples
    alone read an in-band change of 1.9e-4 at 3 -- under the bar -- but
    4.6e-7 of the input's spectral power lies above the coarse band, which
    the coarse samples alias: the predicted change is 9.8e-4 at 3 and
    6.5e-4 at 2, and the full grid is kept.  Measured against the full-grid
    field: every third pixel changes it by 8.7e-4, every second by
    6.4e-4."""
    p = la.make_singlet(R1=0.025, R2=-0.025, d=4e-3, glass='N-SF11',
                        aperture=0.5e-3)
    res = _choice_only(_gauss(w=100e-6), p, LAM, DX, monkeypatch)
    pred = res['maslov_predicted_upsample']
    assert res['maslov_output_subsample'] == 1
    assert 0.9e-4 < pred['3']['rel_l2'] < 3.7e-4                   # 1.9e-4
    assert 2.3e-7 < pred['3']['out_of_band'] < 9.2e-7              # 4.6e-7
    assert pred['3']['change'] > 5e-4                              # 9.8e-4
    assert pred['2']['change'] > 5e-4                              # 6.5e-4


def test_the_notice_gives_the_predicted_changes_when_every_pixel_is_kept(
        monkeypatch):
    """The same fast singlet: the automatic sampling keeps every pixel, and
    the long-work notice gives the predicted change of the field at 3 and 2
    (9.8e-4 and 6.5e-4) so that a caller can state one."""
    import re
    p = la.make_singlet(R1=0.025, R2=-0.025, d=4e-3, glass='N-SF11',
                        aperture=0.5e-3)
    monkeypatch.setattr(LM, '_LONG_WORK_EVALUATIONS', 1e3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        warnings.filterwarnings('error', message='.*integrand evaluations',
                                category=RuntimeWarning)
        with pytest.raises(RuntimeWarning) as exc:
            la.apply_real_lens_maslov(_gauss(w=100e-6), prescription=p,
                                      wavelength=LAM, dx=DX)
    msg = str(exc.value)
    assert "output_subsample='auto' kept every pixel" in msg
    got = dict((int(a), float(b)) for a, b in re.findall(
        r'output_subsample=(\d) is predicted to change the field by ([0-9.e-]+)',
        msg))
    assert set(got) == {3, 2}
    assert 4.9e-4 < got[3] < 2e-3                                  # 9.8e-4
    assert 3.2e-4 < got[2] < 1.3e-3                                # 6.5e-4
    assert 'a stated output_subsample accepts that change' in msg


def test_a_stated_sampling_through_the_config_field_equals_the_keyword():
    """The exactly linear mode: a stated integer, through the keyword or the
    configuration field, gives the same field bit for bit."""
    for k in (1, 2):
        kw_out, _, _ = _call(_gauss(R=-0.02), output_subsample=k)
        cfg_out, res, _ = _call(
            _gauss(R=-0.02),
            numerics=la.LensNumerics(maslov_output_subsample=k))
        assert res['maslov_output_subsample'] == k
        assert np.array_equal(kw_out, cfg_out)


def test_the_prediction_reads_the_input_the_entrance_stop_passes(
        monkeypatch):
    """The clipped-beam case below with 1e-5 of the power outside the stop:
    the stop's edge puts 5.6e-7 of the masked input's spectral power above
    the coarse band of 3 (the unmasked Gaussian has 2.4e-11 there and would
    allow 3, predicted change 7.2e-6), so the full grid is kept."""
    E, p = _clip_case(1e-5)
    res = _choice_only(E, p, _CLIP_LAM, _CLIP_DX, monkeypatch)
    pred = res['maslov_predicted_upsample']
    assert res['maslov_output_subsample'] == 1
    assert 2.8e-7 < pred['3']['out_of_band'] < 1.1e-6              # 5.6e-7
    assert pred['3']['change'] > 5e-4                              # 1.1e-3


def test_an_input_predicted_over_the_bar_keeps_the_full_grid():
    out, res, warned = _call(_gauss(R=-5e-3), on_power_gain='ignore')
    assert res['maslov_output_subsample'] == 1
    pred = res['maslov_predicted_upsample']
    assert pred['3']['deficit'] > 6e-3                             # 1.2e-2
    assert pred['2']['deficit'] > 5e-4                             # 6.5e-4
    explicit, _, _ = _call(_gauss(R=-5e-3), on_power_gain='ignore',
                           output_subsample=1)
    assert np.array_equal(out, explicit)
    assert not [m for m in warned if 'refused it after' in m]


def test_an_explicit_value_the_check_refuses_still_raises():
    with pytest.raises(ValueError, match='output upsample'):
        _call(_gauss(R=-5e-3), on_power_gain='ignore', output_subsample=3)


def test_a_refused_automatic_choice_is_recomputed_on_the_full_grid(
        monkeypatch):
    """The prediction is replaced by one that allows 3 where the check
    refuses 3 after the transport: the call returns the full-grid field,
    warns with the cost and records the refused value."""
    monkeypatch.setattr(LM, '_choose_output_subsample',
                        lambda *a, **k: (3, {3: 0.0}))
    out, res, warned = _call(_gauss(R=-5e-3), on_power_gain='ignore')
    hits = [m for m in warned if 'refused it after the transport' in m]
    assert len(hits) == 1 and 'about 9 times' in hits[0]
    assert res['maslov_output_subsample'] == 1
    assert res['maslov_output_subsample_refused'] == 3
    explicit, _, _ = _call(_gauss(R=-5e-3), on_power_gain='ignore',
                           output_subsample=1)
    assert np.array_equal(out, explicit)


def test_a_field_bright_at_its_grid_edge_keeps_the_full_grid(monkeypatch):
    """A w 2 mm Gaussian on an 80 x 5 um grid (0.99 of its peak at the grid
    edge) through an air/air flat: the coarse lattice's outer nodes read the
    input outside the sampled field, where it reads zero, and the coarse
    samples drop there -- predicted change 1.0e-2 at 3, 7.8e-3 at 2 -- so
    the full grid is kept.  Read as periodic, the coarse samples would show
    1.1e-5 at 3 and 3 would be chosen, where the element's input read
    refuses the call."""
    n, dx = 80, 5e-6
    x = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / 2.0e-3 ** 2).astype(complex)
    rx = {'surfaces': [{'radius': np.inf, 'conic': 0.0,
                        'glass_before': 'air', 'glass_after': 'air'}],
          'thicknesses': [], 'aperture_diameter': 8e-3, 'name': 'identity'}
    res = _choice_only(E, rx, 0.633e-6, dx, monkeypatch)
    pred = res['maslov_predicted_upsample']
    assert res['maslov_output_subsample'] == 1
    assert 5e-3 < pred['3']['change'] < 2e-2                       # 1.0e-2
    assert 3.9e-3 < pred['2']['change'] < 1.6e-2                   # 7.8e-3


def test_outputs_of_separate_automatic_calls_do_not_combine_coherently():
    """E1 flat, E3 the diverging input above, E2 = -E1 + 1e-3 E3: the parts
    are given 3, their sum (1e-3 E3) the full grid.  The sum of the outputs
    departs from the output of the sum by 8.3e-2 (each part's interpolation
    error scales with the part, and the parts cancel); at a stated sampling
    the element is linear to rounding."""
    E1, E3 = _gauss(), _gauss(R=-5e-3)
    E2 = -E1 + 1e-3 * E3
    kw = dict(on_power_gain='ignore')
    o1, r1, _ = _call(E1, **kw)
    o2, r2, _ = _call(E2, **kw)
    o12, r12, _ = _call(E1 + E2, **kw)
    assert (r1['maslov_output_subsample'], r2['maslov_output_subsample'],
            r12['maslov_output_subsample']) == (3, 3, 1)
    dep = np.linalg.norm(o1 + o2 - o12) / np.linalg.norm(o12)
    assert 4e-2 < dep < 0.17                                       # 8.3e-2
    s1, _, _ = _call(E1, output_subsample=1, **kw)
    s2, _, _ = _call(E2, output_subsample=1, **kw)
    s12, _, _ = _call(E1 + E2, output_subsample=1, **kw)
    assert np.linalg.norm(s1 + s2 - s12) / np.linalg.norm(s12) < 1e-9


def test_a_configured_call_records_its_output_sampling():
    """A call routed through a configuration object records what it
    resolved on its own record, as the keyword call does."""
    plain, rp, _ = _call(_gauss())
    for kw in (dict(numerics=la.LensNumerics()),
               dict(geometry=la.LensGeometry(dy=DX))):
        out, res, _ = _call(_gauss(), **kw)
        assert res['maslov_output_subsample'] == 3
        assert res['maslov_predicted_upsample'] == rp[
            'maslov_predicted_upsample']
        assert np.array_equal(out, plain)


def test_the_gbd_output_sampling_field_names_the_maslov_field():
    with pytest.raises(ValueError, match='numerics.maslov_output_subsample'):
        _call(_gauss(), numerics=la.LensNumerics(output_subsample=3))


def test_the_long_work_notice_is_given_at_an_automatic_count(monkeypatch):
    """With the budget lowered under this call's work (23^2 output pixels at
    output_subsample=3 times its automatic count squared), the notice comes
    before the quadrature: made an error, it stops the call early."""
    monkeypatch.setattr(LM, '_LONG_WORK_EVALUATIONS', 1e3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        warnings.filterwarnings('error', message='.*integrand evaluations',
                                category=RuntimeWarning)
        with pytest.raises(RuntimeWarning, match=(
                r'the quadrature will take about .* integrand evaluations '
                r'\(23\^2 output pixels at output_subsample=3 times')):
            la.apply_real_lens_maslov(_gauss(), prescription=_lens(),
                                      wavelength=LAM, dx=DX)


def test_the_notice_names_the_automatic_sampling_for_a_stated_full_grid(
        monkeypatch):
    monkeypatch.setattr(LM, '_LONG_WORK_EVALUATIONS', 1e3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        warnings.filterwarnings('error', message='.*integrand evaluations',
                                category=RuntimeWarning)
        with pytest.raises(RuntimeWarning,
                           match=r"output_subsample='auto' would use 3 here"):
            la.apply_real_lens_maslov(_gauss(), prescription=_lens(),
                                      wavelength=LAM, dx=DX,
                                      output_subsample=1)


# ---------------------------------------------------------------------------
# A beam that fills most of its entrance stop
# ---------------------------------------------------------------------------
_CLIP_LAM, _CLIP_N, _CLIP_DX = 1.31e-6, 128, 20e-6


def _clip_case(frac):
    """R1 51.5 mm plano-convex N-BK7, 4 mm, 2 mm stop; a Gaussian whose tail
    outside the 1 mm stop radius carries ``frac`` of its power."""
    w = 1e-3 * np.sqrt(2.0 / np.log(1.0 / frac))
    p = la.make_singlet(R1=51.5e-3, R2=float('inf'), d=4e-3, glass='N-BK7',
                        aperture=2e-3)
    return _gauss(n=_CLIP_N, dx=_CLIP_DX, w=w, lam=_CLIP_LAM), p


def _up(E, q):
    n = E.shape[0]
    S = np.fft.fftshift(np.fft.fft2(E))
    P = np.zeros((n * q, n * q), complex)
    o = (n * q - n) // 2
    P[o:o + n, o:o + n] = S
    return np.fft.ifft2(np.fft.ifftshift(P)) * (q * q)


def _down(F, q, n):
    S = np.fft.fftshift(np.fft.fft2(F))
    o = (S.shape[0] - n) // 2
    return np.fft.ifft2(np.fft.ifftshift(S[o:o + n, o:o + n])) / (q * q)


def _split_step(E, p, q):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        A = np.asarray(la.apply_real_lens(_up(E, q), prescription=p,
                                          wavelength=_CLIP_LAM,
                                          dx=_CLIP_DX / q))
    return _down(A, q, E.shape[0])


def _relg(a, b):
    c = np.vdot(a, b)
    ph = c / abs(c) if abs(c) > 0 else 1.0
    return float(np.linalg.norm(a * ph - b) / np.linalg.norm(b))


@functools.lru_cache(maxsize=None)
def _clipped(frac):
    E, p = _clip_case(frac)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = np.asarray(la.apply_real_lens_maslov(
            E, prescription=p, wavelength=_CLIP_LAM, dx=_CLIP_DX,
            output_subsample=1))
    fp = la.last_numerics_fingerprint() or {}
    removed = [g['value'] for g in fp.get('guards', [])
               if g.get('guard') == 'maslov:entrance_aperture'][-1]
    r8, r16 = _split_step(E, p, 8), _split_step(E, p, 16)
    conv = float(np.linalg.norm(r16 - r8) / np.linalg.norm(r8))
    return removed, _relg(out, r16), conv


def test_a_beam_filling_its_stop_reads_its_measured_disagreement():
    """Measured on this case, on the full output grid: removed power 1e-6 /
    1e-5 / 4e-5 / 1e-4 / 1e-3 / 3e-3 -> 1.25e-3 / 1.35e-3 / 1.6e-3 / 2.0e-3 /
    4.5e-3 / 7.0e-3 off the split-step element (1.25e-3 with nothing
    removed); at 3e-3 removed the disagreement is 0.13 times the root of
    the removed power.  The reference's own pitch step (16 against 8 times
    finer) is 2.9e-4, a twentieth of the asserted value."""
    removed, err, conv = _clipped(3e-3)
    assert conv < 1e-3
    assert 1.5e-3 < removed < 6e-3                                 # 3.0e-3
    assert 0.064 < err / np.sqrt(removed) < 0.26                   # 0.128


@pytest.mark.xfail(strict=True, reason=(
    'known limitation: a beam that fills most of its stop differs from the '
    'split-step element by more than the target (7.0e-3 on this case, 3e-3 '
    'of its power removed); the 1 % stop warning does not fire there'))
def test_known_defect_a_beam_filling_its_stop_is_outside_the_target():
    _, err, _ = _clipped(3e-3)
    assert err < 3e-3
