"""The OPD pupil mask must not admit FFT rounding noise.

What was wrong
--------------
``wave_opd_2d`` built its pupil mask as ``|E| > 0``.  Every propagated field
carries FFT rounding noise (about 1e-16 .. 1e-13 of the peak in complex128,
1e-7 in complex64) where it should be dark, so every such sample joined the
masked unwrap with a uniformly random phase.  The residues it carries slip
whole waves into the BRIGHT pupil.  Measured on an annular pupil
(N = 256, dx = 4 um, outer radius 0.45 N dx, inner 0.3 of it, 0.3 waves of
defocus plus 0.15 waves of spherical) after one angular-spectrum round trip
(+1 mm, -1 mm): 1.55 waves rms, 6.00 waves max error inside the annulus, a
map RMS of 1.75 waves against 0.19 analytic, and only a residue warning.
``wave_opd_1d`` had the same rule: a cut through the round-tripped annulus
came back with a 0.5-wave shape error.

The fix is a relative amplitude floor (``amplitude_floor``, default
``OPD_AMPLITUDE_FLOOR`` = 1e-6 of the peak amplitude, i.e. intensity 1e-12),
recorded in ``return_diagnostics``.  ``amplitude_floor=0`` restores the old
rule exactly.

The oracles are analytic wavefronts, so "correct" is absolute.  The
dim-but-real tests (apodised pupils down to an edge amplitude of 1e-5) pin
that the default does not remove signal a wavefront merit should see.
"""
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.analysis.opd import (
    OPD_AMPLITUDE_FLOOR, wave_opd_1d, wave_opd_2d)

LAM = 1e-6
K0 = 2 * np.pi / LAM
N, DX = 256, 4e-6
_x = (np.arange(N) - N / 2) * DX
X, Y = np.meshgrid(_x, _x)
A = 0.45 * N * DX                    # pupil radius
R2 = (X ** 2 + Y ** 2) / A ** 2
PUPIL = R2 <= 1.0
# 0.3 waves of defocus + 0.15 waves of primary spherical, in metres.
W = LAM * (0.3 * (2 * R2 - 1) + 0.15 * (6 * R2 ** 2 - 6 * R2 + 1))
ANNULUS = PUPIL & (R2 >= 0.3 ** 2)
# Where the annulus is bright after the round trip (edges excluded).
ANN_CORE = (R2 <= 0.95) & (R2 >= 0.35 ** 2)

# Bar for "the map is the analytic wavefront" in complex128.  The unwrap
# integrates exact wrapped differences along paths of at most ~N samples:
# ~N * eps * |k0 W| = 256 * 2.2e-16 * 2 pi * 0.5 = 1.8e-13 rad, 3e-14 waves.
# Measured max 9.9e-16 waves (annulus) after the fix.  The defect is an
# integer slip (>= 1 wave; measured 6 waves before).  The bar sits at three
# times the bound, so a regression of a few hundred eps per sample is seen.
WAVE_TOL = 1e-13
# Bar where samples near the FLOOR are in the map (a Gaussian tail, a pupil
# apodised to 1e-5): a sample's phase error is ~ noise / |E|, complex128
# FFT noise ~1e-15 .. 1e-13 of the peak against |E| >= 1e-6 of it ->
# <= 1e-7 rad = 1.6e-8 waves; measured 1.7e-11 (Gaussian tail) and 3.5e-12
# (apodised to 1e-5, round trip).  1e-9 waves is 60x the measurement.
WAVE_TOL_DIM = 1e-9
# complex64: each phase carries ~eps32 = 6e-8 rad at the peak, ~N times
# along a path -> ~2e-6 waves bound; measured 9.9e-8 waves.  1e-5 waves is
# above the bound and five decades below the defect.
WAVE_TOL_C64 = 1e-5


def _round_trip(E0, dtype=np.complex128):
    E = np.asarray(E0, dtype=dtype)
    E = np.asarray(la.angular_spectrum_propagate(E, 1e-3, LAM, DX))
    return np.asarray(la.angular_spectrum_propagate(E, -1e-3, LAM, DX))


def _err_waves(opd, core):
    m = np.isfinite(opd) & core
    d = opd[m] - W[m]
    d = d - np.median(d)
    return float(np.sqrt(np.mean(d ** 2))) / LAM, float(np.abs(d).max()) / LAM


def test_default_floor_value_is_recorded():
    assert OPD_AMPLITUDE_FLOOR == 1e-6
    E = PUPIL * np.exp(1j * K0 * W)
    out = wave_opd_2d(E, DX, LAM, aperture=2 * A, return_diagnostics=True)
    assert len(out) == 4
    diag = out[3]
    assert diag['amplitude_floor'] == OPD_AMPLITUDE_FLOOR
    assert diag['peak_amplitude'] == pytest.approx(1.0)
    assert diag['amplitude_threshold'] == pytest.approx(1e-6)
    assert diag['n_valid'] == int(PUPIL.sum())
    assert diag['n_below_floor'] == 0
    assert diag['unwrap'] == 'itoh'
    # Without the flag the historical 3-tuple is unchanged.
    assert len(wave_opd_2d(E, DX, LAM, aperture=2 * A)) == 3


def test_annulus_after_fft_round_trip_is_exact():
    """The reported case.  Before the fix: 1.55 waves rms, 6.00 max inside
    the bright annulus, residue warning."""
    E = _round_trip(ANNULUS * np.exp(1j * K0 * W))
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        _, _, opd = wave_opd_2d(E, DX, LAM, aperture=2 * A)
    rms, mx = _err_waves(opd, ANN_CORE)
    assert mx < WAVE_TOL, f'annulus core error rms {rms:.3g} max {mx:.3g} waves'
    # Every map sample, not only the core, is the analytic wavefront.
    rms_all, mx_all = _err_waves(opd, np.ones_like(PUPIL))
    assert mx_all < WAVE_TOL, f'map error max {mx_all:.3g} waves'
    # The noise in the obscuration and outside the pupil is out of the map.
    assert not np.isfinite(opd[R2 < 0.25 ** 2]).any()
    assert not [m for m in wl if 'residues' in str(m.message)]
    *_, diag = wave_opd_2d(E, DX, LAM, aperture=2 * A,
                           return_diagnostics=True)
    assert diag['residue_waves'] < 0.01
    assert diag['n_below_floor'] > 0


def test_annulus_round_trip_complex64():
    """complex64 noise is ~1e-7 of the peak: the floor must sit above it.
    Before the fix: 1.2 waves rms, 6.0 max in the annulus."""
    E = _round_trip(ANNULUS * np.exp(1j * K0 * W), np.complex64)
    assert E.dtype == np.complex64
    _, _, opd = wave_opd_2d(E, DX, LAM, aperture=2 * A)
    rms, mx = _err_waves(opd, ANN_CORE)
    assert mx < WAVE_TOL_C64, f'complex64 annulus rms {rms:.3g} max {mx:.3g} waves'


def test_gaussian_tail_after_round_trip():
    """A Gaussian (w = 0.15 of the pupil radius) whose tail inside the
    aperture falls into the noise.  Before the fix the returned map was
    0.24 waves rms / 4.2 waves max wrong and its RMS read 0.298 waves
    against 0.186 analytic; after it, every returned sample is the
    analytic wavefront (measured max 1.7e-11 waves)."""
    E0 = np.exp(-(X ** 2 + Y ** 2) / (0.15 * A) ** 2) * np.exp(1j * K0 * W)
    E = _round_trip(E0)
    _, _, opd = wave_opd_2d(E, DX, LAM, aperture=2 * A)
    rms, mx = _err_waves(opd, np.ones_like(PUPIL))
    assert mx < WAVE_TOL_DIM, f'Gaussian map error rms {rms:.3g} max {mx:.3g} waves'
    v = np.isfinite(opd)
    # The map RMS (what a Zernike / RMS merit reads) equals the analytic
    # RMS over the same samples.
    assert np.std(opd[v]) / LAM == pytest.approx(np.std(W[v]) / LAM,
                                                 abs=WAVE_TOL_DIM)


@pytest.mark.parametrize('edge', [1e-2, 1e-4, 1e-5])
@pytest.mark.parametrize('round_trip', [False, True])
def test_dim_but_real_apodised_pupil_is_kept_whole(edge, round_trip):
    """A hard pupil apodised (Gaussian profile) down to ``edge`` of its
    peak amplitude at the rim: the default floor must keep EVERY pupil
    sample and return the analytic wavefront there (measured max error
    3.5e-12 waves at edge 1e-5 after a round trip).  This holds with the
    historical mask too: it pins that the floor removed nothing real."""
    s2 = -np.log(edge)
    E = PUPIL * np.exp(-s2 * R2) * np.exp(1j * K0 * W)
    if round_trip:
        E = _round_trip(E)
    _, _, opd = wave_opd_2d(E, DX, LAM, aperture=2 * A)
    assert np.isfinite(opd[PUPIL]).all()
    assert not np.isfinite(opd[~PUPIL]).any()
    _, mx = _err_waves(opd, PUPIL)
    assert mx < (WAVE_TOL_DIM if round_trip else WAVE_TOL)


@pytest.mark.parametrize('edge, kept', [(1.05e-6, True), (0.95e-6, False)])
def test_the_default_floor_sits_at_1e_6_of_the_peak(edge, kept):
    """Pinned from both sides: a pupil apodised to 1.05e-6 of its peak at
    the rim is kept whole, one apodised to 0.95e-6 loses its outermost
    ring (and only that: everything above 1e-6 of the peak stays)."""
    E = PUPIL * np.exp(np.log(edge) * R2) * np.exp(1j * K0 * W)
    _, _, opd = wave_opd_2d(E, DX, LAM, aperture=2 * A)
    m = np.isfinite(opd)
    assert m[PUPIL].all() == kept
    np.testing.assert_array_equal(m, PUPIL & (np.abs(E) > 1e-6))


def test_floor_zero_is_the_historical_mask():
    """``amplitude_floor=0`` keeps every in-aperture sample with |E| > 0
    (the old rule), noise included."""
    E = _round_trip(ANNULUS * np.exp(1j * K0 * W))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        _, _, opd = wave_opd_2d(E, DX, LAM, aperture=2 * A,
                                amplitude_floor=0.0)
    old_mask = (np.abs(E) > 0) & (X ** 2 + Y ** 2 <= A ** 2)
    np.testing.assert_array_equal(np.isfinite(opd), old_mask)


def test_floor_is_relative_to_the_peak_inside_the_aperture():
    """A bright feature outside the aperture must not raise the floor
    over the pupil it is not part of."""
    E = PUPIL * 1e-4 * np.exp(1j * K0 * W)
    E = E + (R2 > 1.3) * 1e3                  # bright, outside the aperture
    _, _, opd, diag = wave_opd_2d(E, DX, LAM, aperture=2 * A,
                                  return_diagnostics=True)
    assert diag['peak_amplitude'] == pytest.approx(1e-4)
    assert diag['n_valid'] == int(PUPIL.sum())


@pytest.mark.parametrize('bad', [-1e-9, 1.0, 2.0, np.nan, np.inf])
def test_bad_floor_values_raise(bad):
    E = PUPIL * np.exp(1j * K0 * W)
    with pytest.raises(ValueError, match='amplitude_floor'):
        wave_opd_2d(E, DX, LAM, aperture=2 * A, amplitude_floor=bad)
    with pytest.raises(ValueError, match='amplitude_floor'):
        wave_opd_1d(E, DX, LAM, aperture=2 * A, amplitude_floor=bad)


def test_non_numeric_floor_raises_type_error():
    E = PUPIL * np.exp(1j * K0 * W)
    with pytest.raises(TypeError, match='amplitude_floor'):
        wave_opd_2d(E, DX, LAM, amplitude_floor='auto')


def _cut_err_waves(coord, opd, inner):
    row = W[N // 2, :]
    ref = row[np.searchsorted(_x, coord)]
    m = (np.abs(coord) <= 0.95 * A) & (np.abs(coord) >= inner * A)
    d = (opd - ref)[m]
    return float(np.median(d)) / LAM, float(np.abs(d - np.median(d)).max()) / LAM


@pytest.mark.parametrize('aperture', [None, 2 * A])
def test_1d_cut_through_round_tripped_annulus(aperture):
    """``wave_opd_1d`` through the annulus after the round trip.  Before the
    fix: shape error 0.50 waves (one side of the obscuration a whole wave
    off the other), and without an aperture the cut ran to the grid edge
    (256 samples instead of the pupil's 231)."""
    E0 = ANNULUS * np.exp(1j * K0 * W)
    c0, _ = wave_opd_1d(E0, DX, LAM, aperture=aperture)
    c, opd = wave_opd_1d(_round_trip(E0), DX, LAM, aperture=aperture)
    assert c.size == c0.size
    _, shape_err = _cut_err_waves(c, opd, 0.35)
    assert shape_err < WAVE_TOL, f'1-D shape error {shape_err:.3g} waves'


def test_1d_cut_through_round_tripped_disc_has_no_piston_slip():
    """Without an aperture the noise at the ends of the cut used to start
    the 1-D unwrap: the profile came back one whole wave off."""
    E0 = PUPIL * np.exp(1j * K0 * W)
    c, opd = wave_opd_1d(_round_trip(E0), DX, LAM)
    piston, shape_err = _cut_err_waves(c, opd, 0.0)
    assert abs(piston) < WAVE_TOL, f'piston {piston:+.3f} waves'
    assert shape_err < WAVE_TOL


# ---------------------------------------------------------------------------
# Isolated peak.  The floor is referred to the peak, so ONE corrupted sample
# far above the field raised the floor over the whole pupil, silently: a
# sample 1e7 above a uniform pupil left 1 of 41,689 pupil samples in the map
# (1e6 above a round-tripped pupil: 24,378, i.e. 42 % of the pupil gone).
# Now a RuntimeWarning names it and the diagnostics carry the outlier ratio
# and the kept fraction.  The floor itself is unchanged.
# ---------------------------------------------------------------------------
_ISO = 'ISOLATED peak'


def _opd_warns(E, **kw):
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        out = wave_opd_2d(E, DX, LAM, aperture=2 * A, **kw)
    return out, [str(m.message) for m in wl if _ISO in str(m.message)]


def test_a_single_hot_sample_is_warned_about():
    E = (PUPIL * np.exp(1j * K0 * W)).copy()
    E[128, 128] *= 1e7
    (_, _, opd), msgs = _opd_warns(E)
    assert len(msgs) == 1, msgs
    assert int(np.isfinite(opd).sum()) == 1         # the damage it reports
    (*_, diag), _ = _opd_warns(E, return_diagnostics=True)
    assert diag['outlier_ratio'] == pytest.approx(1e7)
    assert diag['n_valid_robust'] == int(PUPIL.sum())
    assert diag['kept_fraction'] == pytest.approx(1 / PUPIL.sum())
    assert diag['isolated_peak_warned'] is True


def test_a_hot_sample_that_drops_part_of_a_round_tripped_pupil_is_warned():
    E = _round_trip(PUPIL * np.exp(1j * K0 * W))
    E[128, 128] *= 1e6
    (*_, diag), msgs = _opd_warns(E, return_diagnostics=True)
    assert len(msgs) == 1 and diag['kept_fraction'] < 0.9, diag


def test_the_1d_cut_warns_about_the_same_outlier():
    E = (PUPIL * np.exp(1j * K0 * W)).copy()
    E[128, 128] *= 1e7
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        wave_opd_1d(E, DX, LAM, aperture=2 * A)
    assert sum(_ISO in str(m.message) for m in wl) == 1


def _no_alarm_cases():
    g = lambda wf: np.exp(-(X ** 2 + Y ** 2) / (wf * A) ** 2)   # noqa: E731
    spot = lambda wpx: np.exp(-(X ** 2 + Y ** 2) / (wpx * DX) ** 2)  # noqa: E731
    ph = np.exp(1j * K0 * W)
    hot = PUPIL.astype(float).copy()
    hot[120:130, 120:130] *= 1e7
    harmless = (PUPIL * ph).copy()
    harmless[128, 128] *= 1e5          # isolated, but drops nothing
    return {
        'hard pupil, round trip': _round_trip(PUPIL * ph),
        'annulus, round trip, complex64': _round_trip(ANNULUS * ph, np.complex64),
        'under-filled Gaussian, round trip': _round_trip(g(0.15) * ph),
        'apodised pupil to 1e-5': PUPIL * np.exp(np.log(1e-5) * R2) * ph,
        'focused spot, waist 0.5 px': spot(0.5).astype(complex),
        'focused spot, waist 3 px, round trip': _round_trip(spot(3.0)),
        'bright ring on a pupil': PUPIL * (1 + 1e3 * (np.abs(np.sqrt(R2) - 0.5)
                                                     < 0.02)) * ph,
        'hot region of 100 samples': hot * ph,
        'isolated sample that costs nothing': harmless,
    }


@pytest.mark.parametrize('name', list(_no_alarm_cases()))
def test_no_isolated_peak_warning_on_real_fields(name):
    """False-alarm table (measured): none of these warns.  The one measured
    false alarm is an aliased spot of 1/e^2 radius 0.3 pixel, whose peak IS
    a single sample (neighbour ratio 6.7e4)."""
    _out, msgs = _opd_warns(_no_alarm_cases()[name])
    assert msgs == []


# ---------------------------------------------------------------------------
# Non-finite samples.  On the published code one NaN anywhere in a row that
# also held pupil samples raised OverflowError inside the unwrap, with or
# without an aperture and with the NaN inside or outside it; complex(inf, nan)
# did the same.  The optimizer merits do not catch OverflowError.
# ---------------------------------------------------------------------------
_NF = 'non-finite sample'


@pytest.mark.parametrize('where, value, inside', [
    ((128, 3), np.nan, False),                    # same row, outside
    ((128, 140), np.nan, True),
    ((128, 3), complex(np.inf, np.nan), False),
    ((120, 120), np.inf, True)])
@pytest.mark.parametrize('aperture', [True, False])
def test_non_finite_samples_are_left_out_not_fatal(where, value, inside,
                                                   aperture):
    E = (PUPIL * np.exp(1j * K0 * W)).astype(complex)
    E[where] = value
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        *_, opd, diag = wave_opd_2d(E, DX, LAM,
                                    aperture=2 * A if aperture else None,
                                    return_diagnostics=True)
    assert not np.isfinite(opd[where])
    _, mx = _err_waves(opd, PUPIL)
    assert mx < WAVE_TOL
    counted = inside or not aperture
    assert diag['n_nonfinite'] == int(counted)
    assert sum(_NF in str(m.message) for m in wl) == int(counted)


def test_a_1d_cut_through_a_dim_row_is_short_then_refused_by_name():
    """The 1-D floor is the FIELD's, so a cut through the dim part of a beam
    is short at it, and empty further out -- refused with a message that
    names the floor and the keyword (measured: 229 / 135 samples through
    the centre / 3 w off it, none 4 w off)."""
    w = 0.12 * N * DX
    lengths = []
    for off in (0.0, 3.0):
        E = np.exp(-(X ** 2 + (Y - off * w) ** 2) / w ** 2).astype(complex)
        c, _ = wave_opd_1d(E, DX, LAM)
        lengths.append(c.size)
    assert lengths == [229, 135]
    E = np.exp(-(X ** 2 + (Y - 4.0 * w) ** 2) / w ** 2).astype(complex)
    with pytest.raises(ValueError, match='amplitude_floor'):
        wave_opd_1d(E, DX, LAM)
    c, _ = wave_opd_1d(E, DX, LAM, amplitude_floor=0.0)
    assert c.size == N - 1 or c.size == N


# ---------------------------------------------------------------------------
# Non-finite samples in a 1-D cut.  On 20ffc4c4 one NaN made every later
# sample of the profile NaN (also at amplitude_floor=0) and an inf was read as
# phase 0, both without a word.  Now, as in 2-D: left out (returned as NaN,
# never in the unwrap), counted, warned about.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('value', [np.nan, np.inf, complex(np.inf, np.nan)])
@pytest.mark.parametrize('floor', [OPD_AMPLITUDE_FLOOR, 0.0])
def test_1d_non_finite_sample_is_left_out_and_warned(value, floor):
    E = (PUPIL * np.exp(1j * K0 * W)).astype(complex)
    E[N // 2, N // 2 - 40] = value                # inside the pupil, on the cut
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        c, opd = wave_opd_1d(E, DX, LAM, aperture=2 * A, amplitude_floor=floor)
    bad = np.searchsorted(c, _x[N // 2 - 40])
    assert np.isnan(opd[bad]) and np.isfinite(np.delete(opd, bad)).all()
    ref = W[N // 2, :][np.searchsorted(_x, c)]
    d = np.delete(opd - ref, bad)
    assert np.abs(d - np.median(d)).max() / LAM < WAVE_TOL
    assert sum(_NF in str(m.message) for m in wl) == 1


# ---------------------------------------------------------------------------
# Bridging a non-finite gap in a 1-D cut.  4e00a2e7 joined the finite samples
# either side of a gap directly (zero slope across it), so when the phase
# moved by more than pi across the gap the far side came back whole waves off
# (201-sample tilt: 1.0 rad/sample with a 3-sample gap -1 wave; 0.5 / 6 -1;
# 1.5 / 2 -1; 1.5 / 6 -2).  Now the far side takes the branch nearest the
# linear extrapolation by the slopes on both sides; where they disagree by
# more than pi the far side is a separate piece of undetermined piston.
# ---------------------------------------------------------------------------
def _tilt_cut(step, gap, n=201, start=100, curv=0.0):
    j = np.arange(n)
    true = step * j + curv * (j - start) ** 2
    E = np.tile(np.exp(1j * true), (3, 1)).astype(complex)
    E[1, start:start + gap] = np.nan
    return E, true


@pytest.mark.parametrize('step, gap', [(1.0, 3), (0.5, 6), (1.5, 2), (1.5, 6),
                                       (2.5, 4), (0.2, 40)])
def test_1d_gap_is_bridged_by_the_local_slope(step, gap):
    E, true = _tilt_cut(step, gap)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        _c, opd = wave_opd_1d(E, 1e-6, LAM)
    ph = opd * K0
    m = np.isfinite(ph)
    assert m.sum() == true.size - gap
    err = (ph - true)[m]
    err = err - err[0]
    assert np.abs(err).max() / (2 * np.pi) < WAVE_TOL, (step, gap, err.max())
    msgs = [str(w.message) for w in wl if _NF in str(w.message)]
    assert len(msgs) == 1 and 'UNDETERMINED' not in msgs[0]


def test_1d_gap_across_strong_curvature_is_an_undetermined_piece():
    """Curvature 0.005 rad/sample^2 across a 40-sample gap: the two sides'
    slopes differ by 0.41 rad/sample, so their predictions at the far edge
    are 16 rad apart -- the branch is not determined, and the far side is a
    separate piece whose own shape is exact."""
    gap, start = 40, 100
    E, true = _tilt_cut(0.0, gap, start=start, curv=0.005)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        _c, opd = wave_opd_1d(E, 1e-6, LAM)
    ph = opd * K0
    msgs = [str(w.message) for w in wl if _NF in str(w.message)]
    assert len(msgs) == 1 and 'UNDETERMINED' in msgs[0] and '2 pieces' in msgs[0]
    for sl in (slice(0, start), slice(start + gap, None)):
        e = ph[sl] - true[sl]
        assert np.isfinite(e).all()
        assert np.abs(e - e[0]).max() / (2 * np.pi) < WAVE_TOL


def test_1d_finite_cut_is_bitwise_the_plain_unwrap():
    """No non-finite sample: the profile is ``np.unwrap`` of the wrapped
    phase over the cropped cut, bit for bit (zero-amplitude interior samples
    included, as before)."""
    E = (ANNULUS * np.exp(1j * K0 * W)).astype(complex)
    c, opd = wave_opd_1d(E, DX, LAM, aperture=2 * A, amplitude_floor=0.0)
    row = E[N // 2, :]
    nz = np.flatnonzero(np.abs(row) > 0)
    crop = row[nz[0]:nz[-1] + 1]
    np.testing.assert_array_equal(opd, np.unwrap(np.angle(crop)) / K0)
