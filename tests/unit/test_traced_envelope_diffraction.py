"""The beam envelope's diffraction inside a traced group (``envelope_diffraction``).

The 'remap' route carries the de-chirped residual geometrically from a group's
front vertex to its back vertex.  ``envelope_diffraction='fresnel'`` steps it
over the group's reduced distance ``z_eff = B / (A + B / R_in)`` first,
carrying the input's residual phase either on the rays or in the stepped
field, whichever its error estimate says is smaller.  These are known-answer
tests against references that share no code with the library:

* a plane-parallel plate: the exact angular-spectrum slab
  (``tests.support.propagation_invariants.slab_field``);
* thick singlets and a two-element air-spaced group: a split-step wave
  reference written here (exact angular-spectrum steps, per-pixel
  fractional-fill OPL screens, symmetric splitting), whose convergence in
  slice size, zero padding and pixel pitch is itself asserted; for an
  oblique beam a wave-propagation reference with fractional fill of each
  medium's kernel, converged in slice.

Every accuracy assertion is a complex-field relative L2 with one global phase
removed, plus a centre cut; power is never asserted alone.  Bars are at least
a factor 2 above the measured value (stated beside each).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy import _fingerprint as _fpr
from lumenairy.elements import _lens_envelope_step as ENV
from tests.support import propagation_invariants as PI

LAM = 1.0e-6
K0 = 2.0 * np.pi / LAM
GLASS = 'N-BK7'
REMAP = dict(preserve_input_phase='remap', amplitude_model='ray_density',
             remap_sampling='full', fit_radius_beam_factor=2.0,
             ray_subsample=4, inverse_map=False, n_workers=1,
             on_aperture_beam='ignore', min_coarse_samples_per_aperture=0)


def _n():
    return float(la.get_glass_index(GLASS, LAM))


def _grid(N, dx):
    x = PI.grid(N, dx)
    return x[None, :], x[:, None]


def _sphere(X, Y, s):
    r2 = X * X + Y * Y
    return np.sign(s) * r2 / (np.sqrt(r2 + s * s) + abs(s))


def _err(E, O):
    """(field relative L2, global phase free; max centre-cut intensity
    difference over the reference peak)."""
    e = PI.field_err(np.asarray(E), O)[1]
    I, J = np.abs(np.asarray(E)) ** 2, np.abs(O) ** 2
    m = J.shape[0] // 2
    cut = float(max(np.max(np.abs(I[m] - J[m])),
                    np.max(np.abs(I[:, m] - J[:, m]))) / J.max())
    return e, cut


def _traced(E, rx, dx, carrier=None, **kw):
    k = dict(REMAP)
    k.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = la.apply_real_lens_traced(E, prescription=rx, wavelength=LAM,
                                        dx=dx, carrier=carrier, **k)
        fp = _fpr.last_numerics_fingerprint()
    rd = (fp or {}).get('resolved', {}).get('envelope_diffraction')
    return np.asarray(out), rd


# ---------------------------------------------------------------------------
# an independent split-step reference (front vertex plane -> back vertex)
# ---------------------------------------------------------------------------
def _sag(r2, R):
    if not np.isfinite(R):
        return np.zeros_like(r2)
    c = 1.0 / R
    return c * r2 / (1.0 + np.sqrt(np.maximum(1.0 - c * c * r2, 0.0)))


def _asm(E, dx, k, z):
    f = np.fft.fftfreq(E.shape[0], d=dx)
    kz = np.sqrt((k * k - (2 * np.pi) ** 2 * (f[None, :] ** 2 + f[:, None] ** 2))
                 .astype(np.complex128))
    return np.fft.ifft2(np.fft.fft2(E) * np.exp(1j * kz * z))


def _split_step(E, dx, radii, media, gaps, dz=2e-6, pad=2, r_cap=None):
    """``radii``: surface radii; ``media``: indices, one more than radii;
    ``gaps``: vertex separations.  Fine slices only where a surface crosses
    the region ``r <= r_cap``; exact steps through each homogeneous stretch."""
    N = E.shape[0]
    M = pad * N
    o = (M - N) // 2
    F = np.zeros((M, M), dtype=np.complex128)
    F[o:o + N, o:o + N] = E
    x = (np.arange(M) - M / 2) * dx
    r2 = np.minimum(x[None, :] ** 2 + x[:, None] ** 2,
                    (r_cap if r_cap else 0.5 * N * dx) ** 2)
    Z = np.concatenate([[0.0], np.cumsum(gaps)])
    zs = [Z[i] + _sag(r2, R) for i, R in enumerate(radii)]
    S = len(radii)
    z = 0.0
    for i in range(S):
        za = max(min(float(zs[i].min()), Z[i]), 0.0)
        zb = min(max(float(zs[i].max()), Z[i]), Z[-1])
        if za > z:
            F = _asm(F, dx, K0 * media[i], za - z)
            z = za
        L = zb - z
        n_sl = int(np.ceil(L / dz)) if L > 0 else 0
        for j in range(n_sl):
            a, b = z + j * L / n_sl, z + (j + 1) * L / n_sl
            nref = media[i + 1] if a >= Z[i] else media[i]
            ph = np.zeros((M, M))
            for m in range(S + 1):
                lo = zs[m - 1] if m > 0 else -np.inf
                hi = zs[m] if m < S else np.inf
                ph += (media[m] - nref) * np.clip(
                    np.minimum(hi, b) - np.maximum(lo, a), 0.0, b - a)
            F = _asm(F, dx, K0 * nref, (b - a) / 2)
            F = F * np.exp(1j * K0 * ph)
            F = _asm(F, dx, K0 * nref, (b - a) / 2)
        z = z + L if n_sl else z
    if Z[-1] > z:
        F = _asm(F, dx, K0 * media[S], Z[-1] - z)
    return F[o:o + N, o:o + N]


# ---------------------------------------------------------------------------
# fixtures (generic round numbers)
# ---------------------------------------------------------------------------
N, DX, W = 256, 6e-6, 60e-6


def _beam(s=None, tilt=None, clip=None, w=W, n=N, dx=DX):
    X, Y = _grid(n, dx)
    env = np.exp(-(X ** 2 + Y ** 2) / w ** 2) + 0j * X
    ap = None
    if clip:
        ap = 2 * clip * w
        env = env * (X ** 2 + Y ** 2 <= (ap / 2) ** 2)
    carrier, Wc = None, 0.0 * X
    if tilt is not None:
        carrier = la.TiltedCarrier(np.inf if s is None else s, tilt, 0.0)
        Wc = PI.tilted_eikonal(X, Y, carrier.R, tilt, 0.0)[0]
    elif s is not None:
        carrier, Wc = s, _sphere(X, Y, s)
    return (env * np.exp(1j * K0 * Wc)).astype(np.complex128), carrier, ap


def _plate(t, ap):
    return la.make_singlet(np.inf, np.inf, t, GLASS,
                           aperture=ap if ap is not None else 0.9 * N * DX)


# ---------------------------------------------------------------------------
# the released route is untouched
# ---------------------------------------------------------------------------
def test_the_default_is_explicit_geometric_bit_for_bit():
    """The default call and the call that names
    ``envelope_diffraction='geometric'`` give the same bytes, and the record
    names the mode and carries its reading.  (That this route is the one
    released before the setting existed is checked against that release's
    output outside the suite; a stored hash would pin one machine's
    floating-point library.)"""
    E, s, _ = _beam(s=-30e-3)
    rx = la.make_singlet(50e-3, -50e-3, 4e-3, GLASS, aperture=1.2e-3)
    a, _ = _traced(E, rx, DX, carrier=s)
    b, rd = _traced(E, rx, DX, carrier=s, envelope_diffraction='geometric')
    assert a.tobytes() == b.tobytes()
    assert rd['mode'] == 'geometric' and rd['reading'] > 1e-3


# ---------------------------------------------------------------------------
# plate against the exact slab: both carrier signs, clipped, tilted
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('s, tilt, clip, bar_new', [
    (None, None, None, 1e-5),       # measured 2.6e-6
    (20e-3, None, None, 1e-5),      # measured 3.1e-6 (diverging)
    (-20e-3, None, None, 1e-5),     # measured 2.7e-6 (converging)
    (-20e-3, 0.03, None, 1e-4),     # measured 1.9e-5 (tilted, converging)
])
def test_plate_matches_the_exact_slab(s, tilt, clip, bar_new):
    t = 5e-3
    E, car, ap = _beam(s=s, tilt=tilt, clip=clip)
    rx = _plate(t, ap)
    ex = PI.slab_field(E, DX, rx, lam=LAM, apertures='entrance')
    old, rd_old = _traced(E, rx, DX, carrier=car)
    new, rd_new = _traced(E, rx, DX, carrier=car,
                          envelope_diffraction='fresnel')
    e_old, _ = _err(old, ex)
    e_new, c_new = _err(new, ex)
    # the released route misses z_eff / (2 z_R) (~0.15 here) ...
    assert e_old > 0.1, e_old
    # ... and its reading predicts that to 1 %
    assert abs(rd_old['reading'] / e_old - 1.0) < 0.01, (rd_old, e_old)
    assert e_new < bar_new, e_new
    assert c_new < 10 * bar_new, c_new
    # the reading on the modelled route stays a bound on what is left
    assert rd_new['reading'] >= e_new, (rd_new['reading'], e_new)


# ---------------------------------------------------------------------------
# singlets and an air-spaced group against the split-step reference
# ---------------------------------------------------------------------------
_SINGLET = ([50e-3, -50e-3], [5e-3])
_GROUP2 = ([60e-3, -60e-3, 80e-3, np.inf], [4e-3, 5e-3, 3e-3])


def _rx_of(radii, gaps, ap):
    surfs = []
    for i, R in enumerate(radii):
        inside = (i % 2 == 0)
        surfs.append({'radius': R, 'conic': 0.0, 'aspheric_coeffs': None,
                      'radius_y': None, 'conic_y': None,
                      'aspheric_coeffs_y': None,
                      'glass_before': 'air' if inside else GLASS,
                      'glass_after': GLASS if inside else 'air'})
    return {'name': 'test group', 'aperture_diameter': ap,
            'surfaces': surfs, 'thicknesses': list(gaps)}


def _media(radii):
    n = _n()
    return [1.0] + [n if i % 2 == 0 else 1.0 for i in range(len(radii))]


def _reference(E, radii, gaps, ap, **kw):
    r_cap = 0.45 * N * DX
    return _split_step(E, DX, radii, _media(radii), gaps, r_cap=r_cap, **kw)


def test_split_step_reference_is_converged():
    """The reference the singlet / group tests use: slice size 2 um vs 1 um,
    zero padding 2x vs 4x, pitch dx vs dx/2 (coincident samples).  Measured
    on the converging singlet: 9.3e-7 / 1.1e-12 / 2.4e-14."""
    radii, gaps = _SINGLET
    E, s, _ = _beam(s=-40e-3)
    R0 = _reference(E, radii, gaps, None)
    e_dz = PI.field_err(_reference(E, radii, gaps, None, dz=1e-6), R0)[1]
    e_pad = PI.field_err(_reference(E, radii, gaps, None, pad=4), R0)[1]
    X, Y = _grid(2 * N, DX / 2)
    E2 = (np.exp(-(X ** 2 + Y ** 2) / W ** 2)
          * np.exp(1j * K0 * _sphere(X, Y, s))).astype(np.complex128)
    R2 = _split_step(E2, DX / 2, radii, _media(radii), gaps,
                     r_cap=0.45 * N * DX)
    e_dx = PI.field_err(R2[0::2, 0::2], R0)[1]
    assert e_dz < 1e-5 and e_pad < 1e-8 and e_dx < 1e-4, (e_dz, e_pad, e_dx)


@pytest.mark.parametrize('lens, s, clip, bar_new', [
    ('singlet', None, None, 2e-5),      # measured 2.8e-6
    ('singlet', -40e-3, None, 2e-5),    # measured 3.0e-6
    ('singlet', 60e-3, None, 2e-5),     # measured 2.6e-6
    ('group2', None, None, 4e-5),       # measured 7.2e-6
    ('group2', -50e-3, None, 4e-5),     # measured 1.6e-5
])
def test_thick_lenses_match_the_split_step_reference(lens, s, clip, bar_new):
    radii, gaps = _SINGLET if lens == 'singlet' else _GROUP2
    E, car, ap = _beam(s=s, clip=clip)
    rx = _rx_of(radii, gaps, ap if ap is not None else 0.9 * N * DX)
    ref = _reference(E, radii, gaps, ap)
    old, rd_old = _traced(E, rx, DX, carrier=car)
    new, rd_new = _traced(E, rx, DX, carrier=car,
                          envelope_diffraction='fresnel')
    e_old, _ = _err(old, ref)
    e_new, c_new = _err(new, ref)
    assert e_old > 0.05, e_old
    assert abs(rd_old['reading'] / e_old - 1.0) < 0.02, (rd_old, e_old)
    assert e_new < bar_new, e_new
    assert c_new < 10 * bar_new, c_new


# ---------------------------------------------------------------------------
# a focus of the carrier inside the group is refused by name
# ---------------------------------------------------------------------------
def test_internal_focus_is_refused_by_name_and_read_on_the_released_route():
    E, s, _ = _beam(s=-2e-3, w=40e-6, dx=2e-6)
    rx = la.make_singlet(np.inf, np.inf, 5e-3, GLASS, aperture=0.4e-3)
    with pytest.raises(ValueError, match='focus inside the group'):
        _traced(E, rx, 2e-6, carrier=s, envelope_diffraction='fresnel')
    _, rd = _traced(E, rx, 2e-6, carrier=s)
    # the released route reads no distance there: a placeholder that fires
    # the reading, recorded and worded as no estimate
    assert rd['focus_vertex'] == 1 and rd['reading'] == pytest.approx(
        np.sqrt(2.0))
    assert rd['reading_is_estimate'] is False
    assert 'NOT COMPUTED' in rd['message'] and 'not an estimate' in rd['message']


# ---------------------------------------------------------------------------
# vocabulary and refusals
# ---------------------------------------------------------------------------
def test_vocabulary_and_conflicts_are_refused():
    E, s, _ = _beam(s=-30e-3)
    rx = la.make_singlet(50e-3, -50e-3, 4e-3, GLASS, aperture=1.2e-3)
    with pytest.raises(ValueError, match='envelope_diffraction must be one of'):
        _traced(E, rx, DX, carrier=s, envelope_diffraction='Fresnel')
    with pytest.raises(ValueError, match='_envelope_decomposition must be'):
        _traced(E, rx, DX, carrier=s, envelope_diffraction='fresnel',
                _envelope_decomposition='both')
    with pytest.raises(ValueError, match="preserve_input_phase='remap'"):
        la.apply_real_lens_traced(E, prescription=rx, wavelength=LAM, dx=DX,
                                  n_workers=1, envelope_diffraction='fresnel')
    with pytest.raises(ValueError, match='not a valid guard policy'):
        _traced(E, rx, DX, carrier=s, on_envelope_diffraction='loud')


def test_reading_warns_refuses_or_records_by_policy():
    E, s, _ = _beam(s=-30e-3)
    rx = la.make_singlet(50e-3, -50e-3, 4e-3, GLASS, aperture=1.2e-3)
    k = dict(REMAP)
    with pytest.warns(RuntimeWarning, match="envelope_diffraction='fresnel' "
                                            "models it"):
        la.apply_real_lens_traced(E, prescription=rx, wavelength=LAM, dx=DX,
                                  carrier=s, **k)
    with pytest.raises(ValueError, match='is not modelled on this call'):
        la.apply_real_lens_traced(E, prescription=rx, wavelength=LAM, dx=DX,
                                  carrier=s, on_envelope_diffraction='error',
                                  **k)
    with warnings.catch_warnings(record=True) as wr:
        warnings.simplefilter('always')
        with la.recording_numerics() as recs:
            la.apply_real_lens_traced(E, prescription=rx, wavelength=LAM,
                                      dx=DX, carrier=s,
                                      on_envelope_diffraction='ignore', **k)
    assert not [w for w in wr if 'envelope' in str(w.message)]
    g = [x for x in _fpr.all_guards(recs[0])
         if x['guard'] == 'traced:envelope_diffraction']
    assert g and g[-1]['fired'] is True and g[-1]['disposition'] == 'ignore'


# ---------------------------------------------------------------------------
# the chain hands the setting to its element calls and records it
# ---------------------------------------------------------------------------
def test_chain_forwards_and_records_the_setting():
    E, _, _ = _beam()
    rx = la.make_singlet(50e-3, -50e-3, 4e-3, GLASS, aperture=1.2e-3)
    groups = [{'prescription': rx, 'gap_before': 0.0}]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a = la.propagate_traced_carrier_chain(E, groups, LAM, DX, n_workers=1)
        fp = _fpr.last_numerics_fingerprint()
        b = la.propagate_traced_carrier_chain(
            E, groups, LAM, DX, n_workers=1,
            traced_kwargs={'envelope_diffraction': 'geometric'})
        c = la.propagate_traced_carrier_chain(
            E, groups, LAM, DX, n_workers=1, envelope_diffraction='fresnel')
        fpc = _fpr.last_numerics_fingerprint()
    assert np.asarray(a.field).tobytes() == np.asarray(b.field).tobytes()
    assert fp['resolved']['element_kwargs_base']['envelope_diffraction'] == \
        'geometric'
    assert fpc['resolved']['element_kwargs_base']['envelope_diffraction'] == \
        'fresnel'
    assert PI.field_err(np.asarray(c.field), np.asarray(a.field))[1] > 0.05
    with pytest.raises(ValueError, match='give it once'):
        la.propagate_traced_carrier_chain(
            E, groups, LAM, DX, n_workers=1, envelope_diffraction='fresnel',
            traced_kwargs={'envelope_diffraction': 'geometric'})


# ---------------------------------------------------------------------------
# hard edges: an entrance stop, and a stop INSIDE an air-spaced group
# ---------------------------------------------------------------------------
def _disc_area(n, dx, radius, ss=128):
    """The area of a disc on each pixel (ss x ss sub-samples on the pixels
    the edge can cross): a circular stop, which a 0 / 1 pixel mask is not
    (it is a different stop on every grid)."""
    x = PI.grid(n, dx)
    r = np.sqrt(x[None, :] ** 2 + x[:, None] ** 2)
    out = (r <= radius).astype(np.float64)
    iy, ix = np.nonzero(np.abs(r - radius) <= dx)
    off = (np.arange(ss) + 0.5) / ss - 0.5
    for j in range(iy.size):
        xs = x[ix[j]] + off * dx
        ys = x[iy[j]] + off * dx
        out[iy[j], ix[j]] = np.mean(
            xs[None, :] ** 2 + ys[:, None] ** 2 <= radius ** 2)
    return out


def _exact_layers(E, dx, layers):
    """``layers``: sequence of ('medium', n, t) and ('stop', semi_diameter)."""
    out = E
    for item in layers:
        if item[0] == 'stop':
            out = out * _disc_area(E.shape[0], dx, item[1])
        else:
            out = PI.slab_field(out, dx, la.make_singlet(
                np.inf, np.inf, item[2], 'air' if item[1] == 1.0 else GLASS,
                aperture=1.0), lam=LAM, apertures=False)
    return out


def test_clipped_plate_matches_the_exact_slab():
    t, ap = 5e-3, 2 * 1.4 * 100e-6
    E, _, _ = _beam(w=100e-6, dx=5e-6)
    rx = la.make_singlet(np.inf, np.inf, t, GLASS, aperture=ap)
    ex = _exact_layers(E, 5e-6, [('stop', ap / 2), ('medium', _n(), t)])
    old, _ = _traced(E, rx, 5e-6)
    new, rd = _traced(E, rx, 5e-6, envelope_diffraction='fresnel')
    e_old, e_new = _err(old, ex)[0], _err(new, ex)[0]
    assert e_old > 0.1 and e_new < CLIP_BAR, (e_old, e_new)
    assert rd['reading'] > 1e-3      # the hard edge is flagged


def test_stop_inside_an_air_spaced_group():
    """Two plates 3 mm / 4 mm air / 3 mm, a stop of 1.4 beam radii on the
    rear face of the first: the modelled route steps to the stop, applies
    it, and steps on; the released route vignettes it geometrically."""
    sd = 1.4 * 100e-6
    E, _, _ = _beam(w=100e-6, dx=5e-6)
    rx = la.make_singlet(np.inf, np.inf, 3e-3, GLASS, aperture=0.9 * N * 5e-6)
    rx = dict(rx, surfaces=[dict(s) for s in rx['surfaces']] + [
        dict(rx['surfaces'][0]), dict(rx['surfaces'][1])],
        thicknesses=[3e-3, 4e-3, 3e-3])
    rx['surfaces'][1]['semi_diameter'] = sd
    ex = _exact_layers(E, 5e-6, [('medium', _n(), 3e-3), ('stop', sd),
                                 ('medium', 1.0, 4e-3),
                                 ('medium', _n(), 3e-3)])
    old, rd_old = _traced(E, rx, 5e-6)
    new, rd = _traced(E, rx, 5e-6, envelope_diffraction='fresnel')
    e_old, e_new = _err(old, ex)[0], _err(new, ex)[0]
    assert e_old > 0.1 and e_new < STOP_BAR, (e_old, e_new)
    assert rd['internal_stops'][0]['vertex'] == 1
    assert rd_old['reading'] > 0.1


def test_the_released_route_assesses_no_decomposition(monkeypatch):
    """The released route's reading fires here (a stop inside the group)
    and its warning judges the remedy from this call's own numbers only:
    with the modelled mode's assessment made to fail, the call completes
    and warns."""
    def boom(*a, **k):
        raise AssertionError('the released route assessed a decomposition')
    monkeypatch.setattr(ENV, 'assess_decomposition', boom)
    monkeypatch.setattr(ENV, 'choose_decomposition', boom)
    sd = 1.4 * 100e-6
    E, _, _ = _beam(w=100e-6, dx=5e-6)
    rx = la.make_singlet(np.inf, np.inf, 3e-3, GLASS, aperture=0.9 * N * 5e-6)
    rx = dict(rx, surfaces=[dict(s) for s in rx['surfaces']] + [
        dict(rx['surfaces'][0]), dict(rx['surfaces'][1])],
        thicknesses=[3e-3, 4e-3, 3e-3])
    rx['surfaces'][1]['semi_diameter'] = sd
    k = dict(REMAP)
    with pytest.warns(RuntimeWarning, match='not modelled on this call'):
        la.apply_real_lens_traced(E, prescription=rx, wavelength=LAM,
                                  dx=5e-6, **k)
    rd = _fpr.last_numerics_fingerprint()['resolved']['envelope_diffraction']
    assert rd['reading'] > 0.1 and 'stepped_mode' in rd


def test_forcing_the_launch_kept_needs_a_launch():
    """The tests' argument cannot force the launch kept on a call whose
    launch carries nothing (a flat beam on a flat carrier)."""
    E, _, _ = _beam()
    rx = la.make_singlet(50e-3, -50e-3, 4e-3, GLASS, aperture=1.2e-3)
    with pytest.raises(ValueError, match='carries nothing'):
        _traced(E, rx, DX, envelope_diffraction='fresnel',
                _envelope_decomposition='launch_kept')


CLIP_BAR = 5e-3       # measured 1.6e-3 (released route 0.124)
STOP_BAR = 1.5e-2      # measured 5.1e-3 (released route 0.202)


# ---------------------------------------------------------------------------
# the known-defect plate test's twin on the modelled route
# ---------------------------------------------------------------------------
def test_known_defect_plate_twin_passes_with_the_step():
    """``test_propagation_known_defects.py::
    test_traced_plate_matches_the_exact_slab_for_a_small_beam`` (strict
    expected failure on the released route) with
    ``envelope_diffraction='fresnel'``: a w = 60 um beam diverging from
    R = 5 mm through a 0.5 mm N-BK7 plate, against the exact slab."""
    lam, N_, dx, w, R = 1.0e-6, 256, 4.0e-6, 60e-6, 5e-3
    X, Y = _grid(N_, dx)
    env = np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(np.complex128)
    W_, _, _ = PI.tilted_eikonal(X, Y, R, 0.0, 0.0)
    E = env * np.exp(1j * 2 * np.pi / lam * W_)
    plate = la.make_singlet(float('inf'), float('inf'), 0.5e-3, 'N-BK7',
                            aperture=0.9e-3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = np.asarray(la.apply_real_lens_traced(
            E, prescription=plate, wavelength=lam, dx=dx, carrier=R,
            n_workers=1, preserve_input_phase='remap',
            amplitude_model='ray_density', remap_sampling='full',
            ray_subsample=1, fit_radius_beam_factor=2.0,
            envelope_diffraction='fresnel'))
    ex = PI.slab_field(E, dx, plate, lam=lam, apertures=False)
    assert PI.field_err(out, ex)[0] < 2e-3, PI.field_err(out, ex)[0]
    assert PI.field_err(out, ex)[0] < KNOWN_TWIN_BAR, PI.field_err(out, ex)[0]


KNOWN_TWIN_BAR = 2e-5  # measured 4.1e-6 (released route 1.375e-2)


# ---------------------------------------------------------------------------
# stops in the 'elements' form, a rotated anamorphic congruence, linearity,
# a steep chief ray, one warning per chain call
# ---------------------------------------------------------------------------
def test_a_stop_given_in_elements_is_the_same_stop():
    """A back-face stop of 1.4 beam radii given the way a .zmx loader gives
    it (``'elements'``) and on the surface dict: one stop, read through the
    trace's resolver -- the two calls are the same arithmetic."""
    sd = 1.4 * 100e-6
    E, _, _ = _beam(w=100e-6, dx=5e-6)
    base = la.make_singlet(np.inf, np.inf, 5e-3, GLASS, aperture=1.0)
    base['aperture_diameter'] = 0.9 * N * 5e-6
    rx_s = dict(base, surfaces=[dict(s) for s in base['surfaces']])
    rx_s['surfaces'][1]['semi_diameter'] = sd
    rx_e = dict(base, elements=[
        {'element_type': 'surface', 'semi_diameter': 1.0},
        {'element_type': 'surface', 'semi_diameter': sd}])
    ex = _exact_layers(E, 5e-6, [('medium', _n(), 5e-3), ('stop', sd)])
    a, rda = _traced(E, rx_s, 5e-6, envelope_diffraction='fresnel')
    b, rdb = _traced(E, rx_e, 5e-6, envelope_diffraction='fresnel')
    assert a.tobytes() == b.tobytes()
    assert _err(b, ex)[0] < ELEMENTS_STOP_BAR, _err(b, ex)[0]
    # the front face's (wide) disc is stepped through; the back face's is
    # the exit plane's own disc, applied to the exit field and recorded
    assert [s['vertex'] for s in rdb['internal_stops']] == [0]
    assert rdb['exit_stop_semi_diameter'] == sd
    assert rda['exit_stop_semi_diameter'] == sd


def _rot_anam(R1, R2, ang, n=N, dx=DX):
    X, Y = _grid(n, dx)
    c, s = np.cos(ang), np.sin(ang)
    u, v = c * X + s * Y, -s * X + c * Y
    return _sphere(u, 0 * v, R1) + _sphere(0 * u, v, R2)


def test_rotated_anamorphic_congruence_steps_its_cross_term():
    W_ = _rot_anam(-20e-3, -60e-3, np.pi / 6)
    X, Y = _grid(N, DX)
    E = (np.exp(-(X ** 2 + Y ** 2) / W ** 2)
         * np.exp(1j * K0 * W_)).astype(np.complex128)
    rx = _plate(5e-3, None)
    ex = PI.slab_field(E, DX, rx, lam=LAM, apertures='entrance')
    new, rd = _traced(E, rx, DX, carrier=np.ascontiguousarray(W_),
                      envelope_diffraction='fresnel')
    assert abs(rd['z_eff_xy']) > 1e-5          # the cross term is there
    assert _err(new, ex)[0] < ROT_ANAM_BAR, _err(new, ex)[0]


def test_a_rotated_line_focus_inside_the_group_is_refused():
    """Principal curvatures -1/2.5 mm and +1/10 mm rotated 45 deg: both
    diagonal magnifications are positive, but one eigenvalue of A + B K is
    negative -- a line focus inside the plate."""
    n_, dx_ = 512, 1e-6
    W_ = _rot_anam(-2.5e-3, 10e-3, np.pi / 4, n=n_, dx=dx_)
    X, Y = _grid(n_, dx_)
    E = (np.exp(-(X ** 2 + Y ** 2) / (40e-6) ** 2)
         * np.exp(1j * K0 * W_)).astype(np.complex128)
    rx = la.make_singlet(np.inf, np.inf, 5e-3, GLASS, aperture=0.4e-3)
    with pytest.raises(ValueError, match='focus inside the group'):
        _traced(E, rx, dx_, carrier=np.ascontiguousarray(W_),
                envelope_diffraction='fresnel')


def test_the_modelled_route_is_linear_in_the_input():
    """Two beams 200 um either side of the axis under one aberrated
    congruence (a sphere plus r^4): the step, its distance and the stops
    depend on the congruence and the prescription only."""
    n_, dx_, w_ = 512, 4e-6, 50e-6
    X, Y = _grid(n_, dx_)
    Wc = _sphere(X, Y, -25e-3) + 2e7 * (X * X + Y * Y) ** 2
    ph = np.exp(1j * K0 * Wc)
    E1 = (np.exp(-((X - 200e-6) ** 2 + Y ** 2) / w_ ** 2) * ph)
    E2 = 0.7 * np.exp(0.9j) * (
        np.exp(-((X + 200e-6) ** 2 + (Y - 30e-6) ** 2) / w_ ** 2) * ph)
    rx = la.make_singlet(np.inf, np.inf, 5e-3, GLASS, aperture=0.95 * n_ * dx_)
    kw = dict(envelope_diffraction='fresnel', on_multi_congruence='ignore')
    car = np.ascontiguousarray(Wc)
    o12, _ = _traced((E1 + E2).astype(np.complex128), rx, dx_, carrier=car,
                     **kw)
    o1, _ = _traced(E1.astype(np.complex128), rx, dx_, carrier=car, **kw)
    o2, _ = _traced(E2.astype(np.complex128), rx, dx_, carrier=car, **kw)
    lin = float(np.linalg.norm(o1 + o2 - o12) / np.linalg.norm(o12))
    assert lin < LINEAR_BAR, lin


@pytest.mark.parametrize('both', [False, True])
def test_a_steep_chief_ray_is_stepped_along_its_obliquity(both):
    """A chief ray at direction cosine 0.3 (along x, or split over both
    axes) under a converging congruence through a 1 mm plate: the step takes
    the chief ray's in-glass obliquity, z / N across and z / N^3 along."""
    s = 0.3
    L_, M_ = (s / np.sqrt(2), s / np.sqrt(2)) if both else (s, 0.0)
    n_, dx_ = 1024, 1e-6
    X, Y = _grid(n_, dx_)
    car = la.TiltedCarrier(-25e-3, L_, M_)
    Wc = PI.tilted_eikonal(X, Y, -25e-3, L_, M_)[0]
    E = (np.exp(-(X ** 2 + Y ** 2) / (40e-6) ** 2)
         * np.exp(1j * K0 * Wc)).astype(np.complex128)
    rx = la.make_singlet(np.inf, np.inf, 1e-3, GLASS, aperture=1.0)
    rx['aperture_diameter'] = 0.95 * n_ * dx_
    ex = PI.slab_field(E, dx_, rx, lam=LAM, apertures=False)
    old, _ = _traced(E, rx, dx_, carrier=car)
    new, rd = _traced(E, rx, dx_, carrier=car, envelope_diffraction='fresnel')
    assert _err(old, ex)[0] > 0.05
    assert _err(new, ex)[0] < STEEP_BAR, _err(new, ex)[0]


def test_a_chain_warns_once_for_all_its_groups():
    E, _, _ = _beam()
    rx = la.make_singlet(50e-3, -50e-3, 4e-3, GLASS, aperture=1.2e-3)
    groups = [{'prescription': rx, 'gap_before': 0.0},
              {'prescription': rx, 'gap_before': 5e-3}]
    with warnings.catch_warnings(record=True) as wr:
        warnings.simplefilter('always')
        res = la.propagate_traced_carrier_chain(E, groups, LAM, DX,
                                                n_workers=1)
    env = [w for w in wr if 'envelope' in str(w.message)]
    assert len(env) == 1, [str(w.message)[:120] for w in env]
    assert 'element calls read' in str(env[0].message)
    assert len(res.envelope_diffraction) >= 2
    assert all(r['reading'] > 1e-3 for r in res.envelope_diffraction)
    with pytest.raises(ValueError, match='give it once'):
        la.propagate_traced_carrier_chain(
            E, groups, LAM, DX, n_workers=1,
            traced_kwargs={'envelope_diffraction': 'fresnel'})
    with pytest.raises(ValueError, match='not accepted by the chain'):
        la.propagate_traced_carrier_chain(
            E, groups, LAM, DX, n_workers=1, envelope_diffraction='fresnel',
            traced_kwargs={'_envelope_decomposition': 'launch_kept'})


ELEMENTS_STOP_BAR = 3e-4   # measured 1.1e-4 (the stop's area, 32 x 32 sub-samples)
ROT_ANAM_BAR = 2e-4        # measured 8.0e-5
LINEAR_BAR = 1e-5          # measured 1.6e-6
STEEP_BAR = 3e-4           # measured 9.8e-5 on either axis split


# ---------------------------------------------------------------------------
# a tilted, decentred beam through a curved singlet; the reading's range:
# close to a focus, and fast aberrated beams through a thick plate
# ---------------------------------------------------------------------------
TILT_DECENTRED_BAR = 1.5e-4                 # measured 5.1e-5 (released 0.164)
TILT_DECENTRED_REF_MOVE = 5e-5              # measured 1.6e-5 (slice 0.125 -> 0.0625 um)
NEAR_FOCUS_BAR = {0.3: 2.5e-4, 0.15: 2.5e-3}  # measured 1.1e-4 / 1.2e-3
ABERRATED_PLATE_BAR = {0.16: 8e-4, 0.25: 1.2e-3}  # measured 3.3e-4 / 4.7e-4 (launch kept)
SLOW_PLATE_BAR = 1.5e-2                       # measured 6.2e-3 (released 9.6e-2)
SLOW_PLATE_KEPT_BAR = 0.35                   # measured 0.152 (released 0.217)
MISMATCH_KEPT_BAR = 2.5e-5                    # measured 5.6e-6 .. 1.04e-5
FAST_M04_BAR = 0.15                          # measured 6.2e-2, launch off (released 6.4e-3)
FAST_M04_KEPT_BAR = 2e-3                     # measured 9.6e-4, launch kept forced
KNOWN_LIMIT_BAR = 6e-2                       # measured 2.6e-2 (released 4.3e-3)
HALO_STEPPED_BAR = 2e-4                      # measured 4.9e-5 (reference moves 1.0e-5 from 0.125 to 0.0625 um)
HALO_STEPPED_AMAX = (1.4e-3, 2.2e-3)         # measured 1.761e-3 (reference 1.762e-3)
HALO_LOBE_AMAX = (4.5e-3, 8.5e-3)            # measured 6.206e-3 (0.0 with the support bound on)
SLOW_KEPT_FAMILY = 'slow aberrated beams whose whole residual the resampler refuses'
FAST_PLATE_FAMILY = 'fast, aberrated beams through a thick plate'


def _tilted_decentred_singlet():
    """A converging point-source congruence whose chief ray enters one beam
    radius off the axis with direction cosines (0.04, -0.02), through the
    thick singlet: (released error, modelled error, modelled record)."""
    radii, gaps = _SINGLET
    x0, y0, L, M, R = W, -0.5 * W, 0.04, -0.02, -40e-3
    X, Y = _grid(N, DX)
    env = np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / W ** 2)
    Wc = PI.tilted_eikonal(X, Y, R, L, M, x0, y0)[0]
    E = (env * np.exp(1j * K0 * Wc)).astype(np.complex128)
    car = la.TiltedCarrier(R, L, M, x0, y0)
    rx = _rx_of(radii, gaps, 0.9 * N * DX)
    kw = dict(r_cap=0.45 * N * DX)
    ref = _wpm(E, DX, radii, _media(radii), gaps, dz=0.0625e-6, **kw)
    coarse = _wpm(E, DX, radii, _media(radii), gaps, dz=0.125e-6, **kw)
    old, _ = _traced(E, rx, DX, carrier=car)
    new, rd = _traced(E, rx, DX, carrier=car, envelope_diffraction='fresnel')
    return (_err(old, ref)[0], _err(new, ref)[0], rd,
            PI.field_err(coarse, ref)[1])


def _wpm(E, dx, radii, media, gaps, dz, pad=2, r_cap=None):
    """Wave-propagation reference with fractional fill (each medium's exact
    angular-spectrum DIFFRACTION kernel, its on-axis phase removed, mixed
    pixel by pixel by that medium's share of the slice; the slice's exact
    vertical OPL applied as a symmetric screen), exact steps through
    homogeneous stretches.  Unlike the single-kernel split step it carries
    an oblique beam's in-glass propagation without a reference-index
    error."""
    N_ = E.shape[0]
    M_ = pad * N_
    o = (M_ - N_) // 2
    F = np.zeros((M_, M_), dtype=np.complex128)
    F[o:o + N_, o:o + N_] = E
    x = (np.arange(M_) - M_ / 2) * dx
    r2 = np.minimum(x[None, :] ** 2 + x[:, None] ** 2,
                    (r_cap if r_cap else 0.5 * N_ * dx) ** 2)
    Z = np.concatenate([[0.0], np.cumsum(gaps)])
    zs = [Z[i] + _sag(r2, R) for i, R in enumerate(radii)]
    S = len(radii)
    f = np.fft.fftfreq(M_, d=dx)
    q2 = (2 * np.pi) ** 2 * (f[None, :] ** 2 + f[:, None] ** 2)

    def kz(n):
        k = K0 * n
        return np.sqrt((k * k - q2).astype(np.complex128))
    z = 0.0
    for i in range(S):
        za = max(min(float(zs[i].min()), Z[i]), 0.0)
        zb = min(max(float(zs[i].max()), Z[i]), Z[-1])
        if za > z:
            F = np.fft.ifft2(np.fft.fft2(F) * np.exp(1j * kz(media[i]) * (za - z)))
            z = za
        L = zb - z
        n_sl = int(np.ceil(L / dz)) if L > 0 else 0
        for j in range(n_sl):
            a, b = z + j * L / n_sl, z + (j + 1) * L / n_sl
            fr = []
            for m in range(S + 1):
                lo = zs[m - 1] if m > 0 else -np.inf
                hi = zs[m] if m < S else np.inf
                fr.append(np.clip(np.minimum(hi, b) - np.maximum(lo, a),
                                  0.0, b - a) / (b - a))
            opl = sum(fr[m] * media[m] * (b - a) for m in range(S + 1))
            half = np.exp(0.5j * K0 * opl)
            Fh = np.fft.fft2(F * half)
            out = np.zeros_like(F)
            for m in range(S + 1):
                if float(fr[m].max()) > 0.0:
                    out += fr[m] * np.fft.ifft2(
                        Fh * np.exp(1j * (kz(media[m]) - K0 * media[m])
                                    * (b - a)))
            F = out * half
        z = z + L if n_sl else z
    if Z[-1] > z:
        F = np.fft.ifft2(np.fft.fft2(F) * np.exp(1j * kz(media[S]) * (Z[-1] - z)))
    return F[o:o + N_, o:o + N_]


def test_a_tilted_decentred_beam_through_a_singlet():
    """Against a wave-propagation reference converged in slice (the
    single-kernel split step is itself 2.6e-4 off for this oblique beam)."""
    e_old, e_new, rd, ref_move = _tilted_decentred_singlet()
    assert ref_move < TILT_DECENTRED_REF_MOVE, ref_move
    assert e_old > 0.05, e_old
    assert e_new < TILT_DECENTRED_BAR, e_new
    assert rd['reading_is_estimate'] and rd['measured_family'], rd


def _near_focus(m, n=1024, dx=2e-6, w=150e-6, t=5e-3):
    """A Gaussian on the converging sphere that the plate's first-order
    magnification takes to ``m``: (modelled error against the exact slab,
    modelled record)."""
    R = (t / _n()) / (m - 1.0)
    X, Y = _grid(n, dx)
    E = (np.exp(-(X ** 2 + Y ** 2) / w ** 2)
         * np.exp(1j * K0 * _sphere(X, Y, R))).astype(np.complex128)
    rx = la.make_singlet(np.inf, np.inf, t, GLASS, aperture=1.0)
    rx['aperture_diameter'] = 0.95 * n * dx
    ex = PI.slab_field(E, dx, rx, lam=LAM, apertures=False)
    new, rd = _traced(E, rx, dx, carrier=R, envelope_diffraction='fresnel')
    return _err(new, ex)[0], rd


@pytest.mark.parametrize('m, bar', [
    (0.3, NEAR_FOCUS_BAR[0.3]),     # inside the range
    (0.15, NEAR_FOCUS_BAR[0.15]),   # the calibration row
])
def test_close_to_a_focus_the_reading_covers_the_error(m, bar):
    e, rd = _near_focus(m)
    assert e < bar, e
    assert rd['reading'] >= e, (rd['reading'], e)
    assert rd['reading_is_estimate'], rd.get('outside_measured_range')


def test_past_the_measured_focus_the_reading_is_not_an_estimate():
    """At first-order magnification 0.07 the step's error is above its
    reading (measured 1.1e-2 against 9.9e-3): outside the measured range
    the reading is a floor and says so."""
    e, rd = _near_focus(0.07)
    assert not rd['reading_is_estimate'] and rd['measured_family'] is None
    assert rd['reading'] >= 2e-3
    assert 'NOT an estimate' in rd['message']


def _asm_padded(E, dx, n, z, pad=2):
    M = pad * E.shape[0]
    o = (M - E.shape[0]) // 2
    F = np.zeros((M, M), dtype=np.complex128)
    F[o:o + E.shape[0], o:o + E.shape[0]] = E
    return _asm(F, dx, K0 * n, z)[o:o + E.shape[0], o:o + E.shape[0]]


def _aberrated_plate(S, C, n=2048, dx=0.5e-6, w=150e-6, mt=0.5, c6=0.0,
                     inverse_map=True):
    """A Gaussian on a converging sphere whose rays two rms radii out have
    direction cosine ``S``, times the residual phase ``C (r / w)^4`` the
    sphere does not hold, through a plate of first-order magnification
    ``mt``: {route: (error against the exact slab, record, field)} for the
    released route, the modelled mode as it chooses and each decomposition
    forced, with the inverse map engaged or not (``inverse_map``)."""
    nb = _n()
    R = -w * np.sqrt(1.0 - S * S) / S
    t = nb * abs(R) * (1.0 - mt)
    X, Y = _grid(n, dx)
    r2 = X * X + Y * Y
    E = (np.exp(-r2 / w ** 2) * np.exp(1j * (C * (r2 / w ** 2) ** 2
                                             + c6 * (r2 / w ** 2) ** 3))
         * np.exp(1j * K0 * _sphere(X, Y, R))).astype(np.complex128)
    rx = la.make_singlet(np.inf, np.inf, t, GLASS, aperture=1.0)
    rx['aperture_diameter'] = 0.95 * n * dx
    ex = _asm_padded(E, dx, nb, t)
    return _routes(E, rx, dx, R, ex, inverse_map=inverse_map)


def _routes(E, rx, dx, carrier, ref, **extra):
    out = {}
    for name, kw in (('geometric', {}),
                     ('chosen', dict(envelope_diffraction='fresnel')),
                     ('launch_off', dict(envelope_diffraction='fresnel',
                                         _envelope_decomposition='launch_off')),
                     ('launch_kept', dict(envelope_diffraction='fresnel',
                                          _envelope_decomposition='launch_kept'))):
        try:
            o, rd = _traced(E, rx, dx, carrier=carrier, **kw, **extra)
        except ValueError as exc:
            if name == 'chosen':
                raise
            out[name] = (np.inf, {'raised': str(exc)}, None)  # forced, refused
            continue
        out[name] = (_err(o, ref)[0], rd, o)
    return out


@pytest.mark.slow
@pytest.mark.parametrize('S, C, bar', [
    (0.16, 0.621, ABERRATED_PLATE_BAR[0.16]),   # envelope change 0.06
    (0.25, 2.36, ABERRATED_PLATE_BAR[0.25]),    # envelope change 0.29
])
def test_a_fast_aberrated_beam_through_a_thick_plate(S, C, bar):
    """Fast, strongly reshaped beams: the modelled mode keeps the launch
    (the aberration on the rays), which its readings say is the smaller
    error, and is far more accurate than with the whole residual stepped
    or than the released route; the reading covers the error."""
    r = _aberrated_plate(S, C)
    e, rd, o = r['chosen']
    assert rd['decomposition'] == 'launch_kept', rd['decomposition']
    assert o.tobytes() == r['launch_kept'][2].tobytes()
    alt = rd['alternative']
    assert alt['decomposition'] == 'launch_off' and alt['raw'] > rd['raw_reading']
    assert e < bar, e
    assert r['launch_off'][0] > 3 * e and r['geometric'][0] > 5 * e, (
        r['launch_off'][0], r['geometric'][0], e)
    assert rd['reading'] >= e, (rd['reading'], e)
    assert rd['measured_family'] == FAST_PLATE_FAMILY, rd['measured_family']


@pytest.mark.slow
def test_outside_its_measured_settings_the_launch_kept_is_not_run():
    """A fast aberrated beam at ray_subsample 1 (no inverse map): the launch
    kept was not measured at these settings -- there the transport adds an
    error its reading does not see -- so it is not eligible and the launch
    off runs, said so in the record, and the light beyond the traced ray
    support stays under the HALO tolerance.  Forcing the launch kept stays
    possible (a test argument)."""
    nb = _n()
    S, C, n, dx, w = 0.25, 2.36, 1024, 1e-6, 150e-6
    R = -w * np.sqrt(1.0 - S * S) / S
    t = nb * abs(R) * 0.5
    X, Y = _grid(n, dx)
    r2 = X * X + Y * Y
    E = (np.exp(-r2 / w ** 2) * np.exp(1j * C * (r2 / w ** 2) ** 2)
         * np.exp(1j * K0 * _sphere(X, Y, R))).astype(np.complex128)
    rx = la.make_singlet(np.inf, np.inf, t, GLASS, aperture=1.0)
    rx['aperture_diameter'] = 0.95 * n * dx
    kw = dict(envelope_diffraction='fresnel', ray_subsample=1)
    _, rd = _traced(E, rx, dx, carrier=R, **kw)
    h = _fpr.last_numerics_fingerprint()['resolved'].get('ray_density_halo_stepped')
    assert rd['decomposition'] == 'launch_off'
    assert rd['alternative']['refused'] == ENV.KEPT_NOT_ELIGIBLE
    assert 'not eligible' in rd['decomposition_reason']
    # the HALO figures are recorded, not judged, in this mode; measured
    # amax_halo 4.4e-4 of the peak (the released check's tolerance 1e-3)
    assert h is not None and h['judged'] is False and h['amax_halo'] < 1e-3, h
    _, rk = _traced(E, rx, dx, carrier=R, _envelope_decomposition='launch_kept',
                    **kw)
    assert rk['decomposition'] == 'launch_kept'
    assert rk['measured_family'] is None and not rk['reading_is_estimate']


def _slow_plate(t=5e-3, C=1.0, n=512, dx=2e-6, w=80e-6, R=-30e-3):
    """A slow Gaussian (rays two rms radii out at direction cosine 0.003) on
    a converging sphere, times the residual phase ``C (r / w)^4``, through a
    thick plate: the aberration's own features diffract over the span."""
    X, Y = _grid(n, dx)
    q = (X * X + Y * Y) / w ** 2
    E = (np.exp(-q) * np.exp(1j * C * q * q)
         * np.exp(1j * K0 * _sphere(X, Y, R))).astype(np.complex128)
    rx = la.make_singlet(np.inf, np.inf, t, GLASS, aperture=1.0)
    rx['aperture_diameter'] = 0.95 * n * dx
    ex = _asm_padded(E, dx, _n(), t)
    return _routes(E, rx, dx, R, ex)


def test_a_slow_aberrated_beam_keeps_its_residual_in_the_stepped_field():
    """The other way: on a slow beam the aberration diffracts over the span,
    so carrying it on the rays is wrong; the readings say so and the
    modelled mode steps the whole residual."""
    r = _slow_plate()
    e, rd, o = r['chosen']
    assert rd['decomposition'] == 'launch_off', rd['decomposition']
    assert o.tobytes() == r['launch_off'][2].tobytes()
    alt = rd['alternative']
    assert alt['decomposition'] == 'launch_kept' and alt['raw'] > rd['raw_reading']
    assert e < SLOW_PLATE_BAR, e
    assert r['launch_kept'][0] > 3 * e and r['geometric'][0] > 3 * e, (
        r['launch_kept'][0], r['geometric'][0], e)
    assert rd['reading'] >= e, (rd['reading'], e)


def test_a_decomposition_the_resampler_refuses_hands_over_to_the_other():
    """The same beam through a plate twice as thick: stepped whole, the
    residual spreads past the grid's edge and the resampler's guard refuses
    it after the transport.  The launch kept is eligible here, so the call
    runs again with it; the record keeps the guard's refusal of the first
    and says why the second ran, and the reading covers the error."""
    r = _slow_plate(t=10e-3, C=1.0)
    e, rd, o = r['chosen']
    assert rd['decomposition'] == 'launch_kept', rd['decomposition']
    assert o.tobytes() == r['launch_kept'][2].tobytes()
    alt = rd['alternative']
    assert alt['decomposition'] == 'launch_off'
    assert alt['refused'] == ENV.LATE_REFUSAL, alt
    assert rd['late_refusal']['power_change'] > ENV._bar()
    assert 'after the transport' in rd['decomposition_reason']
    assert e < SLOW_PLATE_KEPT_BAR, e
    assert rd['reading'] >= e, (rd['reading'], e)
    assert r['geometric'][0] > e, (r['geometric'][0], e)


def test_a_refusal_of_both_decompositions_carries_both_figures(monkeypatch):
    """A CONSTRUCTED case (no measured row has the resampler refuse both
    decompositions): the resampler guard's bar is set to zero for this test,
    so it refuses whatever it reads.  On the 10 mm slow plate the launch off
    is refused, the launch kept is eligible and runs, and is refused too:
    the call raises with both decompositions' measured figures, and the
    record keeps both guard verdicts."""
    from lumenairy._math import field_resample as FR
    monkeypatch.setattr(FR, 'DEFICIT_BAR', 0.0)
    n_, dx_, w_, t = 512, 2e-6, 80e-6, 10e-3
    X, Y = _grid(n_, dx_)
    q = (X * X + Y * Y) / w_ ** 2
    E = (np.exp(-q) * np.exp(1j * q * q)
         * np.exp(1j * K0 * _sphere(X, Y, -30e-3))).astype(np.complex128)
    rx = la.make_singlet(np.inf, np.inf, t, GLASS, aperture=1.0)
    rx['aperture_diameter'] = 0.95 * n_ * dx_
    with pytest.raises(ValueError, match='of both decompositions') as ei:
        _traced(E, rx, dx_, carrier=-30e-3, envelope_diffraction='fresnel')
    msg = str(ei.value)
    assert 'launch_off: power change' in msg and 'launch_kept:' in msg, msg
    fp = ei.value.numerics_fingerprint
    fired = [g for g in fp.get('guards', [])
             if g.get('guard') == 'resample:residual_step' and g.get('fired')]
    assert len(fired) >= 2, fired
    assert fp['resolved']['envelope_diffraction']['decomposition'] == 'launch_kept'


HALO_DECLINE_RADIUS = (1.6e-3, 2.5e-3)   # measured 2.038e-3 (exit support 1.631e-3)
HALO_DECLINE_REACH = (0.45e-3, 0.57e-3)  # measured 0.510e-3


def test_the_halo_decline_is_recorded_on_a_slow_launch_kept_call():
    """The 10 mm slow plate, which the launch kept completes: the traced exit
    support is wider than the grid reaches, so the HALO check's circle runs
    past the grid and the check declines by its own scope rule.  The
    modelled mode records the decline (the circle's radius and the grid's
    reach, in bands about their measured values: 2.04 mm in 1.6 to 2.5 mm,
    0.51 mm in 0.45 to 0.57 mm); there is no HALO guard and no warning.  The
    released route does not add the record."""
    n_, dx_, w_, t = 512, 2e-6, 80e-6, 10e-3
    X, Y = _grid(n_, dx_)
    q = (X * X + Y * Y) / w_ ** 2
    E = (np.exp(-q) * np.exp(1j * q * q)
         * np.exp(1j * K0 * _sphere(X, Y, -30e-3))).astype(np.complex128)
    rx = la.make_singlet(np.inf, np.inf, t, GLASS, aperture=1.0)
    rx['aperture_diameter'] = 0.95 * n_ * dx_
    k = dict(REMAP, envelope_diffraction='fresnel')
    with warnings.catch_warnings(record=True) as wr:
        warnings.simplefilter('always')
        la.apply_real_lens_traced(E, prescription=rx, wavelength=LAM,
                                  dx=dx_, carrier=-30e-3, **k)
    fp = _fpr.last_numerics_fingerprint()
    assert fp['resolved']['envelope_diffraction']['decomposition'] == 'launch_kept'
    h = fp['resolved']['ray_density_halo_stepped']
    assert h['declined'] is True and h['judged'] is False, h
    assert h['decomposition'] == 'launch_kept', h
    assert HALO_DECLINE_RADIUS[0] < h['radius'] < HALO_DECLINE_RADIUS[1], h
    assert HALO_DECLINE_REACH[0] < h['grid_reach'] < HALO_DECLINE_REACH[1], h
    assert h['radius'] > h['grid_reach'], h
    assert not [g for g in fp['guards'] if g['guard'] == 'traced:ray_density_halo']
    assert not [w for w in wr if 'HALO' in str(w.message)]
    _traced(E, rx, dx_, carrier=-30e-3)
    assert 'ray_density_halo_stepped' not in (
        _fpr.last_numerics_fingerprint()['resolved'])


def test_a_handed_over_call_warns_once_and_records_one_envelope_guard():
    """The 10 mm slow plate: the launch off is refused after the transport
    and the launch kept produces the output.  The call carries one envelope
    warning and one envelope guard, those of the launch kept; the refused
    attempt's reading is kept only under 'late_refusal'."""
    n_, dx_, w_, t = 512, 2e-6, 80e-6, 10e-3
    X, Y = _grid(n_, dx_)
    q = (X * X + Y * Y) / w_ ** 2
    E = (np.exp(-q) * np.exp(1j * q * q)
         * np.exp(1j * K0 * _sphere(X, Y, -30e-3))).astype(np.complex128)
    rx = la.make_singlet(np.inf, np.inf, t, GLASS, aperture=1.0)
    rx['aperture_diameter'] = 0.95 * n_ * dx_
    k = dict(REMAP, envelope_diffraction='fresnel')
    with warnings.catch_warnings(record=True) as wr:
        warnings.simplefilter('always')
        la.apply_real_lens_traced(E, prescription=rx, wavelength=LAM,
                                  dx=dx_, carrier=-30e-3, **k)
    fp = _fpr.last_numerics_fingerprint()
    rd = fp['resolved']['envelope_diffraction']
    env_w = [w for w in wr if "envelope_diffraction='fresnel'" in str(w.message)]
    env_g = [g for g in fp.get('guards', [])
             if g.get('guard') == 'traced:envelope_diffraction']
    assert rd['decomposition'] == 'launch_kept'
    assert len(env_w) == 1 and 'launch kept ran' in str(env_w[0].message)
    assert len(env_g) == 1 and env_g[0]['value'] == rd['reading'], env_g
    assert rd['late_refusal']['decomposition'] == 'launch_off'
    assert rd['late_refusal']['reading'] != rd['reading']


@pytest.mark.slow
def test_the_halo_self_check_does_not_judge_the_launch_off():
    """A slow quartic beam (0.25 rad at one beam radius) through a strong
    singlet, against a wave-propagation reference converged in slice: the
    step puts light beyond the traced support of the input rays, as the
    reference has it.  The modelled mode runs the launch off, records the
    HALO figures under a neutral entry and does not warn; the released
    route's check runs as before on the same input.  The recorded figure is
    pinned in a band about its measured value, 1.761e-3 (the reference's
    own 1.762e-3): 1.4e-3 to 2.2e-3."""
    radii, gaps = [20e-3, -20e-3], [5e-3]
    n_, dx_, w_, R = 512, 2e-6, 80e-6, -30e-3
    X, Y = _grid(n_, dx_)
    q = (X * X + Y * Y) / w_ ** 2
    E = (np.exp(-q) * np.exp(0.25j * q * q)
         * np.exp(1j * K0 * _sphere(X, Y, R))).astype(np.complex128)
    rx = _rx_of(radii, gaps, 0.95 * n_ * dx_)
    ref = _wpm(E, dx_, radii, _media(radii), gaps, dz=0.0625e-6,
               r_cap=0.45 * n_ * dx_)
    with warnings.catch_warnings(record=True) as wr:
        warnings.simplefilter('always')
        o, rd = _traced(E, rx, dx_, carrier=R, envelope_diffraction='fresnel')
        fp = _fpr.last_numerics_fingerprint()
    assert rd['decomposition'] == 'launch_off', rd['decomposition']
    assert not [w for w in wr if 'HALO' in str(w.message)]
    h = fp['resolved']['ray_density_halo_stepped']
    assert h['judged'] is False, h
    assert HALO_STEPPED_AMAX[0] < h['amax_halo'] < HALO_STEPPED_AMAX[1], h
    assert not [g for g in fp.get('guards', [])
                if g.get('guard') == 'traced:ray_density_halo']
    assert _err(o, ref)[0] < HALO_STEPPED_BAR, _err(o, ref)[0]
    _traced(E, rx, dx_, carrier=R)
    fg = _fpr.last_numerics_fingerprint()
    assert 'ray_density_halo_stepped' not in fg['resolved']
    assert [g for g in fg.get('guards', [])
            if g.get('guard') == 'traced:ray_density_halo']


def _flat_surface(radius=np.inf, before='air', after='air'):
    return {'radius': radius, 'glass_before': before, 'glass_after': after,
            'conic': 0.0, 'radius_y': None, 'conic_y': None,
            'aspheric_coeffs': None, 'aspheric_coeffs_y': None}


def test_with_the_launch_kept_a_manufactured_lobe_is_reported(monkeypatch):
    """A stimulus built to make the fitted map's inversion put light where no
    traced ray goes (the stationary-phase launch and its fit guard on, the
    inverse support bound off, an order-10 decentred fit): a quartic beam
    through a weak singlet and an air space.  With the launch kept (forced)
    the HALO self-check judges the modelled mode as it does the released
    route, and the user is told by its warning; the figure is pinned in a
    band about its measured value, 6.21e-3 of the peak: 4.5e-3 to 8.5e-3.
    With the support bound on (the lobe removed at its source) the figure
    is 0.0, below the check's tolerance."""
    from lumenairy.elements import _lens_traced as LT
    wl, n_, dx_, w_, rc, alpha = 1.31e-6, 768, 25e-6, 1.5e-3, -0.15, 5.0
    k0 = 2.0 * np.pi / wl
    rx = {'name': 'lobe', 'aperture_diameter': 18e-3,
          'surfaces': [_flat_surface(150e-3, 'air', GLASS),
                       _flat_surface(-150e-3, GLASS, 'air'), _flat_surface()],
          'thicknesses': [4e-3, 6e-3]}
    X, Y = _grid(n_, dx_)
    r2 = X * X + Y * Y
    E = (np.exp(-r2 / w_ ** 2)
         * np.exp(1j * k0 * (-(np.sqrt(r2 + rc * rc) - abs(rc))
                             + (alpha / k0) * (r2 / w_ ** 2) ** 2))
         ).astype(np.complex128)
    kw = dict(wavelength=wl, dx=dx_, carrier=rc, amplitude_model='ray_density',
              preserve_input_phase='remap', remap_sampling='full',
              parallel_amp=False, on_undersample='silent',
              on_noncollimated='silent', on_aperture_beam='silent',
              ray_subsample=4, fit_radius_beam_factor=2.0,
              decentred_fit_poly_order=10, on_poly_fit_residual='ignore',
              envelope_diffraction='fresnel',
              _envelope_decomposition='launch_kept')
    monkeypatch.setattr(LT, 'REMAP_STATIONARY_PHASE_LAUNCH', True)
    monkeypatch.setattr(LT, 'REMAP_STATIONARY_PHASE_FIT_GUARD', True)

    def run(bound):
        monkeypatch.setattr(LT, 'REMAP_INVERSE_SUPPORT_BOUND', bound)
        with warnings.catch_warnings(record=True) as wr:
            warnings.simplefilter('always')
            la.apply_real_lens_traced(E, prescription=rx, **kw)
            fp = _fpr.last_numerics_fingerprint()
        g = [x for x in fp['guards'] if x['guard'] == 'traced:ray_density_halo']
        assert fp['resolved']['envelope_diffraction']['decomposition'] == 'launch_kept'
        assert 'ray_density_halo_stepped' not in fp['resolved']
        assert len(g) == 1, g
        return g[0], [w for w in wr if 'HALO self-check FAILED' in str(w.message)]
    g, hw = run(False)
    assert g['fired'] is True and len(hw) == 1, (g, hw)
    assert HALO_LOBE_AMAX[0] < g['value'] < HALO_LOBE_AMAX[1], g
    assert ('%.3e' % g['value']) in str(hw[0].message)
    g, hw = run(True)
    assert g['fired'] is False and not hw, (g, hw)


def test_the_launch_kept_eligibility_reads_the_family_and_the_settings():
    """The eligibility decision on its own (no transport): inside the plate
    box at its measured settings the launch kept is eligible; the same
    numbers at settings that were not measured, or just outside each edge
    of the box, are not."""
    box = [b for b in ENV.MEASURED_STEP_RANGE
           if b[7] == FAST_PLATE_FAMILY][0]
    s_lo, s_hi, p_lo, p_hi, m_lo, m_hi = box[:6]
    s, p, m = 0.5 * (s_lo + s_hi), 0.5 * (p_lo + p_hi), 0.5 * (m_lo + m_hi)

    def elig(s_, p_, m_, tr):
        fam = ENV.measured_family(s_, p_, m_, 'launch_kept', tr)
        a = ENV.kept_eligible({'decomposition': 'launch_kept', 'raw': 1e-4,
                               'family': fam})
        return not a.get('refused')
    assert elig(s, p, m, (4, True))
    assert not elig(s, p, m, (4, False)) and not elig(s, p, m, (1, False))
    eps = 1e-6
    for args in ((s_lo - eps, p, m), (s_hi + eps, p, m), (s, p_lo - eps, m),
                 (s, p_hi + eps, m), (s, p, m_lo - eps), (s, p, m_hi + eps)):
        assert not elig(*args, (4, True)), args
    off = ENV.choose_decomposition(
        {'decomposition': 'launch_off', 'raw': 1e-3},
        {'decomposition': 'launch_kept', 'raw': 1e-5, 'family': None})
    assert off['decomposition'] == 'launch_off'
    assert off['alternative']['refused'] == ENV.KEPT_NOT_ELIGIBLE


def test_the_slow_launch_kept_box_is_eligible_with_the_map_requested():
    """The eligibility decision on its own (no transport) for the slow-beam
    launch-kept family: its rows were measured at ray_subsample 4 with the
    inverse map off and with it requested (the map refusing to build there),
    so inside its box it is eligible at both, and not at ray_subsample 1.
    Eligibility reads the map as requested; the family records the measured
    engagement for the check after the transport."""
    box = [b for b in ENV.MEASURED_STEP_RANGE if b[7] == SLOW_KEPT_FAMILY][0]
    s, p, m = (0.5 * (box[0] + box[1]), 0.5 * (box[2] + box[3]),
               0.5 * (box[4] + box[5]))

    def elig(tr):
        fam = ENV.measured_family(s, p, m, 'launch_kept', tr)
        a = ENV.kept_eligible({'decomposition': 'launch_kept', 'raw': 1e-4,
                               'family': fam})
        return not a.get('refused')
    assert elig((4, True)) and elig((4, False))
    assert not elig((1, False))
    assert ENV.measured_engagement(SLOW_KEPT_FAMILY, (4, True)) is False
    assert ENV.measured_engagement(SLOW_KEPT_FAMILY, (4, False)) is False
    assert ENV.measured_engagement(FAST_PLATE_FAMILY, (4, True)) is True


@pytest.mark.parametrize('family, engaged, outside', [
    (SLOW_KEPT_FAMILY, True, True), (SLOW_KEPT_FAMILY, False, False),
    (FAST_PLATE_FAMILY, False, True), (FAST_PLATE_FAMILY, True, False)])
def test_a_map_that_engaged_otherwise_than_measured_is_outside_the_family(
        family, engaged, outside):
    """The check after the transport, with the map's engagement injected (no
    transport): a launch-kept record inside a family at ray_subsample 4 with
    the map requested.  When the map did otherwise than on the family's
    measured rows the call is outside the family -- ``measured_family`` is
    False with the reason recorded, the reading is the floor of twice the
    bar and not an estimate, and the one envelope warning and guard say so
    in the sentence every out-of-family call carries; when it matches,
    nothing but the engagement is added."""
    tol = ENV.ENVELOPE_DIFFRACTION_TOL
    base = {'mode': 'fresnel', 'policy': 'warn', 'call': None,
            'decomposition': 'launch_kept', 'measured_family': family,
            'transport': [4, True], 'reading': 4e-4,
            'reading_is_estimate': True, 'outside_measured_range': [],
            'predicted_window_wrap': 1e-5,
            'predicted_congruence_spread': 1e-4,
            'predicted_nonparaxial_bound': 1e-6,
            'predicted_obliquity_bound': 2e-4, 'obliquity': 0.2,
            'decomposition_reason': 'the launch kept ran: its reading is the '
                                    'smaller of the two'}

    @_fpr.records_numerics(entry='test.envelope_engagement')
    def call():
        _fpr.note_resolved(envelope_diffraction=dict(base))
        _fpr.note_guard('traced:envelope_diffraction', fired=False,
                        disposition='warn', value=base['reading'],
                        threshold=tol, message=None, mode='fresnel')
        return ENV.note_map_engagement(engaged)
    with warnings.catch_warnings(record=True) as wr:
        warnings.simplefilter('always')
        why = call()
    fp = _fpr.last_numerics_fingerprint()
    rd = fp['resolved']['envelope_diffraction']
    g = [x for x in fp['guards'] if x['guard'] == 'traced:envelope_diffraction']
    assert len(g) == 1, g
    assert rd['inverse_map_engaged'] is engaged
    if not outside:
        assert why is None and rd['measured_family'] == family
        assert rd['reading'] == base['reading'] and rd['reading_is_estimate']
        assert g[0]['fired'] is False and not wr
        return
    assert rd['measured_family'] is False
    assert rd['measured_family_by_numbers'] == family
    assert rd['outside_measured_range'] == [why] and family in why
    assert rd['reading'] == 2.0 * tol and rd['reading_is_estimate'] is False
    assert g[0]['fired'] is True and g[0]['value'] == rd['reading']
    assert len(wr) == 1 and str(wr[0].message) == rd['message']
    assert 'OUTSIDE the measured range' in rd['message'] and why in rd['message']
    assert 'NOT an estimate' in rd['message']


def test_a_refusal_with_no_eligible_alternative_stands():
    """A beam that fills a small grid: the launch off's stepped field runs
    off its edge and the resampler's guard refuses it after the transport;
    the launch kept is not eligible here (outside its measured families),
    so the guard's refusal stands, with its own diagnosis."""
    n_, dx_, w_ = 128, 2e-6, 60e-6
    X, Y = _grid(n_, dx_)
    q = (X * X + Y * Y) / w_ ** 2
    E = (np.exp(-q) * np.exp(0.3j * q * q)
         * np.exp(1j * K0 * _sphere(X, Y, -30e-3))).astype(np.complex128)
    rx = la.make_singlet(np.inf, np.inf, 20e-3, GLASS, aperture=1.0)
    rx['aperture_diameter'] = 0.95 * n_ * dx_
    with pytest.raises(ValueError, match='under-resolved') as ei:
        _traced(E, rx, dx_, carrier=-30e-3, envelope_diffraction='fresnel')
    fp = ei.value.numerics_fingerprint
    rd = fp['resolved']['envelope_diffraction']
    assert rd['decomposition'] == 'launch_off'
    assert rd['alternative']['refused'] == ENV.KEPT_NOT_ELIGIBLE
    assert [g for g in fp.get('guards', [])
            if g.get('guard') == 'resample:residual_step' and g.get('fired')]


@pytest.mark.parametrize('n_, t, c4, c6', [
    (160, 8e-3, 0.5, 0.0),    # a window the launch off fills to its edge
    (128, 4e-3, 0.0, 0.4),    # a thin plate under a sextic aberration
])
def test_a_resolved_residual_is_never_refused(n_, t, c4, c6):
    """Rows whose transported residual the resampler's guard passes (its
    measured power change well under its bar) run, whatever any estimate
    taken before the transport would say (measured: 5.6e-5 and 3.9e-5
    of the power, the guard's bar 5e-4)."""
    dx_, w_, R = (4e-6, 50e-6, -40e-3) if c4 else (3e-6, 40e-6, -60e-3)
    X, Y = _grid(n_, dx_)
    q = (X * X + Y * Y) / w_ ** 2
    E = (np.exp(-q) * np.exp(1j * (c4 * q * q + c6 * q ** 3))
         * np.exp(1j * K0 * _sphere(X, Y, R))).astype(np.complex128)
    rx = la.make_singlet(np.inf, np.inf, t, GLASS, aperture=1.0)
    rx['aperture_diameter'] = None
    o, rd = _traced(E, rx, dx_, carrier=R, envelope_diffraction='fresnel')
    fp = _fpr.last_numerics_fingerprint()
    g = [x for x in fp.get('guards', [])
         if x.get('guard') == 'resample:residual_step']
    assert g and not any(x.get('fired') for x in g)
    assert np.isfinite(o).all() and rd['decomposition'] in (
        'launch_off', 'launch_kept')


@pytest.mark.parametrize('R_car', [-18e-3, -40e-3, -120e-3, 40e-3])
def test_the_launched_fit_holds_wherever_the_beam_is(R_car):
    """A beam on a -12 mm wavefront given a carrier of another radius: with
    the launch kept, the fitted wavefront the rays follow must be the
    input's wherever the input has power (frozen inside the beam's skirt
    it cost 6e-4 at -40 mm)."""
    n_, dx_, w_ = 512, 4e-6, 60e-6
    X, Y = _grid(n_, dx_)
    E = (np.exp(-(X ** 2 + Y ** 2) / w_ ** 2)
         * np.exp(1j * K0 * _sphere(X, Y, -12e-3))).astype(np.complex128)
    rx = la.make_singlet(np.inf, np.inf, 5e-3, GLASS, aperture=1.0)
    rx['aperture_diameter'] = 0.95 * n_ * dx_
    ex = _asm_padded(E, dx_, _n(), 5e-3)
    o, rd = _traced(E, rx, dx_, carrier=R_car, envelope_diffraction='fresnel',
                    _envelope_decomposition='launch_kept')
    assert rd['decomposition'] == 'launch_kept'
    e = _err(o, ex)[0]
    assert e < MISMATCH_KEPT_BAR, e


@pytest.mark.slow
def test_a_fast_aberrated_beam_closer_to_a_focus_runs_the_launch_off():
    """Magnification 0.4 lies outside the launch kept's measured families,
    so the launch kept is not eligible and the launch off runs -- although
    the launch kept, forced, is the more accurate here: outside its
    measured range nothing says how far its reading holds.  The record and
    the warning say why; the reading covers the launch off's error."""
    r = _aberrated_plate(0.25, 2.0, mt=0.4)
    e, rd, o = r['chosen']
    assert rd['decomposition'] == 'launch_off'
    assert o.tobytes() == r['launch_off'][2].tobytes()
    assert rd['alternative']['refused'] == ENV.KEPT_NOT_ELIGIBLE
    assert 'not eligible' in rd['decomposition_reason']
    assert 'not eligible' in rd['message']
    assert e < FAST_M04_BAR, e
    assert r['launch_kept'][0] < FAST_M04_KEPT_BAR, r['launch_kept'][0]
    assert rd['reading'] >= e, (rd['reading'], e)


@pytest.mark.slow
def test_a_known_limit_the_launch_off_is_worse_than_the_released_route():
    """A known limit, pinned: a fast plate (direction cosine 0.20,
    magnification 0.6) under a quartic and a sextic aberration lies outside
    every measured family.  An explicit 'fresnel' request is honoured (the
    launch off, the launch kept not eligible), and is less accurate than the
    released route here; its warning gives its own reading and says the
    call is outside the measured range, and neither route's warning names
    the other as a remedy."""
    r = _aberrated_plate(0.20, 1.0, mt=0.6, c6=0.6)
    e, rd, _ = r['chosen']
    eg, rdg, _ = r['geometric']
    assert rd['decomposition'] == 'launch_off'
    assert rd['measured_family'] is None and not rd['reading_is_estimate']
    assert e > eg, (e, eg)
    assert e < KNOWN_LIMIT_BAR and rd['reading'] >= e, (e, rd['reading'])
    assert 'OUTSIDE the measured range' in rd['message']
    assert "envelope_diffraction='geometric'" not in rd['message']
    assert 'No remedy is named' in rdg['message']
