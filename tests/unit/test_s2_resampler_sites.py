"""Stage 2 site regressions for the ONE complex-field resampler.

Each test FAILS on the stage-2 base, where the site interpolated with the
policy named, and passes once the site goes through
lumenairy._math.field_resample.  Only names that exist on the base are
imported at module level, so a failure there is the assertion, not an
import error.

* the shared quintic's edge samples (coefficients computed with the
  prefilter's mirror boundary and sampled as if zero outside: 4.2 error on
  unit-variance data at the edge row);
* the rotationally symmetric displaced remap and the 2-D displaced remap
  (bilinear on the residual, and bilinear from the launch lattice), against
  the exact magnified field;
* the Maslov output upsample (amplitude and unit phasor interpolated
  separately with a cubic), against the full-resolution call;
* the residual-step guard in the numerics record of an entry point that
  resamples.
"""
import re
import warnings

import numpy as np
import pytest

LAM = 1.0e-6
K0 = 2.0 * np.pi / LAM


def _gauss(x, y, w, L=0.0, M=0.0, R=np.inf):
    iR = 0.0 if not np.isfinite(R) else 1.0 / R
    r2 = x * x + y * y
    return np.exp(-r2 / (w * w)) * np.exp(1j * K0 * (L * x + M * y
                                                      + 0.5 * iR * r2))


def _grid(n, dx, dy):
    x = (np.arange(n) - n / 2) * dx
    y = (np.arange(n) - n / 2) * dy
    return x, y


def test_every_sample_is_reproduced_including_the_edges():
    """Fails on the base: its shared quintic computed the coefficients with
    the prefilter's mirror boundary and sampled them as if zero outside, so
    the interpolant missed the samples near the edge.  The field is smooth
    and fills the grid (so the resampler's guard passes it)."""
    from lumenairy._math.complex_resample import complex_resample
    j, i = np.meshgrid(np.arange(32.0), np.arange(40.0), indexing='ij')
    F = (1.0 + 0.5 * np.cos(0.2 * i + 0.1 * j)) * np.exp(1j * 0.05 * j)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        z = complex_resample(F, j, i)
    assert np.max(np.abs(z - F)) < 1e-12


def _remap_fixture(n=192, step=1.0):
    dx = dy = 1.0e-6
    x, y = _grid(n, dx, dy)
    w = 0.12 * n * dx
    L = step / (K0 * dx)
    E = _gauss(x[None, :], y[:, None], w, L)
    return E, x, y, dx, dy, w, L


def test_displaced_remap_carries_a_residual_tilt_without_loss():
    """Rotationally symmetric displaced remap, uniform exit magnification 0.8
    (``h_out = 0.8 h_in``, flat eikonal): the exact exit field is
    ``1.25 E_in(1.25 x)``.  A residual tilt of 1.0 rad/px: the base's bilinear
    resample keeps 0.856 of the power (relL2 0.090); the kernel's quintic
    gives relL2 7.7e-5 and 0.99989.  (The fan starts just off axis, as the
    element's own fan does: a fan containing h = 0 exactly would read the
    0 / 0 Jacobian there.)"""
    from lumenairy.elements._lens_real import _apply_displaced_remap
    E, x, y, dx, dy, w, L = _remap_fixture()
    h_in = np.linspace(1e-9, 0.5 * len(x) * dx, 400)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = _apply_displaced_remap(E, h_in, 0.8 * h_in, LAM, dx, dy,
                                     np.zeros_like(h_in))
    X, Y = np.meshgrid(x, y)
    exact = 1.25 * _gauss(1.25 * X, 1.25 * Y, w, L)
    exact = np.where(np.hypot(X, Y) <= 0.8 * h_in[-1], exact, 0.0)
    rel = np.linalg.norm(out - exact) / np.linalg.norm(exact)
    p = (np.abs(out) ** 2).sum() / (np.abs(exact) ** 2).sum()
    assert rel < 1e-3, rel
    assert abs(p - 1.0) < 1e-3, p


def test_displaced_remap_2d_spline_carries_a_residual_tilt_without_loss(
        monkeypatch):
    """2-D displaced remap on a synthetic ray map (exit = 0.8 x launch, flat
    OPL) whose launch lattice matches the field pitch, with the spline
    selected (opt-in on both trees: the 2-D remap's default stays bilinear,
    see ``_lens_real.DISPLACED_REMAP_2D_INTERP``).  On the base the opt-in
    reached only the first of its two complex resamples (field -> launch
    points); the second (launch lattice -> field grid) stayed bilinear:
    relL2 0.062 here (0.106 with the base's bilinear default for both).
    Through the kernel, both: 3.4e-5, power 0.99995."""
    import lumenairy.elements._lens_real as LR
    from lumenairy.elements._lens_real import _apply_displaced_remap_2d
    monkeypatch.setattr(LR, 'DISPLACED_REMAP_INTERP', 'spline')
    monkeypatch.setattr(LR, 'DISPLACED_REMAP_2D_INTERP', 'spline',
                        raising=False)
    n = 160
    E, x, y, dx, dy, w, L = _remap_fixture(n=n, step=0.8)
    r_ap = 0.40 * n * dx
    ns = 129
    ax = np.linspace(-1.03 * r_ap, 1.03 * r_ap, ns)
    X0, Y0 = np.meshgrid(ax, ax)
    dstep = ax[1] - ax[0]
    ray_map = (X0, Y0, 0.8 * X0, 0.8 * Y0, np.zeros_like(X0),
               np.ones(X0.shape, bool), dstep, r_ap)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = _apply_displaced_remap_2d(E, ray_map, LAM, dx, dy)
    X, Y = np.meshgrid(x, y)
    inside = np.hypot(X, Y) <= 0.8 * r_ap * 0.95
    exact = 1.25 * _gauss(1.25 * X, 1.25 * Y, w, L)
    d = (out - exact)[inside]
    rel = np.linalg.norm(d) / np.linalg.norm(exact[inside])
    p = (np.abs(out[inside]) ** 2).sum() / (np.abs(exact[inside]) ** 2).sum()
    assert rel < 1e-3, rel
    assert abs(p - 1.0) < 2e-3, p


def test_maslov_output_upsample_matches_the_full_resolution_call():
    """The Maslov output upsample (output_subsample > 1).  Its coarse samples
    are the full-resolution call's own samples at those pixels (to 3e-16), so
    ``sub=4`` minus ``sub=1`` is the upsample's interpolation error alone.
    The base interpolated |E| and the unit phasor (cos, sin) separately with
    a cubic (not linear in the field): relL2 4.77e-4 on this focusing
    singlet; the kernel's quintic of the complex field 8.58e-5, and 6.87e-5
    with the residual read against the element's paraxial output sphere and
    one more coarse node per side.  The bar sits 3.2x under the base and
    2.2x over the measured value."""
    import lumenairy as la
    n, dx, R = 96, 6.0e-6, 0.03
    x, y = _grid(n, dx, dx)
    X, Y = np.meshgrid(x, y)
    w = 0.12 * n * dx
    E = _gauss(X, Y, w, L=0.002)
    presc = la.make_singlet(R1=R, R2=-R, d=2e-3, glass='N-BK7',
                            aperture=0.8 * n * dx)
    # the passivity guard judges this small fixture's coarse quadrature,
    # which is not what is tested here
    kw = dict(prescription=presc, wavelength=LAM, dx=dx,
              on_power_gain='ignore')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a1 = la.apply_real_lens_maslov(E, output_subsample=1, **kw)
        a4 = la.apply_real_lens_maslov(E, output_subsample=4, **kw)
    nodes = np.max(np.abs(a4[::4, ::4] - a1[::4, ::4])) / np.max(np.abs(a1))
    assert nodes < 1e-12, nodes
    rel = np.linalg.norm(a4 - a1) / np.linalg.norm(a1)
    assert rel < 1.5e-4, rel


def test_traced_and_remap_guard_is_recorded():
    """The kernel's guard lands in the numerics record of an instrumented
    entry point that resamples (here the displaced remap), with its order,
    support and predicted kept power."""
    import lumenairy as la
    from lumenairy import _fingerprint as F
    n, dx = 96, 4.0e-6
    x, y = _grid(n, dx, dx)
    E = _gauss(x[None, :], y[:, None], 0.15 * n * dx)
    presc = la.make_singlet(R1=0.04, R2=-0.04, d=2e-3, glass='N-BK7',
                            aperture=0.6 * n * dx)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with la.recording_numerics() as recs:
            la.apply_real_lens(E, prescription=presc, wavelength=LAM, dx=dx,
                               surface_model='displaced',
                               displaced_mode='remap')
    g = [r for r in F.all_guards(recs[0])
         if r['guard'] == 'resample:residual_step']
    assert g, [r['guard'] for r in F.all_guards(recs[0])]
    d = g[0]['detail']
    assert d['order'] == 5 and d['support'] == 'centred'
    # the judged value is the predicted power deficit for the remap's own
    # targets: a smooth beam (waist 14 px) is far inside the bar
    assert d['n_targets'] > 0
    assert 0.0 <= g[0]['value'] < 1e-6, g[0]['value']
    assert d['rel_l2'] < 1e-4 and not g[0].get('fired')


def test_the_remap_applies_the_element_stop_after_interpolating():
    """apply_real_lens masked its entrance stop on the INPUT grid and the
    rotationally symmetric remap then interpolated that hard edge with the
    spline.  The stop is now applied in target coordinates from each output
    sample's source point, after the interpolation: outside it the field is
    exactly zero, and inside it the field is the one the same element gives
    without the stop.  Against the same singlet with a stop 1.8x wider than
    the grid's lit disc (max over the lit samples, of the peak): 0.46 at the
    rim pixels and 1.6e-2 three pixels in at the package's round-1 head,
    9.4e-6 now (the wider stop also sizes the element's ray fan)."""
    import lumenairy as la
    n, dx = 128, 8e-6
    x, y = _grid(n, dx, dx)
    X, Y = np.meshgrid(x, y)
    E = np.exp(-(X ** 2 + Y ** 2) / (0.6 * n * dx) ** 2).astype(complex)
    kw = dict(wavelength=LAM, dx=dx, surface_model='displaced',
              displaced_mode='remap')
    presc = la.make_singlet(R1=0.05, R2=-0.05, d=2e-3, glass='N-BK7',
                            aperture=0.5 * n * dx)
    wide = la.make_singlet(R1=0.05, R2=-0.05, d=2e-3, glass='N-BK7',
                           aperture=0.9 * n * dx)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = la.apply_real_lens(E, prescription=presc, **kw)
        free = la.apply_real_lens(E, prescription=wide, **kw)
    a = np.abs(out)
    pk = a.max()
    lit = a > 0
    err = np.abs(out - free)[lit].max() / pk
    assert err < 1e-4, err
    # and the lit region is the stop's image: a disc
    r = np.hypot(X, Y)
    assert r[lit].max() < r[~lit].min() + 1.5 * dx


def test_the_remap_stop_leaves_the_interior_untouched():
    """Remap-then-mask: the samples inside the stop's image are bit for bit
    the samples of the same remap without a stop; mask-then-remap carried
    the spline's response to the stop edge inwards."""
    from lumenairy.elements._lens_real import _apply_displaced_remap
    n = 160
    E, x, y, dx, dy, w, L = _remap_fixture(n=n, step=0.3)
    E = np.exp(-(np.add.outer(y ** 2, x ** 2)) / (0.5 * n * dx) ** 2) * E
    h_in = np.linspace(1e-9, 0.5 * n * dx, 400)
    r_stop = 0.3 * n * dx
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        free = _apply_displaced_remap(E, h_in, 0.8 * h_in, LAM, dx, dy,
                                      np.zeros_like(h_in))
        stopped = _apply_displaced_remap(E, h_in, 0.8 * h_in, LAM, dx, dy,
                                         np.zeros_like(h_in),
                                         stop_radius=r_stop)
    lit = stopped != 0
    assert np.array_equal(stopped[lit], free[lit])
    X, Y = np.meshgrid(x, y)
    src_r = 1.25 * np.hypot(X, Y)
    assert np.all(stopped[src_r > r_stop * (1 + 1e-9)] == 0)
    assert np.all(lit[src_r < r_stop * (1 - 1e-6)])


def test_maslov_output_upsample_never_extrapolates_a_grid_filling_beam():
    """A beam that fills the grid: the fine grid reaches (sub - 1) samples
    past the stride grid's last node, where the base continued the coarse
    field by its edge sample (and the first stage-2 head did the same).  One
    more coarse node per side now covers that band, and the spline reads the
    residual against the element's own paraxial output sphere.  Against the
    full-resolution call, sub-sampling 4 (relative L2):

        overall    base 6.66e-2   first stage-2 head 6.57e-2   now 2.32e-2
        interior   base 3.32e-2                      3.20e-2       2.28e-2
        edge band  base 0.552                        0.548         0.048

    The coarse output is aliased in its own samples here, which the guard
    under-predicts (a known limit), so the measurement runs under 'ignore'.
    (The grid-filling input also rings at the input read's grid edge, the
    same in both calls, so the difference is the upsample's.)"""
    import lumenairy as la
    n, dx, sub = 64, 8.0e-6, 4
    x, y = _grid(n, dx, dx)
    X, Y = np.meshgrid(x, y)
    E = _gauss(X, Y, 0.45 * n * dx).astype(complex)
    presc = la.make_singlet(R1=0.05, R2=-0.05, d=2e-3, glass='N-BK7',
                            aperture=2.5 * n * dx)
    # The chart is stated as the field-sized one (the statistic the element
    # itself computes, so bit for bit the chart these numbers were measured
    # on): the subject is the output upsample, and by default a chart this
    # narrow at the exit plane is now widened to four Fresnel widths of the
    # kernel, which moves the coarse field this measurement was made on.
    from lumenairy.elements.lenses_maslov import _measured_input_na
    kw = dict(prescription=presc, wavelength=LAM, dx=dx,
              on_power_gain='ignore', on_aperture_spill='ignore',
              input_na=_measured_input_na(E, LAM, dx, dx, n)[0])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a1 = la.apply_real_lens_maslov(E, output_subsample=1,
                                       on_resample='ignore', **kw)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a4 = la.apply_real_lens_maslov(E, output_subsample=sub,
                                       on_resample='ignore', **kw)
    edge = np.zeros((n, n), bool)
    edge[:, -sub:] = True
    edge[-sub:, :] = True
    d = a4 - a1

    def rel(m):
        return np.linalg.norm(d[m]) / np.linalg.norm(a1[m])
    assert rel(np.ones_like(edge)) < 0.04, rel(np.ones_like(edge))
    assert rel(~edge) < 0.03, rel(~edge)
    assert rel(edge) < 0.15, rel(edge)


# ---------------------------------------------------------------------------
# round 3
# ---------------------------------------------------------------------------
def _resample_guards(recs):
    from lumenairy import _fingerprint as F
    out = []
    for r in recs:
        out += [q for q in F.all_guards(r)
                if q['guard'] == 'resample:residual_step']
    return out


def _decentred_singlet(dec):
    return {'wavelength': LAM, 'aperture_diameter': 10e-3, 'surfaces': [
        {'radius': 51.68e-3, 'thickness': 5e-3, 'glass_before': 'air',
         'glass_after': 'N-BK7', 'semi_diameter': 6e-3, 'decenter': dec,
         'tilt': (0.0, 0.0)},
        {'radius': -51.68e-3, 'thickness': 0.0, 'glass_before': 'N-BK7',
         'glass_after': 'air', 'semi_diameter': 6e-3}],
        'thicknesses': [5e-3], 'stop_index': 0}


def test_an_explicit_on_resample_reaches_the_2d_remap(monkeypatch):
    """The 2-D displaced remap's legacy bilinear route (the field sampled at
    the launch points and resampled off the lattice) is judged like every
    other resample: an explicit on_resample='warn' warns, and with nothing
    passed the default refuses.  On the round-2 head a hard-coded 'ignore'
    overrode both: a decentred singlet with a 1.0 rad/px residual tilt
    recorded 0.0895 and 0.0432 fired with disposition 'ignore' and no
    warning."""
    import lumenairy as la
    import lumenairy.elements._lens_real as LR
    monkeypatch.setattr(LR, 'DISPLACED_REMAP_2D_INTERP', 'bilinear')
    n, dx = 192, 64e-6
    x, y = _grid(n, dx, dx)
    X, Y = np.meshgrid(x, y)
    E = (np.exp(-(X ** 2 + Y ** 2) / (3e-3) ** 2)
         * np.exp(1j * (1.0 / dx) * X)).astype(complex)
    presc = _decentred_singlet((0.3e-3, 0.0))
    kw = dict(prescription=presc, wavelength=LAM, dx=dx,
              surface_model='displaced')
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        with la.recording_numerics() as recs:
            la.apply_real_lens(E, on_resample='warn', **kw)
    fired = [q for q in _resample_guards(recs) if q.get('fired')]
    assert fired and all(q.get('disposition') == 'warn' for q in fired), \
        [(q['value'], q.get('disposition')) for q in fired]
    assert any('under-resolved' in str(m.message) for m in rec)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='under-resolved'):
            la.apply_real_lens(E, **kw)


def _upsample_stage(C, presc, xc, dxc, n_up):
    """The Maslov element's output-upsample stage on a coarse field ``C``:
    the reference it decides, the kernel's spline, the fine lattice."""
    from lumenairy._math import field_resample as FR
    import lumenairy.elements.lenses_maslov as LM
    if hasattr(LM, '_maslov_output_reference'):
        ref = LM._maslov_output_reference(presc, LAM, 0.0, 1.0, None)
    else:                                   # the round-2 stage read the field
        ref = LM._maslov_output_sphere(
            presc, LAM, 0.0, 1.0, FR.quadratic_reference,
            FR.residual_step_report, C, xc[0], xc[0], dxc, dxc, 5)
    ax = np.arange(n_up) / 4.0
    fs = FR.prepare_field_spline(C, dx=dxc, x0=xc[0], y0=xc[0], reference=ref,
                                 extend='edge', on_undersampled='ignore')
    return FR.sample_field_spline_grid(fs, ax, ax)


def test_the_maslov_upsample_is_linear_in_the_field():
    """The upsample's reference is decided from the element alone (the ABCD
    output sphere), never by comparing predictions on the field: the round-2
    stage chose the sphere for one beam but not for another or for their
    sum, and superposition failed by 1.2e-2."""
    import lumenairy as la
    presc = la.make_singlet(R1=0.03, R2=-0.03, d=2e-3, glass='N-BK7',
                            aperture=2e-3)
    nc, dxc = 40, 24e-6
    xc = (np.arange(nc) - nc / 2) * dxc
    Xc, Yc = np.meshgrid(xc, xc)
    C1 = (np.exp(-(Xc ** 2 + Yc ** 2) / (0.25e-3) ** 2)
          * np.exp(-1j * K0 * (Xc ** 2 + Yc ** 2) / (2 * 0.03)))
    C2 = (0.7 * np.exp(-((Xc - 0.1e-3) ** 2 + Yc ** 2) / (0.2e-3) ** 2)
          * np.exp(1j * K0 * 0.004 * Xc))
    a = _upsample_stage(C1 + C2, presc, xc, dxc, 4 * nc)
    b = _upsample_stage(C1, presc, xc, dxc, 4 * nc)
    c = _upsample_stage(C2, presc, xc, dxc, 4 * nc)
    assert np.linalg.norm(a - b - c) / np.linalg.norm(a) < 1e-12


def test_the_maslov_input_read_keeps_a_tilted_beam():
    """The Maslov element read its input bilinearly at the ray entrance
    points: a beam tilted by 1.0 rad per input sample came out with 0.84 -
    0.89 of the power of the exact read (four integrators).  The read now
    goes through the one resampler (order 5, no reference without a
    carrier, entrance stop after the read): the tilted beam keeps the
    untilted one's power to 1e-3, and the read is linear in the field."""
    import lumenairy as la
    n, dx = 96, 6.0e-6
    x, y = _grid(n, dx, dx)
    X, Y = np.meshgrid(x, y)
    w = 0.12 * n * dx
    presc = la.make_singlet(R1=0.03, R2=-0.03, d=2e-3, glass='N-BK7',
                            aperture=0.8 * n * dx)
    kw = dict(prescription=presc, wavelength=LAM, dx=dx,
              integration_method='stationary_phase', on_power_gain='ignore')
    p = {}
    for t in (0.0, 1.0):
        E = np.exp(-(X ** 2 + Y ** 2) / w ** 2) * np.exp(1j * t * X / dx)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = la.apply_real_lens_maslov(E.astype(complex), **kw)
        p[t] = float(np.sum(np.abs(out) ** 2))
    assert abs(p[1.0] / p[0.0] - 1.0) < 1e-3, p[1.0] / p[0.0]
    from lumenairy.elements.lenses_maslov import _maslov_input_reader
    E1 = np.exp(-(X ** 2 + Y ** 2) / w ** 2) * np.exp(1j * 0.7 * X / dx)
    E2 = 0.5 * np.exp(-((X - 2 * w / 3) ** 2 + Y ** 2) / w ** 2)
    rng = np.random.default_rng(4)
    sx = rng.uniform(-0.3, 0.3, 500) * n * dx
    sy = rng.uniform(-0.3, 0.3, 500) * n * dx

    def read(E):
        return _maslov_input_reader(E.astype(complex), dx, dx, LAM, None,
                                    0.4 * n * dx, 'ignore', np)(sx, sy)
    a, b, c = read(E1 + E2), read(E1), read(E2)
    assert np.linalg.norm(a - b - c) / np.linalg.norm(a) < 1e-12


@pytest.mark.parametrize('interp', ['bilinear', None])
def test_the_remap_reads_past_the_grid_are_charged(interp, monkeypatch):
    """Rotationally symmetric remap, exit magnification 0.8, on a beam that
    is 0.4 of peak at the grid edge: the outer exit samples read their input
    up to 1.25 x the grid's half-width, outside the sampled field, where the
    resample returns 0.  Up to round 3 the guard counted only targets inside
    the last sample (predicted 1.3e-4 for the bilinear read, which passed);
    now every target outside is charged against the nearest edge sample.
    Predicted within a factor 2 of the deficit measured against the exact
    magnified beam, and refused by default with that cause named."""
    import lumenairy._math.field_resample as FR
    import lumenairy.elements._lens_real as LR
    if interp is not None:
        monkeypatch.setattr(LR, 'DISPLACED_REMAP_INTERP', interp)
    n, dx = 128, 1.0e-6
    x, y = _grid(n, dx, dx)
    X, Y = np.meshgrid(x, y)
    w = 0.5 * n * dx / np.sqrt(-np.log(0.4))        # 0.4 of peak at the edge
    E = np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(complex)
    h_in = np.linspace(1e-9, 0.75 * n * dx, 400)
    args = (E, h_in, 0.8 * h_in, LAM, dx, dx, np.zeros_like(h_in))
    with pytest.raises(ValueError, match='outside the sampled field'):
        LR._apply_displaced_remap(*args)
    seen = []
    orig = FR._judge_report

    def spy(fs, rep):
        seen.append(dict(rep))
        return orig(fs, rep)
    monkeypatch.setattr(FR, '_judge_report', spy)
    with FR.policy_scope('ignore'):
        out = LR._apply_displaced_remap(*args)
    exact = 1.25 * np.exp(-((1.25 * X) ** 2 + (1.25 * Y) ** 2) / w ** 2)
    exact = np.where(np.hypot(X, Y) <= 0.8 * h_in[-1], exact, 0.0)
    meas = 1.0 - float(np.sum(np.abs(out) ** 2) / np.sum(exact ** 2))
    pred = seen[-1]['deficit']
    assert meas > 1e-2, meas
    assert 0.5 < pred / meas < 2.0, (pred, meas)


# ---------------------------------------------------------------------------
# round 3, R4: the 2-D displaced remap reads the field at the inverted launch
# coordinate
# ---------------------------------------------------------------------------
def _plate_2d(tx=4e-3, t=5e-3):
    return {'wavelength': LAM, 'aperture_diameter': 4e-3, 'surfaces': [
        {'radius': float('inf'), 'thickness': t, 'glass_before': 'air',
         'glass_after': 'N-BK7', 'semi_diameter': 3e-3, 'tilt': (tx, 0.0)},
        {'radius': float('inf'), 'thickness': 0.0, 'glass_before': 'N-BK7',
         'glass_after': 'air', 'semi_diameter': 3e-3}],
        'thicknesses': [t], 'stop_index': 0}


def _remap_2d(E, presc, dx, n_side):
    import lumenairy.elements._lens_real as LR
    from lumenairy._math.field_resample import policy_scope
    rm = LR._build_displaced_ray_map_2d(
        presc['surfaces'], presc['thicknesses'], LAM,
        presc['aperture_diameter'] / 2.0, n_side=n_side)
    with policy_scope('ignore'):
        return np.asarray(LR._apply_displaced_remap_2d(E.copy(), rm, LAM, dx,
                                                       dx)), rm


def _affine(U, V, F):
    A = np.column_stack([U.ravel(), V.ravel(), np.ones(U.size)])
    c, *_ = np.linalg.lstsq(A, np.asarray(F).ravel(), rcond=None)
    return c


def test_the_2d_remap_carries_a_residual_tilt_against_the_closed_form():
    """A tilted plane-parallel plate maps the pupil affinely with a linear
    OPL, so the exit field has a closed form,
    E_in(M^-1 (r - b)) / sqrt|det M| exp(i k0 OPL).  A smooth beam with a
    residual tilt of 1.0 rad per input sample: the former route (the field
    sampled at the launch points and resampled off the launch lattice, both
    bilinear) came out with relative L2 0.24 and 0.60 of the power over the
    lit core; read at the inverted launch coordinate it is 1.0e-4 and
    0.9998."""
    n, dx = 256, 16e-6
    p = _plate_2d()
    x, y = _grid(n, dx, dx)
    X, Y = np.meshgrid(x, y)
    w = 0.6e-3

    def ein(xx, yy):
        return ((1.0 + 0.2 * xx / w + 0.1 * yy / w)
                * np.exp(-(xx * xx + yy * yy) / w ** 2)
                * np.exp(1j * 1.0 * xx / dx))
    E, rm = _remap_2d(ein(X, Y), p, dx, 181)
    X0, Y0, XO, YO, OPL = rm[0], rm[1], rm[2], rm[3], rm[4]
    cx, cy, co = _affine(X0, Y0, XO), _affine(X0, Y0, YO), _affine(X0, Y0, OPL)
    M = np.array([[cx[0], cx[1]], [cy[0], cy[1]]])
    Mi = np.linalg.inv(M)
    U = Mi[0, 0] * (X - cx[2]) + Mi[0, 1] * (Y - cy[2])
    V = Mi[1, 0] * (X - cx[2]) + Mi[1, 1] * (Y - cy[2])
    want = (ein(U, V) / np.sqrt(abs(float(np.linalg.det(M))))
            * np.exp(1j * K0 * (co[0] * U + co[1] * V)))
    core = np.hypot(U, V) < 1.4e-3
    z = np.vdot(want[core], E[core])
    got = E[core] * np.conj(z / abs(z))
    rel = np.linalg.norm(got - want[core]) / np.linalg.norm(want[core])
    pw = np.sum(np.abs(got) ** 2) / np.sum(np.abs(want[core]) ** 2)
    assert rel < 5e-4, rel
    assert abs(pw - 1.0) < 1e-3, pw


def test_the_2d_remap_does_not_move_with_the_launch_lattice():
    """The launch lattice is no longer in the field's path, only in the
    smooth Jacobian factor and OPL: on the decentred singlet the answer at
    lattices 91 and 181 differs from 361 by 2.0e-4 and 5.3e-5 of the peak;
    the former route moved by 0.47 of the peak."""
    n, dx = 512, 8e-6
    x, y = _grid(n, dx, dx)
    X, Y = np.meshgrid(x, y)
    E0 = np.exp(-(X ** 2 + Y ** 2) / (3e-3) ** 2).astype(complex)
    p = _decentred_singlet((0.6e-3, 0.0))
    ref, _ = _remap_2d(E0, p, dx, 361)
    pk = np.abs(ref).max()
    for ns in (91, 181):
        got, _ = _remap_2d(E0, p, dx, ns)
        both = (np.abs(ref) > 0) & (np.abs(got) > 0)
        z = np.vdot(ref[both], got[both])
        d = np.abs(got[both] * np.conj(z / abs(z)) - ref[both]).max() / pk
        assert d < 1e-3, (ns, d)


def test_the_2d_remap_reads_an_affine_opl_exactly_at_any_lattice():
    """A tilted plate's exit map is affine and its OPL linear, so the
    answer must not depend on the launch lattice at all.  The OPL is read off
    the lattice by a cubic spline, whose constant extension past the lattice
    is a slope kink: with the plate's plane OPL read as it was, lattice 91
    against 361 differed by 9.2e-3 of the peak at the rim; with the best-fit
    plane taken out before the spline and put back exactly, 1.1e-11."""
    n, dx = 256, 16e-6
    x, y = _grid(n, dx, dx)
    X, Y = np.meshgrid(x, y)
    E0 = ((1.0 + 0.3 * X / (n * dx)) + 0j).astype(complex)
    p = _plate_2d()
    ref, _ = _remap_2d(E0, p, dx, 361)
    got, _ = _remap_2d(E0, p, dx, 91)
    both = (np.abs(ref) > 0) & (np.abs(got) > 0)
    assert both.sum() > 0.5 * both.size
    z = np.vdot(ref[both], got[both])
    d = np.abs(got[both] * np.conj(z / abs(z)) - ref[both]).max()
    assert d / np.abs(ref).max() < 1e-9, d / np.abs(ref).max()


def _synthetic_ray_map(mapper, n_side=181, r_ap=0.40 * 160 * 1e-6):
    ax = np.linspace(-1.03 * r_ap, 1.03 * r_ap, n_side)
    X0, Y0 = np.meshgrid(ax, ax)
    XO, YO = mapper(X0, Y0)
    return (X0, Y0, XO, YO, np.zeros_like(X0), np.ones(X0.shape, bool),
            ax[1] - ax[0], r_ap)


def test_the_2d_remap_refuses_a_folding_launch_map():
    """A launch->exit map r_out = r (1 - a r^2) that folds inside the
    aperture is not invertible: the default route refuses (the field at a
    folded exit point is a sum over branches).  It used to return 0.59 of
    the power, silently.  A monotonic aberrated map (pincushion,
    r_out = r (1 + b r^2)) is invertible and is not refused.  (Its strength
    was b = 3 / r_ap^2 until the Jacobian floor: that map compresses the
    beam's centre to 0.215 of the lit median and is wrong by 6.8e-4 of
    the power at this lattice, so it is now refused, rightly.)"""
    import lumenairy.elements._lens_real as LR
    from lumenairy._math.field_resample import policy_scope
    n, dx = 160, 1e-6
    x, y = _grid(n, dx, dx)
    X, Y = np.meshgrid(x, y)
    E = np.exp(-(X ** 2 + Y ** 2) / (0.12 * n * dx) ** 2).astype(complex)
    r_ap = 0.40 * n * dx
    a = 1.0 / (3.0 * (0.5 * r_ap) ** 2)

    def fold(p, q):
        r2 = p * p + q * q
        return p * (1 - a * r2), q * (1 - a * r2)

    def mono(p, q):
        r2 = (p * p + q * q) * 0.5 / r_ap ** 2
        return p * (1 + r2), q * (1 + r2)
    with policy_scope('ignore'):
        with pytest.raises(ValueError, match='folds inside the aperture'):
            LR._apply_displaced_remap_2d(E.copy(), _synthetic_ray_map(fold),
                                         LAM, dx, dx)
        out = LR._apply_displaced_remap_2d(E.copy(), _synthetic_ray_map(mono),
                                           LAM, dx, dx)
    assert np.all(np.isfinite(out)) and np.abs(out).max() > 0


def _remap_power(mapper, n_side=181):
    """Power out / power in (inside the aperture) of the 2-D remap of a
    Gaussian of 1/e radius 0.3 of the aperture through a synthetic launch
    map, at the default ('inverse') route."""
    import lumenairy.elements._lens_real as LR
    from lumenairy._math.field_resample import policy_scope
    n, dx = 160, 1e-6
    x, y = _grid(n, dx, dx)
    X, Y = np.meshgrid(x, y)
    r_ap = 0.40 * n * dx
    E = np.exp(-(X ** 2 + Y ** 2) / (0.3 * r_ap) ** 2).astype(complex)
    with policy_scope('ignore'):
        out = LR._apply_displaced_remap_2d(
            E.copy(), _synthetic_ray_map(mapper, n_side=n_side), LAM, dx, dx)
    return (np.sum(np.abs(out) ** 2)
            / np.sum(np.abs(E[np.hypot(X, Y) <= r_ap]) ** 2))


@pytest.mark.parametrize('between_nodes', [False, True])
def test_the_2d_remap_refuses_a_jacobian_that_touches_zero(between_nodes):
    """x -> xc + (x - xc)^3 / (3 L^2): the Jacobian falls to zero at xc,
    inside the beam, without changing sign, so the fold test did not see
    it, and the remap returned 1.058 / 0.905 of the power (zero on / between
    lattice nodes) with a peak 2.8 / 2.3 times the input's.  Its Jacobian,
    where the light is, falls to 1e-4 - 3e-3 of its median, below the
    near-zero threshold (0.055): refused outright."""
    r_ap = 0.40 * 160 * 1e-6
    xc = 0.3 * r_ap + (0.5 * 2.06 * r_ap / 180 if between_nodes else 0.0)
    lw = 0.5 * r_ap
    with pytest.raises(ValueError, match="Jacobian falls to"):
        _remap_power(lambda p, q: (xc + (p - xc) ** 3 / (3 * lw ** 2), q))


@pytest.mark.parametrize('n_side', [91, 181, 361])
@pytest.mark.parametrize('c', [0.2, 0.3])
def test_the_2d_remap_returns_maps_monotonic_over_the_aperture(c, n_side):
    """r -> r (1 - c (r / r_ap)^2) folds only OUTSIDE the aperture (at 1.29
    / 1.05 r_ap).  The inversion strayed into the fan's corners, beyond the
    fold, and the non-convergence check refused both maps (176 / 340
    points "inside the aperture" that did not invert).  Bounded to the
    kept aperture's launch region, it inverts them: the power is kept
    within the bar."""
    r_ap = 0.40 * 160 * 1e-6

    def mapper(p, q):
        f = 1 - c * (p * p + q * q) / r_ap ** 2
        return p * f, q * f
    assert abs(_remap_power(mapper, n_side) - 1.0) < 5e-4


@pytest.mark.parametrize('fold', ['radial 0.7', 'radial 0.95', 'x only 0.7'])
def test_the_2d_remap_still_refuses_folds_inside_the_aperture(fold):
    """The bounded inversion does not hide a fold inside the aperture."""
    r_ap = 0.40 * 160 * 1e-6
    rf = float(fold.split()[-1])
    a = 1.0 / (3.0 * (rf * r_ap) ** 2)
    if fold.startswith('radial'):
        def mapper(p, q):
            f = 1 - a * (p * p + q * q)
            return p * f, q * f
    else:
        def mapper(p, q):
            return p * (1 - a * p * p), q
    with pytest.raises(ValueError, match='folds inside the aperture'):
        _remap_power(mapper)


def _closed_form_check(mapper, beam, n_side, policy):
    """The 2-D remap of ``beam`` through a synthetic launch map at the
    given disposition, and its power change against the closed form
    E(x) = E_in(x0(x)) / sqrt|det J(x0)| (x0 the inverse map), relative to
    the input power in the aperture (grid 200 x 1 um, aperture 0.4 of the
    grid)."""
    import lumenairy.elements._lens_real as LR
    from lumenairy._math.field_resample import policy_scope
    n, dx = 200, 1e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    r_ap = 0.40 * n * dx
    u, v, h = X.copy(), Y.copy(), 1e-9
    for _ in range(60):
        fx, fy = mapper(u, v)
        ax_, cx_ = [(a - b) / h for a, b in zip(mapper(u + h, v), (fx, fy))]
        bx_, dx_ = [(a - b) / h for a, b in zip(mapper(u, v + h), (fx, fy))]
        det = ax_ * dx_ - bx_ * cx_
        u, v = (u + (dx_ * (X - fx) - bx_ * (Y - fy)) / det,
                v + (-cx_ * (X - fx) + ax_ * (Y - fy)) / det)
    fx, fy = mapper(u, v)
    inside = ((u * u + v * v <= r_ap ** 2)
              & (np.hypot(X - fx, Y - fy) < 1e-12))
    exact = np.where(inside, beam(u, v) / np.sqrt(np.abs(det)), 0.0)
    E = beam(X, Y).astype(complex)
    with policy_scope(policy):
        out = LR._apply_displaced_remap_2d(
            E, _synthetic_ray_map(mapper, n_side=n_side, r_ap=r_ap), LAM,
            dx, dx)
    pin = np.sum(np.abs(E[np.hypot(X, Y) <= r_ap]) ** 2)
    return (np.sum(np.abs(out) ** 2) - np.sum(np.abs(exact) ** 2)) / pin


_R_AP_200 = 0.40 * 200 * 1e-6


def _barrel(c):
    def m(p, q):
        f = 1 - c * (p * p + q * q) / _R_AP_200 ** 2
        return p * f, q * f
    return m


@pytest.mark.parametrize('case', ['barrel 0.3, beam bright at the rim',
                                  'barrel 0.3, beam off axis',
                                  'x barrel 0.3, y pincushion 0.15'])
def test_the_2d_remap_returns_smooth_compressing_maps(case):
    """Three smooth compressing maps the remap represents within 1.3e-4 of
    the closed form, whose Jacobian where the light is falls to 0.115 -
    0.15 of its median: a ratio floor (0.245) refused them.  The gate now
    predicts the lattice's own error (below the bar here) and they return
    at the default disposition, the power within the bar."""
    r = _R_AP_200
    if case.startswith('barrel 0.3, beam bright'):
        mapper = _barrel(0.3)

        def beam(a, b):
            return np.exp(-(a ** 2 + b ** 2) / (0.9 * r) ** 2)
    elif case.startswith('barrel 0.3, beam off'):
        mapper = _barrel(0.3)

        def beam(a, b):
            return np.exp(-((a - 0.55 * r) ** 2 + b ** 2) / (0.25 * r) ** 2)
    else:
        def mapper(p, q):
            return p * (1 - 0.3 * (p / r) ** 2), q * (1 + 0.15 * (q / r) ** 2)

        def beam(a, b):
            return np.exp(-(a ** 2 + b ** 2) / (0.9 * r) ** 2)
    assert abs(_closed_form_check(mapper, beam, 181, 'error')) < 5e-4


def test_a_near_zero_jacobian_is_refused_whatever_the_lattice():
    """A dip J = 0.01 + (x - xc)^2 / L^2 through the beam: the remap's
    error depends on where the zero sits within a launch cell (-3.3e-3
    with the zero on a node, +1.2e-4 half a cell off, at a 361 lattice,
    where the lattice's own error estimate reads about 2e-4 for both).
    Refused outright, even at the 361 lattice."""
    r = _R_AP_200
    xc, lw = 0.3 * r, 0.5 * r

    def beam(a, b):
        return np.exp(-(a ** 2 + b ** 2) / (0.3 * r) ** 2)
    with pytest.raises(ValueError, match="Jacobian falls to"):
        _closed_form_check(
            lambda p, q: (xc + (p - xc) * (0.01 + (p - xc) ** 2
                                           / (3 * lw ** 2)), q),
            beam, 361, 'ignore')


def test_a_coarse_lattice_refusal_names_the_finer_lattice():
    """r (1 - 0.3 (r / r_ap)^2) with a beam bright at the rim: at a 91
    launch lattice the lattice's Jacobian is off by a predicted +1.4e-3 of
    the power (measured +1.3e-3 against the closed form) and the default
    refuses, naming a finer displaced_n_side; at 181 (predicted 3.6e-4,
    measured 7e-5) it returns."""
    r = _R_AP_200

    def beam(a, b):
        return np.exp(-(a ** 2 + b ** 2) / (0.9 * r) ** 2)
    with pytest.raises(ValueError, match=r"displaced_n_side=\.\.\.\), now 91"):
        _closed_form_check(_barrel(0.3), beam, 91, 'error')
    assert abs(_closed_form_check(_barrel(0.3), beam, 181, 'error')) < 5e-4


def _swirled_barrel(c, a0):
    """A swirl (rotation a0 (r / r_ap)^2) composed with a barrel c:
    invertible, det J > 0 over the aperture."""
    r = _R_AP_200

    def m(p, q):
        r2 = (p * p + q * q) / r ** 2
        a = a0 * r2
        s_ = 1 - c * r2
        return (s_ * (p * np.cos(a) - q * np.sin(a)),
                s_ * (p * np.sin(a) + q * np.cos(a)))
    return m


def _swirl_holes(mapper, beam, n_side):
    """(power change against the closed form, hole pixels): pixels inside
    0.95 of the aperture's image where the remap returns exactly 0 while
    the closed form is above 1e-3 of its peak."""
    import lumenairy.elements._lens_real as LR
    from lumenairy._math.field_resample import policy_scope
    n, dx = 200, 1e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    r_ap = _R_AP_200
    u, v, h = X.copy(), Y.copy(), 1e-10
    for _ in range(80):
        fx, fy = mapper(u, v)
        ax_, cx_ = [(a - b) / h for a, b in zip(mapper(u + h, v), (fx, fy))]
        bx_, dx_ = [(a - b) / h for a, b in zip(mapper(u, v + h), (fx, fy))]
        det = ax_ * dx_ - bx_ * cx_
        u, v = (u + (dx_ * (X - fx) - bx_ * (Y - fy)) / det,
                v + (-cx_ * (X - fx) + ax_ * (Y - fy)) / det)
    fx, fy = mapper(u, v)
    ok = ((u * u + v * v <= (0.95 * r_ap) ** 2)
          & (np.hypot(X - fx, Y - fy) < 1e-12))
    exact = np.where(ok, beam(u, v) / np.sqrt(np.abs(det)), 0.0)
    with policy_scope('error'):
        out = LR._apply_displaced_remap_2d(
            beam(X, Y).astype(complex),
            _synthetic_ray_map(mapper, n_side=n_side, r_ap=r_ap), LAM, dx, dx)
    hole = ok & (np.abs(out) == 0) & (np.abs(exact) > 1e-3 * np.abs(exact).max())
    pch = (np.sum(np.abs(out[ok]) ** 2) / np.sum(np.abs(exact[ok]) ** 2)
           - 1.0)
    return pch, int(hole.sum())


@pytest.mark.parametrize('case', ['swirl 1.5, barrel 0.2, small beam, 181',
                                  'swirl 1.5, barrel 0.2, small beam, 513',
                                  'swirl 1.2, barrel 0.25, rim beam, 361'])
def test_an_invertible_swirl_leaves_no_holes(case):
    """A swirl composed with a barrel is invertible over the aperture, but
    the global affine seed sits far from the answer and the inversion
    stalled for thousands of field points; each stalled iterate, projected
    onto the search region's rim beyond the aperture, was read as "outside
    the aperture" and cut, silently: 7.6k - 7.9k pixels carrying 8.4e-2 of
    the power returned as 0 (up to 0.82 of peak and 0.34 of the power with
    a rim-bright beam).  Stragglers now restart from their nearest
    converged neighbour, and whether a point lies inside the aperture's
    image is decided against the mapped aperture rim: no hole, the power
    within the bar of the closed form."""
    r = _R_AP_200
    c, a0 = (0.2, 1.5) if case.startswith('swirl 1.5') else (0.25, 1.2)
    w = 0.35 if 'small' in case else 0.9

    def beam(a, b):
        return np.exp(-(a ** 2 + b ** 2) / (w * r) ** 2)
    pch, holes = _swirl_holes(_swirled_barrel(c, a0), beam,
                              int(case.split()[-1]))
    assert holes == 0
    assert abs(pch) < 5e-4, pch


def test_points_that_stay_unconverged_inside_the_image_refuse(monkeypatch):
    """Points inside the aperture's image that have no converged solution
    are counted and refused above the power threshold; where a stalled
    search ended never decides they are outside.  Forced here with one
    Newton sweep and no re-seeding: the call refuses instead of returning
    with holes."""
    import lumenairy.elements._lens_real as LR
    r = _R_AP_200
    monkeypatch.setattr(LR, '_DISP_REMAP_2D_INV_MAX_ITERS', 1)
    monkeypatch.setattr(LR, '_DISP_REMAP_2D_INV_RESEED_ROUNDS', 0,
                        raising=False)

    def beam(a, b):
        return np.exp(-(a ** 2 + b ** 2) / (0.35 * r) ** 2)
    with pytest.raises(ValueError, match='did not invert'):
        _swirl_holes(_swirled_barrel(0.2, 1.5), beam, 181)


@pytest.mark.parametrize('n_side', [181, 361])
def test_image_membership_comes_from_the_mapped_rim_not_the_search(n_side):
    """Whether a field point with no converged solution lies inside the
    kept aperture's image is decided from the point alone, against the
    forward-mapped aperture rim -- a stalled search projected onto the
    search region's rim (beyond r_ap) must not make it "outside".  On the
    swirled barrel whose inversion stalled for thousands of points: every
    image of a launch point at 0.98 r_ap is inside, every image of one at
    1.02 r_ap is outside, whatever a search reached."""
    import lumenairy.elements._lens_real as LR
    r = _R_AP_200
    mapper = _swirled_barrel(0.2, 1.5)
    rm = _synthetic_ray_map(mapper, n_side=n_side, r_ap=r)
    X0, Y0, XO, YO, _opl, _alive, dstep, r_ap = rm
    th = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    for rho, want in ((0.98, True), (1.02, False)):
        px, py = mapper(rho * r * np.cos(th), rho * r * np.sin(th))
        got = LR._inside_mapped_rim(XO, YO, float(X0[0, 0]),
                                    float(Y0[0, 0]), dstep, r_ap, px, py)
        assert bool(np.all(got == want)), (rho, int(np.sum(got != want)))


def test_a_search_stalled_on_the_bound_inside_the_image_refuses(monkeypatch):
    """A field point whose search stalled and was projected onto the search
    bound (beyond r_ap) but whose target lies inside the aperture's image
    is unconverged-INSIDE, never "outside the aperture".  With the full
    Newton sweep and no re-seeding, the swirled barrel leaves thousands of
    such points (they were cut silently: 7.6k hole pixels carrying 8.4e-2
    of the power); classified as inside, they are counted and the call
    refuses instead of returning with holes."""
    import lumenairy.elements._lens_real as LR
    r = _R_AP_200
    monkeypatch.setattr(LR, '_DISP_REMAP_2D_INV_RESEED_ROUNDS', 0,
                        raising=False)

    def beam(a, b):
        return np.exp(-(a ** 2 + b ** 2) / (0.35 * r) ** 2)
    with pytest.raises(ValueError, match='did not invert'):
        _swirl_holes(_swirled_barrel(0.2, 1.5), beam, 181)


def _multi_chain_beams_past_the_grid(congruence_workers):
    """Two congruences, one of them read outside its 1.5 mm grid, through the
    multi-congruence chain: the resampler's outside charge fires in the
    congruence's own chain."""
    import lumenairy as la
    n, dx, wl = 128, 12e-6, 1.31e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=1.2e-3)
    E0 = np.exp(-(X ** 2 + Y ** 2) / (0.2e-3) ** 2).astype(complex)
    E1 = np.exp(-((X - 2e-3) ** 2 + Y ** 2) / (0.2e-3) ** 2).astype(complex)
    congr = [{'field': E0, 'carrier': float('inf'), 'name': 'c0'},
             {'field': E1, 'carrier': float('inf'), 'name': 'c1'}]
    return la.propagate_traced_carrier_chain_multi(
        congr, [presc], wl, dx,
        output_grid=dict(dx_out=1e-6, N_out=64, n_fine_cap=512),
        final_distance=36e-3, ray_subsample=2, n_workers=1,
        final_leg='exact', on_multi_congruence='ignore',
        congruence_workers=congruence_workers)


def test_a_worker_process_runs_under_the_callers_resample_policy():
    """The policy a caller sets with ``policy_scope`` is a context variable,
    which a spawned worker does not inherit: with congruence_workers=2 a
    congruence the caller ran under 'warn' was refused inside its worker
    (the call failed with "a congruence worker failed").  The worker now
    re-enters the caller's policy, so the read warns -- replayed in the
    parent under the congruence's name -- and the call returns."""
    import lumenairy as la
    from lumenairy._math.field_resample import policy_scope
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        with policy_scope('warn'):
            res = _multi_chain_beams_past_the_grid(2)
    fp = la.numerics_fingerprint(res)
    workers = [c for c in fp['children']
               if c['entry'].endswith('propagate_traced_carrier_chain')
               and 'worker' in c]
    if not workers:
        pytest.skip('the RAM clamp ran this call serially on this box')
    assert any(issubclass(m.category, RuntimeWarning) and re.search(
        r'^\[c1\] apply_real_lens_traced: the complex residual is under-resolved'
        r'(?s:.*)OUTSIDE THE SAMPLED FIELD', str(m.message)) for m in rec)


@pytest.mark.parametrize('parallel_amp', [True, False])
def test_the_traced_amplitude_threads_run_under_the_callers_resample_policy(
        parallel_amp):
    """The traced element computes its analytic amplitude and phase in a
    thread pair (``parallel_amp``), or serially; neither leg received the
    element's own on_resample, and the caller's policy_scope is a context
    variable, which a thread does not inherit -- so a gap-leg resample in
    those legs was judged at the default and refused a call made with
    on_resample='warn'.  The legs now run under the element's policy (the
    threads re-enter it): the resample-back warns and the call returns."""
    from tests.unit.test_audit2609_a15a_lens_covering_array import (
        WAVELENGTH,
        lens_covering_array_fixture,
    )

    from lumenairy.elements._lens_traced import apply_real_lens_traced
    e_in, dx, rx, _ = lens_covering_array_fixture()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        out = apply_real_lens_traced(
            e_in, prescription=rx, wavelength=WAVELENGTH, dx=dx,
            ray_subsample=1, on_input_sampling='ignore',
            wave_propagator='fresnel', parallel_amp=parallel_amp, on_resample='warn')
    assert np.all(np.isfinite(np.asarray(out)))
    assert any(issubclass(m.category, RuntimeWarning) and re.search(
        r'^resample_field: the complex residual is under-resolved'
        r'(?s:.*)OUTSIDE THE SAMPLED FIELD', str(m.message)) for m in rec)
