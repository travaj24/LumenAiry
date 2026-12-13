"""``launch_gaussian_beam`` / ``LaunchedBeam`` (refactor decision D8).

The original mistake (two design runners, 2026-12-05): the envelope was built
at the emitter's LAB position on an axis-centred grid AND the same offset was
passed in ``TiltedCarrier(R, L, M, x0, y0)``.  The chain reads the array in
the chief-ray-tracking frame (array centre = ``(x0, y0)``), so the beam was
launched at TWICE its offset, and nothing refused.

What is pinned here:

* the launch plane against an INDEPENDENT wave-optics reference -- the waist
  field built in lab coordinates and propagated by the exact angular spectrum
  (not the helper's own formulas), including a tilted beam steep enough that
  dropping the oblique-footprint stretch or the axial-radius conversion of
  the carrier fails it;
* the object is taken WHOLE by the chain, the multi chain and the traced
  element, and each of the review's four misuses is refused: the result's
  array with a scalar carrier, the result's array handed to the element, the
  original 2x hand build with the helper's carrier, and two launched beams
  summed (only ``register_launched_beams`` combines them, correctly);
* a launch plus one chain call through a lens lands on the exact real-ray
  trace of the chief ray (the runner path in miniature); and, when the
  LOCAL-ONLY design data is present, a converted runner's ``chain_a`` runs;
* the input checks: odd grids, beams that do not fit, ``n_medium != 1``,
  ``axial_distance <= 0``, the radius convention and the normalisation.
"""
import math
import os
import subprocess
import sys

import numpy as np
import pytest

import lumenairy as la
from lumenairy.elements._lens_traced import _tilted_carrier_parts
from tests.support.design_data import design_data_path

LAM = 1.31e-6
K = 2 * np.pi / LAM
W0 = 20e-6
D = 10e-3


def _launch(**kw):
    base = dict(waist_radius=W0, wavelength=LAM, lab_position=(0.0, 0.0),
                direction_cosines=(0.0, 0.0), axial_distance=D, grid_n=256,
                dx=8e-6)
    base.update(kw)
    return la.launch_gaussian_beam(**base)


def _chain_reading(beam, env=None):
    """The lab field of an (envelope, carrier) pair read the way the CHAIN
    reads it: grid centred on ``carrier.(x0, y0)``, field
    ``env * exp(i k0 W_carrier)``.  Built from the raw envelope, not from
    ``lab_field``, so the envelope itself is what is tested."""
    env = np.asarray(beam.envelope) if env is None else env
    n = env.shape[0]
    k = np.arange(n) - n / 2
    X = beam.carrier.x0 + k[None, :] * beam.dx
    Y = beam.carrier.y0 + k[:, None] * beam.dx
    W = _tilted_carrier_parts(beam.carrier, X, Y)[0]
    return X, Y, env * np.exp(1j * K * W)


def _gauss_lab(X, Y, xe, ye, z):
    """Independent paraxial Gaussian beam along +z from a waist at (xe, ye)."""
    zR = np.pi * W0 ** 2 / LAM
    w = W0 * np.sqrt(1 + (z / zR) ** 2)
    R = z * (1 + (zR / z) ** 2)
    r2 = (X - xe) ** 2 + (Y - ye) ** 2
    phase = K * (np.sqrt(r2 + R * R) - R)
    return np.exp(-r2 / w ** 2) * np.exp(1j * phase), w


def _centroid(X, Y, E):
    p = np.abs(E) ** 2
    return float((X * p).sum() / p.sum()), float((Y * p).sum() / p.sum())


def _rel(a, b):
    """Relative L2 of two complex fields, power-normalised, global phase
    removed."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    c = np.vdot(a, b)
    a = a * c / abs(c)
    return float(np.linalg.norm(a - b))


# ---------------------------------------------------------------------------
# framing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('xe, ye', [(0.0, 0.0), (150e-6, -80e-6)])
def test_off_centre_emitter_is_framed_once(xe, ye):
    b = _launch(lab_position=(xe, ye))
    assert b.grid_centre_lab == pytest.approx((xe, ye), abs=1e-15)
    assert (b.carrier.x0, b.carrier.y0) == b.grid_centre_lab
    X, Y, E = _chain_reading(b)
    ref, w = _gauss_lab(X, Y, xe, ye, D)
    assert b.beam_radius == pytest.approx(w, rel=1e-12)
    cx, cy = _centroid(X, Y, E)
    assert abs(cx - xe) < 1e-3 * w and abs(cy - ye) < 1e-3 * w
    assert _rel(E, ref) < 2e-3


def test_lab_field_is_the_chain_reading_on_any_stated_grid():
    """``lab_field`` evaluates the physical field on a STATED grid: on the
    beam's own grid it equals the chain's reading of (envelope, carrier); on
    an axis-centred grid the beam sits at its real offset."""
    xe, ye = 120e-6, -60e-6
    b = _launch(lab_position=(xe, ye))
    _X, _Y, E = _chain_reading(b)
    own = b.lab_field(grid_centre_lab=b.grid_centre_lab)
    assert own.dx == b.dx and own.grid_centre_lab == b.grid_centre_lab
    assert np.max(np.abs(own.field - E)) < 1e-12
    ax = b.lab_field(grid_centre_lab=(0.0, 0.0), grid_n=320)
    k = (np.arange(320) - 160) * b.dx
    X, Y = np.meshgrid(k, k)
    cx, cy = _centroid(X, Y, ax.field)
    assert abs(cx - xe) < 1e-3 * b.beam_radius
    assert abs(cy - ye) < 1e-3 * b.beam_radius
    with pytest.raises(TypeError):                    # the grid is STATED
        b.lab_field()


def test_the_runners_hand_built_field_is_at_twice_the_offset():
    """The pre-fix runner pattern, read the way the chain reads it, puts the
    beam at 2x the emitter offset; the helper puts it at 1x."""
    xe = 150e-6
    b = _launch(lab_position=(xe, 0.0))
    n, dx = 256, 8e-6
    x = (np.arange(n) - n // 2) * dx
    Xg, Yg = np.meshgrid(x, x)
    wrong_env = np.exp(-((Xg - xe) ** 2 + Yg ** 2) / b.beam_radius ** 2)
    X, Y, E = _chain_reading(b, wrong_env.astype(complex))
    assert _centroid(X, Y, E)[0] == pytest.approx(2 * xe, rel=1e-3)
    X, Y, E = _chain_reading(b)
    assert _centroid(X, Y, E)[0] == pytest.approx(xe, rel=1e-3)


def test_tilted_emitter_lands_on_its_chief_ray():
    L, M = 0.02, -0.01
    xe, ye = 50e-6, 20e-6
    b = _launch(lab_position=(xe, ye), direction_cosines=(L, M))
    N = np.sqrt(1 - L * L - M * M)
    assert b.grid_centre_lab == pytest.approx(
        (xe + D * L / N, ye + D * M / N), abs=1e-15)
    assert (b.carrier.L, b.carrier.M) == (L, M)
    assert (b.carrier.x0, b.carrier.y0) == b.grid_centre_lab
    # the carrier radius is AXIAL: R_along_ray * N
    assert b.carrier.R == pytest.approx(b.wavefront_radius_along_ray * N,
                                        rel=1e-14)
    X, Y, E = _chain_reading(b)
    cx, cy = _centroid(X, Y, E)
    assert abs(cx - b.grid_centre_lab[0]) < 1e-3 * b.beam_radius
    assert abs(cy - b.grid_centre_lab[1]) < 1e-3 * b.beam_radius
    i0 = 128
    ph = np.unwrap(np.angle(E[i0, i0 - 2:i0 + 3]))
    kx = np.gradient(ph, b.dx)[2] / K
    assert kx == pytest.approx(L, abs=2e-4)


# ---------------------------------------------------------------------------
# independent wave-optics reference (review F8)
# ---------------------------------------------------------------------------
def _asm_waist_reference(xe, ye, L, M, d, n_lab, dx):
    """The emitter's WAIST in lab coordinates (the Gaussian transverse to the
    ray, cut by the plane z = 0, carrying the ray's tilt), propagated to
    z = d by the exact angular spectrum.  Shares nothing with the helper but
    the definition of the emitter."""
    x = (np.arange(n_lab) - n_lab / 2) * dx
    X, Y = np.meshgrid(x, x)
    s2 = L * L + M * M
    N = math.sqrt(1 - s2)
    U, V = X - xe, Y - ye
    if s2 > 0:
        st = math.sqrt(s2)
        tx, ty = L / st, M / st
        par = U * tx + V * ty
        perp = -U * ty + V * tx
        rho2 = (par * N) ** 2 + perp ** 2
    else:
        rho2 = U * U + V * V
    E0 = np.exp(-rho2 / W0 ** 2) * np.exp(1j * K * (L * X + M * Y))
    return la.angular_spectrum_propagate(E0, d, LAM, dx)


def _second_moments(X, Y, E, L, M):
    """1/e^2-intensity radii (2 sigma) along and across the tilt azimuth."""
    p = np.abs(E) ** 2
    P = p.sum()
    cx, cy = (X * p).sum() / P, (Y * p).sum() / P
    s2 = L * L + M * M
    tx, ty = (L / math.sqrt(s2), M / math.sqrt(s2)) if s2 > 0 else (1.0, 0.0)
    par = (X - cx) * tx + (Y - cy) * ty
    perp = -(X - cx) * ty + (Y - cy) * tx
    return (2 * math.sqrt(float((par ** 2 * p).sum() / P)),
            2 * math.sqrt(float((perp ** 2 * p).sum() / P)))


@pytest.mark.parametrize(
    'target, L, M, d, n_h, dx, n_lab, tol_field',
    [
        # inside the Rayleigh range (zR = 0.96 mm) and far outside it
        ((150e-6, -80e-6), 0.0, 0.0, 0.4e-3, 256, 1e-6, 1024, 3e-4),
        ((150e-6, -80e-6), 0.0, 0.0, 10e-3, 512, 4e-6, 1024, 1e-3),
        # steep tilt: N = 0.975.  Measured 5.4e-3 field / 2.7e-4 moments;
        # without the 1/N footprint stretch the along-tilt radius is 2.6 %
        # short, and with the ray radius in place of the AXIAL one in the
        # carrier the field error is 5.4e-2.
        ((410e-6, -205e-6), 0.2, -0.1, 4e-3, 512, 1e-6, 2048, 1.5e-2),
    ])
def test_launch_plane_matches_an_exact_angular_spectrum_reference(
        target, L, M, d, n_h, dx, n_lab, tol_field):
    N = math.sqrt(1 - L * L - M * M)
    x0 = round(target[0] / dx) * dx                # chief ray on a lab pixel
    y0 = round(target[1] / dx) * dx
    xe, ye = x0 - d * L / N, y0 - d * M / N
    b = _launch(lab_position=(xe, ye), direction_cosines=(L, M),
                axial_distance=d, grid_n=n_h, dx=dx)
    X, Y, E = _chain_reading(b)
    Er = _asm_waist_reference(xe, ye, L, M, d, n_lab, dx)
    ix = int(round(x0 / dx)) + n_lab // 2 - n_h // 2
    iy = int(round(y0 / dx)) + n_lab // 2 - n_h // 2
    Ec = Er[iy:iy + n_h, ix:ix + n_h]
    assert (np.abs(Ec) ** 2).sum() > 0.9999 * (np.abs(Er) ** 2).sum()
    assert _rel(E, Ec) < tol_field
    hp, hq = _second_moments(X, Y, E, L, M)
    rp, rq = _second_moments(X, Y, Ec, L, M)
    assert abs(hp / rp - 1) < 3e-3 and abs(hq / rq - 1) < 3e-3
    cx, cy = _centroid(X, Y, E)
    rx, ry = _centroid(X, Y, Ec)
    assert math.hypot(cx - rx, cy - ry) < 5e-3 * b.beam_radius


# ---------------------------------------------------------------------------
# conventions, input checks, beam model (review F4-F7, F10)
# ---------------------------------------------------------------------------
def test_conventions_are_named_and_required():
    with pytest.raises(TypeError):
        la.launch_gaussian_beam(W0, LAM, (0, 0), (0, 0), D, 64, 1e-6)
    with pytest.raises(TypeError):                   # no direction default
        la.launch_gaussian_beam(waist_radius=W0, wavelength=LAM,
                                lab_position=(0, 0), axial_distance=D,
                                grid_n=64, dx=1e-6)
    for old in ({'waist': W0}, {'distance': D}, {'n': 64}, {'dy': 4e-6}):
        with pytest.raises(TypeError):               # old / ambiguous names
            _launch(**old)
    with pytest.raises(ValueError, match='forward direction'):
        _launch(direction_cosines=(0.8, 0.8))


def test_radius_convention_is_the_1_over_e_amplitude_radius():
    """``waist_radius`` and ``beam_radius`` are where the AMPLITUDE falls to
    1/e (the field is exp(-r^2/w^2)): the 1/e^2 INTENSITY radius."""
    b = _launch(dx=1e-6, grid_n=2048)
    env = np.asarray(b.envelope)
    i = 1024 + int(round(b.beam_radius / b.dx))
    r = (i - 1024) * b.dx
    assert env[1024, i].real == pytest.approx(
        math.exp(-(r / b.beam_radius) ** 2), rel=1e-12)
    assert math.exp(-(r / b.beam_radius) ** 2) == pytest.approx(
        math.exp(-1.0), rel=2e-2)


def test_normalisation_is_peak_one_so_power_depends_on_distance():
    near = _launch(axial_distance=2e-3, dx=1e-6, grid_n=1024)
    far = _launch(axial_distance=4e-3, dx=1e-6, grid_n=1024)
    for b in (near, far):
        env = np.asarray(b.envelope)
        assert np.abs(env).max() == pytest.approx(1.0, abs=1e-12)
        P = float((np.abs(env) ** 2).sum()) * b.dx ** 2
        assert P == pytest.approx(math.pi * b.beam_radius ** 2 / 2, rel=1e-6)
    assert far.beam_radius > 1.5 * near.beam_radius


def test_n_medium_other_than_one_is_refused():
    assert _launch(n_medium=1.0).beam_radius > 0
    with pytest.raises(ValueError, match='n_medium'):
        _launch(n_medium=1.5)


def test_odd_grid_is_refused():
    with pytest.raises(ValueError, match='EVEN'):
        _launch(grid_n=255)


def test_a_beam_that_does_not_fit_its_grid_is_refused():
    with pytest.raises(ValueError, match='does not fit'):
        _launch(grid_n=64, dx=4e-6)                  # w = 209 um vs +-128 um
    # the bar is stated and movable
    b = _launch(grid_n=64, dx=4e-6, edge_amplitude_max=0.9)
    assert b.grid_n == 64
    # 256 x 4 um (+-512 um = 2.45 w) leaves 2.8e-3 on the border: refused
    with pytest.raises(ValueError, match='does not fit'):
        _launch(grid_n=256, dx=4e-6)
    with pytest.raises(ValueError, match='does not fit'):
        _launch(lab_position=(150e-6, 0.0)).lab_field(
            grid_centre_lab=(0.0, 0.0), grid_n=128)


@pytest.mark.parametrize('d', [0.0, -1e-3])
def test_axial_distance_at_or_before_the_waist_is_refused(d):
    with pytest.raises(ValueError, match='not supported'):
        _launch(axial_distance=d)


def test_the_object_is_immutable_and_its_array_read_only():
    b = _launch()
    with pytest.raises(AttributeError):
        b.carrier = None
    with pytest.raises(ValueError):
        b.envelope[0, 0] = 1.0
    assert isinstance(b.envelope, la.TrackingFrameEnvelope)


# ---------------------------------------------------------------------------
# common carrier / registration
# ---------------------------------------------------------------------------
def test_common_carrier_launch_is_the_same_lab_field():
    """One emitter on a SHARED grid and carrier: its lab field (envelope x
    common carrier) equals its own-carrier launch -- the residual wavefront
    is supplied by the helper."""
    xe, ye = 120e-6, -60e-6
    own = _launch(lab_position=(xe, ye))
    R_axis = own.wavefront_radius_along_ray        # the axis source's sphere
    com = _launch(lab_position=(xe, ye), common_carrier=R_axis)
    assert com.grid_centre_lab == (0.0, 0.0) and com.frame == 'common'
    Xc, Yc, Ec = _chain_reading(com)
    ref_c, _w = _gauss_lab(Xc, Yc, xe, ye, D)
    assert _rel(Ec, ref_c) < 2e-3
    cx, cy = _centroid(Xc, Yc, Ec)
    assert abs(cx - xe) < 1e-3 * own.beam_radius
    assert abs(cy - ye) < 1e-3 * own.beam_radius
    with pytest.raises(ValueError, match='grid_centre_lab'):
        _launch(grid_centre_lab=(1e-3, 0))           # only with a carrier


def test_pitfall_3_bare_gaussian_on_one_axis_carrier_is_another_beam():
    """On one on-axis carrier, a bare Gaussian at the emitter's offset (no
    residual phase) describes a beam diverging from the AXIS source: its
    local wave vector at the beam is xe/R instead of 0.  A position check
    cannot see it (the centroid is right); the helper's residual removes it."""
    xe = 200e-6
    R_axis = _launch(grid_n=8, edge_amplitude_max=1.0
                     ).wavefront_radius_along_ray
    com = _launch(lab_position=(xe, 0.0), common_carrier=R_axis)
    bare = np.abs(np.asarray(com.envelope)).astype(complex)
    i0 = 128
    j0 = i0 + int(round(xe / com.dx))
    for env, want in ((None, 0.0), (bare, xe / R_axis)):
        _X, _Y, E = _chain_reading(com, env)
        ph = np.unwrap(np.angle(E[i0, j0 - 2:j0 + 3]))
        kx = np.gradient(ph, com.dx)[2] / K
        assert kx == pytest.approx(want, abs=2e-4)


# ---------------------------------------------------------------------------
# the review's four misuses (F3) -- refused, or made correct
# ---------------------------------------------------------------------------
def _singlet():
    return la.make_singlet(R1=50e-3, R2=-50e-3, d=4e-3, glass='N-BK7',
                           aperture=8e-3)


# fit_radius_beam_factor: restrict the ray-fit domain to the beam (the 8 mm
# aperture is ~20x the beam); 23 s -> 1.5 s per chain call, same answer.
_CHAIN_KW = dict(ray_subsample=4, n_workers=1, final_distance=20e-3,
                 traced_kwargs={'fit_radius_beam_factor': 2.0})


def test_misuse_1_result_array_with_a_scalar_carrier_is_refused():
    b = _launch(lab_position=(600e-6, -300e-6), grid_n=128, dx=10e-6)
    with pytest.raises(AttributeError, match='envelope'):
        b.field                                         # noqa: B018
    with pytest.raises(TypeError, match='TrackingFrameEnvelope'):
        la.propagate_traced_carrier_chain(
            b.envelope, [_singlet()], LAM, b.dx,
            r_in=b.wavefront_radius_along_ray, **_CHAIN_KW)
    with pytest.raises(TypeError, match='r_in'):
        la.propagate_traced_carrier_chain(
            b, [_singlet()], LAM, r_in=b.wavefront_radius_along_ray,
            **_CHAIN_KW)
    with pytest.raises(TypeError, match='not an array'):
        np.asarray(b)


def test_misuse_2_result_array_handed_to_the_element_is_refused():
    b = _launch(lab_position=(300e-6, -150e-6), grid_n=128, dx=10e-6)
    with pytest.raises(TypeError, match='TrackingFrameEnvelope'):
        la.apply_real_lens_traced(b.envelope, prescription=_singlet(),
                                  wavelength=LAM, dx=b.dx, carrier=b.carrier)
    # stripped of its marker, the envelope is caught by the frame guard: the
    # beam sits at the grid centre, not at the carrier's (x0, y0)
    with pytest.raises(ValueError, match='GRID CENTRE'):
        la.apply_real_lens_traced(np.asarray(b.envelope),
                                  prescription=_singlet(), wavelength=LAM,
                                  dx=b.dx, carrier=b.carrier,
                                  ray_subsample=2, n_workers=1)
    with pytest.raises(TypeError, match='carrier'):
        la.apply_real_lens_traced(b, prescription=_singlet(), wavelength=LAM,
                                  carrier=b.carrier)


def test_misuse_3_the_original_2x_hand_build_is_refused():
    """The pre-D8 runner pattern -- envelope at the lab offset on an
    axis-centred grid, plus the helper's (correct) carrier -- is refused by
    the chain's frame guard (default 'error'), with the cause named."""
    xe, ye = 600e-6, -300e-6
    b = _launch(lab_position=(xe, ye), grid_n=256, dx=10e-6)
    n, dx = 256, 10e-6
    u = (np.arange(n) - n // 2) * dx
    U, V = np.meshgrid(u, u)
    wrong = np.exp(-((U - xe) ** 2 + (V - ye) ** 2)
                   / b.beam_radius ** 2).astype(complex)
    with pytest.raises(ValueError, match='TWICE'):
        la.propagate_traced_carrier_chain(wrong, [_singlet()], LAM, dx,
                                          r_in=b.carrier, **_CHAIN_KW)


def test_misuse_4_summing_two_beams_is_refused_registration_is_correct():
    b1 = _launch(lab_position=(300e-6, 0.0))
    b2 = _launch(lab_position=(-300e-6, 0.0))
    # the arrays are identical: each is centred on its own chief ray
    assert np.array_equal(np.asarray(b1.envelope), np.asarray(b2.envelope))
    with pytest.raises(TypeError, match='register_launched_beams'):
        b1 + b2                                         # noqa: B018
    with pytest.raises(TypeError, match='TrackingFrameEnvelope'):
        la.propagate_traced_carrier_chain(b1.envelope + b2.envelope,
                                          [_singlet()], LAM, b1.dx,
                                          r_in=b1.carrier, **_CHAIN_KW)
    R = b1.wavefront_radius_along_ray
    reg = la.register_launched_beams([b1, b2], common_carrier=R, grid_n=320,
                                     dx=8e-6, weights=[1.0, 0.5j])
    assert reg.frame == 'common' and reg.n_emitters == 2
    assert reg.beam_radius is None
    lab = reg.lab_field(grid_centre_lab=(0.0, 0.0))
    want = (b1.lab_field(grid_centre_lab=(0.0, 0.0), grid_n=320).field
            + 0.5j * b2.lab_field(grid_centre_lab=(0.0, 0.0),
                                  grid_n=320).field)
    assert np.max(np.abs(lab.field - want)) < 1e-12
    _X, _Y, E = _chain_reading(reg)                     # envelope x carrier
    assert np.max(np.abs(E - want)) < 1e-12
    with pytest.raises(TypeError, match='LaunchedBeam'):
        la.register_launched_beams([b1, np.asarray(b2.envelope)],
                                   common_carrier=R, grid_n=320, dx=8e-6)


# ---------------------------------------------------------------------------
# the object taken whole, and a launch + chain call against an exact trace
# ---------------------------------------------------------------------------
def _exact_chief_ray(xe, ye, presc, z_lens, z_after):
    """Real-ray trace of the chief ray (along +z from the emitter) through
    the lens to the output plane, and the Gaussian-weighted centroid of a
    ray fan from the emitter."""
    import dataclasses
    from lumenairy.raytrace import Surface, trace
    from lumenairy.raytrace.trace import (_make_bundle,
                                          surfaces_from_prescription)
    sf = surfaces_from_prescription(presc)
    sf[-1] = dataclasses.replace(sf[-1], thickness=z_after)
    surfs = ([Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf,
                      glass_before='air', glass_after='air', is_mirror=False,
                      thickness=z_lens)] + sf
             + [Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf,
                        glass_before='air', glass_after='air',
                        is_mirror=False, thickness=0.0)])
    th0 = LAM / (np.pi * W0)
    t = np.linspace(-2.2, 2.2, 41) * th0
    LL, MM = (a.ravel() for a in np.meshgrid(t, t))
    wgt = np.exp(-2 * (LL ** 2 + MM ** 2) / th0 ** 2)
    b = trace(_make_bundle(np.full(LL.size, xe), np.full(LL.size, ye), LL,
                           MM, LAM), surfs, LAM).rays_at(len(surfs) - 1)
    ok = np.asarray(b.alive, bool)
    bx, by = np.asarray(b.x), np.asarray(b.y)
    i = int(np.argmin(LL ** 2 + MM ** 2))
    return ((float(bx[i]), float(by[i])),
            (float((wgt[ok] * bx[ok]).sum() / wgt[ok].sum()),
             float((wgt[ok] * by[ok]).sum() / wgt[ok].sum())))


def _lab_centroid(res):
    tg = [st for st in res.stages if st.get('target')]
    xc, yc = ((float(tg[-1]['x_c']), float(tg[-1]['y_c'])) if tg
              else (0.0, 0.0))
    n = res.field.shape[0]
    u = (np.arange(n) - n / 2) * res.dx
    p = np.abs(res.field) ** 2
    cx = xc + float((p.sum(0) * u).sum() / p.sum())
    cy = yc + float((p.sum(1) * u).sum() / p.sum())
    w = 2 * math.sqrt(float((p.sum(0) * (u - (cx - xc)) ** 2).sum()
                            / p.sum()))
    return cx, cy, w


def test_launch_and_one_chain_call_land_on_the_exact_chief_ray():
    """The runner path in miniature: an off-axis emitter launched by the
    helper, the LaunchedBeam handed to the chain WHOLE, through a singlet;
    the output centroid lands on the exact real-ray trace from the emitter
    (the 2x build is refused: test_misuse_3).  The object call is bitwise the
    bare (envelope, dx, carrier) call -- the unpacking adds nothing."""
    xe, ye, d = 300e-6, -150e-6, 4e-3
    b = _launch(lab_position=(xe, ye), axial_distance=d, grid_n=160, dx=8e-6)
    res = la.propagate_traced_carrier_chain(b, [_singlet()], LAM,
                                            **_CHAIN_KW)
    bare = la.propagate_traced_carrier_chain(
        np.asarray(b.envelope), [_singlet()], LAM, b.dx, r_in=b.carrier,
        **_CHAIN_KW)
    assert np.array_equal(res.field, bare.field) and res.dx == bare.dx
    cx, cy, w = _lab_centroid(res)
    chief, fan = _exact_chief_ray(xe, ye, _singlet(), d, 20e-3)
    assert math.hypot(cx - fan[0], cy - fan[1]) < 0.01 * w
    assert math.hypot(cx - chief[0], cy - chief[1]) < 0.01 * w
    # refusals that cost nothing: a second pitch or wavelength
    with pytest.raises(ValueError, match='pitch'):
        la.propagate_traced_carrier_chain(b, [_singlet()], LAM, 2 * b.dx)
    with pytest.raises(ValueError, match='wavelength'):
        la.propagate_traced_carrier_chain(b, [_singlet()], 1.55e-6)
    with pytest.raises(TypeError, match='dx is required'):
        la.propagate_traced_carrier_chain(np.asarray(b.envelope),
                                          [_singlet()], LAM)


def test_the_element_takes_the_launched_beam_whole():
    """``apply_real_lens_traced(beam, ...)`` builds the beam's FULL lab field
    on its own axis-centred grid and takes the carrier from it: bitwise the
    explicit call with ``beam.lab_field(grid_centre_lab=(0, 0))``."""
    b = _launch(lab_position=(50e-6, -25e-6), grid_n=128, dx=10e-6)
    kw = dict(prescription=_singlet(), wavelength=LAM, ray_subsample=4,
              n_workers=1, fit_radius_beam_factor=2.0)
    E_obj = la.apply_real_lens_traced(b, **kw)
    lab = b.lab_field(grid_centre_lab=(0.0, 0.0))
    E_bare = la.apply_real_lens_traced(lab.field, dx=lab.dx,
                                       carrier=b.carrier, **kw)
    assert np.array_equal(E_obj, E_bare)
    with pytest.raises(TypeError, match='beam_centre'):
        la.apply_real_lens_traced(b, beam_centre=(0.0, 0.0), **kw)


def test_the_multi_chain_takes_launched_beams():
    from lumenairy.propagators.carrier import _normalise_congruence
    b = _launch(lab_position=(100e-6, 0.0), grid_n=128, dx=10e-6)
    fld, car, wt, _nm, _do, bdx, blam = _normalise_congruence(b, 0, 'f')
    assert car is b.carrier and bdx == b.dx and blam == LAM
    assert np.array_equal(fld, np.asarray(b.envelope))
    fld, car, wt, *_ = _normalise_congruence({'field': b, 'weight': 2j},
                                             0, 'f')
    assert car is b.carrier and wt == 2j
    with pytest.raises(TypeError, match='carrier'):
        _normalise_congruence({'field': b, 'carrier': b.carrier}, 0, 'f')
    with pytest.raises(TypeError, match='TrackingFrameEnvelope'):
        _normalise_congruence({'field': b.envelope, 'carrier': b.carrier},
                              0, 'f')
    grid = {'dx_out': 10e-6, 'N_out': 64}
    with pytest.raises(TypeError, match='dx is required'):
        la.propagate_traced_carrier_chain_multi(
            [b, np.asarray(b.envelope)], [_singlet()], LAM,
            output_grid=grid)
    with pytest.raises(ValueError, match='pitch'):
        la.propagate_traced_carrier_chain_multi(
            [b], [_singlet()], LAM, 2 * b.dx, output_grid=grid)


# ---------------------------------------------------------------------------
# a converted runner, run (LOCAL-ONLY design data; skipped without it)
# ---------------------------------------------------------------------------
_TREE = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))


@pytest.mark.slow
@pytest.mark.skipif(not os.path.isdir(design_data_path('designs',
                                                       'larch')),
                    reason='LOCAL-ONLY design-larch data not present '
                           '(LUMENAIRY_PRIVATE_DESIGNS)')
def test_converted_runner_chain_a_runs():
    """Import the converted larch runner from THIS tree (in a subprocess: it
    registers glasses globally) and run its chain A on a small grid, for the
    on-axis emitter (the untilted, undecentred fallback) and two corner
    emitters (frames checked to coincide before the sum)."""
    code = (
        "import sys, numpy as np\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import _d_larch_common as C\n"
        "import lumenairy as la\n"
        "assert la.__file__.startswith(sys.argv[2]), la.__file__\n"
        "env, R, dx, P = C.chain_a(n=128, ntx=1, cache=False, progress=False)\n"
        "assert np.isfinite(env).all() and P > 0\n"
        "env, R, dx, P = C.chain_a(n=128, cache=False, progress=False,\n"
        "                          emitters=[(0, 0), (7, 7)])\n"
        "assert np.isfinite(env).all()\n"
        "c = C.LAST_CHAIN_A_CENTRE\n"
        "assert abs(c[0]) < 1e-6 and abs(c[1]) < 1e-6, c\n"
        "print('OK', R, dx)\n")
    here = os.path.join(_TREE, 'validation', 'repro_traced_carrier_larch')
    env = dict(os.environ, PYTHONPATH=_TREE, MPLBACKEND='Agg')
    env.pop('LUMENAIRY_ROOT', None)
    p = subprocess.run([sys.executable, '-c', code, here,
                        os.path.join(_TREE, 'lumenairy')],
                       capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, env=env, timeout=900)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-4000:]
    assert 'OK' in p.stdout


def _spawn_roundtrip(beam):
    # module-level so a spawned worker can import it
    return (beam.grid_centre_lab, float(np.abs(np.asarray(beam.envelope)).sum()),
            type(beam).__name__)


#: Bounded wait for the spawned worker (s).  A multiprocessing.Pool whose
#: worker dies (here: a box whose child processes failed to start with
#: 0xC0000142) silently replaces the worker and loses the task, so an
#: unbounded ``pool.apply`` waited forever and hung a whole gate session.
_SPAWN_TIMEOUT_S = 300.0


def _in_spawned_process(fn, arg, timeout=_SPAWN_TIMEOUT_S):
    """``fn(arg)`` in a fresh spawned process, failing the test (not hanging
    it) if no result arrives within ``timeout`` seconds."""
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(1) as pool:
        try:
            return pool.apply_async(fn, (arg,)).get(timeout=timeout)
        except mp.TimeoutError:
            pytest.fail(f'the spawned worker returned no result within '
                        f'{timeout:g} s (it died or could not start)')


def test_launched_beam_pickles_copies_and_crosses_a_process():
    """A LaunchedBeam goes to process pools and pipeline workers: pickle,
    copy and deepcopy round-trip it (the immutability guard used to raise),
    including through a spawned process."""
    import copy
    import pickle
    b = la.launch_gaussian_beam(waist_radius=W0, wavelength=LAM,
                                lab_position=(120e-6, -60e-6),
                                direction_cosines=(0.01, 0.0),
                                axial_distance=D, grid_n=256, dx=6e-6)
    for c in (pickle.loads(pickle.dumps(b)), copy.copy(b), copy.deepcopy(b)):
        assert type(c) is type(b)
        assert c.grid_centre_lab == b.grid_centre_lab
        assert c.carrier == b.carrier and c.dx == b.dx
        assert np.array_equal(np.asarray(c.envelope), np.asarray(b.envelope))
        assert type(c.envelope).__name__ == 'TrackingFrameEnvelope'
        with pytest.raises(AttributeError):
            c.dx = 1.0
    got = _in_spawned_process(_spawn_roundtrip, b)
    assert got[0] == b.grid_centre_lab and got[2] == 'LaunchedBeam'
    assert got[1] == pytest.approx(float(np.abs(np.asarray(b.envelope)).sum()))
