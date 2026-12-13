"""Physics invariants for propagation methods: the exact-ray reference and the
profile scores.

ONE implementation, used by the permanent unit tests
(``tests/unit/test_propagation_invariants.py``,
``tests/unit/test_propagation_known_defects.py``) and by the method-matrix
harness (``validation/method_matrix`` on the audit branch, which loads this file).
It imports ``lumenairy`` lazily through the already-imported module, so a harness
that imported lumenairy from a particular tree scores with that tree.

REFERENCE (the "oracle").  The library's exact sequential ray trace
(``lumenairy.raytrace.trace``) from the input plane to the element's exit vertex
plane, on a structured lattice of rays over +-3 beam radii.  Two products:

* :func:`oracle_field` -- a complex field on the method's own grid: amplitude
  from ray-tube intensity transport (``|E|^2 dA`` conserved, the methods' own
  power convention), phase ``k * eikonal`` (least-squares quadratic + linearly
  interpolated remainder);
* the ray set -- closed-form geometric focus, landing and chief direction.

SCORES (:func:`score`).  Exit-plane complex relative L2 after one global complex
factor, and the FOCAL-PLANE PROFILE: both fields are carried to the reference's
best focus by the exact zoom angular spectrum (band limit off -- with it on, the
Matsushima limit of a small window clips the converging cone and puts false
wings at about -63 dB), onto a grid at 1/6 spot radius centred on the
reference's landing point, and compared by: intensity-profile relative L2
normalised to the INPUT power (``I_err``; a loss shows), the wing level (mean
intensity in the annulus 3-5 spot radii around the reference peak, dB re the
reference peak; ``wing_dB`` and ``wing_dB_ref``), enclosed energy within 1/2/3
spot radii (``EE1``.. and ``EE1_ref``..), and the pointing error of the field's
own local wave vector against the reference rays (``dpoint``, rad).  Power
(``P``) is reported and is NEVER sufficient on its own (REFACTOR brief section 8).

The reference's own accuracy is measurable with :func:`oracle_floor` (a 361^2
lattice against the 241^2 one, scored with the same metrics); tests assert it.

ASCII only.
"""
from __future__ import annotations

import dataclasses

import numpy as np

LAM = 1.31e-6
K0 = 2.0 * np.pi / LAM
WING_ANNULUS = (3.0, 5.0)          # spot radii
PROFILE_RADII = (1.0, 2.0, 3.0)    # spot radii
PLATE_F = 50e-3                    # ideal lens forming a far-field profile behind a plate


def _la():
    import lumenairy
    return lumenairy


# ---------------------------------------------------------------------------
# fields
# ---------------------------------------------------------------------------
def grid(N, dx):
    """Pixel coordinates, x[N//2] = 0 (the library's convention)."""
    return (np.arange(N) - N // 2) * dx


def _wxy(w):
    return (float(w), float(w)) if np.isscalar(w) else (float(w[0]), float(w[1]))


def gauss(N, dx, w, L=0.0, M=0.0, x0=0.0, y0=0.0, lam=LAM):
    """Collimated Gaussian, 1/e^2 intensity radius ``w`` (or ``(wx, wy)``),
    direction cosines ``(L, M)``, centred at ``(x0, y0)``; phase referenced to
    the grid origin."""
    k = 2.0 * np.pi / lam
    wx, wy = _wxy(w)
    x = grid(N, dx)
    ex = np.exp(-((x - x0) ** 2) / wx ** 2 + 1j * k * L * x)
    ey = np.exp(-((x - y0) ** 2) / wy ** 2 + 1j * k * M * x)
    return (ey[:, None] * ex[None, :]).astype(np.complex128)


def power(E, dx):
    return float(np.sum(np.abs(E) ** 2) * dx * dx)


def rel_l2(A, B):
    """``||A - B|| / ||B||``."""
    nb = np.sqrt(np.sum(np.abs(B) ** 2))
    return float(np.sqrt(np.sum(np.abs(A - B) ** 2)) / nb) if nb > 0 else float('nan')


def field_err(E, O):
    """Relative L2 of ``E`` against ``O`` after removing ONE global complex
    factor.  Returns ``(err_shape, err_piston_only, |c|^2)``."""
    c = np.vdot(O, E) / np.vdot(O, O)
    e_shape = rel_l2(E, c * O)
    ph = c / abs(c) if abs(c) > 0 else 1.0
    return e_shape, rel_l2(E, ph * O), float(abs(c) ** 2)


# ---------------------------------------------------------------------------
# linearity / superposition on ONE output lattice
# ---------------------------------------------------------------------------
# "T(E1 + E2) against T(E1) + T(E2)" subtracts arrays, so it is a statement
# about fields only when all three outputs sit on the SAME lattice.  Operators
# that RESOLVE their output lattice from the field they are handed break that
# silently: the Collins carrier leg (``propagate_carrier_referenced`` and the
# chain's gap / final legs, default ``transport='collins'``) sizes its output
# pitch from each field's measured phase-space box -- a centred beam and a
# two-emitter sum come back on different pitches (measured on dc9858b6: 8.0 /
# 9.76 / 9.70 um for one centred beam, one at +0.6 mm, and their sum; a
# production emitter-array chain: 10.24 um for one emitter, 15.40 um for the
# two-emitter sum).  The subtraction then compares different points and reads
# as a "nonlinearity".
# Every per-beam-versus-summed test PINS the output lattice (``dx_out`` /
# ``carrier_out`` on the leg, ``output_grid`` / ``focus_readout`` dx_out and
# N_out on the chain, ``transport='sziklas'`` whose co-moving pitch m*dx is a
# function of the carrier and the leg only, or no free leg at all) and checks
# it with :func:`assert_same_lattice` before subtracting.  Where a lattice
# cannot be pinned the outputs go onto a common grid through the library's ONE
# shared resampler (``lumenairy._math.complex_resample``, decision D7), never
# a new interpolation kernel.


class LatticeMismatch(RuntimeError):
    """Two outputs compared point by point sit on different lattices.  A
    RuntimeError, NOT an AssertionError: a strict expected failure
    (``xfail(raises=AssertionError)``) must not absorb it as the defect."""


def output_lattice(r):
    """The output lattice of a propagation result, as a dict.

    * a chain result (``.field``, ``.dx``, ``.stages``): pitch, shape and the
      lab centre of the grid (the published chief ray on a tilted target, the
      readout's ``centre_out`` after a focus readout, else the axis).  The
      field is the FULL field, so the carrier radius is not part of it;
    * a carrier-referenced leg (``.env``, ``.R``, ``.dx``): pitch, shape and
      the reference radius ``R`` (the envelope means nothing without it);
    * a plain array: its shape only (the caller states the pitch)."""
    if hasattr(r, 'env') and hasattr(r, 'R'):
        d = r.dx
        dx, dy = (float(d[0]), float(d[1])) if isinstance(d, tuple) else (float(d), float(d))
        R = r.R
        R = (float(R[0]), float(R[1])) if isinstance(R, tuple) else float(R)
        return dict(dx=dx, dy=dy, shape=tuple(np.shape(r.env)), R=R, centre=(0.0, 0.0))
    if hasattr(r, 'field') and hasattr(r, 'stages'):
        d = r.dx
        dx, dy = (float(d[0]), float(d[1])) if isinstance(d, tuple) else (float(d), float(d))
        st = r.stages[-1] if r.stages else {}
        if 'centre_out' in st and st['centre_out'] is not None:
            c = (float(st['centre_out'][0]), float(st['centre_out'][1]))
        elif st.get('target'):
            c = (float(st.get('x_c', 0.0)), float(st.get('y_c', 0.0)))
        else:
            c = (0.0, 0.0)
        return dict(dx=dx, dy=dy, shape=tuple(np.shape(r.field)), centre=c)
    return dict(shape=tuple(np.shape(r)))


def _lattice_equal(a, b, rtol):
    if a.keys() != b.keys() or a['shape'] != b['shape']:
        return False
    for k in ('dx', 'dy'):
        if k in a and abs(a[k] - b[k]) > rtol * max(abs(a[k]), abs(b[k])):
            return False
    if 'centre' in a:
        scale = max(a.get('dx', 0.0), 1e-30)
        if max(abs(a['centre'][0] - b['centre'][0]),
               abs(a['centre'][1] - b['centre'][1])) > rtol * scale:
            return False
    if 'R' in a and a['R'] != b['R']:
        ra, rb = np.atleast_1d(a['R']).astype(float), np.atleast_1d(b['R']).astype(float)
        same = np.all((ra == rb) | (np.abs(ra - rb) <= rtol * np.maximum(np.abs(ra), np.abs(rb))))
        if not same:
            return False
    return True


def assert_same_lattice(*results, rtol=1e-12, label=''):
    """Refuse (:class:`LatticeMismatch`) unless every result sits on one
    output lattice (pitch to ``rtol`` -- the co-moving pitch can differ in its
    last bit between inputs -- identical shape, same grid centre, same
    reference radius for an envelope).  Returns the lattice."""
    lats = [output_lattice(r) for r in results]
    for i, lt in enumerate(lats[1:], 1):
        if not _lattice_equal(lats[0], lt, rtol):
            raise LatticeMismatch(
                f'{label}: output {i} is on another lattice than output 0 ({lt!r} vs '
                f'{lats[0]!r}); a point-by-point comparison would compare different '
                f'points.  Pin the output lattice (dx_out / carrier_out on the leg, '
                f"output_grid / focus_readout on the chain, transport='sziklas') or "
                f'resample onto one grid with lumenairy._math.complex_resample.')
    return lats[0]


# ---------------------------------------------------------------------------
# cases (prescriptions sized so the exit-plane phase is sampled on small grids)
# ---------------------------------------------------------------------------
def make_cases(lam=LAM):
    """Named cases: prescription, beam radius ``w``, grid ``span``, pitch
    ladder ``Ns`` and tilts.  All apertures sit inside the grid unless the name
    says otherwise."""
    la = _la()
    nb = float(la.get_glass_index('N-BK7', lam))
    C = {}

    def singlet(f, t, ap):
        R = 2.0 * (nb - 1.0) * f
        return la.make_singlet(R, -R, t, 'N-BK7', aperture=ap)

    def join(p1, gap, p2):
        s = [dict(x) for x in p1['surfaces']] + [dict(x) for x in p2['surfaces']]
        t = list(p1['thicknesses']) + [gap] + list(p2['thicknesses'])
        return dict(name='pair', aperture_diameter=max(p1['aperture_diameter'],
                                                       p2['aperture_diameter']),
                    surfaces=s, thicknesses=t)

    # f/16 singlet (the audit's fast case)
    C['fs'] = dict(presc=singlet(15e-3, 2e-3, 2.5e-3), w=15e-3 / 32, span=2.6e-3,
                   Ns=(320, 448), tilts=(0.0, 0.01),
                   desc='N-BK7 biconvex f~15 mm, f/16, w=0.47 mm')
    C['fsw'] = dict(C['fs'], tilts=(0.0, 0.01, 0.03, 0.05),
                    desc='as fs, tilt 0-50 mrad (wing case)')
    C['fsA'] = dict(C['fs'], presc=singlet(15e-3, 2e-3, 4.0e-3),
                    desc='as fs, aperture 4 mm larger than the 2.6 mm grid')
    # f/8 singlet (exit phase sampled from N = 1024 on a 5.2 mm grid)
    C['s8'] = dict(presc=singlet(15e-3, 2e-3, 5.0e-3), w=15e-3 / 16, span=5.2e-3,
                   Ns=(1024, 2048), tilts=(0.0, 0.01),
                   desc='N-BK7 biconvex f~15 mm, f/8, w=0.94 mm')
    C['s8A'] = dict(C['s8'], presc=singlet(15e-3, 2e-3, 6.0e-3),
                    desc='as s8, aperture 6 mm larger than the 5.2 mm grid')
    # slow singlet for the unit tests: f/32, phase sampled at N = 256 to 30 mrad
    C['ss'] = dict(presc=singlet(30e-3, 2e-3, 2.5e-3), w=30e-3 / 64, span=2.6e-3,
                   Ns=(256, 384), tilts=(0.0, 0.015, 0.03),
                   desc='N-BK7 biconvex f~30 mm, f/32, w=0.47 mm')
    C['fplate'] = dict(presc=la.make_singlet(np.inf, np.inf, 5e-3, 'N-BK7',
                                             aperture=2.7e-3),
                       w=0.5e-3, span=2.8e-3, Ns=(256, 384),
                       tilts=(0.0, 0.005, 0.015, 0.03, 0.05),
                       desc='N-BK7 plate 5 mm, w=0.5 mm')
    s1 = singlet(30e-3, 2e-3, 2.5e-3)
    C['fpair'] = dict(presc=join(s1, 5e-3, s1), parts=(s1, 5e-3, s1), w=0.47e-3,
                      span=2.6e-3, Ns=(320, 448), tilts=(0.0, 0.01),
                      desc='two f~30 mm singlets 5 mm apart')
    for k, c in C.items():
        c['name'] = k
    return C


# ---------------------------------------------------------------------------
# the exact-ray reference
# ---------------------------------------------------------------------------
def exit_surfaces(presc, after=0.0):
    la = _la()
    from lumenairy.raytrace import Surface
    from lumenairy.raytrace.trace import surfaces_from_prescription
    del la
    sf = surfaces_from_prescription(presc)
    sf[-1] = dataclasses.replace(sf[-1], thickness=float(after))
    sf.append(Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf,
                      glass_before='air', glass_after='air', is_mirror=False,
                      thickness=0.0, label='exit_plane'))
    return sf


def ray_bundle(x, y, L, M, lam=LAM):
    from lumenairy.raytrace.surface import RayBundle
    n = len(x)
    L = np.broadcast_to(np.asarray(L, float), (n,)).copy()
    M = np.broadcast_to(np.asarray(M, float), (n,)).copy()
    return RayBundle(x=np.asarray(x, float), y=np.asarray(y, float), z=np.zeros(n),
                     L=L, M=M, N=np.sqrt(1.0 - L ** 2 - M ** 2), wavelength=lam,
                     alive=np.ones(n, bool), opd=np.zeros(n))


def oracle_lattice(presc, w, L, M=0.0, x0=0.0, y0=0.0, n_across=241, extent=3.0,
                   surfaces=None, lam=LAM, launch=None):
    """Trace a structured ``n_across^2`` lattice of rays of the collimated beam
    (direction cosines ``(L, M)``, centre ``(x0, y0)``) to the exit vertex plane.

    ``launch(x, y) -> (S0, L, M)`` replaces the collimated launch by a general
    input wavefront: path length ``S0`` (m) and its gradient (the ray direction
    cosines) at each launch point -- e.g. an exact converging sphere.
    ``w`` may be ``(wx, wy)`` (elliptical beam)."""
    from lumenairy.raytrace.trace import trace
    wx, wy = _wxy(w)
    tx = np.linspace(-extent, extent, n_across) * wx
    ty = np.linspace(-extent, extent, n_across) * wy
    TX, TY = np.meshgrid(tx, ty)
    xi = (TX + x0).ravel()
    yi = (TY + y0).ravel()
    if launch is None:
        S0 = L * xi + M * yi
    else:
        S0, L, M = launch(xi, yi)
    sf = surfaces if surfaces is not None else exit_surfaces(presc)
    b = trace(ray_bundle(xi, yi, L, M, lam), sf, lam, output_filter='last').image_rays
    sh = TX.shape
    return dict(x=b.x.reshape(sh), y=b.y.reshape(sh), L=b.L.reshape(sh),
                M=b.M.reshape(sh), S=(b.opd + S0).reshape(sh),
                I0=np.exp(-2 * ((xi - x0) ** 2 / wx ** 2
                                + (yi - y0) ** 2 / wy ** 2)).reshape(sh),
                ok=np.asarray(b.alive, bool).reshape(sh),
                h=(float(tx[1] - tx[0]), float(ty[1] - ty[0])))


def oracle_rays(lat, rel_floor=1e-6):
    m = lat['ok'] & (lat['I0'] > rel_floor)
    return dict(x=lat['x'][m], y=lat['y'][m], L=lat['L'][m], M=lat['M'][m],
                wt=lat['I0'][m], S=lat['S'][m])


def oracle_field(lat, N, dx, lam=LAM, centre=(0.0, 0.0), power_bookkeeping=True):
    """Reference complex field on the ``(N, dx)`` grid from a structured lattice:
    ``I_out = I_in |dA_in / dA_out|``, phase ``k * S``.  ``centre`` = the
    absolute position of the grid's centre pixel (a chain's tracking frame).
    ``power_bookkeeping``: rescale to the ray tubes' own transported power
    ``sum I0 dA_in`` over the surviving rays (exact for ray-tube transport;
    linear interpolation of the amplitude between lattice nodes otherwise
    under-reads it by about 2e-4)."""
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import Delaunay
    k = 2.0 * np.pi / lam
    X, Y = lat['x'] - centre[0], lat['y'] - centre[1]
    hx, hy = _wxy(lat['h'])
    h = min(hx, hy)
    gx = np.gradient(X, hy, hx)
    gy = np.gradient(Y, hy, hx)
    J = np.abs(gx[1] * gy[0] - gx[0] * gy[1])
    ok = lat['ok'] & (J > 0)
    Iout = np.where(ok, lat['I0'] / np.where(J > 0, J, 1.0), 0.0)
    m = ok & (lat['I0'] > 1e-9)
    px, py, S = X[m], Y[m], lat['S'][m]
    B = np.column_stack([np.ones_like(px), px, py, px * px, px * py, py * py])
    cf, *_ = np.linalg.lstsq(B, S, rcond=None)
    res = S - B @ cf
    # a perfectly regular exit lattice (plate) is cocircular: jitter the NODES
    jit = 1e-4 * h * np.random.default_rng(0).standard_normal((px.size, 2))
    tri = Delaunay(np.column_stack([px, py]) + jit)
    g = grid(N, dx)
    i0 = max(0, int(np.floor(px.min() / dx)) + N // 2)
    i1 = min(N, int(np.ceil(px.max() / dx)) + N // 2 + 1)
    j0 = max(0, int(np.floor(py.min() / dx)) + N // 2)
    j1 = min(N, int(np.ceil(py.max() / dx)) + N // 2 + 1)
    Xs, Ys = np.meshgrid(g[i0:i1], g[j0:j1])
    Rs = LinearNDInterpolator(tri, res)(Xs, Ys)
    As = LinearNDInterpolator(tri, np.sqrt(Iout[m]))(Xs, Ys)
    inside = np.isfinite(Rs) & np.isfinite(As)
    Sq = (cf[0] + cf[1] * Xs + cf[2] * Ys + cf[3] * Xs * Xs + cf[4] * Xs * Ys
          + cf[5] * Ys * Ys)
    E = np.zeros((N, N), np.complex128)
    E[j0:j1, i0:i1] = np.where(inside, As * np.exp(1j * k * (Sq + np.where(inside, Rs, 0.0))),
                               0.0)
    if power_bookkeeping:
        P_tubes = float(np.sum(lat['I0'][ok]) * hx * hy)
        P_grid = power(E, dx)
        if P_grid > 0:
            E *= np.sqrt(P_tubes / P_grid)
    return E


def oracle(case, N, L=0.0, x0=0.0, n_across=241, M=0.0):
    """``(O, rays)`` for ``case`` (a :func:`make_cases` entry) at grid ``N``:
    the exact-RAY reference (no diffraction inside the element)."""
    dx = case['span'] / N
    lat = oracle_lattice(case['presc'], case['w'], L, M, x0=x0, n_across=n_across)
    return oracle_field(lat, N, dx), oracle_rays(lat)


def is_plate(presc):
    return all(not np.isfinite(s['radius']) for s in presc['surfaces'])


def slab_field(E, dx, presc, lam=LAM, apertures=True):
    """EXACT scalar transfer through a plane-parallel plate (no Fresnel
    factors; neither the methods nor the ray reference carry them): the
    angular spectrum times ``exp(i kz t)`` in each glass layer, with the
    prescription's circular aperture applied at every face (Kirchhoff).
    ``apertures='entrance'`` applies it at the entrance face only (what the
    screen models do; measured identical to 3e-12)."""
    la = _la()
    if not is_plate(presc):
        raise ValueError('slab_field: not a plane-parallel prescription')
    N = E.shape[0]
    g = grid(N, dx)
    X, Y = np.meshgrid(g, g)
    a = presc.get('aperture_diameter')
    stop = ((X ** 2 + Y ** 2) <= (0.5 * a) ** 2) if (apertures and a) else None
    f = 2.0 * np.pi * np.fft.fftfreq(N, dx)
    KX, KY = np.meshgrid(f, f)
    out = E if stop is None else E * stop
    for surf, t in zip(presc['surfaces'][:-1], presc['thicknesses']):
        gl = surf['glass_after']
        n = 1.0 if gl == 'air' else float(la.get_glass_index(gl, lam))
        k = n * 2.0 * np.pi / lam
        kz = np.sqrt(k * k - KX * KX - KY * KY + 0j)
        S = np.fft.fft2(np.fft.ifftshift(out))
        out = np.fft.fftshift(np.fft.ifft2(S * np.exp(1j * kz * t)))
        if stop is not None and apertures != 'entrance':
            out = out * stop
    return out


def reference(case, N, L=0.0, M=0.0, n_across=241):
    """The test reference for ``case``: EXACT (:func:`slab_field`) for a
    plate, the exact-ray :func:`oracle` otherwise.  The ray set (focus,
    landing, direction) comes from the ray trace in both cases."""
    O, rays = oracle(case, N, L, n_across=n_across, M=M)
    if is_plate(case['presc']):
        dx = case['span'] / N
        O = slab_field(gauss(N, dx, case['w'], L=L, M=M), dx, case['presc'])
    return O, rays


def tilted_eikonal(x, y, R, L, M, x0=0.0, y0=0.0):
    """Exact point-source wavefront through the chief ray ``(x0, y0)`` with
    direction ``(L, M)``, source at signed AXIAL distance ``R`` (> 0
    diverging): ``(W, dW/dx, dW/dy)`` (m).  Written here independently of the
    library's ``TiltedCarrier`` so a sign or axis error there shows."""
    nz = np.sqrt(1.0 - L * L - M * M)
    if not np.isfinite(R):
        return L * (x - x0) + M * (y - y0), L + 0 * x, M + 0 * y
    a = x - x0 + R * L / nz
    b = y - y0 + R * M / nz
    r = np.sqrt(a * a + b * b + R * R)
    s = np.sign(R)
    return s * (r - abs(R) / nz), s * a / r, s * b / r


# ---------------------------------------------------------------------------
# geometric metrics from the field's own phase
# ---------------------------------------------------------------------------
def wave_rays(E, dx, rel_floor=1e-3, lam=LAM):
    """Local wave vector from the ANGLE of neighbour products (exact for a
    linear phase; a complex central difference under-reads as sin(k L dx))."""
    k = 2.0 * np.pi / lam
    I = np.abs(E) ** 2
    px = np.angle(E[:, 1:] * np.conj(E[:, :-1]))
    py = np.angle(E[1:, :] * np.conj(E[:-1, :]))
    Lw = np.zeros(E.shape)
    Mw = np.zeros(E.shape)
    Lw[:, 1:-1] = 0.5 * (px[:, 1:] + px[:, :-1]) / (k * dx)
    Mw[1:-1, :] = 0.5 * (py[1:, :] + py[:-1, :]) / (k * dx)
    m = I > rel_floor * I.max()
    m[:, 0] = m[:, -1] = m[0, :] = m[-1, :] = False
    ms = m[:, 1:] & m[:, :-1]
    g = grid(E.shape[0], dx)
    X, Y = np.meshgrid(g, g)
    return dict(x=X[m], y=Y[m], L=Lw[m], M=Mw[m], wt=I[m], mask=m,
                max_step=float(np.abs(px)[ms].max()) if ms.any() else 0.0)


def focus_metrics(r, z_land=None):
    w = r['wt'] / r['wt'].sum()
    Nz = np.sqrt(np.maximum(1 - r['L'] ** 2 - r['M'] ** 2, 1e-12))
    u, v, x, y = r['L'] / Nz, r['M'] / Nz, r['x'], r['y']

    def cov(a, b):
        return np.sum(w * (a - np.sum(w * a)) * (b - np.sum(w * b)))
    den = cov(u, u) + cov(v, v)
    z_r = -(cov(x, u) + cov(y, v)) / den if den > 0 else np.inf
    zl = z_r if z_land is None else z_land
    return dict(z_rms=float(z_r), cx=float(np.sum(w * (x + zl * u))),
                cy=float(np.sum(w * (y + zl * v))), u0=float(np.sum(w * u)),
                v0=float(np.sum(w * v)))


def oracle_dir_grid(rays, N, dx):
    """Reference ray directions linearly interpolated to the grid (cached on
    the ray dict)."""
    if rays.get('Lg') is not None and rays['Lg'].shape == (N, N):
        return rays['Lg'], rays['Mg']
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import Delaunay
    h = 1e-4 * np.sqrt(np.ptp(rays['x']) * np.ptp(rays['y']) / max(rays['x'].size, 1))
    jit = h * np.random.default_rng(1).standard_normal((rays['x'].size, 2))
    tri = Delaunay(np.column_stack([rays['x'], rays['y']]) + jit)
    g = grid(N, dx)
    X, Y = np.meshgrid(g, g)
    rays['Lg'] = LinearNDInterpolator(tri, rays['L'])(X, Y)
    rays['Mg'] = LinearNDInterpolator(tri, rays['M'])(X, Y)
    return rays['Lg'], rays['Mg']


def focus_compare(E, dx, rays, rel_floor=1e-2):
    """Field's direction field vs the reference directions on the SAME pixels
    with the SAME weights: focus error ``dz`` (secondary: unreliable at the
    ~1-20 um level on strongly converging beams -- prefer the focal profile),
    landing error, pointing error ``dpoint`` (rad)."""
    wr = wave_rays(E, dx, rel_floor=rel_floor)
    Lg, Mg = oracle_dir_grid(rays, E.shape[0], dx)
    Lo, Mo = Lg[wr['mask']], Mg[wr['mask']]
    ok = np.isfinite(Lo) & np.isfinite(Mo)
    if ok.sum() < 20:
        return dict(dz=np.nan, dcx=np.nan, dcy=np.nan, dpoint=np.nan, dir_rms=np.nan,
                    max_step=wr['max_step'], z_orc=np.nan)
    base = dict(x=wr['x'][ok], y=wr['y'][ok], wt=wr['wt'][ok])
    fw = focus_metrics(dict(base, L=wr['L'][ok], M=wr['M'][ok]))
    fo = focus_metrics(dict(base, L=Lo[ok], M=Mo[ok]))
    fw2 = focus_metrics(dict(base, L=wr['L'][ok], M=wr['M'][ok]), z_land=fo['z_rms'])
    ww = base['wt'] / base['wt'].sum()
    dL, dM = wr['L'][ok] - Lo[ok], wr['M'][ok] - Mo[ok]
    return dict(dz=fw['z_rms'] - fo['z_rms'], z_orc=fo['z_rms'], dcx=fw2['cx'] - fo['cx'],
                dcy=fw2['cy'] - fo['cy'],
                dpoint=float(np.hypot(fw['u0'] - fo['u0'], fw['v0'] - fo['v0'])),
                dir_rms=float(np.sqrt(np.sum(ww * (dL ** 2 + dM ** 2)))),
                max_step=wr['max_step'])


# ---------------------------------------------------------------------------
# focal-plane profiles
# ---------------------------------------------------------------------------
def focal_profiles(E, O, dx, rays, w, Nf=256, oversample=6.0, plate_f=None, O_focal=None,
                   lam=LAM):
    """Carry ``E`` and ``O`` to the reference's best focus with the exact zoom
    ASM.  Returns ``(Ef, Of, dxf, r_spot, z)``."""
    la = _la()
    k = 2.0 * np.pi / lam
    if plate_f is not None:
        # far-field profile behind a focus-free element: remove the reference's
        # mean direction (the same phase ramp on both fields, so the spot sits
        # on axis and the window fits any tilt), then an ideal lens of focal
        # length plate_f
        g = grid(E.shape[0], dx)
        fm = focus_metrics(rays)
        q = np.exp(-1j * k * ((g[None, :] ** 2 + g[:, None] ** 2) / (2 * plate_f)
                              + fm['u0'] * g[None, :] + fm['v0'] * g[:, None]))
        E, O = E * q, O * q
        z, cx, cy, wexit = plate_f, 0.0, 0.0, w
    else:
        fm = focus_metrics(rays)
        z, cx, cy = fm['z_rms'], fm['cx'], fm['cy']
        wt = rays['wt'] / rays['wt'].sum()
        xc, yc = np.sum(wt * rays['x']), np.sum(wt * rays['y'])
        wexit = np.sqrt(2 * np.sum(wt * ((rays['x'] - xc) ** 2 + (rays['y'] - yc) ** 2)))
    r_spot = lam * abs(z) / (np.pi * wexit)
    dxf = r_spot / oversample
    # keep the focal window inside the transform's faithful zone
    # (2 |centre| + N_out dx_out <= input period), else part of it holds
    # periodic replicas; the wing annulus needs >= 2 x 5 spot radii.
    period = E.shape[0] * dx
    room = period - 2.0 * max(abs(cx), abs(cy))
    Nf = int(min(Nf, 2 * int(0.5 * room / dxf)))
    if Nf < 64:
        raise ValueError(f'focal window does not fit the input period ({period:.3g} m) at '
                         f'centre ({cx:.3g}, {cy:.3g}) m; use a wider grid')
    kw = dict(centre_out=(float(cx), float(cy)), bandlimit=False)
    Ef = la.angular_spectrum_propagate_mft(E, float(z), lam, dx, dxf, Nf, **kw)
    Of = O_focal if O_focal is not None else la.angular_spectrum_propagate_mft(
        O, float(z), lam, dx, dxf, Nf, **kw)
    return np.asarray(Ef), np.asarray(Of), dxf, r_spot, float(z)


def profile_metrics(Ef, Of, dxf, r_spot, P_in):
    """Focal-profile comparison, normalised to the INPUT power."""
    Iw = np.abs(Ef) ** 2 * dxf * dxf / P_in
    Io = np.abs(Of) ** 2 * dxf * dxf / P_in
    g = grid(Ef.shape[0], dxf)
    X, Y = np.meshgrid(g, g)
    jo, io = np.unravel_index(np.argmax(Io), Io.shape)
    R = np.hypot(X - g[io], Y - g[jo]) / r_spot
    pk = Io.max()
    ann = (R >= WING_ANNULUS[0]) & (R < WING_ANNULUS[1])
    out = dict(f_err=field_err(Ef, Of)[0], I_err=rel_l2(Iw, Io), peak=float(Iw.max() / pk),
               wing_dB=float(10 * np.log10(max(Iw[ann].mean() / pk, 1e-30))),
               wing_dB_ref=float(10 * np.log10(max(Io[ann].mean() / pk, 1e-30))))
    for r in PROFILE_RADII:
        out[f'EE{r:g}'] = float(Iw[R < r].sum())
        out[f'EE{r:g}_ref'] = float(Io[R < r].sum())
    return out


def profile_cuts(Ef, Of, dxf, r_spot):
    """x-cut through the reference peak in dB re the reference peak."""
    Io, Iw = np.abs(Of) ** 2, np.abs(Ef) ** 2
    jo, io = np.unravel_index(np.argmax(Io), Io.shape)
    g = (grid(Ef.shape[0], dxf) - grid(Ef.shape[0], dxf)[io]) / r_spot
    pk = Io.max()
    return (g, 10 * np.log10(np.maximum(Iw[jo] / pk, 1e-12)),
            10 * np.log10(np.maximum(Io[jo] / pk, 1e-12)))


def score(out, E, dx, O, rays, w, plate=False, P_in=None):
    """Every score of a method's exit field ``out`` for input ``E`` against the
    reference ``(O, rays)``.  Caches the reference's focal field on ``rays``,
    keyed on the grid, the plate flag and the reference itself.  ``P_in``
    overrides ``power(E, dx)`` when the output grid differs from the input's
    (a chain's co-moving grid)."""
    out = np.asarray(out)
    Pin = power(E, dx) if P_in is None else float(P_in)
    es, ep, _ = field_err(out, O)
    fc = focus_compare(out, dx, rays)
    d = dict(P=power(out, dx) / Pin, err=es, err_pist=ep, dz=fc['dz'], dcx=fc['dcx'],
             dcy=fc['dcy'], dpoint=fc['dpoint'], dir_rms=fc['dir_rms'],
             max_step=fc['max_step'], z_orc=fc['z_orc'])
    key = (out.shape[0], float(dx), bool(plate),
           hash(np.ascontiguousarray(O[::7, ::7]).tobytes()))
    cache = rays.setdefault('_Of', {})
    Ef, Of, dxf, rs, zf = focal_profiles(out, O, dx, rays, w,
                                         plate_f=PLATE_F if plate else None,
                                         O_focal=cache.get(key))
    cache[key] = Of
    d.update(profile_metrics(Ef, Of, dxf, rs, Pin), r_spot=rs, z_focal=zf)
    return d


def oracle_floor(case, N, L=0.0, n_fine=361):
    """The reference's own accuracy: the ``n_fine^2``-lattice reference scored
    against the default 241^2 one (a method difference below these numbers
    cannot be resolved)."""
    dx = case['span'] / N
    E = gauss(N, dx, case['w'], L=L)
    O1, rays = oracle(case, N, L)
    O2, _ = oracle(case, N, L, n_across=n_fine)
    return score(O2, E, dx, O1, rays, case['w'], plate='plate' in case['name'])


def dark_pixels(out, O, rel=1e-3):
    """Pixels where the reference is bright and the method's output is dark
    (a truncation signature)."""
    a, b = np.abs(out), np.abs(O)
    return int(((a < rel * a.max()) & (b > rel * b.max())).sum())


# ---------------------------------------------------------------------------
# one convention for the wing check (both test files)
# ---------------------------------------------------------------------------
# Dynamic range of the wing comparison.  The ray reference agrees with the
# exact plate field (apertures included) to 0.5 dB down to -84 dB in the 3-5
# spot-radius annulus; below about -80 dB a Gaussian's annulus is set by its
# own tail, aperture diffraction and interpolation, not by the method.  So
# wings are judged ABOVE max(reference, WING_FLOOR_DB) only (flare,
# truncation rings), and a DEFICIT only where the reference itself is above
# the floor by more than the tolerance.
WING_FLOOR_DB = -80.0


def wing_verdict(s, tol_dB):
    """``None`` if the wing level agrees with the reference within ``tol_dB``
    inside the judged dynamic range, else a message."""
    w, wr = s['wing_dB'], s['wing_dB_ref']
    if w > max(wr, WING_FLOOR_DB) + tol_dB:
        return f"wing {w:.1f} dB above reference {wr:.1f} dB (floor {WING_FLOOR_DB:g})"
    if wr > WING_FLOOR_DB + tol_dB and w < wr - tol_dB:
        return f"wing {w:.1f} dB below reference {wr:.1f} dB"
    return None


# ---------------------------------------------------------------------------
# shared fixtures (no test module imports another's)
# ---------------------------------------------------------------------------
def relay_singlet_fixture():
    """A f ~ 60 mm N-BK7 singlet, 14 mm aperture, collimated 4.5 mm beam on
    N = 256 at 60 um (the b4 relay's first group): a case where the default
    order-6 polynomial ray map misses where the beam is."""
    la = _la()
    n, dx, w = 256, 60e-6, 4.5e-3
    g = grid(n, dx)
    env = np.exp(-((g[None, :] ** 2 + g[:, None] ** 2) / w ** 2)).astype(np.complex128)
    return env, dx, la.make_singlet(60e-3, -60e-3, 3e-3, 'N-BK7', aperture=14e-3)


def analytic_gaussian(N, dx, w0, L, z, lam=LAM):
    """Paraxial Gaussian beam (waist ``w0`` at z = 0, tilt ``L`` along x) a
    distance ``z`` on, in this library's exp(+i k z) convention (a tilt
    exp(+i k L x) walks to +x)."""
    k = 2.0 * np.pi / lam
    x = grid(N, dx)
    nz = np.sqrt(1 - L ** 2)
    zR = np.pi * w0 ** 2 / lam
    q, q0 = z - 1j * zR, -1j * zR
    xc = z * L / nz
    ex = np.sqrt(q0 / q) * np.exp(1j * k * (x - xc) ** 2 / (2 * q) + 1j * k * L * x)
    ey = np.sqrt(q0 / q) * np.exp(1j * k * x ** 2 / (2 * q))
    return np.outer(ey, ex) * np.exp(1j * k * nz * z)
