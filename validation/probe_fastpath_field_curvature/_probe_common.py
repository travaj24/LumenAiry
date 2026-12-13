"""Shared machinery for the fast-path field-curvature probe ladder.

Oracle: exact sequential ray trace (lumenairy.raytrace) through the SAME
prescription.  Wave methods return the field on the exit vertex plane; both
are reduced to the same "ray set" (position, direction, weight) on that plane
and the SAME closed-form geometric metrics are evaluated on each:

  * best-focus distance from the exit vertex: RMS-spot minimum, and the
    tangential / sagittal (variance along / across the field azimuth) minima
  * landing centroid at the oracle's RMS best focus
  * the residual wavefront (method phase minus oracle eikonal), fitted with a
    low-order polynomial from its GRADIENT (no phase unwrapping), reported as
    defocus / astig / coma coefficients and RMS after piston/tilt/focus removal.

The wave field's local direction is taken from its own phase gradient
(Im(E* grad E) / (k |E|^2)), so nothing about the wave method is assumed.

Only the worktree library is imported (sys.path is pointed at it).
"""
import os
import sys
import time
import tracemalloc

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_WT = os.path.abspath(os.path.join(_HERE, '..', '..'))
if _WT not in sys.path:
    sys.path.insert(0, _WT)

import lumenairy as la  # noqa: E402
from lumenairy.raytrace import Surface  # noqa: E402
from lumenairy.raytrace.trace import (surfaces_from_prescription,  # noqa: E402
                                      trace)
from lumenairy.raytrace.surface import RayBundle  # noqa: E402

assert os.path.abspath(la.__file__).startswith(_WT), la.__file__


# ---------------------------------------------------------------------------
# sources
# ---------------------------------------------------------------------------
def grid(N, dx):
    x = (np.arange(N) - N // 2) * dx
    return x


def gauss_beam(N, dx, w, L, M, lam, x0=0.0, y0=0.0):
    """Collimated Gaussian, 1/e^2 intensity radius w, plane-wave direction
    cosines (L, M), centred at (x0, y0) on the input plane."""
    x = grid(N, dx)
    k = 2 * np.pi / lam
    ex = np.exp(-((x - x0) ** 2) / w ** 2) * np.exp(1j * k * L * x)
    ey = np.exp(-((x - y0) ** 2) / w ** 2) * np.exp(1j * k * M * x)
    return (ey[:, None] * ex[None, :]).astype(np.complex128)


# ---------------------------------------------------------------------------
# oracle
# ---------------------------------------------------------------------------
def _bundle(x, y, L, M, lam):
    n = len(x)
    N = np.sqrt(1.0 - L ** 2 - M ** 2)
    return RayBundle(x=np.asarray(x, float), y=np.asarray(y, float),
                     z=np.zeros(n), L=np.asarray(L, float) * np.ones(n),
                     M=np.asarray(M, float) * np.ones(n), N=N * np.ones(n),
                     wavelength=lam, alive=np.ones(n, bool), opd=np.zeros(n))


def exit_surfaces(presc, after=0.0):
    """Prescription surfaces with the final plane at the LAST VERTEX
    (+ ``after`` metres of air)."""
    import dataclasses
    sf = surfaces_from_prescription(presc)
    sf[-1] = dataclasses.replace(sf[-1], thickness=float(after))
    sf.append(Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf,
                      glass_before='air', glass_after='air', is_mirror=False,
                      thickness=0.0, label='exit_plane'))
    return sf


def oracle_rays(presc, lam, w, L, M, x0=0.0, y0=0.0, n_across=121,
                extent=2.0, surfaces=None):
    """Trace a square grid of rays (within ``extent`` * w of the beam centre)
    from the input vertex plane to the exit vertex plane.

    Returns dict(x, y, L, M, wt, S) on the exit plane; S is the full eikonal
    k-free OPL (metres) including the input plane-wave phase L x + M y."""
    t = np.linspace(-extent, extent, n_across) * w
    TX, TY = np.meshgrid(t, t)
    m = (TX ** 2 + TY ** 2) <= (extent * w) ** 2
    xi = TX[m] + x0
    yi = TY[m] + y0
    wt = np.exp(-2 * ((xi - x0) ** 2 + (yi - y0) ** 2) / w ** 2)
    sf = surfaces if surfaces is not None else exit_surfaces(presc)
    res = trace(_bundle(xi, yi, L, M, lam), sf, lam, output_filter='last')
    b = res.image_rays
    ok = np.asarray(b.alive, bool)
    S = b.opd + L * xi + M * yi
    return dict(x=b.x[ok], y=b.y[ok], L=b.L[ok], M=b.M[ok], N=b.N[ok],
                wt=wt[ok], S=S[ok], xi=xi[ok], yi=yi[ok], n_dead=int((~ok).sum()))


# ---------------------------------------------------------------------------
# wave -> rays
# ---------------------------------------------------------------------------
def wave_rays(E, dx, lam, rel_floor=1e-3, ref=None):
    """Ray set from a sampled field: direction from the phase gradient.

    ``ref`` (optional) = (Lref, Mref) callable or None -- not needed when the
    phase per pixel is < pi; a guard checks that."""
    k = 2 * np.pi / lam
    I = np.abs(E) ** 2
    Imax = I.max()
    # Local wavenumber from the ANGLE of neighbour products (exact for a
    # linear phase as long as the per-pixel step is < pi).  NB a plain
    # complex central difference Im(E* dE)/(k|E|^2) returns sin(k L dx)/(k dx)
    # -- a 31 % under-read at a 1.44 rad step (found the hard way, rung 1).
    px = np.angle(E[:, 1:] * np.conj(E[:, :-1]))      # (N, N-1)
    py = np.angle(E[1:, :] * np.conj(E[:-1, :]))      # (N-1, N)
    Lw = np.zeros(E.shape)
    Mw = np.zeros(E.shape)
    Lw[:, 1:-1] = 0.5 * (px[:, 1:] + px[:, :-1]) / (k * dx)
    Mw[1:-1, :] = 0.5 * (py[1:, :] + py[:-1, :]) / (k * dx)
    m = (I > rel_floor * Imax)
    m[:, 0] = m[:, -1] = m[0, :] = m[-1, :] = False
    mstep = m[:, 1:] & m[:, :-1]
    step = np.abs(px)
    max_step = float(step[mstep].max()) if mstep.any() else 0.0
    N = E.shape[0]
    x = grid(N, dx)
    X, Y = np.meshgrid(x, x)
    return dict(x=X[m], y=Y[m], L=Lw[m], M=Mw[m], wt=I[m],
                max_phase_step=max_step, power=float(I.sum() * dx * dx))


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def focus_metrics(r, az=0.0, z_land=None):
    """Closed-form geometric foci of a weighted ray set propagated in air.

    az: field azimuth (rad) -- 'tangential' = variance along (cos az, sin az).
    Returns dict(z_rms, z_tan, z_sag, cx, cy at z_land (or z_rms), rms at z)."""
    w = r['wt'] / r['wt'].sum()
    Nz = np.sqrt(np.maximum(1 - r['L'] ** 2 - r['M'] ** 2, 1e-12))
    u = r['L'] / Nz
    v = r['M'] / Nz
    x = r['x']
    y = r['y']
    ca, sa = np.cos(az), np.sin(az)
    t_pos = ca * x + sa * y
    s_pos = -sa * x + ca * y
    t_dir = ca * u + sa * v
    s_dir = -sa * u + ca * v

    def cov(a, b):
        return np.sum(w * (a - np.sum(w * a)) * (b - np.sum(w * b)))

    z_t = -cov(t_pos, t_dir) / cov(t_dir, t_dir)
    z_s = -cov(s_pos, s_dir) / cov(s_dir, s_dir)
    z_r = -(cov(x, u) + cov(y, v)) / (cov(u, u) + cov(v, v))
    zl = z_r if z_land is None else z_land
    cx = np.sum(w * (x + zl * u))
    cy = np.sum(w * (y + zl * v))
    rms = np.sqrt(cov(x + zl * u, x + zl * u) + cov(y + zl * v, y + zl * v))
    # chief direction (weighted mean)
    return dict(z_rms=z_r, z_tan=z_t, z_sag=z_s, cx=cx, cy=cy, rms=rms,
                u0=np.sum(w * u), v0=np.sum(w * v))


def focus_compare(E, dx, lam, orc, az=0.0, z_land=None, rel_floor=1e-2):
    """Apples-to-apples foci: the wave's rays and the ORACLE's directions
    interpolated to the SAME pixels with the SAME intensity weights, so the
    only difference between the two closed-form foci is the direction field.
    Also reports the weighted rms and max of the direction error (outlier
    check)."""
    from scipy.interpolate import LinearNDInterpolator
    wr = wave_rays(E, dx, lam, rel_floor=rel_floor)
    pts = np.column_stack([orc['x'], orc['y']])
    Lo = LinearNDInterpolator(pts, orc['L'])(wr['x'], wr['y'])
    Mo = LinearNDInterpolator(pts, orc['M'])(wr['x'], wr['y'])
    ok = np.isfinite(Lo) & np.isfinite(Mo)
    w = dict(x=wr['x'][ok], y=wr['y'][ok], wt=wr['wt'][ok])
    rw = dict(w, L=wr['L'][ok], M=wr['M'][ok])
    ro = dict(w, L=Lo[ok], M=Mo[ok])
    fw = focus_metrics(rw, az, z_land=z_land)
    fo = focus_metrics(ro, az, z_land=z_land)
    dL = rw['L'] - ro['L']
    dM = rw['M'] - ro['M']
    ww = w['wt'] / w['wt'].sum()
    return dict(dz_rms=fw['z_rms'] - fo['z_rms'], dz_tan=fw['z_tan'] - fo['z_tan'],
                dz_sag=fw['z_sag'] - fo['z_sag'], dcx=fw['cx'] - fo['cx'],
                dcy=fw['cy'] - fo['cy'], z_rms_orc=fo['z_rms'],
                dir_err_rms=float(np.sqrt(np.sum(ww * (dL ** 2 + dM ** 2)))),
                dir_err_max=float(np.sqrt(np.max(dL ** 2 + dM ** 2))),
                frac_px=float(ok.mean()))


def residual_modes(E, dx, lam, orc, rel_floor=1e-2, deg=6):
    """Fit the residual wavefront phase(E) - k*S_oracle from its gradient.

    Oracle eikonal gradient on the exit plane = (L, M) of the oracle rays,
    interpolated to the grid.  Returns coefficient dict (OPD metres) on the
    basis {x, y, x^2+y^2, x^2-y^2, 2xy, x r^2, y r^2, r^4} plus the RMS (waves)
    of the residual after piston/tilt and after piston/tilt/defocus, weighted
    by intensity over pixels above rel_floor.  Normalised radius = the
    intensity-weighted rms radius * 2 (stated in 'r0')."""
    from scipy.interpolate import LinearNDInterpolator
    wr = wave_rays(E, dx, lam, rel_floor=rel_floor)
    pts = np.column_stack([orc['x'], orc['y']])
    iL = LinearNDInterpolator(pts, orc['L'])
    iM = LinearNDInterpolator(pts, orc['M'])
    Lo = iL(wr['x'], wr['y'])
    Mo = iM(wr['x'], wr['y'])
    ok = np.isfinite(Lo) & np.isfinite(Mo) & np.isfinite(wr['L'])
    # residual OPD gradient (direction-cosine difference = d(OPD)/dx)
    gx = (wr['L'] - Lo)[ok]
    gy = (wr['M'] - Mo)[ok]
    x = wr['x'][ok]
    y = wr['y'][ok]
    wt = wr['wt'][ok]
    wt = wt / wt.sum()
    xc = np.sum(wt * x)
    yc = np.sum(wt * y)
    r0 = 2 * np.sqrt(np.sum(wt * ((x - xc) ** 2 + (y - yc) ** 2)))
    X = (x - xc) / r0
    Y = (y - yc) / r0
    # monomial basis x^i y^j, 1 <= i+j <= deg; gradient design matrix
    terms = [(i, j) for d in range(1, deg + 1) for i in range(d + 1)
             for j in [d - i]]
    Ax = np.zeros((len(x), len(terms)))
    Ay = np.zeros((len(x), len(terms)))
    for c, (i, j) in enumerate(terms):
        Ax[:, c] = (i * X ** (i - 1) * Y ** j if i > 0 else 0.0) / r0
        Ay[:, c] = (j * X ** i * Y ** (j - 1) if j > 0 else 0.0) / r0
    sw = np.sqrt(wt)
    A = np.vstack([Ax * sw[:, None], Ay * sw[:, None]])
    b = np.concatenate([gx * sw, gy * sw])
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    W = np.zeros_like(X)
    for c, (i, j) in enumerate(terms):
        W += coef[c] * X ** i * Y ** j

    def wrms(F, basis):
        B = np.column_stack(basis) * np.sqrt(wt)[:, None]
        cc, *_ = np.linalg.lstsq(B, F * np.sqrt(wt), rcond=None)
        R = F - np.column_stack(basis) @ cc
        return np.sqrt(np.sum(wt * R ** 2)), cc

    one = np.ones_like(X)
    R2 = X ** 2 + Y ** 2
    rms_pt, _ = wrms(W, [one, X, Y])
    rms_ptf, ccf = wrms(W, [one, X, Y, R2])
    _, cc_full = wrms(W, [one, X, Y, R2, X ** 2 - Y ** 2, 2 * X * Y,
                          X * R2, Y * R2, R2 ** 2])
    names = ['piston', 'tilt_x', 'tilt_y', 'defocus', 'astig0', 'astig45',
             'coma_x', 'coma_y', 'spher']
    out = {n: float(v) / lam for n, v in zip(names, cc_full)}   # waves at r0
    out.update(rms_pt_waves=float(rms_pt) / lam,
               rms_ptf_waves=float(rms_ptf) / lam,
               r0=float(r0), n_px=int(ok.sum()),
               max_phase_step=wr['max_phase_step'])
    return out


# ---------------------------------------------------------------------------
# runner helper
# ---------------------------------------------------------------------------
def timed(fn, *a, **k):
    tracemalloc.start()
    t0 = time.perf_counter()
    out = fn(*a, **k)
    dt = time.perf_counter() - t0
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return out, dt, peak / 1e9


def fmt_row(d, keys):
    return '  '.join(f"{k}={d[k]:+.4g}" if isinstance(d[k], float) else
                     f"{k}={d[k]}" for k in keys)
