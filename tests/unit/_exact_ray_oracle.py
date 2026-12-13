"""Exact ray-trace oracle for PROFILE-level element tests (not a test module).

Compact copy of the method-matrix audit's oracle
(``validation/method_matrix/mm_common.py`` on the audit branch): a structured
lattice of rays is traced exactly to the element's exit-vertex plane; the
exit field is ``sqrt(I_in / |det J|) * exp(i k S)`` with ``S`` the exact
eikonal (input tilt included), interpolated onto the grid; both the method's
field and this oracle are carried to the oracle's best focus by the exact
zoom ASM and compared as PROFILES: focal intensity relative L2, the wing level
(mean intensity in 3-5 spot radii, dB re the reference peak), enclosed energy
at 1/2/3 spot radii, and pointing (intensity centroid offset in spot radii).
"""
import dataclasses

import numpy as np

import lumenairy as la
from lumenairy.raytrace import RayBundle, Surface, trace
from lumenairy.raytrace.trace import surfaces_from_prescription

LAM = 1.31e-6
K0 = 2 * np.pi / LAM


def grid(N, dx):
    return (np.arange(N) - N // 2) * dx


def gauss(N, dx, w, L=0.0, M=0.0):
    x = grid(N, dx)
    ex = np.exp(-(x ** 2) / w ** 2 + 1j * K0 * L * x)
    ey = np.exp(-(x ** 2) / w ** 2 + 1j * K0 * M * x)
    return (ey[:, None] * ex[None, :]).astype(np.complex128)


def fast_singlet(aperture=2.5e-3):
    """f ~ 15 mm N-BK7 biconvex, f/16 for w = 0.47 mm (the audit's 'fs')."""
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 15e-3
    return la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=aperture)


def _exit_surfaces(presc):
    sf = surfaces_from_prescription(presc)
    sf[-1] = dataclasses.replace(sf[-1], thickness=0.0)
    sf.append(Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf,
                      glass_before='air', glass_after='air', is_mirror=False,
                      thickness=0.0, label='exit_plane'))
    return sf


def oracle(presc, w, L=0.0, M=0.0, n_across=241, extent=3.0):
    t = np.linspace(-extent, extent, n_across) * w
    TX, TY = np.meshgrid(t, t)
    xi, yi = TX.ravel(), TY.ravel()
    n = xi.size
    Nz = np.sqrt(1.0 - L ** 2 - M ** 2)
    b = trace(RayBundle(x=xi.copy(), y=yi.copy(), z=np.zeros(n),
                        L=np.full(n, float(L)), M=np.full(n, float(M)),
                        N=np.full(n, Nz), wavelength=LAM,
                        alive=np.ones(n, bool), opd=np.zeros(n)),
              _exit_surfaces(presc), LAM, output_filter='last').image_rays
    sh = TX.shape
    return dict(x=b.x.reshape(sh), y=b.y.reshape(sh), L=b.L.reshape(sh),
                M=b.M.reshape(sh), S=(b.opd + L * xi + M * yi).reshape(sh),
                I0=np.exp(-2 * (xi ** 2 + yi ** 2) / w ** 2).reshape(sh),
                ok=np.asarray(b.alive, bool).reshape(sh), h=float(t[1] - t[0]))


def oracle_field(lat, N, dx):
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import Delaunay
    X, Y, h = lat['x'], lat['y'], lat['h']
    gx = np.gradient(X, h, h)
    gy = np.gradient(Y, h, h)
    J = np.abs(gx[1] * gy[0] - gx[0] * gy[1])
    ok = lat['ok'] & (J > 0)
    I = np.where(ok, lat['I0'] / np.where(J > 0, J, 1.0), 0.0)
    m = ok & (lat['I0'] > 1e-9)
    px, py, S = X[m], Y[m], lat['S'][m]
    B = np.column_stack([np.ones_like(px), px, py, px * px, px * py, py * py])
    cf, *_ = np.linalg.lstsq(B, S, rcond=None)
    jit = 1e-4 * h * np.random.default_rng(0).standard_normal((px.size, 2))
    tri = Delaunay(np.column_stack([px, py]) + jit)
    g = grid(N, dx)
    Xs, Ys = np.meshgrid(g, g)
    Rs = LinearNDInterpolator(tri, S - B @ cf)(Xs, Ys)
    As = LinearNDInterpolator(tri, np.sqrt(I[m]))(Xs, Ys)
    inside = np.isfinite(Rs) & np.isfinite(As)
    Sq = (cf[0] + cf[1] * Xs + cf[2] * Ys + cf[3] * Xs * Xs
          + cf[4] * Xs * Ys + cf[5] * Ys * Ys)
    return np.where(inside, As * np.exp(1j * K0 * (Sq + np.where(inside, Rs, 0.0))),
                    0.0).astype(np.complex128)


def _focus(lat):
    m = lat['ok'] & (lat['I0'] > 1e-6)
    w = lat['I0'][m] / lat['I0'][m].sum()
    Nz = np.sqrt(np.maximum(1 - lat['L'][m] ** 2 - lat['M'][m] ** 2, 1e-12))
    u, v = lat['L'][m] / Nz, lat['M'][m] / Nz
    x, y = lat['x'][m], lat['y'][m]

    def cov(a, b):
        return np.sum(w * (a - np.sum(w * a)) * (b - np.sum(w * b)))
    z = -(cov(x, u) + cov(y, v)) / (cov(u, u) + cov(v, v))
    cx, cy = np.sum(w * (x + z * u)), np.sum(w * (y + z * v))
    xc, yc = np.sum(w * x), np.sum(w * y)
    wexit = np.sqrt(2 * np.sum(w * ((x - xc) ** 2 + (y - yc) ** 2)))
    return float(z), float(cx), float(cy), float(wexit)


def profile_scores(E, O, dx, lat, P_in, Nf=256, os_=6.0):
    """Carry E and the oracle O to the oracle's best focus; score profiles."""
    z, cx, cy, wexit = _focus(lat)
    r_spot = LAM * abs(z) / (np.pi * wexit)
    dxf = r_spot / os_
    kw = dict(centre_out=(cx, cy), bandlimit=False)
    Ef = np.asarray(la.angular_spectrum_propagate_mft(E, z, LAM, dx, dxf, Nf, **kw))
    Of = np.asarray(la.angular_spectrum_propagate_mft(O, z, LAM, dx, dxf, Nf, **kw))
    Iw = np.abs(Ef) ** 2 * dxf * dxf / P_in
    Io = np.abs(Of) ** 2 * dxf * dxf / P_in
    g = grid(Nf, dxf)
    X, Y = np.meshgrid(g, g)
    jo, io = np.unravel_index(np.argmax(Io), Io.shape)
    R = np.hypot(X - g[io], Y - g[jo]) / r_spot
    pk = Io.max()
    ann = (R >= 3.0) & (R < 5.0)
    out = dict(
        I_err=float(np.linalg.norm(Iw - Io) / np.linalg.norm(Io)),
        wing_dB=float(10 * np.log10(max(Iw[ann].mean() / pk, 1e-30))),
        wing_dB_ref=float(10 * np.log10(max(Io[ann].mean() / pk, 1e-30))),
        point=float(np.hypot((Iw * X).sum() / Iw.sum() - (Io * X).sum() / Io.sum(),
                             (Iw * Y).sum() / Iw.sum() - (Io * Y).sum() / Io.sum())
                    / r_spot))
    for r in (1.0, 2.0, 3.0):
        out[f'EE{r:g}'] = float(Iw[R < r].sum())
        out[f'EE{r:g}_ref'] = float(Io[R < r].sum())
    return out
