"""Capture the plate's fitted forward map (the _Cheb2DEvaluator instances the
call builds) and compare it along +x with the ANALYTIC ray map of a converging
spherical carrier (focus |R| beyond the entrance face) through a flat N-BK7
slab: x_out = r - t tan(theta'), sin(theta') = sin(theta)/n, theta =
atan(r/|R|).  Also Newton-inverts the fitted map at output radii across the
ghost annulus and reports the entrance radius it lands on, the fitted det J,
and the true entrance radius.

usage: python plate_fit_vs_analytic.py [rs]
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402

LAM = 1.31e-6
DX_CHAIN = 1.442706830990462e-06
CARRIER = -0.0056530386987987576
T = 3.2e-3


def gauss(N, dx, w):
    x = (np.arange(N) - N // 2) * dx
    return (np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2)).astype(complex)


def main():
    rs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    nb = float(la.get_glass_index('N-BK7', LAM))
    plate = la.make_singlet(np.inf, np.inf, T, 'N-BK7', aperture=4e-3)
    n = 2048
    xg = (np.arange(n) - n // 2) * DX_CHAIN
    r2g = xg[None, :] ** 2 + xg[:, None] ** 2
    k = 2 * np.pi / LAM
    # converging spherical wave toward a focus |R| beyond the entrance face
    Ein = gauss(n, DX_CHAIN, 0.54e-3) * np.exp(-1j * k * (np.sqrt(r2g + CARRIER ** 2)
                                                         - abs(CARRIER)))
    made = []
    orig_init = LT._Cheb2DEvaluator.__init__

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        made.append(self)
    LT._Cheb2DEvaluator.__init__ = init
    try:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter('always')
            la.apply_real_lens_traced(
                Ein, prescription=plate, wavelength=LAM, dx=DX_CHAIN, carrier=CARRIER,
                n_workers=1, amplitude_model='ray_density', preserve_input_phase='remap',
                remap_sampling='full', fit_radius_beam_factor=2.0, ray_subsample=rs,
                inverse_map=False)
    finally:
        LT._Cheb2DEvaluator.__init__ = orig_init
    for w in wl:
        print('  warning:', str(w.message)[:240])
    Sx, Sy = made[-3], made[-2]
    R = abs(CARRIER)

    def xtrue(r):
        th = np.arctan(r / R)
        thp = np.arcsin(np.sin(th) / nb)
        return r - T * np.tan(thp)
    r = np.linspace(0, 2.0e-3, 21)
    fx, jxx, jxy = Sx.ev_value_and_grad(r, 0 * r)
    fy, jyx, jyy = Sy.ev_value_and_grad(r, 0 * r)
    det = jxx * jyy - jxy * jyx
    print(f"{'r_in mm':>8s} {'x_fit mm':>10s} {'x_true mm':>10s} {'fit-true um':>12s} {'detJ fit':>9s}")
    for i in range(r.size):
        print(f"{r[i]*1e3:8.3f} {fx[i]*1e3:10.4f} {xtrue(r[i])*1e3:10.4f} "
              f"{(fx[i]-xtrue(r[i]))*1e6:12.3f} {det[i]:9.4f}")
    # Newton on the fitted map at output radii across the ghost annulus
    print("Newton on the fitted map (start r_out/M):")
    M = float(jxx[0])
    from scipy.optimize import brentq
    for ro in np.linspace(0.6e-3, 1.4e-3, 9):
        xe = ro / M
        for _ in range(60):
            f, a, _b = Sx.ev_value_and_grad(np.array([xe]), np.array([0.0]))
            xe = float(np.clip(xe - (f[0] - ro) / a[0], -2e-3, 2e-3))
        f, a, _b = Sx.ev_value_and_grad(np.array([xe]), np.array([0.0]))
        try:
            rt = brentq(lambda q: xtrue(q) - ro, 0, 2.0e-3)
        except ValueError:
            rt = float('nan')
        print(f"  r_out {ro*1e3:.3f} mm -> entrance {xe*1e3:.4f} mm (residual "
              f"{(f[0]-ro)*1e6:.2e} um, dx_out/dx_in {a[0]:.4f}); true entrance {rt*1e3:.4f} mm; "
              f"|E_in| there {np.exp(-(xe/0.54e-3)**2):.2e} vs {np.exp(-(rt/0.54e-3)**2):.2e}")


if __name__ == '__main__':
    main()
