"""Map the plate ghost: converging spherical Gaussian (focus |R| beyond the
entrance face) through the 3.2 mm N-BK7 plate, ray_subsample 4 with
inverse_map=False, against the exact slab (angular spectrum in glass).
Reports where |E_out| - |E_ref| is large: radius, azimuth, pixel count, and
the input amplitude the exact entrance point would carry.

usage: python plate_ghost_map.py [rs]
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402

LAM = 1.31e-6
DX = 1.442706830990462e-06
CARRIER = -0.0056530386987987576
T = 3.2e-3


def main():
    rs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    nb = float(la.get_glass_index('N-BK7', LAM))
    plate = la.make_singlet(np.inf, np.inf, T, 'N-BK7', aperture=4e-3)
    n = 2048
    x = (np.arange(n) - n // 2) * DX
    r2 = x[None, :] ** 2 + x[:, None] ** 2
    rr = np.sqrt(r2)
    k = 2 * np.pi / LAM
    Ein = (np.exp(-r2 / 0.54e-3 ** 2)
           * np.exp(-1j * k * (np.sqrt(r2 + CARRIER ** 2) - abs(CARRIER)))).astype(complex)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        kw = dict(inverse_map=False) if rs > 1 else {}
        Eo = np.asarray(la.apply_real_lens_traced(
            Ein, prescription=plate, wavelength=LAM, dx=DX, carrier=CARRIER, n_workers=1,
            amplitude_model='ray_density', preserve_input_phase='remap', remap_sampling='full',
            fit_radius_beam_factor=2.0, ray_subsample=rs, **kw))
    for w in wl:
        s = str(w.message)
        if 'exceed the simulation grid' not in s:
            print('  warning:', s[:300])
    ref = np.asarray(la.angular_spectrum_propagate(Ein, T, LAM / nb, DX))
    c = np.vdot(Eo, ref) / np.vdot(Eo, Eo)
    A, Ar = np.abs(c * Eo), np.abs(ref)
    pk = Ar.max()
    err = float(np.linalg.norm(c * Eo - ref) / np.linalg.norm(ref))
    print(f"rs {rs}: field error {err:.3e}; peak |E_ref| {pk:.3f}")
    D = A - Ar
    big = D > 0.05 * pk
    print(f"pixels with |E| - |E_ref| > 5% of peak: {int(big.sum())}")
    if big.any():
        print(f"  their radius: {rr[big].min()*1e3:.3f} .. {rr[big].max()*1e3:.3f} mm "
              f"(grid half-width {x[-1]*1e3:.3f} mm)")
        ang = np.degrees(np.arctan2(*np.nonzero(big)[::-1] - np.array([[n // 2], [n // 2]])))
        print(f"  azimuth histogram (deg, 8 bins): {np.histogram(ang, bins=8, range=(-180, 180))[0]}")
        j = np.unravel_index(np.argmax(D), D.shape)
        print(f"  worst pixel at r {rr[j]*1e3:.3f} mm (row {j[0]}, col {j[1]}): |E| {A[j]/pk:.3f} "
              f"vs ref {Ar[j]/pk:.2e} of peak")
    # radial profile (azimuthal max) of both
    edges = np.linspace(0, 1.45e-3, 30)
    print("  r mm   max|E|/pk   max|E_ref|/pk")
    for a, b in zip(edges[:-1], edges[1:]):
        m = (rr >= a) & (rr < b)
        print(f"  {0.5*(a+b)*1e3:5.3f}   {A[m].max()/pk:9.3e}   {Ar[m].max()/pk:9.3e}")


if __name__ == '__main__':
    main()
