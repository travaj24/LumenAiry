"""The chain's free leg after a fast group: is the error the PARABOLA frame?

The exit field of an f = 8 mm singlet (exact element, fine grid) is carried
2 / 6.2 mm three ways and compared with the exact angular spectrum:
  parabola frame  envelope = field / exp(i k r^2 / 2R)   (Fresnel-exact
                  for the full field; what the chain does after converting
                  its sphere-referenced envelope back to a parabola)
  sphere frame    envelope = field / exp(i k S(R)), S the exact sphere,
                  transported by the SAME co-moving step, re-attached to the
                  exact sphere S(R + z) at the output (rays through the
                  carrier's centre stay straight and the sphere stays a
                  sphere under exact propagation)

usage: python free_leg_sphere_frame.py [N]
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402
from lumenairy.propagators.carrier import propagate_carrier_referenced  # noqa: E402

LAM = 1.31e-6
K = 2 * np.pi / LAM


def S(r2, R):
    return np.sign(R) * (np.sqrt(r2 + R * R) - abs(R))


def ferr(F, ref):
    c = np.vdot(ref, F) / np.vdot(ref, ref)
    return float(np.linalg.norm(F - c * ref) / np.linalg.norm(F))


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    dx = 4e-3 / N
    nb = float(la.get_glass_index('N-BK7', LAM))
    Rl = 2 * (nb - 1) * 8e-3
    presc = la.make_singlet(Rl, -Rl, 2e-3, 'N-BK7', aperture=4e-3)
    x = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(x, x)
    r2 = X ** 2 + Y ** 2
    E = np.exp(-r2 / (0.8e-3) ** 2).astype(complex)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        Etf = np.asarray(la.apply_real_lens(E, prescription=presc, wavelength=LAM, dx=dx,
                                            surface_model='tangent_facet',
                                            on_screen_obliquity='silent'))
    R = -7.653e-3                      # the chain's paraxial R_out
    for z in (2e-3, 6.2e-3):
        for frame in ('parabola', 'sphere'):
            ref_c = np.exp(1j * K * (r2 / (2 * R) if frame == 'parabola' else S(r2, R)))
            env = Etf / ref_c
            cr = propagate_carrier_referenced(env, R, z, LAM, dx, gap_kernel='fresnel',
                                              transport='sziklas')
            dxo = cr.dx if not isinstance(cr.dx, tuple) else cr.dx[0]
            Ro = cr.R if not isinstance(cr.R, tuple) else cr.R[0]
            xo = (np.arange(N) - N // 2) * dxo
            Xo, Yo = np.meshgrid(xo, xo)
            r2o = Xo ** 2 + Yo ** 2
            out_c = np.exp(1j * K * (r2o / (2 * Ro) if frame == 'parabola' else S(r2o, Ro)))
            Fz = np.asarray(cr.env) * out_c
            ref = np.asarray(la.angular_spectrum_propagate_mft(Etf, z, LAM, dx, dxo, N,
                                                               bandlimit=False))
            print(f"N={N} z={z*1e3:.1f}mm {frame:8s} frame: vs exact ASM {ferr(Fz, ref):.3e} "
                  f"(R_out {Ro*1e3:.4f} mm, dx_out {dxo*1e6:.3f} um)", flush=True)


if __name__ == '__main__':
    main()
