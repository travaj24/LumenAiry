"""propagate_traced_carrier_chain: the free leg after a FAST group.

f = 8 mm N-BK7 singlet (f/5, exit NA ~0.14), collimated Gaussian w = 0.8 mm,
chain of that one group + final_distance; reference = the element
(tangent_facet, own trivial carrier, fine grid) + exact angular spectrum
(zoom onto the chain's own output lattice).  Prints the field error, the
best-fit residual phase (defocus / r^4) between chain and reference, and
the chain's stage bookkeeping (R_out, dx).

usage: python chain_free_leg_fast.py [fd_mm ...]
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402

LAM = 1.31e-6
K = 2 * np.pi / LAM


def gauss(N, dx, w):
    x = (np.arange(N) - N // 2) * dx
    return (np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2)).astype(complex)


def main():
    fds = [float(v) * 1e-3 for v in sys.argv[1:]] or [2e-3, 6.2e-3]
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 8e-3
    presc = la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=4e-3)
    for N in (512, 1024):
        dx = 4.0e-3 / N
        E = gauss(N, dx, 0.8e-3)
        for fd in fds:
            for kw in ({}, dict(transport='sziklas')):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    r = la.propagate_traced_carrier_chain(
                        E, [{'prescription': presc, 'gap_before': 0.0}], LAM, dx,
                        final_distance=fd, n_workers=1, **kw)
                F = np.asarray(r.field)
                Nr, dr = 2048, 4.0e-3 / 2048
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    Eb = np.asarray(la.apply_real_lens(
                        gauss(Nr, dr, 0.8e-3), prescription=presc, wavelength=LAM, dx=dr,
                        surface_model='tangent_facet',
                        carrier=la.TiltedCarrier(np.inf, 0.0, 0.0),
                        on_screen_obliquity='silent'))
                ref = np.asarray(la.angular_spectrum_propagate_mft(
                    Eb, fd, LAM, dr, r.dx, F.shape[0], bandlimit=False))
                c = np.vdot(ref, F) / np.vdot(ref, ref)
                fe = np.linalg.norm(F - c * ref) / np.linalg.norm(F)
                # residual phase fit a0 + a2 r^2 + a4 r^4 over the beam
                n = F.shape[0]
                x = (np.arange(n) - n // 2) * r.dx
                X, Y = np.meshgrid(x, x)
                r2 = X ** 2 + Y ** 2
                I = np.abs(ref) ** 2
                m = I > 1e-3 * I.max()
                ph = np.angle(F[m] * np.conj(ref[m]))
                w = I[m]
                rb = np.sqrt(np.sum(w * r2[m]) / w.sum()) * np.sqrt(2)
                A = np.c_[np.ones(m.sum()), r2[m] / rb ** 2, (r2[m] / rb ** 2) ** 2]
                cf, *_ = np.linalg.lstsq(A * np.sqrt(w)[:, None], ph * np.sqrt(w), rcond=None)
                st = [s for s in r.stages if 'R_out' in s]
                print(f"N={N} fd={fd*1e3:.1f}mm {str(kw or 'default'):26s}: field err {fe:.3e}; residual phase "
                      f"r^2 coef {cf[1]:+.4f} rad, r^4 {cf[2]:+.4f} rad at r_beam {rb*1e6:.1f} um; "
                      f"R_out {st[0]['R_out']*1e3 if st else float('nan'):.4f} mm, dx_out {r.dx*1e6:.3f} um, "
                      f"R_final {r.R}", flush=True)


if __name__ == '__main__':
    main()
