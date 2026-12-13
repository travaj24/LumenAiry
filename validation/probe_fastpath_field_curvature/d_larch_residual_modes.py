"""Where does the ~1 % field residual of a design-larch acceptance tile sit?
Decompose the field difference (chain tile vs the stopped exact-eikonal
reference, the acceptance scorer's comparison) into piston, tilt, defocus,
spherical and the remainder, in waves rms.

Two domains:
  * PUPIL: both fields transformed to their angular spectrum (the fine tile,
    1024 x 0.2 um, and the reference resampled onto the same grid by the
    scorer's exact DFT); the phase of T^ conj(R^) fitted, weight |R^|^2, over
    the spectral support where |R^|^2 > 1e-3 of its peak, on the Zernike
    terms piston, tilt x / y, defocus 2 rho^2 - 1, primary spherical
    6 rho^4 - 6 rho^2 + 1 (rho = direction / its support radius).  These ARE
    the aberrations a pupil carries.
  * READ-OUT PLANE (as asked): the phase of T conj(R) at the design plane,
    weight |R|^2, within the scorer's +-12.8 um crop, on 1, x, y, r^2, r^4.
Then the field rel L2 in the scorer's crop after removing each fitted term
cumulatively (applied in the pupil), and the amplitude-only part.

usage: python d_larch_residual_modes.py <tile.npz> <exact_ref.npz>
"""
import json
import sys

import numpy as np


def load(tf, ef):
    ex = np.load(ef, allow_pickle=True)
    Ec = np.asarray(ex['crop_design'], complex)
    dxe = float(ex['dx'])
    cc = ex['crop_centre_xy']
    cl = ex['chief_landing_xy']
    ne = Ec.shape[0]
    Af = np.fft.fft2(Ec)
    f = np.fft.fftfreq(ne, dxe)
    d = np.load(tf)
    m = json.loads(str(d['meta']))
    F = np.asarray(d['fine'], complex)
    dxo = float(m.get('dxo', 2e-7))
    no = F.shape[0]
    xt = m['centre_fine'][0] + (np.arange(no) - no // 2) * dxo
    yt = m['centre_fine'][1] + (np.arange(no) - no // 2) * dxo
    R = (np.exp(2j * np.pi * f[None, :] * (yt[:, None] - (cc[1] - ne // 2 * dxe))) @ Af @
         np.exp(2j * np.pi * f[:, None] * (xt[None, :] - (cc[0] - ne // 2 * dxe)))) / (ne * ne)
    return F, R, xt, yt, cl, dxo, float(ex['wavelength']) if 'wavelength' in ex.files else 1.31e-6


def crop_rel(T, R, xt, yt, cl):
    si = np.nonzero(np.abs(xt - cl[0]) <= 12.8e-6)[0]
    sj = np.nonzero(np.abs(yt - cl[1]) <= 12.8e-6)[0]
    a, b = T[np.ix_(sj, si)].ravel(), R[np.ix_(sj, si)].ravel()
    c = np.vdot(b, a) / np.vdot(b, b)
    return float(np.linalg.norm(a - c * b) / np.linalg.norm(a))


def wfit(ph, w, cols):
    A = np.column_stack(cols) * np.sqrt(w)[:, None]
    sol, *_ = np.linalg.lstsq(A, ph * np.sqrt(w), rcond=None)
    return sol


def main():
    tf, ef = sys.argv[1], sys.argv[2]
    T, R, xt, yt, cl, dxo, lam = load(tf, ef)
    n = T.shape[0]
    base = crop_rel(T, R, xt, yt, cl)
    si = np.nonzero(np.abs(xt - cl[0]) <= 12.8e-6)[0]
    sj = np.nonzero(np.abs(yt - cl[1]) <= 12.8e-6)[0]
    It = np.abs(T[np.ix_(sj, si)]) ** 2
    Ir = np.abs(R[np.ix_(sj, si)]) ** 2
    Ir = Ir * It.sum() / Ir.sum()
    il2 = float(np.linalg.norm(It - Ir) / np.linalg.norm(Ir))
    print(f"tile {tf}\nref {ef}\nfield rel L2 in the scorer crop: {base:.4e} (scorer: same definition); "
          f"intensity rel L2 in the crop (power-normalised): {il2:.4e}")
    # ---- pupil ----
    Th = np.fft.fftshift(np.fft.fft2(T))
    Rh = np.fft.fftshift(np.fft.fft2(R))
    fx = np.fft.fftshift(np.fft.fftfreq(n, dxo)) * lam      # direction cosines
    FX, FY = np.meshgrid(fx, fx)
    wR = np.abs(Rh) ** 2
    sup = wR > 1e-3 * wR.max()
    jc = (wR * FX).sum() / wR.sum(), (wR * FY).sum() / wR.sum()
    rr = np.hypot(FX - jc[0], FY - jc[1])
    rho_max = float(rr[sup].max())
    rho = rr / rho_max
    px, py = (FX - jc[0]) / rho_max, (FY - jc[1]) / rho_max
    q = (Th * np.conj(Rh))[sup]
    q = q * np.exp(-1j * np.angle(np.vdot(np.abs(Rh[sup]) ** 2, q)))     # remove mean phase first
    ph = np.angle(q)
    w = wR[sup]
    names = ['piston', 'tilt x', 'tilt y', 'defocus', 'spherical']
    zern = [np.ones(w.size), px[sup], py[sup], 2 * rho[sup] ** 2 - 1,
            6 * rho[sup] ** 4 - 6 * rho[sup] ** 2 + 1]
    sol = wfit(ph, w, zern)
    tot_rms = float(np.sqrt((w * (ph - (w * ph).sum() / w.sum()) ** 2).sum() / w.sum())) / (2 * np.pi)
    print(f"\nPUPIL (support NA radius {rho_max:.4f}, centre {jc[0]:+.5f},{jc[1]:+.5f}); phase "
          f"difference rms (weighted, piston removed) {tot_rms:.5f} waves")
    fitted = np.zeros_like(ph)
    for nm, s, z in zip(names, sol, zern):
        zr = float(np.sqrt((w * (z - (w * z).sum() / w.sum()) ** 2).sum() / w.sum())) if nm != 'piston' else 1.0
        print(f"   {nm:10s} coefficient {s / (2 * np.pi):+.5f} waves  rms contribution "
              f"{abs(s) * zr / (2 * np.pi):.5f} waves")
        fitted = fitted + s * z
    rem = ph - fitted
    rem_rms = float(np.sqrt((w * (rem - (w * rem).sum() / w.sum()) ** 2).sum() / w.sum())) / (2 * np.pi)
    print(f"   remainder rms {rem_rms:.5f} waves")
    # cumulative removal, applied in the pupil
    print("\nfield rel L2 in the scorer crop after removing, cumulatively:")
    acc = np.zeros(Th.shape)
    for k_, (nm, s) in enumerate(zip(names, sol)):
        full = [np.ones_like(rho), px, py, 2 * rho ** 2 - 1, 6 * rho ** 4 - 6 * rho ** 2 + 1][k_]
        acc = acc + s * full
        T2 = np.fft.ifft2(np.fft.ifftshift(Th * np.exp(-1j * acc)))
        print(f"   + {nm:10s} -> {crop_rel(T2, R, xt, yt, cl):.4e}")
    # phase-only vs amplitude-only
    Tphase = np.fft.ifft2(np.fft.ifftshift(np.abs(Rh) * np.exp(1j * np.angle(Th))))
    Tamp = np.fft.ifft2(np.fft.ifftshift(np.abs(Th) * np.exp(1j * np.angle(Rh))))
    print(f"   pupil PHASE of the chain with the reference's pupil amplitude: {crop_rel(Tphase, R, xt, yt, cl):.4e}")
    print(f"   pupil AMPLITUDE of the chain with the reference's pupil phase: {crop_rel(Tamp, R, xt, yt, cl):.4e}")
    # ---- read-out plane ----
    si = np.nonzero(np.abs(xt - cl[0]) <= 12.8e-6)[0]
    sj = np.nonzero(np.abs(yt - cl[1]) <= 12.8e-6)[0]
    Tc, Rc = T[np.ix_(sj, si)], R[np.ix_(sj, si)]
    X, Y = np.meshgrid(xt[si] - cl[0], yt[sj] - cl[1])
    r2 = (X ** 2 + Y ** 2) / (12.8e-6) ** 2
    qq = (Tc * np.conj(Rc)).ravel()
    ww = (np.abs(Rc) ** 2).ravel()
    qq = qq * np.exp(-1j * np.angle(np.vdot(ww, qq)))
    p2 = np.angle(qq)
    cols = [np.ones(ww.size), X.ravel() / 12.8e-6, Y.ravel() / 12.8e-6, r2.ravel(), r2.ravel() ** 2]
    s2 = wfit(p2, ww, cols)
    tot2 = float(np.sqrt((ww * (p2 - (ww * p2).sum() / ww.sum()) ** 2).sum() / ww.sum())) / (2 * np.pi)
    r_ = p2 - np.column_stack(cols) @ s2
    rem2 = float(np.sqrt((ww * (r_ - (ww * r_).sum() / ww.sum()) ** 2).sum() / ww.sum())) / (2 * np.pi)
    print(f"\nREAD-OUT PLANE (+-12.8 um, weight |R|^2): phase difference rms {tot2:.5f} waves; terms "
          f"(waves at 12.8 um) piston {s2[0]/(2*np.pi):+.5f} tilt {s2[1]/(2*np.pi):+.5f}/{s2[2]/(2*np.pi):+.5f}"
          f" r^2 {s2[3]/(2*np.pi):+.5f} r^4 {s2[4]/(2*np.pi):+.5f}; remainder rms {rem2:.5f} waves")
    amp = np.abs(Tc) / np.sqrt((np.abs(Tc) ** 2).sum()) - np.abs(Rc) / np.sqrt((np.abs(Rc) ** 2).sum())
    print(f"   amplitude-only rel L2 (normalised |T| vs |R|): {np.linalg.norm(amp):.4e}")


if __name__ == '__main__':
    main()
