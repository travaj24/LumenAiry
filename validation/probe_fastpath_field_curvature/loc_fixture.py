"""LOCALISE the chain's pupil defocus + spherical error on the stop / glass /
focus fixture (stop_glass_focus_validation.py), plane by plane against the
converged full-wave arm B.

Planes: after the block, after the gap (singlet input), at the lens exit vertex
(the chain's singlet output vs B's apply_real_lens output and vs the exact
ray reference C's exit field), then the focal plane through each read-out:
  * the chain as run (final_leg 'auto' -> its route recorded in the stages);
  * final_leg 'exact';
  * the chain's lens-exit field carried by an EXACT angular-spectrum transfer
    (upsampled to 5 um, exact sphere re-chirp) -- transport tested without
    any chain read-out;
  * B's lens-exit field through the chain's read-outs (exact, and the
    paraxial focus read-out) -- read-out tested without the chain transport.
At every plane: pupil-phase decomposition (piston, tilt, defocus 2 rho^2 - 1,
spherical 6 rho^4 - 6 rho^2 + 1, remainder; waves) weighted by |B|^2, and the
amplitude difference; at the focus also the wing power outside 1.6/3/5/10
FWHM against B.

usage: python loc_fixture.py [t_mm] [edge]
"""
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402, I001
import stop_glass_focus_validation as V  # noqa: E402
la = V.la
import lumenairy.elements as ELM  # noqa: E402
import lumenairy.propagators.carrier as CM  # noqa: E402

T = float(sys.argv[1]) * 1e-3 if len(sys.argv) > 1 else 2e-3
EDGE = sys.argv[2] if len(sys.argv) > 2 else 'hard'
K = 2 * np.pi / V.LAM
DXW, HALF = 5e-6, 8e-3
M = int(round(V.DXC / DXW))


def sphere(R, x, y):
    if not np.isfinite(R):
        return np.zeros(np.broadcast(x, y).shape)
    r2 = x * x + y * y
    return np.sign(R) * (np.sqrt(r2 + R * R) - abs(R))


def down_to_chain(uf):
    """Fine (5 um, index n/2 at 0) -> the chain grid (40 um x 256), Fourier crop."""
    n = uf.shape[0]
    nc = n // M
    U = np.fft.fftshift(np.fft.fft2(uf))
    a = (n - nc) // 2
    u = np.fft.ifft2(np.fft.ifftshift(U[a:a + nc, a:a + nc])) / (M * M)
    o = nc // 2 - V.NCH // 2
    return u[o:o + V.NCH, o:o + V.NCH]


def decomp(ua, ub, dx, rho_a):
    """Pupil-plane comparison of two smooth fields on the same grid."""
    n = ua.shape[0]
    x = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(x, x)
    w = np.abs(ub) ** 2
    s = w > 1e-3 * w.max()
    r = np.hypot(X, Y)[s] / rho_a
    px, py = X[s] / rho_a, Y[s] / rho_a
    q = (ua * np.conj(ub))[s]
    ww = w[s]
    q = q * np.exp(-1j * np.angle(np.vdot(ww, q)))
    ph = np.angle(q)
    Z = [np.ones(ww.size), px, py, 2 * r ** 2 - 1, 6 * r ** 4 - 6 * r ** 2 + 1]
    A = np.column_stack(Z) * np.sqrt(ww)[:, None]
    c, *_ = np.linalg.lstsq(A, ph * np.sqrt(ww), rcond=None)

    def rms(v):
        return float(np.sqrt((ww * (v - (ww * v).sum() / ww.sum()) ** 2).sum() / ww.sum())) / (2 * np.pi)
    rem = ph - np.column_stack(Z) @ c
    an = np.abs(ua[s]) / np.sqrt((np.abs(ua[s]) ** 2).sum()) - np.abs(ub[s]) / np.sqrt(ww.sum())
    return (f"phase rms {rms(ph):.4f} | defocus {c[3] / 2 / np.pi:+.4f} spherical {c[4] / 2 / np.pi:+.4f} "
            f"tilt {c[1] / 2 / np.pi:+.4f}/{c[2] / 2 / np.pi:+.4f} remainder {rms(rem):.4f} wave | amplitude "
            f"rel L2 {np.linalg.norm(an):.2e}")


def focal_decomp(Ea, Eb):
    n = Ea.shape[0]
    Ah = np.fft.fftshift(np.fft.fft2(Ea))
    Bh = np.fft.fftshift(np.fft.fft2(Eb))
    f = np.fft.fftshift(np.fft.fftfreq(n, V.DXO)) * V.LAM
    w = np.abs(Bh) ** 2
    s = w > 1e-3 * w.max()
    FX, FY = np.meshgrid(f, f)
    na = float(np.hypot(FX, FY)[s].max())
    return decomp(Ah, Bh, f[1] - f[0], na)


def wing(Ea, Eb):
    m = V.metrics(Ea, Eb)
    return ('outside A/B ' + ' '.join('%.3f' % m['wing_ratio_A_over_B'][r] for r in ('1.6', '3', '5', '10'))
            + f" core field {m['core_field_rel_l2']:.2e}")


def main():
    z = V.bfl()
    print(f"fixture t {T*1e3} mm edge {EDGE}; BFL {z*1e3:.5f} mm; 0.018-wave Zernike defocus = dz "
          f"{2 * V.LAM * 2 * 0.018 / 0.063 ** 2 * 1e6:.1f} um at NA 0.063", flush=True)
    # ---- arm A with the traced calls captured
    calls = []
    orig = ELM.apply_real_lens_traced

    def hook(E, **kw):
        out = orig(E, **kw)
        calls.append((np.asarray(E).copy(), dict(kw), np.asarray(out).copy()))
        return out
    groups = [{'name': 'block', 'prescription': V.block(T), 'gap_before': 0.0},
              {'name': 'singlet', 'prescription': V.LENS, 'gap_before': V.GAP}]
    E0 = V.stopped_input(V.NCH, V.DXC, EDGE)
    fr = dict(dx_out=V.DXO, N_out=V.NO, centre_out=(0.0, 0.0))
    ELM.apply_real_lens_traced = hook
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            res = la.propagate_traced_carrier_chain(E0, groups, V.LAM, V.DXC, r_in=np.inf, ray_subsample=1,
                                                    n_workers=1, final_distance=z, focus_readout=fr,
                                                    final_leg='auto')
            res_x = la.propagate_traced_carrier_chain(E0, groups, V.LAM, V.DXC, r_in=np.inf, ray_subsample=1,
                                                      n_workers=1, final_distance=z, focus_readout=fr,
                                                      final_leg='exact')
    finally:
        ELM.apply_real_lens_traced = orig
    st = res.stages[-1]
    print(f"chain 'auto': route {st.get('readout_route')} ({st.get('readout_route_reason')}), na_exit "
          f"{st.get('na_exit'):.4f}, R_out {st.get('R_out')*1e3:.5f} mm; 'exact' route "
          f"{res_x.stages[-1].get('readout_route')}; traced calls captured {len(calls)} (2 per run)", flush=True)
    Ein_s, kw_s, Eout_s = calls[1]
    R_out = float(st['R_out'])
    # ---- arm B planes
    n = 2 * int(round(HALF / DXW))
    xf = (np.arange(n) - n // 2) * DXW
    XF, YF = np.meshgrid(xf, xf)
    Eb = V.stopped_input(n, DXW, EDGE)
    Eb_blk = V.asm(Eb, T, V.LAM / V.NB, DXW)
    Eb_gap = V.asm(Eb_blk, V.GAP, V.LAM, DXW)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        Eb_ex = np.asarray(la.apply_real_lens(Eb_gap, prescription=V.LENS, wavelength=V.LAM, dx=DXW,
                                              surface_model='tangent_facet', on_screen_obliquity='silent'))
    Fb = V.to_focus(Eb_ex, z, DXW)
    a = V.A_STOP
    xc = (np.arange(V.NCH) - V.NCH // 2) * V.DXC
    XC, YC = np.meshgrid(xc, xc)
    print("\nPLANE 1 after the block   (chain block output vs B):",
          decomp(calls[0][2], down_to_chain(Eb_blk), V.DXC, a), flush=True)
    print("PLANE 2 singlet input     (chain vs B after the gap):",
          decomp(Ein_s, down_to_chain(Eb_gap), V.DXC, a), flush=True)
    ub = Eb_ex * np.exp(-1j * K * sphere(R_out, XF, YF))
    ua = Eout_s * np.exp(-1j * K * sphere(R_out, XC, YC))
    print("PLANE 3 lens exit vertex  (chain vs B, both / exact sphere R_out):",
          decomp(ua, down_to_chain(ub), V.DXC, a), flush=True)
    # ray reference at the exit vertex: reuse arm C's construction up to the exit field
    # (focus it and compare at the focus instead; its exit field is internal to arm_c)
    Fc = V.arm_c(EDGE, z)
    # ---- focus
    print("\nFOCUS, each vs B:", flush=True)
    print("   chain 'auto'       :", focal_decomp(np.asarray(res.field), Fb), '|', wing(np.asarray(res.field), Fb))
    print("   chain 'exact'      :", focal_decomp(np.asarray(res_x.field), Fb), '|', wing(np.asarray(res_x.field), Fb))
    print("   ray reference C    :", focal_decomp(Fc, Fb), '|', wing(Fc, Fb))
    # chain lens-exit field carried exactly (no chain read-out)
    m = M
    uu = V.chain40_fine  # noqa: F841  (keeps the helper import obvious)
    U = np.fft.fftshift(np.fft.fft2(ua))
    P = np.zeros((V.NCH * m, V.NCH * m), complex)
    a0 = (V.NCH * m - V.NCH) // 2
    P[a0:a0 + V.NCH, a0:a0 + V.NCH] = U
    uaf = np.fft.ifft2(np.fft.ifftshift(P)) * m * m
    big = np.zeros((n, n), complex)
    o = n // 2 - (V.NCH * m) // 2
    big[o:o + V.NCH * m, o:o + V.NCH * m] = uaf
    Fa_exact = V.to_focus(big * np.exp(1j * K * sphere(R_out, XF, YF)), z, DXW)
    print("   chain exit + exact ASM:", focal_decomp(Fa_exact, Fb), '|', wing(Fa_exact, Fb))
    # B's exit through the chain read-outs
    Eb_chain = down_to_chain(ub) * np.exp(1j * K * sphere(R_out, XC, YC))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        Fbx = np.asarray(CM.carrier_referenced_exact_focus_readout(
            Eb_chain, R_out, z, V.LAM, V.DXC, dx_out=V.DXO, N_out=V.NO))
    print("   B exit + chain exact read-out:", focal_decomp(Fbx, Fb), '|', wing(Fbx, Fb))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            env_b = CM.carrier_referenced_envelope(Eb_chain, R_out, V.LAM, V.DXC)
            Fbp = np.asarray(CM.carrier_referenced_focus_readout(env_b, R_out, z, V.LAM, V.DXC,
                                                                 dx_out=V.DXO, N_out=V.NO))
        print("   B exit + chain paraxial (Collins) read-out:", focal_decomp(Fbp, Fb), '|', wing(Fbp, Fb))
    except Exception as e:  # noqa: BLE001
        print("   B exit + paraxial read-out: not run --", type(e).__name__, str(e)[:200])


if __name__ == '__main__':
    main()
