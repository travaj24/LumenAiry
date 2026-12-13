"""Follow-up to d_larch_s4s5_isolate.py: WHERE in the entrance field does the
phase that S4-S5 turns into 0.003 wave of defocus + spherical live, and does
the launch distance Z1 enter?

Captures chain A's first element call for emitter (3,3) (Z1 from
D_LARCHWALK_Z1_MM, default 10 mm), saves the chain input, the oracle entrance and
exit fields and the chain output to <out_root>/s4s5_fields.npz, prints the
entrance phase difference and amplitude ratio in radial bins of r / w (w = the
oracle's 1/e amplitude radius), then runs the element (launch on, as in the
chain) on:
  * the chain input (Z1 variants: only this one, the oracle does not depend
    on Z1);
  * oracle amplitude with the chain's phase only where |E_oracle| < 1e-2 of
    peak (the score's support edge), the oracle's phase elsewhere;
  * oracle amplitude with the chain's phase only inside that support.
Each output scored against the oracle exit field (the walk's score).

usage: python d_larch_s4s5_maps.py <out_root> [full|chain_only]
"""
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODE = sys.argv[2] if len(sys.argv) > 2 else 'full'
import d_larch_group_oracle_walk as W  # noqa: E402

np = W.np


def main():
    planes, par = W.oracle_planes()
    calls = []
    orig = W.ELM.apply_real_lens_traced

    def hook(E, **kw):
        out = orig(E, **kw)
        calls.append((np.asarray(E).copy(), dict(kw), np.asarray(out).copy()))
        return out
    W.ELM.apply_real_lens_traced = hook
    try:
        W.C.chain_a(n=W.S.NA, dx0=W.S.DX0, ntx=W.S.NTX, progress=False, emitters=[(W.IX, W.IY)])
    finally:
        W.ELM.apply_real_lens_traced = orig
    E_in, kw, E_out = calls[0]
    n = E_in.shape[0]
    dx = float(kw['dx'])
    xg = (np.arange(n) - n / 2) * dx
    Eor_in = W.field_on_grid(planes[0][2], par, xg, xg)
    Eor_out = W.field_on_grid(planes[0][3], par, xg, xg)
    np.savez_compressed(os.path.join(W.ROOT, 's4s5_fields.npz'), E_in=E_in, E_out=E_out,
                        Eor_in=Eor_in, Eor_out=Eor_out, dx=dx, z1_mm=float(W.C.Z1 * 1e3))
    print(f"Z1 {W.C.Z1*1e3:.1f} mm, N {n}, dx {dx*1e6:.3f} um", flush=True)
    print("entrance: chain vs oracle " + W.fmt(W.score(E_in, Eor_in, xg, xg)), flush=True)
    print("chain output (in the chain): " + W.fmt(W.score(E_out, Eor_out, xg, xg)), flush=True)
    a_o = np.abs(Eor_in)
    pk = a_o.max()
    XG, YG = np.meshgrid(xg, xg)
    wgt = a_o ** 2
    xc, yc = (wgt * XG).sum() / wgt.sum(), (wgt * YG).sum() / wgt.sum()
    R = np.hypot(XG - xc, YG - yc)
    w1e = float(np.sqrt(2.0 * (wgt * R ** 2).sum() / wgt.sum()))  # 1/e amplitude radius of a Gaussian
    c0 = np.vdot(E_in[a_o > 1e-2 * pk], Eor_in[a_o > 1e-2 * pk])
    q = E_in * np.conj(Eor_in) * np.exp(1j * np.angle(c0))
    sc = abs(c0) / np.vdot(E_in[a_o > 1e-2 * pk], E_in[a_o > 1e-2 * pk]).real
    print(f"oracle centroid ({xc*1e6:.2f}, {yc*1e6:.2f}) um, w {w1e*1e3:.4f} mm", flush=True)
    print(" r/w band     |Eor|/pk     phase diff mean / rms (wave)   amp ratio chain/oracle (scaled)", flush=True)
    for lo, hi in ((0, .5), (.5, 1), (1, 1.5), (1.5, 2), (2, 2.15), (2.15, 2.4), (2.4, 2.6), (2.6, 3.0)):
        m = (R >= lo * w1e) & (R < hi * w1e) & (a_o > 0)
        if not m.any():
            print(f" {lo:4.2f}-{hi:4.2f}   (no oracle samples)", flush=True)
            continue
        ph = np.angle(q[m]) / (2 * np.pi)
        ww = wgt[m]
        mu = float((ww * ph).sum() / ww.sum())
        sd = float(np.sqrt((ww * (ph - mu) ** 2).sum() / ww.sum()))
        ar = float(np.median(np.abs(E_in[m]) * sc / a_o[m]))
        print(f" {lo:4.2f}-{hi:4.2f}   {float(a_o[m].min()/pk):.1e}-{float(a_o[m].max()/pk):.1e}   "
              f"{mu:+.5f} / {sd:.5f}                  {ar:.5f}", flush=True)
    sup = a_o > 1e-2 * pk
    ph_c, ph_o = np.angle(E_in), np.angle(Eor_in)
    arms = [('chain input', E_in)]
    if MODE == 'full':
        arms += [('oracle amp, chain phase OUTSIDE support', a_o * np.exp(1j * np.where(sup, ph_o, ph_c))),
                 ('oracle amp, chain phase INSIDE support', a_o * np.exp(1j * np.where(sup, ph_c, ph_o)))]
    for name, E in arms:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            Eo = np.asarray(orig(E, **kw))
        print(f"{name:42s}: " + W.fmt(W.score(Eo, Eor_out, xg, xg)), flush=True)


if __name__ == '__main__':
    main()
