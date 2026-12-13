"""Is S4-S5's 0.003 wave on the chain's input a SENSITIVITY of the element to
a tiny input phase change?  d_larch_s4s5_maps.py showed that the chain's phase
INSIDE the oracle support -- where it differs from the oracle's by at most
0.0005 wave (a smooth radial drift) -- is what produces it.

  sens : (i) the element's published record (_remap_launch_out, scalars) on
         the oracle input and on the chain input, side by side, keys that
         differ marked; (ii) the oracle input times a pure defocus
         exp(i 2 pi a (2 rho^2 - 1)) over the support, a = 1e-4 / 3e-4 /
         1e-3 wave, and times the chain-minus-oracle phase scaled by 0.25 /
         0.5 / 1 / 2 -- is the output error linear in the input change?
  z1   : launch distance Z1 = <mm> (chain A's module value overridden after
         import; the oracle and the entrance plane do not depend on it): the
         entrance mismatch and the element's output on the chain input.

  sens2: is the oracle input's 0.0000 a special point?  The oracle input
         twice (call-order / cache), times a global piston 0.1 rad, times a
         defocus of 1e-7 / 1e-6 / 1e-5 wave; output phase-error maps saved
         (<out_root>/sens2_maps.npz) for the oracle input, its piston copy and
         the chain input.

usage: python d_larch_s4s5_sens.py <out_root> sens
       python d_larch_s4s5_sens.py <out_root> sens2
       python d_larch_s4s5_sens.py <out_root> z1 <mm>
"""
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODE = sys.argv[2]
import d_larch_group_oracle_walk as W  # noqa: E402

np = W.np


def scal(d):
    out = {}
    for k_, v in d.items():
        if isinstance(v, (bool, int, float, str, np.integer, np.floating)) or v is None:
            out[k_] = v
        elif isinstance(v, (tuple, list)) and len(v) <= 6 and all(
                isinstance(q, (int, float, np.integer, np.floating)) for q in v):
            out[k_] = tuple(float(q) for q in v)
        elif isinstance(v, dict):
            for k2, v2 in scal(v).items():
                out[k_ + '.' + k2] = v2
    return out


def main():
    if MODE == 'z1':
        W.C.Z1 = float(sys.argv[3]) * 1e-3
    planes, par = W.oracle_planes()
    calls = []
    orig = W.ELM.apply_real_lens_traced

    def hook(E, **kw):
        out = orig(E, **kw)
        calls.append((np.asarray(E).copy(), dict(kw)))
        return out
    W.ELM.apply_real_lens_traced = hook
    try:
        W.C.chain_a(n=W.S.NA, dx0=W.S.DX0, ntx=W.S.NTX, progress=False, emitters=[(W.IX, W.IY)])
    finally:
        W.ELM.apply_real_lens_traced = orig
    E_in, kw = calls[0]
    n = E_in.shape[0]
    dx = float(kw['dx'])
    xg = (np.arange(n) - n / 2) * dx
    Eor_in = W.field_on_grid(planes[0][2], par, xg, xg)
    Eor_out = W.field_on_grid(planes[0][3], par, xg, xg)
    print(f"Z1 {W.C.Z1*1e3:.1f} mm, N {n}, dx {dx*1e6:.3f} um", flush=True)
    print("entrance: chain vs oracle " + W.fmt(W.score(E_in, Eor_in, xg, xg)), flush=True)

    def run(E):
        d = {}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            Eo = np.asarray(orig(E, _remap_launch_out=d, **kw))
        return W.score(Eo, Eor_out, xg, xg), d
    if MODE == 'sens2':
        dc = None
    else:
        sc, dc = run(E_in)
        print(f"{'chain input':44s}: " + W.fmt(sc), flush=True)
    if MODE == 'sens2':
        a_o = np.abs(Eor_in)
        sup = a_o > 1e-2 * a_o.max()
        XG, YG = np.meshgrid(xg, xg)
        wgt = a_o ** 2
        xc, yc = (wgt * XG).sum() / wgt.sum(), (wgt * YG).sum() / wgt.sum()
        Rr = np.hypot(XG - xc, YG - yc)
        rho2 = (Rr / Rr[sup].max()) ** 2
        maps = {}
        for name, E in (('oracle input', Eor_in), ('oracle input again', Eor_in),
                        ('oracle x piston 0.1 rad', Eor_in * np.exp(0.1j)),
                        ('oracle x defocus 1e-7 wave', Eor_in * np.exp(1j * 2 * np.pi * 1e-7 * (2 * rho2 - 1))),
                        ('oracle x defocus 1e-6 wave', Eor_in * np.exp(1j * 2 * np.pi * 1e-6 * (2 * rho2 - 1))),
                        ('oracle x defocus 1e-5 wave', Eor_in * np.exp(1j * 2 * np.pi * 1e-5 * (2 * rho2 - 1)))):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                Eo = np.asarray(orig(E, **kw))
            print(f"{name:44s}: " + W.fmt(W.score(Eo, Eor_out, xg, xg)), flush=True)
            if name in ('oracle input', 'oracle x piston 0.1 rad'):
                maps[name.replace(' ', '_')] = (Eo * np.conj(Eor_out)).astype(np.complex64)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            Eo = np.asarray(orig(E_in, **kw))
        maps['chain_input'] = (Eo * np.conj(Eor_out)).astype(np.complex64)
        np.savez_compressed(os.path.join(W.ROOT, 'sens2_maps.npz'), dx=dx,
                            amp_out=np.abs(Eor_out).astype(np.float32), **maps)
        return
    if MODE != 'sens':
        return
    so, do = run(Eor_in)
    print(f"{'oracle input':44s}: " + W.fmt(so), flush=True)
    a, b = scal(do), scal(dc)
    print("record, oracle input vs chain input (keys that differ marked *):", flush=True)
    for k_ in sorted(set(a) | set(b)):
        va, vb = a.get(k_), b.get(k_)
        print(f"  {'*' if va != vb else ' '} {k_:48s} {va!r:>28.28} | {vb!r:>28.28}", flush=True)
    a_o = np.abs(Eor_in)
    sup = a_o > 1e-2 * a_o.max()
    XG, YG = np.meshgrid(xg, xg)
    wgt = a_o ** 2
    xc, yc = (wgt * XG).sum() / wgt.sum(), (wgt * YG).sum() / wgt.sum()
    Rr = np.hypot(XG - xc, YG - yc)
    rho2 = (Rr / Rr[sup].max()) ** 2
    for amp in (1e-4, 3e-4, 1e-3):
        E = Eor_in * np.exp(1j * 2 * np.pi * amp * (2 * rho2 - 1))
        s_, _ = run(E)
        print(f"{'oracle x defocus %.0e wave' % amp:44s}: " + W.fmt(s_), flush=True)
    dph = np.angle(E_in * np.conj(Eor_in))
    dph = dph - float((wgt[sup] * dph[sup]).sum() / wgt[sup].sum())
    dph = np.where(sup, dph, 0.0)
    for f in (0.25, 0.5, 1.0, 2.0):
        s_, _ = run(Eor_in * np.exp(1j * f * dph))
        print(f"{'oracle x (chain - oracle phase) x %.2f' % f:44s}: " + W.fmt(s_), flush=True)


if __name__ == '__main__':
    main()
