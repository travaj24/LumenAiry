"""Find the branch behind S4-S5's jump: oracle input -> 0.0000 wave, oracle
input times a defocus of 1e-4 wave -> 0.0031 wave, flat to 1e-3 (the
response of a branch, not of the optics).

  bisect : defocus a = 0, 1e-5, 2e-5, 3e-5, 5e-5, 7e-5, 1e-4 wave: the score,
           the element's published record (scalars, differences to a = 0
           marked), the warnings it raised, and WHERE the output pixels that
           err by > 0.01 wave sit (radius / support radius histogram, angular
           spread, count); maps at the step saved to <out>/branch_maps.npz.
  toggles: each edge-acting switch off in turn, oracle and oracle x 1e-4:
           does the jump survive?  (REMAP_FORWARD_RING_FILL, REMAP_RING_FILL,
           RESID_SLOPE_SPAN_STRIDE, C6_BEAM_FIT_DISC, REMAP_INVERSE_SUPPORT_
           BOUND, REMAP_STATIONARY_PHASE_LAUNCH, REMAP_LATTICE_AS_FULL,
           REMAP_RESIDUAL_QUINTIC, DECENTRED_FIT_ARBITER)

usage: D_LARCHWALK_TREE=<worktree> python d_larch_s4s5_branch.py <out_root> bisect|toggles1|toggles2
"""
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODE = sys.argv[2]
import d_larch_group_oracle_walk as W  # noqa: E402
import d_larch_s4s5_sens as SN  # noqa: E402  (scal)

np = W.np
LT = __import__('lumenairy.elements._lens_traced', fromlist=['x'])
TOG1 = ('REMAP_FORWARD_RING_FILL', 'REMAP_RING_FILL', 'RESID_SLOPE_SPAN_STRIDE', 'C6_BEAM_FIT_DISC',
        'REMAP_INVERSE_SUPPORT_BOUND')
TOG2 = ('REMAP_STATIONARY_PHASE_LAUNCH', 'REMAP_LATTICE_AS_FULL', 'REMAP_RESIDUAL_QUINTIC',
        'DECENTRED_FIT_ARBITER')


def main():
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
    a_o = np.abs(Eor_in)
    sup = a_o > 1e-2 * a_o.max()
    XG, YG = np.meshgrid(xg, xg)
    wgt = a_o ** 2
    xc, yc = (wgt * XG).sum() / wgt.sum(), (wgt * YG).sum() / wgt.sum()
    rho2 = (np.hypot(XG - xc, YG - yc) / np.hypot(XG - xc, YG - yc)[sup].max()) ** 2
    ao = np.abs(Eor_out)
    so = ao > 1e-2 * ao.max()
    wo = ao ** 2
    xo, yo = (wo * XG).sum() / wo.sum(), (wo * YG).sum() / wo.sum()
    Ro = np.hypot(XG - xo, YG - yo)
    Rso = Ro[so].max()
    Th = np.arctan2(YG - yo, XG - xo)
    print(f"N {n}, dx {dx*1e6:.3f} um, tree {W.TREE}", flush=True)

    def run(amp):
        E = Eor_in * np.exp(1j * 2 * np.pi * amp * (2 * rho2 - 1))
        d = {}
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter('always')
            Eo = np.asarray(orig(E, _remap_launch_out=d, **kw))
        q = Eo * np.conj(Eor_out)
        q = q * np.exp(-1j * np.angle(np.vdot(wo[so], q[so])))
        ph = np.angle(q) / (2 * np.pi)
        bad = so & (np.abs(ph) > 0.01)
        return W.score(Eo, Eor_out, xg, xg), d, [str(r.message)[:110] for r in rec], bad, q

    def where(bad):
        if not bad.any():
            return 'no pixel > 0.01 wave'
        rr = Ro[bad] / Rso
        h, e = np.histogram(rr, bins=[0, .5, .8, .9, .95, 1.0, 1.05])
        th = Th[bad]
        cov = len(np.unique(np.floor((th + np.pi) / (2 * np.pi) * 36))) / 36.0
        return (f"{int(bad.sum())} px > 0.01 wave; r/R_support bins {list(e[:-1])} -> {h.tolist()}; "
                f"azimuth coverage {cov:.2f} (36 sectors); r range {rr.min():.3f}-{rr.max():.3f}")
    if MODE == 'bisect':
        ref = None
        maps = {}
        for amp in (0.0, 1e-5, 2e-5, 3e-5, 5e-5, 7e-5, 1e-4):
            sc, d, msgs, bad, q = run(amp)
            rec = SN.scal(d)
            print(f"\n== defocus {amp:.0e} wave: " + W.fmt(sc), flush=True)
            print("   " + where(bad), flush=True)
            if ref is None:
                ref = rec
            else:
                diff = {k_: (ref.get(k_), rec.get(k_)) for k_ in sorted(set(ref) | set(rec))
                        if ref.get(k_) != rec.get(k_)}
                for k_, (va, vb) in diff.items():
                    print(f"   * {k_:46s} {va!r:>26.26} -> {vb!r:>26.26}", flush=True)
            for m in sorted(set(msgs)):
                print(f"   warning: {m}", flush=True)
            if amp in (0.0, 1e-4) or bad.any():
                maps[f'q_{amp:.0e}'] = q.astype(np.complex64)
        np.savez_compressed(os.path.join(W.ROOT, 'branch_maps.npz'), dx=dx, amp_out=ao.astype(np.float32),
                            centre=(xo, yo), r_support=Rso, **maps)
        return
    for name in (TOG1 if MODE == 'toggles1' else TOG2):
        old = getattr(LT, name)
        setattr(LT, name, (not old) if isinstance(old, bool) else old)
        try:
            s0, _d0, _m0, b0, _q0 = run(0.0)
            s1, _d1, _m1, b1, _q1 = run(1e-4)
        finally:
            setattr(LT, name, old)
        print(f"\n== {name} = {not old}", flush=True)
        print("   a = 0     : " + W.fmt(s0) + " | " + where(b0), flush=True)
        print("   a = 1e-4  : " + W.fmt(s1) + " | " + where(b1), flush=True)


if __name__ == '__main__':
    main()
