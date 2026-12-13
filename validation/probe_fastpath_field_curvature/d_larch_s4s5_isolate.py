"""Isolate where chain A's first group (S4-S5) adds 0.003 wave on the chain's
own input but nothing on the exact input (d_larch_group_oracle_walk.py).

Captures the production chain-A call for emitter (3,3) and runs the element
on: the chain's input and the oracle input, each with the stationary-phase
launch on and off, and on two hybrids (chain phase with oracle amplitude;
chain amplitude with oracle phase).  Each output scored against the oracle
exit field (the walk's score).  Also prints the launch's fit diagnostics.

usage: python d_larch_s4s5_isolate.py <out_root>
"""
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d_larch_group_oracle_walk as W  # noqa: E402  (sets up the tree and env from sys.argv[1])

np = W.np
LT = __import__('lumenairy.elements._lens_traced', fromlist=['x'])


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
    print("entrance: chain vs oracle " + W.fmt(W.score(E_in, Eor_in, xg, xg)), flush=True)
    a_c, a_o = np.abs(E_in), np.abs(Eor_in)
    sc = np.vdot(a_c.ravel(), a_o.ravel()) / np.vdot(a_c.ravel(), a_c.ravel())
    hy1 = a_o / max(sc, 1e-30) * np.exp(1j * np.angle(E_in))         # chain phase, oracle amplitude
    hy2 = a_c * np.exp(1j * np.angle(Eor_in))                        # chain amplitude, oracle phase
    for name, E in (('chain input', E_in), ('oracle input', Eor_in),
                    ('chain phase + oracle amplitude', hy1), ('chain amplitude + oracle phase', hy2)):
        for launch in (True, False):
            LT.REMAP_STATIONARY_PHASE_LAUNCH = launch
            d = {}
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    Eo = np.asarray(orig(E, _remap_launch_out=d, **kw))
            finally:
                LT.REMAP_STATIONARY_PHASE_LAUNCH = True
            diag = {k: d.get(k) for k in ('engaged', 'degree', 'w_beam', 'r_freeze', 'ray_fit_radius')}
            print(f"{name:32s} C6 {'on ' if launch else 'off'}: " + W.fmt(W.score(Eo, Eor_out, xg, xg))
                  + f" | {diag}", flush=True)


if __name__ == '__main__':
    main()
