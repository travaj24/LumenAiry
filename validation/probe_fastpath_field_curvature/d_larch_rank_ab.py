"""Rank the two causes of design larch's wing deficit (e33, order (0,0)) by
feeding the corrected field forward to the focus (coordinator item, after the
group walk d_larch_group_oracle_walk.py):

  base : the production chain (as the walk ran it);
  a    : cause (a) removed -- chain A's first group S4-S5 is run on the chain's
         own AMPLITUDE with the exact-ray oracle's PHASE (the isolation showed
         its output then matches the oracle exit to 0.0000 wave; where the
         oracle has no rays, beyond its 2.6 theta0 hull, the chain's own phase
         is kept);
  b    : cause (b) removed -- at S24-S25 and S26-S28 the element's OWN error
         (its output on the oracle entrance field against the oracle exit:
         piston, tilt, defocus and spherical fitted over the oracle support,
         weight |E_oracle|^2) is divided out of the chain's output;
  ab   : both.
  exactlaunch : no correction; the launch envelope at Z1 is the exact
         point-source mapping (angular weight exp(-2 t^2 / theta0^2), t the
         polar angle, on the plane z = Z1: intensity ~ exp(-2 t^2/theta0^2)
         cos^3 t, t = atan(r / Z1)) instead of the paraxial exp(-r^2/w^2),
         same power -- which of the two models the real emitter is an
         assumption about its far field.
  exactlaunch_b : the exact launch with cause (b) removed.
  degfix / exactlaunch_degfix : no correction; the stationary-phase launch's
         residual-fit degree set per group to the value that zeroes that
         group's own error on the exact input (d_larch_group_b_probe.py c6):
         S24-S25 4, S26-S28 8 (all other groups the shipped 6).
The focus tiles go to <out_root>/se/tiles_rank_<arm> (score them with
d_larch_rank_score.py against the point-source reference).

usage: python d_larch_rank_ab.py <out_root> <arm base|a|b|ab|exactlaunch|exactlaunch_b|degfix|exactlaunch_degfix>
"""
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ARM = sys.argv[2]
import d_larch_group_oracle_walk as W  # noqa: E402

np = W.np
B_GROUPS = ('Lens S24-S25', 'Lens S26-S28')


def own_error_phase(E_i, Eor_out, xg, yg):
    """Low-order (piston, tilt, defocus, spherical) fit of angle(E_i conj
    Eor_out) over the oracle support, evaluated on the whole grid."""
    a = np.abs(Eor_out)
    s = a > 1e-2 * a.max()
    w = (a * a)[s]
    XG, YG = np.meshgrid(xg, yg)
    xc = float((w * XG[s]).sum() / w.sum())
    yc = float((w * YG[s]).sum() / w.sum())
    rmax = float(np.hypot(XG[s] - xc, YG[s] - yc).max())
    q = E_i[s] * np.conj(Eor_out[s])
    q = q * np.exp(-1j * np.angle(np.vdot(w, q)))
    ph = np.angle(q)

    def basis(X, Y):
        px, py = (X - xc) / rmax, (Y - yc) / rmax
        rho2 = px * px + py * py
        return [np.ones_like(px), px, py, 2 * rho2 - 1, 6 * rho2 * rho2 - 6 * rho2 + 1]
    Z = np.column_stack([b for b in basis(XG[s], YG[s])])
    c, *_ = np.linalg.lstsq(Z * np.sqrt(w)[:, None], ph * np.sqrt(w), rcond=None)
    full = sum(ci * bi for ci, bi in zip(c, basis(XG, YG)))
    return full, c / (2 * np.pi)


def main():
    planes, par = W.oracle_planes()
    names = [p[1] for p in planes]
    used = {}
    orig = W.ELM.apply_real_lens_traced

    def hook(E, **kw):
        nm = kw['prescription'].get('name')
        j = [i for i, n in enumerate(names) if n == nm]
        jj = j[min(used.get(nm, 0), len(j) - 1)] if j else None
        used[nm] = used.get(nm, 0) + 1
        E = np.asarray(E)
        n = E.shape[0]
        dx = float(kw['dx'])
        org = kw.get('origin') or (0.0, 0.0)
        xg = (np.arange(n) - n / 2) * dx + float(org[0])
        yg = (np.arange(n) - n / 2) * dx + float(org[1])
        if jj is not None and ARM in ('a', 'ab') and nm == 'Lens S4-S5' and used[nm] == 1:
            Eor_in = W.field_on_grid(planes[jj][2], par, xg, yg)
            ph = np.where(np.abs(Eor_in) > 0, np.angle(Eor_in), np.angle(E))
            print(f"[rank] {nm}: chain amplitude with the oracle phase", flush=True)
            return orig(np.abs(E) * np.exp(1j * ph), **kw)
        DEG = {'Lens S24-S25': 4, 'Lens S26-S28': 8}
        if ARM.endswith('degfix') and nm in DEG:
            LT_ = __import__('lumenairy.elements._lens_traced', fromlist=['x'])
            old = (LT_._REMAP_RESID_DEGREE_CAP, LT_._REMAP_RESID_EIKONAL_DEGREE)
            LT_._REMAP_RESID_DEGREE_CAP = LT_._REMAP_RESID_EIKONAL_DEGREE = DEG[nm]
            try:
                out = orig(E, **kw)
            finally:
                LT_._REMAP_RESID_DEGREE_CAP, LT_._REMAP_RESID_EIKONAL_DEGREE = old
            print(f"[rank] {nm}: launch fit degree {DEG[nm]}", flush=True)
            return out
        out = orig(E, **kw)
        if jj is not None and ARM in ('b', 'ab', 'exactlaunch_b') and nm in B_GROUPS:
            Eor_in = W.field_on_grid(planes[jj][2], par, xg, yg)
            Eor_out = W.field_on_grid(planes[jj][3], par, xg, yg)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                E_i = np.asarray(orig(Eor_in, **kw))
            full, cw = own_error_phase(E_i, Eor_out, xg, yg)
            print(f"[rank] {nm}: own error removed (waves: piston {cw[0]:+.4f} tilt {cw[1]:+.4f}/{cw[2]:+.4f} "
                  f"defocus {cw[3]:+.4f} spherical {cw[4]:+.4f})", flush=True)
            out = np.asarray(out) * np.exp(-1j * full)
        return out
    W.ELM.apply_real_lens_traced = hook
    if ARM.startswith('exactlaunch'):
        la = W.C.la
        orig_chain = la.propagate_traced_carrier_chain
        done = {'n': 0}

        def chain(env0, *a, **k):
            env0 = np.asarray(env0)
            if done['n'] == 0 and env0.shape[-1] == W.S.NA:
                done['n'] += 1
                n0 = env0.shape[-1]
                x0 = (np.arange(n0) - n0 // 2) * W.S.DX0
                X0, Y0 = x0[None, :], x0[:, None]
                Z1 = W.C.Z1
                th0 = W.LAM / (np.pi * W.C.W0)
                t = np.arctan(np.hypot(X0, Y0) / Z1)
                A = np.sqrt(np.exp(-2 * t ** 2 / th0 ** 2) * np.cos(t) ** 3)
                A = A * np.sqrt(float((np.abs(env0) ** 2).sum()) / float((A ** 2).sum()))
                print(f"[rank] exact point-source launch envelope (rel. L2 to paraxial "
                      f"{float(np.linalg.norm(A - np.abs(env0)) / np.linalg.norm(env0)):.3e})", flush=True)
                env0 = A.astype(np.complex128)
            return orig_chain(env0, *a, **k)
        la.propagate_traced_carrier_chain = chain
    try:
        W.S.run_chain(W.IX, W.IY, 0, 0, os.path.join(W.ROOT, 'se', 'tiles_rank_' + ARM), 'rank_' + ARM)
    finally:
        W.ELM.apply_real_lens_traced = orig
    print('[rank] done', ARM, flush=True)


if __name__ == '__main__':
    main()
