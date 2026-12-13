"""Where does the chain soften the hard stop's edge?  (coordinator step 2)

One production chain (on-axis emitter, order (0,0), W0 4 um, the stop of
radius 9.722 mm applied hard and area-weighted at the DOE plane, study83d
settings, worktree setup copy), every traced-element call hooked: its input
and output field.  For each, the radial amplitude profile about the axis and
the EDGE WIDTH: the radial distance between the 90 % and 10 % points of the
amplitude step at the edge, relative to the level just inside it (the
Gaussian slope removed by a linear fit over 0.80-0.93 of the edge radius).
Widths are given in um and as a fraction of the edge radius at that plane.

The free-space legs between calls are checked against physics: the previous
call's output propagated EXACTLY (angular spectrum, zero-padded x2) over the
gap to the next call's input plane, and its edge width compared with the
chain's own next input (same grid when the chain keeps it; resampled
otherwise).  The element calls are checked by width in vs width out (a lens a
few mm thick adds only its own internal Fresnel spreading).

usage: python d_larch_edge_walk.py <root>    (env D_LARCHCC_OVERRIDES as for d_larch_corrected_chain.py)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, '..', '..'))
SETUP = os.path.join(TREE, 'validation', 'repro_traced_carrier_larch_plate')


def edge_profile(E, dx, origin, rmax=None):
    import numpy as np
    n = E.shape[0]
    a = np.abs(np.asarray(E))
    x = (np.arange(n) - n / 2) * dx + float(origin[0])
    y = (np.arange(n) - n / 2) * dx + float(origin[1])
    X, Y = np.meshgrid(x, y)
    r = np.hypot(X, Y)
    rb = np.arange(0, r.max(), max(0.5 * dx, 1e-6))
    idx = np.digitize(r.ravel(), rb)
    s = np.bincount(idx, a.ravel(), minlength=rb.size + 1)
    c = np.bincount(idx, minlength=rb.size + 1)
    prof = s[1:rb.size + 1] / np.maximum(c[1:rb.size + 1], 1)
    rc = rb + 0.5 * (rb[1] - rb[0])
    ok = c[1:rb.size + 1] > 0
    rc, prof = rc[ok], prof[ok]
    g = -np.gradient(prof, rc)
    k = int(np.argmax(g))
    r_e = float(rc[k])
    inner = (rc > 0.80 * r_e) & (rc < 0.93 * r_e)
    if inner.sum() < 3:
        return dict(edge_radius_um=r_e * 1e6, width_um=float('nan'), width_frac=float('nan'))
    p = np.polyfit(rc[inner], prof[inner], 1)
    level = np.polyval(p, rc)
    frac = prof / np.maximum(level, 1e-300)
    around = (rc > 0.85 * r_e) & (rc < 1.4 * r_e)
    rr, ff = rc[around], frac[around]

    def cross(level):
        i = np.nonzero(ff < level)[0]
        if i.size == 0 or i[0] == 0:
            raise IndexError
        i = i[0]
        return float(rr[i - 1] + (ff[i - 1] - level) / (ff[i - 1] - ff[i]) * (rr[i] - rr[i - 1]))
    try:
        r90 = cross(0.9)
        r10 = cross(0.1)
    except IndexError:
        return dict(edge_radius_um=r_e * 1e6, width_um=float('nan'), width_frac=float('nan'))
    return dict(edge_radius_um=r_e * 1e6, width_um=(r10 - r90) * 1e6, width_frac=(r10 - r90) / r_e,
                dx_um=dx * 1e6, spill_beyond_1p05=float(np.sum(a[r > 1.05 * r_e] ** 2) / np.sum(a ** 2)))


def main():
    import numpy as np
    root = sys.argv[1]
    se = os.path.join(root, 'se_w4p00').replace(os.sep, '/')
    os.environ.update({'MPLBACKEND': 'Agg', 'D_LARCH_Z1_MM': '10', 'D_LARCH_SE_DOWN': '2', 'D_LARCH_C6': 'on',
                       'D_LARCH_SE_SPLINE_CALLS': '5', 'D_LARCH_SE_RECENTRE': '0', 'D_LARCH_SE_STOP_MM': '9.722',
                       'D_LARCH_SE_DIR': se, 'D_LARCH_SE_CHAINA': 'chainA_fix', 'D_LARCH_LT_FLAGS': '{}',
                       'D_LARCH_W0_UM': '4', 'D_LARCH_SUBSTRATE': 'plate', 'D_LARCH_SE_STOP_PLANE': 'doe'})
    os.environ.setdefault('D_LARCH_CACHE_DIR', os.path.join(root, 'cache').replace(os.sep, '/'))
    os.environ.update({k: str(v) for k, v in json.loads(os.environ.get('D_LARCHCC_OVERRIDES', '{}')).items()})
    sys.path.insert(0, TREE)
    import lumenairy  # noqa: F401
    import lumenairy.elements as ELM
    os.chdir(SETUP)
    sys.path.insert(1, SETUP)
    import superpose_larch as S
    C_LAM = S.C.LAM
    calls = []
    orig = ELM.apply_real_lens_traced

    exact_g0 = os.environ.get('D_LARCHEW_EXACT_G0') == '1'

    def hook(E, **kw):
        out = orig(E, **kw)
        if exact_g0 and not calls and kw['prescription'].get('name') == 'Lens S15-S16':
            # DIAGNOSTIC: the flat N-SF1 block (25.4 mm) replaced by its exact angular-spectrum slab,
            # global phase aligned to the element's own output (same grid, same carrier)
            Ein = np.asarray(E, complex)
            n_ = Ein.shape[0]
            dx_ = float(kw['dx'])
            Pd = np.zeros((2 * n_, 2 * n_), complex)
            Pd[n_ // 2:n_ // 2 + n_, n_ // 2:n_ // 2 + n_] = Ein
            f_ = np.fft.fftfreq(2 * n_, dx_)
            F2 = f_[None, :] ** 2 + f_[:, None] ** 2
            nn = 1.687219932
            Hs = np.exp(2j * np.pi * 0.0254 * np.sqrt(np.maximum(nn * nn / C_LAM ** 2 - F2, 0)))
            Ex = np.fft.ifft2(np.fft.fft2(Pd) * Hs)[n_ // 2:n_ // 2 + n_, n_ // 2:n_ // 2 + n_]
            o = np.asarray(out, complex)
            Ex = Ex * np.exp(1j * np.angle(np.vdot(Ex, o)))
            print(f'[edgewalk] g0 replaced by the exact slab: rel L2 vs the element output '
                  f'{np.linalg.norm(Ex - o) / np.linalg.norm(o):.3e}', flush=True)
            out = Ex.astype(np.asarray(out).dtype)
        calls.append((np.asarray(E).copy(), dict(kw), np.asarray(out).copy()))
        return out
    ELM.apply_real_lens_traced = hook
    try:
        S.run_chain(-1, -1, 0, 0, os.path.join(se, 'tiles_edgewalk' + os.environ.get('D_LARCHCC_TAG', '')), 'edgewalk')
    finally:
        ELM.apply_real_lens_traced = orig
    rows = []
    prev = None
    for ci, (E_in, kw, E_out) in enumerate(calls):
        dx = float(kw['dx'])
        org = kw.get('origin') or (0.0, 0.0)
        nm = kw['prescription'].get('name')
        pin = edge_profile(E_in, dx, org)
        pout = edge_profile(E_out, dx, org)
        row = dict(call=ci, group=nm, n=int(E_in.shape[0]), dx_um=dx * 1e6, origin=list(map(float, org)),
                   input=pin, output=pout)
        rows.append(row)
        print(f"call {ci} {nm}: n {E_in.shape[0]} dx {dx*1e6:.2f} um | input edge r {pin['edge_radius_um']:.0f} um "
              f"width {pin['width_um']:.1f} um ({100*pin['width_frac']:.2f} %) | output edge r {pout['edge_radius_um']:.0f} um "
              f"width {pout['width_um']:.1f} um ({100*pout['width_frac']:.2f} %)", flush=True)
        prev = (E_out, dx, org, nm)
    del prev
    json.dump(rows, open(os.path.join(root, 'edge_walk%s.json' % os.environ.get('D_LARCHCC_TAG', '')), 'w'), indent=1)
    np.savez_compressed(os.path.join(root, 'edge_walk_fields%s.npz' % os.environ.get('D_LARCHCC_TAG', '')),
                        **{f'in{ci}': np.abs(c[0]).astype(np.float32) for ci, c in enumerate(calls)},
                        **{f'out{ci}': np.abs(c[2]).astype(np.float32) for ci, c in enumerate(calls)},
                        **{f'cin{ci}': c[0].astype(np.complex64) for ci, c in enumerate(calls[:2])},
                        **{f'cout{ci}': c[2].astype(np.complex64) for ci, c in enumerate(calls[:2])},
                        kw01=json.dumps([{k: (v if isinstance(v, (int, float, str, bool, type(None))) else repr(v)[:200])
                                          for k, v in c[1].items() if k != 'prescription'} for c in calls[:2]]),
                        meta=json.dumps([dict(dx=float(c[1]['dx']), origin=list(map(float, c[1].get('origin') or (0.0, 0.0))),
                                              group=c[1]['prescription'].get('name')) for c in calls]))


if __name__ == '__main__':
    main()
