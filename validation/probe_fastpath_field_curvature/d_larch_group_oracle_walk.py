"""Design-larch e33 (0,0): per traced group, the element's output against an
EXACT-RAY oracle of the same group, fed (i) the exact entrance field and (ii)
the chain's own field at that plane.

Oracle: rays from the emitter POINT (W0 4 um; Gaussian angular weight,
theta0 = lambda / (pi W0)) traced exactly through chain A's groups, the DOE
substrate, the system stop (9.722 mm, hard, at the DOE plane), the order
(0,0), and the six post-DOE groups.  At each group's entrance and exit vertex
plane: eikonal S (accumulated optical path) and ray-tube amplitude, both
interpolated onto the element call's OWN grid (axis-centred, pitch and origin
from the call) -- pointwise exact samples, the carrier phase aliased exactly
as the chain's field is.

Per element call of the production chain (frozen tree, study83d environment):
  * entrance mismatch: the chain's input field vs the oracle entrance field;
  * feed (i): the element run on the oracle entrance field (same keywords);
  * feed (ii): the element's actual output in the chain;
both scored against the oracle exit field: q = E conj(E_oracle) over the
oracle's support (|E_oracle| > 1e-2 of peak), weight |E_oracle|^2: field rel
L2 (one complex scale removed), and the phase of q decomposed on piston,
tilt, defocus (2 rho^2 - 1), spherical (6 rho^4 - 6 rho^2 + 1), remainder
(waves; rho = radius about the oracle centroid / support radius), plus the
amplitude difference.

usage: python d_larch_group_oracle_walk.py <out_root>
"""
import dataclasses
import json
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
TREE = os.path.join(WT, os.environ.get('D_LARCHWALK_TREE', 'dbg_fastpath_acc'))
MAIN = os.path.abspath(os.path.join(WT, '..', 'Lumenairy', 'validation', 'repro_traced_carrier_larch'))
ROOT = os.path.abspath(sys.argv[1])
os.environ.update({'MPLBACKEND': 'Agg', 'D_LARCH_Z1_MM': os.environ.get('D_LARCHWALK_Z1_MM', '10'), 'D_LARCH_SE_DOWN': '2', 'D_LARCH_C6': 'on',
                   'D_LARCH_SE_SPLINE_CALLS': '5', 'D_LARCH_SE_RECENTRE': '1', 'D_LARCH_SE_STOP_MM': '9.722',
                   'D_LARCH_SE_DIR': os.path.join(ROOT, 'se').replace('\\', '/'),
                   'D_LARCH_CACHE_DIR': os.path.join(ROOT, 'cache').replace('\\', '/'),
                   'D_LARCH_LT_FLAGS': '{}'})
os.makedirs(ROOT, exist_ok=True)
sys.path.insert(0, TREE)
import numpy as np  # noqa: E402, I001
import lumenairy as la  # noqa: E402
assert os.path.dirname(la.__file__).startswith(TREE), la.__file__
import lumenairy.elements as ELM  # noqa: E402
from lumenairy.raytrace import Surface  # noqa: E402
from lumenairy.raytrace.surface import RayBundle  # noqa: E402
from lumenairy.raytrace.trace import surfaces_from_prescription, trace  # noqa: E402
from scipy.interpolate import LinearNDInterpolator  # noqa: E402
from scipy.spatial import Delaunay  # noqa: E402

os.chdir(MAIN)
sys.path.insert(1, MAIN)
import superpose_larch as S  # noqa: E402
C = S.C
LAM = C.LAM
K = 2 * np.pi / LAM
IX, IY = 3, 3
STOP_R = 9.722e-3


def flat(label, t):
    return Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf, glass_before='air',
                   glass_after='air', is_mirror=False, thickness=float(t), label=label)


def group_surfaces(presc):
    s = surfaces_from_prescription(presc)
    s[-1] = dataclasses.replace(s[-1], thickness=0.0)
    return s + [flat('exit', 0.0)]


def bundle(x, y, L, M, alive, opd):
    n = x.size
    return RayBundle(x=x.copy(), y=y.copy(), z=np.zeros(n), L=L.copy(), M=M.copy(),
                     N=np.sqrt(np.clip(1 - L ** 2 - M ** 2, 0, 1)), wavelength=LAM,
                     alive=alive.copy(), opd=opd.copy())


def step(state, surfaces):
    x, y, L, M, alive, opd = state
    b = trace(bundle(x, y, L, M, alive, np.zeros_like(opd)), surfaces, LAM,
              output_filter='last').image_rays
    return (np.asarray(b.x, float), np.asarray(b.y, float), np.asarray(b.L, float),
            np.asarray(b.M, float), alive & np.asarray(b.alive, bool), opd + np.asarray(b.opd, float))


def oracle_planes(n=1201, extent=2.6):
    """The ray state at every element's entrance and exit vertex plane, in
    chain order: chain A's groups, then the post-DOE groups."""
    xe0, ye0 = S.OFFS[IX], S.OFFS[IY]
    th0 = LAM / (np.pi * C.W0)
    t = np.linspace(-extent, extent, n) * th0
    TL, TM = np.meshgrid(t, t)
    Ls, Ms = np.sin(TL).ravel(), np.sin(TM).ravel()
    nr = Ls.size
    w_in = np.exp(-2 * (TL ** 2 + TM ** 2) / th0 ** 2).ravel()
    st = (np.full(nr, xe0), np.full(nr, ye0), Ls, Ms, np.ones(nr, bool), np.zeros(nr))
    pre, _post, _g, _p = C.geometry()
    planes = []
    gap0 = C.OBJ_GAP
    for j, g in enumerate(pre):
        st = step(st, [flat('gap', gap0 if j == 0 else float(g['gap_before'])), flat('ent', 0.0)])
        ent = st
        st = step(st, group_surfaces(g['prescription']))
        planes.append(('A', g['prescription'].get('name'), ent, st))
    # to the DOE plane (the last pre group is the DOE substrate; the DOE sits on its exit face)
    x, y, L, M, alive, opd = st
    alive = alive & ((x ** 2 + y ** 2) <= STOP_R ** 2)
    st = (x, y, L, M, alive, opd)                       # order (0,0): no deflection
    for j, g in enumerate(S.GROUPS):
        st = step(st, [flat('gap', float(g['gap_before'])), flat('ent', 0.0)])
        ent = st
        st = step(st, group_surfaces(g['prescription']))
        planes.append(('post', g['prescription'].get('name'), ent, st))
    return planes, (TL, TM, t[1] - t[0], w_in, n)


def field_on_grid(state, par, xg, yg):
    """Oracle field A exp(i k S) sampled at the grid points."""
    TL, TM, h, w_in, n = par
    x, y, L, M, alive, opd = state
    X2, Y2 = x.reshape(n, n), y.reshape(n, n)
    ok = alive.reshape(n, n)
    dxo_y, dxo_x = np.gradient(np.where(ok, X2, np.nan), h, h)
    dyo_y, dyo_x = np.gradient(np.where(ok, Y2, np.nan), h, h)
    det = np.abs(dxo_x * dyo_y - dxo_y * dyo_x)
    A = np.sqrt(w_in.reshape(n, n) / det)
    g = ok & np.isfinite(A) & (det > 0)
    px, py, Sv, Av = X2[g], Y2[g], opd.reshape(n, n)[g], A[g]
    B = np.column_stack([np.ones(px.size), px, py, px * px, px * py, py * py])
    cf, *_ = np.linalg.lstsq(B, Sv, rcond=None)
    tri = Delaunay(np.column_stack([px, py]))
    XG, YG = np.meshgrid(xg, yg)
    lo = (XG >= px.min()) & (XG <= px.max()) & (YG >= py.min()) & (YG <= py.max())
    Sr = np.full(XG.shape, np.nan)
    Ag = np.full(XG.shape, np.nan)
    Sr[lo] = LinearNDInterpolator(tri, Sv - B @ cf)(XG[lo], YG[lo])
    Ag[lo] = LinearNDInterpolator(tri, Av)(XG[lo], YG[lo])
    Sq = cf[0] + cf[1] * XG + cf[2] * YG + cf[3] * XG * XG + cf[4] * XG * YG + cf[5] * YG * YG
    m = np.isfinite(Sr) & np.isfinite(Ag)
    E = np.zeros(XG.shape, complex)
    E[m] = Ag[m] * np.exp(1j * K * (Sq[m] + Sr[m]))
    return E


def score(E, Eor, xg, yg):
    """Score E against the oracle over its support.  Pixels where E is
    EXACTLY zero are excluded from the phase decomposition (and counted): the
    common-phase rotation turns +0 into -0.0, whose np.angle is pi -- the
    artefact that produced the walk's first-group "0.003 wave" (2026-12-06).
    The field rel L2 keeps every support pixel."""
    a = np.abs(Eor)
    s_all = a > 1e-2 * a.max()
    zero = s_all & (np.abs(E) == 0)
    s = s_all & ~zero
    w = (a * a)[s]
    XG, YG = np.meshgrid(xg, yg)
    xc = float((w * XG[s]).sum() / w.sum())
    yc = float((w * YG[s]).sum() / w.sum())
    rr = np.hypot(XG[s] - xc, YG[s] - yc)
    rho = rr / rr.max()
    px, py = (XG[s] - xc) / rr.max(), (YG[s] - yc) / rr.max()
    c0 = np.vdot(E[s_all], Eor[s_all]) / np.vdot(E[s_all], E[s_all])
    fe = float(np.linalg.norm(c0 * E[s_all] - Eor[s_all]) / np.linalg.norm(Eor[s_all]))
    q = E[s] * np.conj(Eor[s])
    q = q * np.exp(-1j * np.angle(np.vdot(w, q)))
    ph = np.angle(q)
    Z = np.column_stack([np.ones(w.size), px, py, 2 * rho ** 2 - 1, 6 * rho ** 4 - 6 * rho ** 2 + 1])
    c, *_ = np.linalg.lstsq(Z * np.sqrt(w)[:, None], ph * np.sqrt(w), rcond=None)
    rem = ph - Z @ c

    def rms(v):
        return float(np.sqrt((w * (v - (w * v).sum() / w.sum()) ** 2).sum() / w.sum())) / (2 * np.pi)
    an = np.abs(E[s]) / np.sqrt((np.abs(E[s]) ** 2).sum()) - a[s] / np.sqrt(w.sum())
    return dict(field_rel_l2=fe, phase_rms=rms(ph), tilt=[c[1] / 2 / np.pi, c[2] / 2 / np.pi],
                defocus=c[3] / 2 / np.pi, spherical=c[4] / 2 / np.pi, remainder=rms(rem),
                amplitude_rel_l2=float(np.linalg.norm(an)), support_radius_mm=float(rr.max() * 1e3),
                zero_pixels=int(zero.sum()),
                zero_power_frac=float((a[zero] ** 2).sum() / max((a[s_all] ** 2).sum(), 1e-300)))


def fmt(d):
    return (f"field {d['field_rel_l2']:.3e} | phase rms {d['phase_rms']:.4f} defocus {d['defocus']:+.4f} "
            f"sph {d['spherical']:+.4f} tilt {d['tilt'][0]:+.4f}/{d['tilt'][1]:+.4f} rem {d['remainder']:.4f}"
            f" | amp {d['amplitude_rel_l2']:.2e} | zeros {d.get('zero_pixels', 0)} "
            f"({d.get('zero_power_frac', 0.0):.1e} of power)")


def main():
    t0 = time.time()
    planes, par = oracle_planes()
    print(f"oracle traced through {len(planes)} groups ({time.time()-t0:.0f} s)", flush=True)
    calls = []
    orig = ELM.apply_real_lens_traced

    def hook(E, **kw):
        out = orig(E, **kw)
        calls.append((np.asarray(E).copy(), dict(kw), np.asarray(out).copy()))
        return out
    ELM.apply_real_lens_traced = hook
    try:
        S.run_chain(IX, IY, 0, 0, os.path.join(ROOT, 'se', 'tiles_walk'), 'walk')
    finally:
        ELM.apply_real_lens_traced = orig
    print(f"chain ran: {len(calls)} element calls", flush=True)
    names = [p[1] for p in planes]
    used = {}
    rows = []
    for ci, (E_in, kw, E_out) in enumerate(calls):
        nm = kw['prescription'].get('name')
        j = [i for i, n in enumerate(names) if n == nm]
        if not j:
            print(f"call {ci} {nm}: no oracle plane", flush=True)
            continue
        jj = j[min(used.get(nm, 0), len(j) - 1)]
        used[nm] = used.get(nm, 0) + 1
        n = E_in.shape[0]
        dx = float(kw['dx'])
        org = kw.get('origin') or (0.0, 0.0)
        xg = (np.arange(n) - n / 2) * dx + float(org[0])
        yg = (np.arange(n) - n / 2) * dx + float(org[1])
        Eor_in = field_on_grid(planes[jj][2], par, xg, yg)
        Eor_out = field_on_grid(planes[jj][3], par, xg, yg)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            E_i = np.asarray(orig(Eor_in, **kw))
        r = dict(call=ci, group=nm, chain=planes[jj][0], n=n, dx_um=dx * 1e6, origin=list(org),
                 entrance_mismatch=score(E_in, Eor_in, xg, yg),
                 feed_exact=score(E_i, Eor_out, xg, yg), feed_chain=score(E_out, Eor_out, xg, yg))
        rows.append(r)
        print(f"\ncall {ci} [{r['chain']}] {nm} (n {n}, dx {dx*1e6:.2f} um, origin {org})", flush=True)
        print("   entrance: chain vs oracle   " + fmt(r['entrance_mismatch']), flush=True)
        print("   exit, feed (i) exact input  " + fmt(r['feed_exact']), flush=True)
        print("   exit, feed (ii) chain input " + fmt(r['feed_chain']), flush=True)
    json.dump(rows, open(os.path.join(ROOT, 'oracle_walk.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
