"""C6 launch on design-larch's last group, corner order (-2,-4) (item 2).

Uses the method-audit harness (Lumenairy_wt/audit_methods/validation/
method_matrix: mm_common / mm_d_larch / mm_run) with MM_TREE = this tree: the
group's EXACT incoming field (exact ray trace DOE -> g4 entrance, interpolated
onto the grid) and the exact exit oracle (the same rays continued through g4).

Part A (launch model alone): the input's carrier-de-chirped residual and the
leftover a - a_fit per radial band, for degree 6/8/10 and stride 4 vs 1, plus
the spectrum of the residual's pixel-scale slope (lattice ripple).
Part B (the element): traced g4 with the chain settings (remap, ray_density,
full, rs 4, own TiltedCarrier) per launch variant, scored on PROFILES against
the oracle: field rel L2, intensity rel L2 (exit), focal wing dB, EE1,
focus shift dz, pointing.

usage: python c6_item2_corner.py [A|B|AB] [N] [dx_um] [w_DOE_mm]
(the audit's corner numbers: N 3072, dx 2.67 um, w 1.0 mm -- 1.5 mm puts the
corner beam's 2 w edge on the grid boundary)
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, '..', '..'))
os.environ.setdefault('MM_TREE', TREE)
MM = os.path.abspath(os.path.join(TREE, '..', 'audit_methods', 'validation', 'method_matrix'))
sys.path.insert(0, MM)

import numpy as np  # noqa: E402

import mm_common as C  # noqa: E402
import mm_d_larch as D  # noqa: E402
import mm_run as R  # noqa: E402
from mm_common import la  # noqa: E402
from lumenairy.elements import _lens_traced as T  # noqa: E402

assert os.path.abspath(la.__file__).startswith(TREE), la.__file__
C.quiet()
ORIG = T._fit_residual_eikonal


def setup(N, dx, w=1.5e-3):
    gj, (mx, my) = 4, (-2, -4)
    presc = D.groups[gj]['prescription']
    ent = D.entrance_rays(gj, mx, my, w)
    E, _ = D.exact_field(ent, N, dx)
    latx = D.oracle_exit_lattice(ent, gj)
    O = C.oracle_field(latx, N, dx)
    orc = C.oracle_rays_from_lattice(latx)
    x0, y0, Lc, Mc = D.chief(gj, mx, my)
    Rp = D.paraxial_R(gj)
    car = la.TiltedCarrier(Rp, Lc, Mc, x0, y0)
    return dict(presc=presc, E=E, O=O, orc=orc, car=car, w=w, x0=x0, y0=y0, Lc=Lc, Mc=Mc, Rp=Rp)


def variant(lab, deg=6, stride=None, off=False):
    return dict(lab=lab, deg=deg, stride=stride, off=off)


VARIANTS = [variant('C6 off', off=True),
            variant('C6 deg 6, stride = rs (shipped)'),
            variant('C6 deg 6, stride 1', stride=1),
            variant('C6 deg 8, stride = rs', deg=8),
            variant('C6 deg 10, stride = rs', deg=10),
            variant('C6 deg 10, stride 1', deg=10, stride=1)]


VARIANTS_C = [dict(lab='C6 on, spline full map (imap off)', deg=6, stride=None, off=False,
                   kw=dict(newton_fit='spline', inverse_map=False)),
              dict(lab='C6 off, spline full map (imap off)', deg=6, stride=None, off=True,
                   kw=dict(newton_fit='spline', inverse_map=False)),
              dict(lab='C6 on, polynomial forward (imap off)', deg=6, stride=None, off=False,
                   kw=dict(inverse_map=False)),
              dict(lab='C6 off, polynomial forward (imap off)', deg=6, stride=None, off=True,
                   kw=dict(inverse_map=False))]


VARIANTS_D = [dict(lab='C6 on imap, freeze 3 w (margin 1.5)', deg=6, stride=None, off=False,
                   flags=dict(_REMAP_RESID_FREEZE_MARGIN=1.5)),
              dict(lab='C6 on imap, freeze 5 w (margin 2.5, cap 5)', deg=6, stride=None,
                   off=False, flags=dict(_REMAP_RESID_FREEZE_MARGIN=2.5,
                                         _REMAP_RESID_FREEZE_MAX_W=5.0)),
              dict(lab='C6 on poly fwd, freeze 5 w', deg=6, stride=None, off=False,
                   flags=dict(_REMAP_RESID_FREEZE_MARGIN=2.5, _REMAP_RESID_FREEZE_MAX_W=5.0),
                   kw=dict(inverse_map=False))]

VARIANTS_E = [dict(lab='C6 on, frb 2.0 (chain value), imap', deg=6, stride=None, off=False,
                   kw=dict(fit_radius_beam_factor=2.0)),
              dict(lab='C6 off, frb 2.0, imap', deg=6, stride=None, off=True,
                   kw=dict(fit_radius_beam_factor=2.0)),
              dict(lab='C6 on, frb 2.0, poly fwd + ring', deg=6, stride=None, off=False,
                   kw=dict(fit_radius_beam_factor=2.0, inverse_map=False)),
              dict(lab='C6 on, frb 2.0, rs 1', deg=6, stride=None, off=False,
                   kw=dict(fit_radius_beam_factor=2.0, ray_subsample=1))]

VARIANTS_F = [dict(lab='FIX: defaults, no frb (C6 beam disc auto)', deg=6, stride=None,
                   off=False),
              dict(lab='fail-before: C6_BEAM_FIT_DISC False', deg=6, stride=None, off=False,
                   flags=dict(C6_BEAM_FIT_DISC=False))]

_FLAG_SAVED = []


def apply_variant(v):
    _FLAG_SAVED[:] = [(k, getattr(T, k)) for k in v.get('flags', {})]
    for k, val in v.get('flags', {}).items():
        setattr(T, k, val)
    saved = (T.REMAP_STATIONARY_PHASE_LAUNCH, T._REMAP_RESID_EIKONAL_DEGREE,
             T._REMAP_RESID_DEGREE_CAP, T._fit_residual_eikonal)
    T.REMAP_STATIONARY_PHASE_LAUNCH = not v['off']
    T._REMAP_RESID_EIKONAL_DEGREE = v['deg']
    T._REMAP_RESID_DEGREE_CAP = max(saved[2], v['deg'])
    if v['stride'] is not None:
        def fit(*a, **k):
            k['stride'] = v['stride']
            return ORIG(*a, **k)
        T._fit_residual_eikonal = fit
    return saved


def restore(saved):
    (T.REMAP_STATIONARY_PHASE_LAUNCH, T._REMAP_RESID_EIKONAL_DEGREE,
     T._REMAP_RESID_DEGREE_CAP, T._fit_residual_eikonal) = saved
    for k, val in _FLAG_SAVED:
        setattr(T, k, val)


def part_b(S, N, dx, variants=None):
    CH = dict(preserve_input_phase='remap', amplitude_model='ray_density',
              remap_sampling='full', ray_subsample=4)
    cs = dict(name='d_larchg4', w=S['w'])
    for v in (variants or VARIANTS):
        saved = apply_variant(v)
        d = {}
        t0 = time.time()
        try:
            o = np.asarray(la.apply_real_lens_traced(
                S['E'].copy(), prescription=S['presc'], wavelength=C.LAM, dx=dx,
                carrier=S['car'], _remap_launch_out=d, **dict(CH, **v.get('kw', {}))))
        finally:
            restore(saved)
        s = R.score(o, S['E'], dx, S['O'], S['orc'], cs)
        a2, b2 = np.abs(o) ** 2, np.abs(S['O']) ** 2
        c2 = a2.sum() / b2.sum()
        ierr = float(np.linalg.norm(a2 / c2 - b2) / np.linalg.norm(b2))
        print(f"  {v['lab']:32s} fitted deg {d.get('degree')} | field {s['err']:.3e} exit-I {ierr:.3e} "
              f"| focal I {s.get('I_err', np.nan):.3e} wing {s.get('wing_dB', np.nan):.1f}/"
              f"{s.get('wing_dB_ref', np.nan):.1f} dB EE1 {s.get('EE1', np.nan):.4f}/"
              f"{s.get('EE1_ref', np.nan):.4f} dz {s['dz']*1e6:+.2f} um point {s['dpoint']*1e6:.2f} urad "
              f"| {time.time()-t0:.0f} s | C6 r_fit {d.get('r_fit')} r_freeze {d.get('r_freeze')} "
              f"ray_fit {d.get('ray_fit_radius')} w {d.get('w_beam')}", flush=True)


def part_a(S, N, dx):
    E = S['E']
    car = S['car']
    x = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(x, x)
    # the element's own carrier eikonal: TiltedCarrier sphere about (x0, y0)
    # with the chief tilt (exact sphere + linear tilt)
    Rp = S['Rp']
    ex, ey = X - S['x0'], Y - S['y0']
    Wc = (np.sign(Rp) * (np.sqrt(ex ** 2 + ey ** 2 + Rp ** 2) - abs(Rp))
          + S['Lc'] * ex + S['Mc'] * ey)
    k0 = 2 * np.pi / C.LAM
    I = np.abs(E) ** 2
    cx, cy = float((I * X).sum() / I.sum()), float((I * Y).sum() / I.sum())
    w = float(np.sqrt(2 * (I * ((X - cx) ** 2 + (Y - cy) ** 2)).sum() / I.sum()))
    z = E * np.exp(-1j * k0 * Wc)
    sx = np.angle(z[:, 1:] * np.conj(z[:, :-1])) / (k0 * dx)
    rr = np.hypot(X[:, 1:] - cx, Y[:, 1:] - cy)
    m = rr < 1.5 * w
    print(f"input: beam centre ({cx*1e3:.3f}, {cy*1e3:.3f}) mm vs carrier ({S['x0']*1e3:.3f}, "
          f"{S['y0']*1e3:.3f}); w {w*1e3:.3f} mm; residual x-slope rms inside 1.5 w "
          f"{np.sqrt(np.mean(sx[m]**2))*1e6:.1f} urad", flush=True)
    # pixel-scale ripple of the residual slope: spectrum along x inside the beam
    rows = np.where(np.abs(Y[:, 0] - cy) < 0.5 * w)[0]
    cols = np.where(np.abs(x[:-1] - cx) < 1.2 * w)[0]
    seg = sx[np.ix_(rows, cols)]
    seg = seg - seg.mean(axis=1, keepdims=True)
    Fp = (np.abs(np.fft.rfft(seg * np.hanning(seg.shape[1])[None, :], axis=1)) ** 2).mean(0)
    f = np.fft.rfftfreq(seg.shape[1], dx) / (0.5 / dx)
    for lo, hi in [(0, 0.02), (0.02, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01)]:
        sel = (f >= lo) & (f < hi)
        print(f"   residual-slope power at {lo:.2f}-{hi:.2f} of Nyquist: {Fp[sel].sum()/Fp.sum():.3f}")
    kpk = np.argmax(np.where(f > 0.05, Fp, 0))
    print(f"   strongest slope ripple beyond 0.05 Nyquist at {f[kpk]:.3f} Nyquist "
          f"(period {2/f[kpk]:.1f} px)" if f[kpk] > 0 else "")
    # leftover per variant (radial lines from the beam centre)
    from scipy.ndimage import map_coordinates
    r = np.arange(0.0, 2.1 * w, 0.5 * dx)
    th = np.arange(16) * 2 * np.pi / 16
    XR = cx + r[None, :] * np.cos(th)[:, None]
    YR = cy + r[None, :] * np.sin(th)[:, None]
    col = XR / dx + N // 2
    row = YR / dx + N // 2
    zr = (map_coordinates(z.real, [row, col], order=3)
          + 1j * map_coordinates(z.imag, [row, col], order=3))
    ph = np.concatenate([np.zeros((16, 1)),
                         np.cumsum(np.angle(zr[:, 1:] * np.conj(zr[:, :-1])), axis=1)], axis=1)
    a = ph / k0
    for v in VARIANTS[1:]:
        old = T._REMAP_RESID_DEGREE_CAP
        T._REMAP_RESID_DEGREE_CAP = max(old, v['deg'])
        try:
            e = ORIG(E, Wc, C.LAM, dx, dx, (cx, cy), w, degree=v['deg'],
                     stride=(v['stride'] or 4), ray_fit_radius=2 * w, origin=(0.0, 0.0))
        finally:
            T._REMAP_RESID_DEGREE_CAP = old
        if e is None:
            print(f"   {v['lab']}: fit refused")
            continue
        lo = a - (e.value(XR, YR) - e.value(np.array([cx]), np.array([cy]))[0])
        out = []
        for b0, b1 in [(0, 1.0), (1.0, 1.5), (1.5, 1.73), (1.73, 2.0)]:
            mm = (r >= b0 * w) & (r < b1 * w)
            out.append(f"{b0:.2f}-{b1:.2f}w {np.abs(lo[:, mm]).max()/C.LAM:.4f}")
        print(f"   {v['lab']:32s} grad res {e.diag['grad_a_residual_rms']*1e6:7.2f} urad | "
              f"leftover max (waves): " + ', '.join(out), flush=True)


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else 'AB'
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 3072
    dx = float(sys.argv[3]) * 1e-6 if len(sys.argv) > 3 else 2.67e-6
    wd = float(sys.argv[4]) * 1e-3 if len(sys.argv) > 4 else 1.0e-3
    t0 = time.time()
    S = setup(N, dx, wd)
    print(f"[{C.TREE}] g4 (-2,-4) N {N} dx {dx*1e6} um; carrier R {S['Rp']*1e3:.2f} mm "
          f"L {S['Lc']:.5f} M {S['Mc']:.5f}; setup {time.time()-t0:.0f} s", flush=True)
    if 'A' in what:
        part_a(S, N, dx)
    if 'B' in what:
        part_b(S, N, dx)
    if 'C' in what:
        part_b(S, N, dx, VARIANTS_C)
    if 'D' in what:
        part_b(S, N, dx, VARIANTS_D)
    if 'E' in what:
        part_b(S, N, dx, VARIANTS_E)
    if 'F' in what:
        part_b(S, N, dx, VARIANTS_F)


if __name__ == '__main__':
    main()
