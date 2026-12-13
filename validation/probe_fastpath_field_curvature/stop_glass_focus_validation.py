"""Pupil-plane HARD STOP + thick glass + aberrated singlet + focus: is the
focal-plane WING power of the traced chain right?  (Design larch's structure:
stop at 1.57 w in the pupil, tens of mm of glass, read-out at the image.)

Fixture (lambda 1.31 um): collimated Gaussian w = 1.0 mm; stop radius
a = 1.57 w at the front face of an N-BK7 block of thickness t; 5 mm air;
N-BK7 biconvex singlet f ~ 25 mm (R = +-2 (n-1) f, 4 mm thick, NA ~ 0.063,
real spherical aberration); focal plane at the paraxial back focus.

The chain grid pitch is 40 um (design larch's relay pitch is 41 um), so a stop
area-weighted on it has an edge one pixel wide; P_edge = lambda t / (n d^2)
with d = 40 um is ~10 / ~1 / ~0.1 for t = 20 / 2 / 0.2 mm.

Arm A: propagate_traced_carrier_chain (production settings: rs 1, final_leg
'auto', focus read-out on a 0.5 um x 1024 tile at the focal plane).
Arm B: full wave -- the same stop on a fine grid, exact angular spectrum
through the block (lambda / n) and the gap, apply_real_lens tangent_facet for
the singlet, then the exact angular-spectrum transfer to the focal plane
evaluated by a direct (matrix) DFT on the same 0.5 um tile.  Convergence:
fine pitch 5 and 2.5 um, grid half-width 8 and 12 mm.

Edge models (same profile in both arms): 'hard' (A: area-weighted on its
40 um grid; B: area-weighted on its fine grid), and raised-cosine edges 2, 5
and 20 chain pixels wide (80 / 200 / 800 um).

Scores at the focal plane (both normalised to their own total in the tile):
azimuthal mean |E|^2 in dB re peak at radii in FWHM units out to 25; EE vs
radius; power OUTSIDE 1.6 / 3 / 5 / 10 FWHM; field and intensity rel L2 in
the core (r <= 1.6 FWHM).

usage: python stop_glass_focus_validation.py <out_dir> [t_mm,...] [edges] [conv]
       edges: comma list of hard,2,5,20 ; conv: 1 to run the arm-B convergence set
"""
import json
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, TREE)
import numpy as np  # noqa: E402, I001
import lumenairy as la  # noqa: E402
import lumenairy.propagators.carrier as CM  # noqa: E402

assert os.path.dirname(la.__file__).startswith(TREE), la.__file__
LAM = 1.31e-6
W = 1.0e-3
A_STOP = 1.57 * W
NB = float(la.get_glass_index('N-BK7', LAM))
F = 25e-3
RL = 2 * (NB - 1) * F
LENS = la.make_singlet(RL, -RL, 4e-3, 'N-BK7', aperture=10e-3)
GAP = 5e-3
DXC, NCH = 40e-6, 256
DXO, NO = 0.5e-6, 1024


def block(t):
    return la.make_singlet(np.inf, np.inf, t, 'N-BK7', aperture=20e-3)


def bfl():
    """Paraxial back focus from the lens rear vertex (the chain's own exit
    radius for a collimated input, converging = negative)."""
    return -float(CM._paraxial_group_r_out(LENS, np.inf, LAM))


def transmission(r, dx, edge):
    """Stop amplitude transmission on a grid of pitch dx: 'hard' = area-weighted
    (16 x 16 sub-samples on the boundary pixels); else a raised-cosine edge
    `edge` chain pixels (40 um) wide centred on a."""
    if edge == 'hard':
        T = (r <= A_STOP).astype(float)
        e = np.abs(r - A_STOP) <= 0.75 * dx
        return T, e
    s = float(edge) * DXC
    u = np.clip((r - (A_STOP - s / 2)) / s, 0.0, 1.0)
    return 0.5 * (1 + np.cos(np.pi * u)), None


def _chain_mask():
    """The stop exactly as the chain grid holds it: area-weighted on 40 um."""
    return np.abs(stopped_input(NCH, DXC, 'hard')) / np.exp(-(
        np.hypot(*np.meshgrid((np.arange(NCH) - NCH // 2) * DXC,
                              (np.arange(NCH) - NCH // 2) * DXC)) / W) ** 2)


def chain40_fine(n, dxw):
    """The chain-grid stop band-limited-interpolated (the continuous field the
    40 um samples represent) onto an n x dxw grid with the same centring."""
    m = int(round(DXC / dxw))
    assert abs(m * dxw - DXC) < 1e-12 * DXC
    T = _chain_mask()
    U = np.fft.fftshift(np.fft.fft2(T))
    P = np.zeros((NCH * m, NCH * m), complex)
    a0 = (NCH * m - NCH) // 2
    P[a0:a0 + NCH, a0:a0 + NCH] = U
    Tf = np.real(np.fft.ifft2(np.fft.ifftshift(P))) * m * m
    big = NCH * m
    if n <= big:                          # crop the centre (index n/2 stays at x = 0)
        o = big // 2 - n // 2
        return Tf[o:o + n, o:o + n].copy()
    out = np.zeros((n, n))
    o = n // 2 - big // 2
    out[o:o + big, o:o + big] = Tf
    return out


def stopped_input(n, dx, edge):
    x = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(x, x)
    r = np.hypot(X, Y)
    if edge == 'chain40':
        return (np.exp(-(r / W) ** 2) * chain40_fine(n, dx)).astype(complex)
    T, e = transmission(r, dx, edge)
    if e is not None:
        sub = (np.arange(16) + 0.5) / 16 - 0.5
        SX, SY = np.meshgrid(sub, sub)
        for j, i in zip(*np.nonzero(e)):
            T[j, i] = np.mean(np.hypot(x[i] + SX * dx, x[j] + SY * dx) <= A_STOP)
    return (np.exp(-(r / W) ** 2) * T).astype(complex)


def arm_a(t, edge, z):
    E = stopped_input(NCH, DXC, edge)
    groups = [{'name': 'block', 'prescription': block(t), 'gap_before': 0.0},
              {'name': 'singlet', 'prescription': LENS, 'gap_before': GAP}]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = la.propagate_traced_carrier_chain(
            E, groups, LAM, DXC, r_in=np.inf, ray_subsample=1, n_workers=1,
            final_distance=z, focus_readout=dict(dx_out=DXO, N_out=NO, centre_out=(0.0, 0.0)),
            final_leg='auto')
    return np.asarray(res.field)


def asm(E, z, lam, dx):
    n = E.shape[0]
    f = np.fft.fftfreq(n, dx)
    FX, FY = np.meshgrid(f, f)
    kz = np.sqrt(np.maximum(0.0, 1 / lam ** 2 - FX ** 2 - FY ** 2) + 0j)
    H = np.exp(2j * np.pi * z * kz) * ((FX ** 2 + FY ** 2) < 1 / lam ** 2)
    return np.fft.ifft2(np.fft.fft2(E) * H)


def arm_b(t, edge, z, dxw, half):
    n = 2 * int(round(half / dxw))
    E = stopped_input(n, dxw, edge)
    E = asm(E, t, LAM / NB, dxw)
    E = asm(E, GAP, LAM, dxw)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        E = np.asarray(la.apply_real_lens(E, prescription=LENS, wavelength=LAM, dx=dxw,
                                          surface_model='tangent_facet',
                                          on_screen_obliquity='silent'))
    return to_focus(E, z, dxw)


def arm_c(edge, z, dxw=5e-6, half=8e-3, nray=1201):
    """EXACT-EIKONAL ray reference for the singlet (what Zemax's Huygens PSF and
    the acceptance reference do): rays over the stopped beam traced exactly to
    the lens exit vertex plane, phase k S, ray-tube amplitude, interpolated on
    the fine grid, then the same exact transfer to the focal plane.  The block
    and gap are flat / air and do nothing to a collimated ray bundle."""
    import dataclasses

    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import Delaunay

    from lumenairy.raytrace import Surface
    from lumenairy.raytrace.trace import _make_bundle, surfaces_from_prescription, trace
    s = surfaces_from_prescription(LENS)
    s[-1] = dataclasses.replace(s[-1], thickness=0.0)
    s = s + [Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf, glass_before='air',
                     glass_after='air', is_mirror=False, thickness=0.0, label='exit')]
    soft = 0.0 if edge in ('hard', 'chain40') else 0.5 * float(edge) * DXC
    ext = A_STOP + soft + 4 * DXC
    t = np.linspace(-ext, ext, nray)
    h = t[1] - t[0]
    TX, TY = np.meshgrid(t, t)
    rr = np.hypot(TX, TY)
    if edge == 'chain40':
        from scipy.interpolate import RegularGridInterpolator
        dq = DXC / 16
        nq = int(2 * np.ceil((ext + 2 * DXC) / dq / 2))
        xq = (np.arange(nq) - nq // 2) * dq
        T = RegularGridInterpolator((xq, xq), chain40_fine(nq, dq), bounds_error=False, fill_value=0.0)((TY, TX))
        e = None
    else:
        T, e = transmission(rr, h, edge)
    if e is not None:
        sub = (np.arange(16) + 0.5) / 16 - 0.5
        SX, SY = np.meshgrid(sub, sub)
        for j, i in zip(*np.nonzero(e)):
            T[j, i] = np.mean(np.hypot(TX[j, i] + SX * h, TY[j, i] + SY * h) <= A_STOP)
    b = trace(_make_bundle(TX.ravel(), TY.ravel(), np.zeros(TX.size), np.zeros(TX.size), LAM), s, LAM,
              output_filter='last').image_rays
    ok = np.asarray(b.alive, bool).reshape(nray, nray)
    xo, yo = b.x.reshape(nray, nray), b.y.reshape(nray, nray)
    S = np.asarray(b.opd).reshape(nray, nray)
    dxo_y, dxo_x = np.gradient(np.where(ok, xo, np.nan), h, h)
    dyo_y, dyo_x = np.gradient(np.where(ok, yo, np.nan), h, h)
    det = np.abs(dxo_x * dyo_y - dxo_y * dyo_x)
    Aout = np.exp(-(rr / W) ** 2) * T / np.sqrt(det)      # signed: keeps the ripple lobes
    g = ok & np.isfinite(Aout) & (det > 0) & (rr <= ext - DXC)
    n = 2 * int(round(half / dxw))
    x = (np.arange(n) - n // 2) * dxw
    X, Y = np.meshgrid(x, x)
    m = np.hypot(X, Y) <= ext
    pts = np.column_stack([xo[g], yo[g]])
    B = np.column_stack([np.ones(pts.shape[0]), pts[:, 0] ** 2 + pts[:, 1] ** 2])
    cf, *_ = np.linalg.lstsq(B, S[g], rcond=None)
    tri = Delaunay(pts)
    Sr = LinearNDInterpolator(tri, S[g] - B @ cf)(X[m], Y[m])
    Am = LinearNDInterpolator(tri, Aout[g])(X[m], Y[m])
    k = 2 * np.pi / LAM
    E = np.zeros((n, n), complex)
    v = np.isfinite(Sr) & np.isfinite(Am)
    ph = k * (cf[1] * (X[m] ** 2 + Y[m] ** 2) + np.nan_to_num(Sr))
    E[m] = np.where(v, Am * np.exp(1j * ph), 0)
    return to_focus(E, z, dxw)


def to_focus(E, z, dxw):
    """Exact angular-spectrum transfer over z, evaluated on the read-out tile by
    a direct (matrix) DFT."""
    n = E.shape[0]
    f = np.fft.fftfreq(n, dxw)
    Af = np.fft.fft2(E)
    FX, FY = np.meshgrid(f, f)
    kz = np.sqrt(np.maximum(0.0, 1 / LAM ** 2 - FX ** 2 - FY ** 2))
    Af = Af * np.exp(2j * np.pi * z * kz) * ((FX ** 2 + FY ** 2) < 1 / LAM ** 2)
    keep = np.abs(f) <= 0.15 / LAM          # 2.4x the geometric NA; nothing beyond reaches the tile
    fk = f[keep]
    Af = Af[np.ix_(keep, keep)]
    xo = (np.arange(NO) - NO // 2) * DXO
    x0 = -(n // 2) * dxw                    # position of array index 0 (the DFT origin)
    Ey = np.exp(2j * np.pi * (xo[:, None] - x0) * fk[None, :])
    return (Ey @ Af @ Ey.T) / (n * n)


def metrics(Ea, Eb):
    xo = (np.arange(NO) - NO // 2) * DXO
    X, Y = np.meshgrid(xo, xo)
    out = {}
    Ib = np.abs(Eb) ** 2
    pk = Ib.max()
    j, i = np.unravel_index(int(np.argmax(Ib)), Ib.shape)
    row = Ib[j] / pk
    above = np.nonzero(row >= 0.5)[0]
    fwhm = (above.max() - above.min() + 1) * DXO
    cx, cy = xo[i], xo[j]
    rr = np.hypot(X - cx, Y - cy) / fwhm
    out['fwhm_um'] = fwhm * 1e6
    for nm, E in (('A', Ea), ('B', Eb)):
        I = np.abs(E) ** 2
        tot = I.sum()
        out[nm] = {
            'outside': {str(r): float(I[rr > r].sum() / tot) for r in (1.6, 3, 5, 10)},
            'radial_dB': {str(r): float(10 * np.log10(max(I[np.abs(rr - r) <= 0.25].mean() / I.max(), 1e-30)))
                          for r in (0.5, 1, 1.6, 2, 3, 5, 7, 10, 15, 20, 25)},
            'EE': {str(r): float(I[rr <= r].sum() / tot) for r in (0.5, 1, 1.6, 3, 5, 10)}}
    core = rr <= 1.6
    a, b = Ea[core] / np.sqrt((np.abs(Ea) ** 2).sum()), Eb[core] / np.sqrt((np.abs(Eb) ** 2).sum())
    c = np.vdot(a, b) / np.vdot(a, a)
    out['core_field_rel_l2'] = float(np.linalg.norm(c * a - b) / np.linalg.norm(b))
    Ia, Ibb = np.abs(c * a) ** 2, np.abs(b) ** 2
    out['core_intensity_rel_l2'] = float(np.linalg.norm(Ia - Ibb) / np.linalg.norm(Ibb))
    out['wing_ratio_A_over_B'] = {r: out['A']['outside'][r] / out['B']['outside'][r]
                                  for r in out['A']['outside']}
    return out


CREF = {}


def main():
    od = sys.argv[1]
    os.makedirs(od, exist_ok=True)
    ts = [float(v) * 1e-3 for v in (sys.argv[2] if len(sys.argv) > 2 else '20,2,0.2').split(',')]
    edges = (sys.argv[3] if len(sys.argv) > 3 else 'hard,2,5,20').split(',')
    conv = len(sys.argv) > 4 and sys.argv[4] == '1'
    z = bfl()
    print(f"fixture: lambda {LAM*1e6} um, w {W*1e3} mm, stop a {A_STOP*1e3:.3f} mm, singlet f {F*1e3} mm "
          f"(R {RL*1e3:.2f} mm), BFL {z*1e3:.4f} mm; chain {NCH} x {DXC*1e6} um; tile {NO} x {DXO*1e6} um",
          flush=True)
    res = {}
    for t in ts:
        for edge in edges:
            t0 = time.time()
            Ea = arm_a(t, edge, z)
            ta = time.time() - t0
            sets = [(5e-6, 8e-3)] + ([(2.5e-6, 8e-3), (5e-6, 12e-3)] if conv else [])
            Ebs = []
            for dxw, half in sets:
                t1 = time.time()
                Ebs.append(arm_b(t, edge, z, dxw, half))
                print(f"   arm B dx {dxw*1e6} um half {half*1e3} mm: {time.time()-t1:.0f} s", flush=True)
            m = metrics(Ea, Ebs[0])
            if edge not in CREF:
                t2 = time.time()
                CREF[edge] = arm_c(edge, z)
                print(f"   arm C (exact-eikonal rays) edge {edge}: {time.time()-t2:.0f} s", flush=True)
            mAC = metrics(Ea, CREF[edge])
            mBC = metrics(Ebs[0], CREF[edge])
            m['A_vs_C'] = {k_: mAC[k_] for k_ in ('wing_ratio_A_over_B', 'core_field_rel_l2', 'core_intensity_rel_l2')}
            m['B_vs_C'] = {k_: mBC[k_] for k_ in ('wing_ratio_A_over_B', 'core_field_rel_l2', 'core_intensity_rel_l2')}
            m['C'] = mAC['B']
            if conv:
                m['convergence'] = [metrics(Ebs[0], Eb) for Eb in Ebs[1:]]
            pe = LAM * t / (NB * DXC ** 2)
            key = f't{t*1e3:g}mm_edge{edge}'
            res[key] = dict(t_mm=t * 1e3, edge=edge, P_edge_chain=pe, arm_a_s=ta, **m)
            o = m
            print(f"t {t*1e3:5.1f} mm (P_edge {pe:6.2f}), edge {edge:>4}: FWHM {o['fwhm_um']:.2f} um | "
                  f"outside 1.6/3/5/10 FWHM  A " + ' '.join('%.3e' % o['A']['outside'][r] for r in ('1.6', '3', '5', '10'))
                  + "  B " + ' '.join('%.3e' % o['B']['outside'][r] for r in ('1.6', '3', '5', '10'))
                  + "  A/B " + ' '.join('%.3f' % o['wing_ratio_A_over_B'][r] for r in ('1.6', '3', '5', '10'))
                  + f" | core field {o['core_field_rel_l2']:.3e} intensity {o['core_intensity_rel_l2']:.3e}"
                  + f" [{ta:.0f} s]", flush=True)
            for lab in ('A_vs_C', 'B_vs_C'):
                q = o[lab]
                print(f"     {lab}: outside ratio " + ' '.join('%.3f' % q['wing_ratio_A_over_B'][r]
                                                         for r in ('1.6', '3', '5', '10'))
                      + f" core field {q['core_field_rel_l2']:.3e} intensity {q['core_intensity_rel_l2']:.3e}",
                      flush=True)
            print("     radial dB A/B: " +' '.join(f"{r}:{o['A']['radial_dB'][r]:.1f}/{o['B']['radial_dB'][r]:.1f}"
                                                for r in o['A']['radial_dB']), flush=True)
            if conv:
                for (dxw, half), c in zip(sets[1:], m['convergence']):
                    print(f"     convergence B(5um,8mm) vs B({dxw*1e6}um,{half*1e3}mm): outside ratio "
                          + ' '.join('%.4f' % c['wing_ratio_A_over_B'][r] for r in ('1.6', '3', '5', '10'))
                          + f" core field {c['core_field_rel_l2']:.2e}", flush=True)
            np.savez(os.path.join(od, f'focal_{key}.npz'), A=Ea.astype(np.complex64),
                     B=Ebs[0].astype(np.complex64), dxo=DXO)
            json.dump(res, open(os.path.join(od, 'stop_glass_focus.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
