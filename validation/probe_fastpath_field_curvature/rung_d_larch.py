"""Design-larch fast-path slice: per-order analytic tangent-facet relay,
carrier='auto', ONE emitter x ONE order per chain.

Geometry from Lumenairy/validation/repro_traced_carrier_larch/_d_larch_common.py:
post-DOE groups g0..g5 (window kept) through apply_real_lens, then the
explicit design-plane leg (air + substrate t/n, ``relay_split``) by ASM.
The emitter's collimated beam at the DOE plane (substrate exit face) is
taken from the exact trace of the pre-DOE optics: chief ray (axis-parallel
at the emitter) -> position and direction; 1/e^2 marginal ray -> beam radius.

Per case, against the exact ray trace through the same surfaces:
  * best focus vs the design plane (wave: peak-intensity criterion and EE3
    criterion, scan +-SCAN um; oracle: RMS-spot criterion),
  * landing (intensity centroid) vs the exact chief ray, at the design plane
    and at the wave's best plane,
  * FWHM x / y and EE within r = 3 um at the best plane and at the design
    plane (field Fourier-upsampled to 0.275 um),
  * the same image metrics for a REFERENCE field = the wave's own exit
    amplitude carrying the EXACT ray-traced exit eikonal (what a perfect
    lens model would give for this beam), and
  * wall time and peak working set.

usage: python rung_d_larch.py N dx_um "ix,iy;..." "mx,my;..." [SCAN_um]
"""
import os
import sys
import time
import warnings

import numpy as np
from scipy.interpolate import LinearNDInterpolator

import _probe_common as pc
from _probe_common import la

warnings.filterwarnings('ignore')
# THIS tree's design runner (it binds this tree's library and refuses any
# other); D_WILLOW_ROOT, if set, names the design-data folder only.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                'repro_traced_carrier_larch'))
import _d_larch_common as C  # noqa: E402
assert la.__file__.startswith(pc._WT), la.__file__
import dataclasses  # noqa: E402
from lumenairy.raytrace import Surface  # noqa: E402
from lumenairy.raytrace.trace import surfaces_from_prescription, trace  # noqa: E402

try:
    import psutil
    _PROC = psutil.Process()
except Exception:  # noqa: BLE001
    _PROC = None

LAM = C.LAM
pre, post, _g, PERIOD = C.geometry()
groups, TRAIL = C.relay_split(post)
OFF = (np.arange(C.NTX) - (C.NTX - 1) / 2.0) * C.TX_PITCH


def flat(label, t):
    return Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf,
                   glass_before='air', glass_after='air', is_mirror=False,
                   thickness=float(t), label=label)


def pre_surfaces():
    sf = [flat('obj', C.OBJ_GAP)]
    for j, g in enumerate(pre):
        s = surfaces_from_prescription(g['prescription'])
        nxt = float(pre[j + 1]['gap_before']) if j < len(pre) - 1 else 0.0
        s[-1] = dataclasses.replace(s[-1], thickness=nxt)
        sf.extend(s)
    sf.append(flat('doe', 0.0))
    return sf


def exit_surfaces(trailing=0.0):
    """DOE plane -> g0..g5 -> exit vertex of g5 (+ trailing air)."""
    sf = [flat('doe', groups[0]['gap_before'])]
    for j, g in enumerate(groups):
        s = surfaces_from_prescription(g['prescription'])
        nxt = float(groups[j + 1]['gap_before']) if j < len(groups) - 1 else float(trailing)
        s[-1] = dataclasses.replace(s[-1], thickness=nxt)
        sf.extend(s)
    sf.append(flat('plane', 0.0))
    return sf


def emitter_at_doe(ix, iy):
    # index -1 = a hypothetical emitter ON the axis (the simulation agent's
    # 'e-1-1' tiles and Zemax field 1)
    xe = 0.0 if ix < 0 else OFF[ix]
    ye = 0.0 if iy < 0 else OFF[iy]
    sf = pre_surfaces()
    b = trace(pc._bundle(np.array([xe]), np.array([ye]), 0.0, 0.0, LAM), sf, LAM,
              output_filter='last').image_rays
    th = LAM / (np.pi * C.W0)
    m = trace(pc._bundle(np.array([0.0]), np.array([0.0]), np.sin(1e-3 * th), 0.0, LAM),
              sf, LAM, output_filter='last').image_rays
    w = float(m.x[0]) * 1e3
    return float(b.x[0]), float(b.y[0]), float(b.L[0]), float(b.M[0]), abs(w)


def chain(E, dx):
    for g in groups:
        E = la.angular_spectrum_propagate(E, float(g['gap_before']), LAM, dx)
        E = la.apply_real_lens(E, prescription=g['prescription'], wavelength=LAM,
                               dx=dx, surface_model='tangent_facet', carrier='auto',
                               screen_obliquity=False, on_screen_obliquity='silent')
    return E


def upsample(crop, f):
    n = crop.shape[0]
    F = np.fft.fftshift(np.fft.fft2(crop))
    P = np.zeros((n * f, n * f), complex)
    s = (n * f - n) // 2
    P[s:s + n, s:s + n] = F
    return np.fft.ifft2(np.fft.ifftshift(P)) * f * f


def spot_metrics(Ef, dxf, r_in=3e-6):
    I = np.abs(Ef) ** 2
    n = I.shape[0]
    x = (np.arange(n) - n // 2) * dxf
    X, Y = np.meshgrid(x, x)
    j, i = np.unravel_index(np.argmax(I), I.shape)
    pk = I[j, i]
    near = ((X - x[i]) ** 2 + (Y - x[j]) ** 2) < (20e-6) ** 2
    w = np.where(near & (I > 1e-3 * pk), I, 0.0)
    cx = float((w * X).sum() / w.sum())
    cy = float((w * Y).sum() / w.sum())
    ee = float(I[((X - cx) ** 2 + (Y - cy) ** 2) <= r_in ** 2].sum() / I.sum())

    def fwhm(prof):
        h = prof.max() / 2
        k = int(np.argmax(prof))
        a = k
        while a > 0 and prof[a] > h:
            a -= 1
        b = k
        while b < len(prof) - 1 and prof[b] > h:
            b += 1
        la_ = a + (h - prof[a]) / (prof[a + 1] - prof[a])
        lb_ = b - 1 + (prof[b - 1] - h) / (prof[b - 1] - prof[b])
        return (lb_ - la_) * dxf

    return dict(peak=float(pk), cx=cx, cy=cy, ee=ee, fwhm_x=fwhm(I[j, :]),
                fwhm_y=fwhm(I[:, i]))


def image_analysis(E_exit, dx, xl, yl, dzs, half=64, up=8):
    """Propagate to the design plane, crop around (xl, yl), scan dz."""
    N = E_exit.shape[0]
    E_img = la.angular_spectrum_propagate(E_exit, TRAIL, LAM, dx)
    Ptot = float(np.sum(np.abs(E_img) ** 2))
    ic = int(round(xl / dx)) + N // 2
    jc = int(round(yl / dx)) + N // 2
    crop = E_img[jc - half:jc + half, ic - half:ic + half].copy()
    x0 = (ic - N // 2) * dx
    y0 = (jc - N // 2) * dx
    del E_img
    Pc = float(np.sum(np.abs(crop) ** 2))
    rows = []
    for dz in dzs:
        F = la.angular_spectrum_propagate(crop, float(dz), LAM, dx) if dz else crop
        rows.append(spot_metrics(upsample(F, 4), dx / 4))
    ipk = int(np.argmax([r['peak'] for r in rows]))
    iee = int(np.argmax([r['ee'] for r in rows]))
    i0 = int(np.argmin(np.abs(dzs)))
    Fb = la.angular_spectrum_propagate(crop, float(dzs[ipk]), LAM, dx) if dzs[ipk] else crop
    best = spot_metrics(upsample(Fb, up), dx / up)
    design = spot_metrics(upsample(crop, up), dx / up)
    edge = ipk in (0, len(dzs) - 1) or iee in (0, len(dzs) - 1)
    return dict(dz_peak=float(dzs[ipk]), dz_ee=float(dzs[iee]), best=best, design=design,
                x0=x0, y0=y0, crop_frac=Pc / Ptot, edge=edge, crop=crop)


def main():
    N = int(sys.argv[1])
    dx = float(sys.argv[2]) * 1e-6
    emitters = [tuple(int(v) for v in s.split(',')) for s in sys.argv[3].split(';')]
    orders = [tuple(int(v) for v in s.split(',')) for s in sys.argv[4].split(';')]
    scan = float(sys.argv[5]) * 1e-6 if len(sys.argv) > 5 else 60e-6
    dzs = np.arange(-scan, scan + 1e-12, 2e-6)
    k = 2 * np.pi / LAM
    print(f"design larch per-order slice: N={N} dx={dx*1e6:.3f} um span={N*dx*1e3:.2f} mm, "
          f"period {PERIOD*1e6:.4f} um, design-plane leg {TRAIL*1e3:.6f} mm, "
          f"scan +-{scan*1e6:.0f} um step 2 um, lumenairy {la.__file__}", flush=True)
    sf_exit = exit_surfaces()
    sf_img = exit_surfaces(trailing=TRAIL)
    x = pc.grid(N, dx)
    X, Y = np.meshgrid(x, x)
    for (ix, iy) in emitters:
        xe, ye, Le, Me, w = emitter_at_doe(ix, iy)
        print(f"\n##### emitter ({ix},{iy}) at source ({OFF[ix]*1e6:+.1f},{OFF[iy]*1e6:+.1f}) um: "
              f"at DOE x0={xe*1e3:+.4f} y0={ye*1e3:+.4f} mm L={Le:+.3e} M={Me:+.3e}, "
              f"beam 1/e^2 radius {w*1e3:.3f} mm", flush=True)
        for (mx, my) in orders:
            L = Le + mx * LAM / PERIOD
            M = Me + my * LAM / PERIOD
            t0 = time.perf_counter()
            # exact chief ray to the design plane, oracle best focus
            ch = trace(pc._bundle(np.array([xe]), np.array([ye]), L, M, LAM), sf_img, LAM,
                       output_filter='last').image_rays
            xl, yl = float(ch.x[0]), float(ch.y[0])
            orc = pc.oracle_rays(None, LAM, w, L, M, x0=xe, y0=ye, n_across=161,
                                 extent=2.0, surfaces=sf_exit)
            fo = pc.focus_metrics(orc, np.arctan2(yl, xl) if (xl or yl) else 0.0)
            E0 = pc.gauss_beam(N, dx, w, L, M, LAM, x0=xe, y0=ye)
            P0 = float(np.sum(np.abs(E0) ** 2))
            E1 = chain(E0, dx)
            del E0
            t_chain = time.perf_counter() - t0
            P1 = float(np.sum(np.abs(E1) ** 2))
            res = image_analysis(E1, dx, xl, yl, dzs)
            # reference: exit amplitude x exact exit eikonal
            S = LinearNDInterpolator(np.column_stack([orc['x'], orc['y']]), orc['S'])(X, Y)
            Eref = np.where(np.isfinite(S), np.abs(E1) * np.exp(1j * k * np.nan_to_num(S)), 0)
            del E1, S
            ref = image_analysis(Eref, dx, xl, yl, dzs)
            del Eref
            t_all = time.perf_counter() - t0
            sd = os.environ.get('SAVE_DIR', '').strip()
            if sd:
                os.makedirs(sd, exist_ok=True)
                np.savez_compressed(
                    os.path.join(sd, f'tf_auto_d_larch_em{ix}{iy}_m{mx:+d}{my:+d}.npz'),
                    crop_design=res['crop'], dx=dx,
                    crop_centre_xy=np.array([res['x0'], res['y0']]),
                    chief_landing_xy=np.array([xl, yl]), lam=LAM,
                    dz_best_peak=res['dz_peak'], N=N, method='tangent_facet carrier=auto per order',
                    note='crop_design[i,j] at x = cx + (j-64)*dx, y = cy + (i-64)*dx, design plane')
            pk = (_PROC.memory_info().peak_wset / 1e9) if _PROC is not None else float('nan')
            for tag, r in (('tf_auto', res), ('REF exact-eikonal', ref)):
                b, d = r['best'], r['design']
                print(f"  ({mx:+d},{my:+d}) {tag:17s} best focus re design plane: peak {r['dz_peak']*1e6:+5.0f} um, "
                      f"EE3 {r['dz_ee']*1e6:+5.0f} um{' EDGE' if r['edge'] else ''} | "
                      f"landing re chief ray: design ({(r['x0']+d['cx']-xl)*1e6:+6.2f},{(r['y0']+d['cy']-yl)*1e6:+6.2f}) um, "
                      f"best ({(r['x0']+b['cx']-xl)*1e6:+6.2f},{(r['y0']+b['cy']-yl)*1e6:+6.2f}) um | "
                      f"FWHM best {b['fwhm_x']*1e6:.2f} x {b['fwhm_y']*1e6:.2f} um, design {d['fwhm_x']*1e6:.2f} x {d['fwhm_y']*1e6:.2f} um | "
                      f"EE3 best {b['ee']:.4f} design {d['ee']:.4f} | crop {r['crop_frac']:.4f}", flush=True)
            print(f"  ({mx:+d},{my:+d}) oracle: chief ray lands ({xl*1e3:+.5f},{yl*1e3:+.5f}) mm, "
                  f"RMS best focus re design plane {(fo['z_rms']-TRAIL)*1e6:+.2f} um "
                  f"(tan {(fo['z_tan']-TRAIL)*1e6:+.2f}, sag {(fo['z_sag']-TRAIL)*1e6:+.2f}); "
                  f"P_exit/P_in {P1/P0:.5f}; chain {t_chain:.0f} s, case {t_all:.0f} s, "
                  f"peak working set so far {pk:.1f} GB", flush=True)


if __name__ == '__main__':
    main()
