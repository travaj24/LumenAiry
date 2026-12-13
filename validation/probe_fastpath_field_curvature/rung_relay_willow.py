"""Design-willow post-DOE relay, ONE emitter x ONE diffraction order.

Reproduces what lens_design_study_sim.py does after the DOE (ASM gap -> analytic
lens group -> ... -> exit vertex of the last group), but for a single clean
congruence, and compares the exit-plane field of each method with an exact
ray trace through the same surfaces (closed-form geometric foci + residual
wavefront modes).  The image plane (MSoP) is TRAILING = 7.7058 mm past the
exit vertex; foci are reported relative to it.

Carrier variants for the tangent-facet screen:
  none     -- carrier=None (accumulator starts at zero momentum)
  auto     -- carrier='auto' (low-order fit of THIS single-order field)
  centre   -- the on-axis order's own congruence (a scalar conjugate R per
              group, from a paraxial trace of order (0,0)): what a single
              screen fitted to a fan centred on axis can at best supply
  exact    -- TiltedCarrier(R, L, M, x0, y0) of THIS order's chief ray

usage: python rung_relay_willow.py N dx_um orders methods [emitter_ix,emitter_iy]
  orders  e.g. "0,0;1,0;2,0;-4,0;-4,-2"
  methods e.g. "thin,tf_none,tf_auto,tf_centre,tf_exact"
"""
import os
import sys
import time
import warnings

import numpy as np

import _probe_common as pc
from _probe_common import la

warnings.filterwarnings('ignore')
# THIS tree's design runner (it binds this tree's library and refuses any
# other); D_WILLOW_ROOT, if set, names the design-data folder only.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                'repro_traced_carrier_willow'))
import _d_willow_common as d1  # noqa: E402
assert la.__file__.startswith(pc._WT)

from lumenairy.raytrace import Surface  # noqa: E402
from lumenairy.raytrace.trace import surfaces_from_prescription, trace  # noqa: E402
import dataclasses  # noqa: E402

LAM = d1.LAM
pre, post, gap_to_doe, PERIOD = d1.geometry()
TRAIL = d1.TRAILING


def flat(label, t):
    return Surface(radius=np.inf, conic=0.0, semi_diameter=np.inf,
                   glass_before='air', glass_after='air', is_mirror=False,
                   thickness=float(t), label=label)


def relay_surfaces(upto=None, end_at_entrance=False):
    """DOE plane -> groups[0..upto] -> exit vertex of group ``upto``.
    end_at_entrance: stop at the ENTRANCE vertex plane of group ``upto``."""
    last = len(post) - 1 if upto is None else upto
    sf = [flat('doe', post[0]['gap_before'])]
    for j, g in enumerate(post[:last + 1]):
        if end_at_entrance and j == last:
            sf[-1] = dataclasses.replace(sf[-1], thickness=float(g['gap_before'])
                                         if j > 0 else float(post[0]['gap_before']))
            break
        s = surfaces_from_prescription(g['prescription'])
        nxt = float(post[j + 1]['gap_before']) if j < last else 0.0
        s[-1] = dataclasses.replace(s[-1], thickness=nxt)
        sf.extend(s)
    sf.append(flat('plane', 0.0))
    return sf


def emitter_at_doe(ix, iy, pitch=35e-6):
    """Chief ray (axis-parallel at the source) of emitter (ix, iy) of the 8x8
    traced to the DOE plane: returns (x, y, L, M) there."""
    xe = (ix - 3.5) * pitch
    ye = (iy - 3.5) * pitch
    sf = [flat('obj', d1.OBJ_GAP)]
    for j, g in enumerate(pre):
        s = surfaces_from_prescription(g['prescription'])
        nxt = float(pre[j + 1]['gap_before']) if j < len(pre) - 1 else gap_to_doe
        s[-1] = dataclasses.replace(s[-1], thickness=nxt)
        sf.extend(s)
    sf.append(flat('doe', 0.0))
    b = trace(pc._bundle(np.array([xe]), np.array([ye]), 0.0, 0.0, LAM), sf,
              LAM, output_filter='last').image_rays
    return float(b.x[0]), float(b.y[0]), float(b.L[0]), float(b.M[0])


def paraxial_R_per_group(h=1e-5):
    """Signed conjugate R (m, >0 diverging) of the on-axis collimated order at
    each group's entrance vertex plane (paraxial marginal ray, exact tracer)."""
    Rs = []
    for j in range(len(post)):
        sf = relay_surfaces(upto=j, end_at_entrance=True)
        b = trace(pc._bundle(np.array([h]), np.array([0.0]), 0.0, 0.0, LAM),
                  sf, LAM, output_filter='last').image_rays
        u = b.L[0] / b.N[0]
        Rs.append(np.inf if abs(u) < 1e-15 else float(b.x[0] / u))
    return Rs


def chief_per_group(x0, y0, L, M):
    out = []
    for j in range(len(post)):
        sf = relay_surfaces(upto=j, end_at_entrance=True)
        b = trace(pc._bundle(np.array([x0]), np.array([y0]), L, M, LAM), sf, LAM,
                  output_filter='last').image_rays
        out.append((float(b.x[0]), float(b.y[0]), float(b.L[0]), float(b.M[0])))
    return out


def run_chain(E, dx, method, carriers):
    for j, g in enumerate(post):
        E = la.angular_spectrum_propagate(E, float(g['gap_before']), LAM, dx)
        kw = {}
        if method == 'maslov':
            E = la.apply_real_lens_maslov(E, prescription=g['prescription'],
                                          wavelength=LAM, dx=dx,
                                          collimated_input=False)
            continue
        if method == 'gbd':
            E = np.asarray(la.apply_real_lens_gbd(E, prescription=g['prescription'],
                                                  wavelength=LAM, dx=dx))
            continue
        if method == 'thin':
            pass
        elif method == 'thin_slant':
            kw = dict(slant_correction=True)
        else:
            sm, car = method.split('_')
            kw = dict(surface_model={'tf': 'tangent_facet',
                                     'tfr': 'tangent_facet_remap'}[sm])
            c = carriers[car][j]
            if c is not None:
                kw.update(carrier=c, screen_obliquity=False,
                          on_screen_obliquity='silent')
        E = la.apply_real_lens(E, prescription=g['prescription'],
                               wavelength=LAM, dx=dx, **kw)
    return E


def main():
    N = int(sys.argv[1])
    dx = float(sys.argv[2]) * 1e-6
    orders = [tuple(int(v) for v in s.split(',')) for s in sys.argv[3].split(';')]
    methods = sys.argv[4].split(',')
    eix, eiy = ((int(v) for v in sys.argv[5].split(','))
                if len(sys.argv) > 5 else (None, None))
    w = float(os.environ.get('W_DOE_MM', '3.17')) * 1e-3
    if eix is None:
        xe, ye, Le, Me = 0.0, 0.0, 0.0, 0.0
    else:
        xe, ye, Le, Me = emitter_at_doe(eix, eiy)
    Rs = paraxial_R_per_group()
    print(f"design willow relay  N={N} dx={dx*1e6:.3f} um span={N*dx*1e3:.2f} mm  "
          f"period={PERIOD*1e6:.4f} um  w_doe={w*1e3:.2f} mm  emitter {eix},{eiy}"
          f" at DOE x0={xe*1e3:+.4f} y0={ye*1e3:+.4f} mm L={Le:+.3e} M={Me:+.3e}")
    print("  on-axis conjugate R per group [mm]: "
          + ", ".join(f"{r*1e3:+.2f}" for r in Rs))
    sf_exit = relay_surfaces()
    for (mx, my) in orders:
        L = Le + mx * LAM / PERIOD
        M = Me + my * LAM / PERIOD
        chief = chief_per_group(xe, ye, L, M)
        carriers = {
            'none': [None] * len(post),
            'auto': ['auto'] * len(post),
            'centre': [float(r) for r in Rs],
            'exact': [la.TiltedCarrier(float(Rs[j]) if np.isfinite(Rs[j]) else np.inf,
                                       c[2], c[3], c[0], c[1])
                      for j, c in enumerate(chief)],
        }
        orc = pc.oracle_rays(None, LAM, w, L, M, x0=xe, y0=ye, n_across=181,
                             extent=2.2, surfaces=sf_exit)
        az = np.arctan2(chief[-1][1], chief[-1][0]) if (mx or my or eix is not None) else 0.0
        fo = pc.focus_metrics(orc, az)
        fo_img = pc.focus_metrics(orc, az, z_land=TRAIL)
        print(f"\n=== order ({mx},{my}) L={L:+.5f} M={M:+.5f}  dead rays {orc['n_dead']}  "
              f"ORACLE best focus re MSoP: rms {(fo['z_rms']-TRAIL)*1e6:+.2f} um "
              f"tan {(fo['z_tan']-TRAIL)*1e6:+.2f} sag {(fo['z_sag']-TRAIL)*1e6:+.2f}; "
              f"landing at MSoP ({fo_img['cx']*1e6:+.2f},{fo_img['cy']*1e6:+.2f}) um, "
              f"rms spot at best {fo['rms']*1e6:.3f} um", flush=True)
        E0 = pc.gauss_beam(N, dx, w, L, M, LAM, x0=xe, y0=ye)
        P0 = float(np.sum(np.abs(E0) ** 2))
        for meth in methods:
            t0 = time.perf_counter()
            try:
                E1 = run_chain(E0, dx, meth, carriers)
            except Exception as e:  # noqa: BLE001
                print(f"  {meth:10s} FAILED {type(e).__name__}: {str(e)[:300]}",
                      flush=True)
                continue
            dt = time.perf_counter() - t0
            fc = pc.focus_compare(E1, dx, LAM, orc, az)
            fl = pc.focus_compare(E1, dx, LAM, orc, az, z_land=TRAIL)
            md = pc.residual_modes(E1, dx, LAM, orc)
            P1 = float(np.sum(np.abs(E1) ** 2))
            print(f"  {meth:10s} focus err rms {fc['dz_rms']*1e6:+8.2f} um "
                  f"tan {fc['dz_tan']*1e6:+8.2f} sag {fc['dz_sag']*1e6:+8.2f} | "
                  f"landing err @MSoP ({fl['dcx']*1e6:+7.2f},{fl['dcy']*1e6:+7.2f}) um | "
                  f"dir err rms {fc['dir_err_rms']*1e3:.3f} max {fc['dir_err_max']*1e3:.2f} mrad | "
                  f"W[waves@r0={md['r0']*1e3:.2f}mm] foc {md['defocus']:+.3f} "
                  f"ast {md['astig0']:+.3f}/{md['astig45']:+.3f} coma {md['coma_x']:+.3f}/{md['coma_y']:+.3f} "
                  f"sph {md['spher']:+.3f} rms_ptf {md['rms_ptf_waves']:.3f} | P/P0 {P1/P0:.5f} "
                  f"step {md['max_phase_step']:.2f} | {dt:.0f}s", flush=True)


if __name__ == '__main__':
    main()
