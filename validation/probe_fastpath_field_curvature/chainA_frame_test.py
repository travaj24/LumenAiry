"""Chain A (source -> DOE plane, design larch) for ONE off-centre emitter, run
two ways:

  'consumer' : the envelope placed at the emitter's offset on the grid
               (exp(-((X - x0)^2 + (Y - y0)^2)/w^2)) together with
               r_in=TiltedCarrier(R1, 0, 0, x0, y0) -- what _d_larch_common.chain_a
               does;
  'contract' : the envelope centred on the grid (the chief-ray-tracking frame
               the propagate_traced_carrier_chain docstring defines for a
               TiltedCarrier: "the grid is centred on the chief ray at
               (x0, y0) ... u = x - x0"), same carrier.

Prints, at the DOE plane, the chain's own chief-ray position (stages[-1]),
the envelope's intensity centroid in the returned (tracking) frame, and the
absolute centroid = chief + frame centroid; plus the exact beam-axis ray.

usage: python chainA_frame_test.py [n] [dx0_um] [ix,iy;...]
"""
import os
import sys
import time
import warnings

# This tree's library and this tree's design runner (no fixed checkout path).
_WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _WT)
import lumenairy as la  # noqa: E402

assert os.path.abspath(la.__file__).startswith(_WT), la.__file__
os.environ.setdefault('D_LARCH_Z1_MM', '10')
DESIGN = os.environ.get('CHAINA_DESIGN', 'larch')
_REPRO = os.path.join(_WT, 'validation', 'repro_traced_carrier_' + DESIGN)
sys.path.append(_REPRO)
import importlib  # noqa: E402
import numpy as np  # noqa: E402
C = importlib.import_module('_d_%s_common' % DESIGN)

assert os.path.abspath(C.la.__file__).startswith(_WT), C.la.__file__
warnings.filterwarnings('ignore')
import inspect  # noqa: E402
_HAS_FRAME_GUARD = 'on_carrier_frame' in inspect.signature(
    la.propagate_traced_carrier_chain).parameters
MODES = tuple(os.environ.get('CHAINA_MODES', 'consumer,contract,scalar').split(','))


def centroid(E, dx):
    n = E.shape[-1]
    x = (np.arange(n) - n // 2) * dx
    I = np.abs(E) ** 2
    return float((I.sum(0) * x).sum() / I.sum()), float((I.sum(1) * x).sum() / I.sum())


def axis_ray(x0, y0):
    if not hasattr(C, 'full_system_surfaces'):
        return float('nan'), float('nan')
    from lumenairy.raytrace import trace
    from lumenairy.raytrace.trace import _make_bundle
    sf = C.full_system_surfaces()
    idoe = C.full_system_doe_index()
    t = trace(_make_bundle([x0], [y0], [0.0], [0.0], C.LAM), sf, C.LAM)
    r = t.rays_at(idoe)
    return float(r.x[0]), float(r.y[0])


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    dx0 = float(sys.argv[2]) * 1e-6 if len(sys.argv) > 2 else 4e-6
    ems = ([tuple(int(v) for v in s.split(',')) for s in sys.argv[3].split(';')]
           if len(sys.argv) > 3 else [(7, 7), (4, 4)])
    pre, _post, gap_to_doe, _per = C.geometry()
    zR = np.pi * C.W0 ** 2 / C.LAM
    w1 = C.W0 * np.sqrt(1 + (C.Z1 / zR) ** 2)
    R1 = C.Z1 * (1 + (zR / C.Z1) ** 2)
    off = (np.arange(C.NTX) - (C.NTX - 1) / 2.0) * C.TX_PITCH
    x = (np.arange(n) - n // 2) * dx0
    X, Y = x[None, :], x[:, None]
    print(f"chain A frame test: Z1 {C.Z1*1e3} mm, w(Z1) {w1*1e6:.1f} um, R1 {R1*1e3:.4f} mm, "
          f"grid {n} x {dx0*1e6} um, lumenairy {la.__file__}", flush=True)
    for (ix, iy) in ems:
        x0, y0 = float(off[ix]), float(off[iy])
        xa, ya = axis_ray(x0, y0)
        for mode in MODES:
            t0 = time.time()
            if mode in ('consumer', 'scalar', 'scalar_tilt'):
                e0 = np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / w1 ** 2).astype(complex)
            else:
                e0 = np.exp(-(X ** 2 + Y ** 2) / w1 ** 2).astype(complex)
            if mode == 'scalar_tilt':
                # the emitter's OWN sphere about (x0, y0) divided by the
                # on-axis carrier sphere: the residual an off-axis emitter
                # carries on an on-axis carrier (exact spheres)
                k = 2 * np.pi / C.LAM
                s_own = np.sqrt((X - x0) ** 2 + (Y - y0) ** 2 + R1 ** 2) - R1
                s_axis = np.sqrt(X ** 2 + Y ** 2 + R1 ** 2) - R1
                e0 = e0 * np.exp(1j * k * (s_own - s_axis))
            # 'scalar' / 'scalar_tilt': ONE on-axis carrier (a plain radius),
            # envelope at the emitter's offset on the axis-centred grid -- the
            # common-grid launch of an array on one carrier (bare Gaussian /
            # with the emitter's residual phase)
            car = (R1 if mode in ('scalar', 'scalar_tilt')
                   else la.TiltedCarrier(R1, 0.0, 0.0, x0, y0))
            res = la.propagate_traced_carrier_chain(
                e0, pre, C.LAM, dx0, r_in=car, ray_subsample=1, n_workers=1,
                final_distance=gap_to_doe, final_leg='exact',
                **({'on_carrier_frame': 'ignore'} if _HAS_FRAME_GUARD else {}))
            st = res.stages[-1]
            xc, yc = float(st.get('x_c', st.get('x_c_out', 0.0))), float(st.get('y_c', st.get('y_c_out', 0.0)))
            cx, cy = centroid(np.asarray(res.field), res.dx)
            P = float(np.sum(np.abs(res.field) ** 2)) * res.dx ** 2
            P0 = float(np.sum(np.abs(e0) ** 2)) * dx0 ** 2
            print(f"  em({ix},{iy}) offset ({x0*1e6:+.1f},{y0*1e6:+.1f}) um, {mode:8s}: launch centroid "
                  f"(frame) {tuple(round(v*1e6, 2) for v in centroid(e0, dx0))} um | DOE: chain chief "
                  f"({xc*1e6:+.2f},{yc*1e6:+.2f}) um, frame centroid ({cx*1e6:+.2f},{cy*1e6:+.2f}) um, "
                  f"ABSOLUTE ({(xc+cx)*1e6:+.2f},{(yc+cy)*1e6:+.2f}) um; exact axis ray ({xa*1e6:+.2f},"
                  f"{ya*1e6:+.2f}) um; dx_doe {res.dx*1e6:.3f} um, P/P0 {P/P0:.5f}; stage keys "
                  f"{sorted(k for k in st if k in ('x_c', 'x_c_out', 'target'))} | {time.time()-t0:.0f} s",
                  flush=True)


if __name__ == '__main__':
    main()
