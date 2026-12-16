"""Time and peak memory of one resampling SITE call, on whichever library tree is
first on sys.path (run it once from the stage-2 base tree and once from the
package head, each in a fresh process).

usage: python perf_sites.py <case> <N> [interp]
(the tree to measure: $PERF_SITES_TREE if set, else the working directory)
$PERF_ON_RESAMPLE ('warn' / 'ignore'), if set, replaces the resampler's default
disposition for the call (a tree that has the shared resampler only), so a
case the guard refuses can still be timed.

cases:
  displaced      apply_real_lens(surface_model='displaced', displaced_mode='remap')
                 on a centred singlet (rotationally symmetric remap)
  displaced2d    the same singlet decentred (2-D transverse-walk remap)
  tfremap        apply_real_lens(surface_model='tangent_facet_remap')
  maslov4        apply_real_lens_maslov(output_subsample=4)
  maslov1        apply_real_lens_maslov at its defaults (output_subsample=1,
                 integration_method='auto')
  resample       mft.resample_field(dx_out = 0.83 dx_in)
  traced         apply_real_lens_traced(preserve_input_phase='remap',
                 remap_sampling='full') with a tilted carrier-referenced beam
  maslovread     the Maslov element's input read alone, at N^2 entrance
                 points inside the stop: the shared resampler
                 (_maslov_input_reader) where the tree has it, else the
                 former bilinear read (_sample_bilinear_xp)
``interp`` sets _lens_real.DISPLACED_REMAP_INTERP ('bilinear' / 'spline') for the
displaced cases.  Prints one JSON line: seconds, peak traced MB (tracemalloc,
which sees NumPy buffers), power out / in.
"""
import json
import os
import sys
import time
import tracemalloc
import warnings

import numpy as np

LAM = 1.31e-6
K0 = 2 * np.pi / LAM


def main():
    sys.path.insert(0, os.environ.get('PERF_SITES_TREE') or os.getcwd())
    case, n = sys.argv[1], int(sys.argv[2])
    interp = sys.argv[3] if len(sys.argv) > 3 else None
    import lumenairy as la
    import lumenairy.elements._lens_real as LR
    if interp:
        LR.DISPLACED_REMAP_INTERP = interp
    if os.environ.get('PERF_ON_RESAMPLE'):
        import lumenairy._math.field_resample as FRM
        FRM.ON_UNDERSAMPLED = os.environ['PERF_ON_RESAMPLE']
    span = 6.0e-3
    dx = span / n
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    w = 1.2e-3
    E = (np.exp(-(X ** 2 + Y ** 2) / w ** 2)
         * np.exp(1j * K0 * 0.01 * X)).astype(np.complex128)
    presc = la.make_singlet(R1=0.06, R2=-0.06, d=3e-3, glass='N-BK7',
                            aperture=4.5e-3)
    if case == 'displaced2d':
        presc['surfaces'][0]['decenter'] = (0.2e-3, 0.0)
        presc['surfaces'][1]['decenter'] = (0.2e-3, 0.0)
    warnings.simplefilter('ignore')
    tracemalloc.start()
    t0 = time.perf_counter()
    if case in ('displaced', 'displaced2d'):
        out = la.apply_real_lens(E, prescription=presc, wavelength=LAM, dx=dx,
                                 surface_model='displaced',
                                 displaced_mode='remap')
    elif case == 'tfremap':
        out = la.apply_real_lens(E, prescription=presc, wavelength=LAM, dx=dx,
                                 surface_model='tangent_facet_remap')
    elif case == 'maslov4':
        out = la.apply_real_lens_maslov(E, prescription=presc, wavelength=LAM,
                                        dx=dx, output_subsample=4,
                                        on_power_gain='ignore')
    elif case == 'maslov1':
        out = la.apply_real_lens_maslov(E, prescription=presc, wavelength=LAM,
                                        dx=dx, on_power_gain='ignore')
    elif case == 'resample':
        out, _ = la.resample_field(E, dx, 0.83 * dx, N_out=n)
    elif case == 'maslovread':
        import lumenairy.elements.lenses_maslov as LM
        rng = np.random.default_rng(1)
        sx = rng.uniform(-2.2e-3, 2.2e-3, n * n)
        sy = rng.uniform(-2.2e-3, 2.2e-3, n * n)
        tracemalloc.stop()
        tracemalloc.start()
        t0 = time.perf_counter()
        if hasattr(LM, '_maslov_input_reader'):
            out = LM._maslov_input_reader(E, dx, dx, LAM, None, 2.25e-3,
                                          None, np)(sx, sy)
        else:
            out = LM._sample_bilinear_xp(np, E, n, dx, dx, sx, sy)
        out = np.asarray(out).reshape(n, n)
    elif case == 'traced':
        out = la.apply_real_lens_traced(E, prescription=presc,
                                        wavelength=LAM, dx=dx,
                                        preserve_input_phase='remap',
                                        amplitude_model='ray_density',
                                        remap_sampling='full', ray_subsample=1,
                                        carrier=np.inf)
    else:
        raise SystemExit('unknown case ' + case)
    dt = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    out = np.asarray(out)
    p = float((np.abs(out) ** 2).sum() / (np.abs(E) ** 2).sum())
    if case == 'maslovread':
        ex = np.exp(-(sx ** 2 + sy ** 2) / w ** 2) * np.exp(1j * K0 * 0.01 * sx)
        ex = np.where(sx ** 2 + sy ** 2 <= 2.25e-3 ** 2, ex, 0.0)
        p = float((np.abs(out) ** 2).sum() / (np.abs(ex) ** 2).sum())
    print(json.dumps({'case': case, 'N': n, 'interp': interp,
                      'seconds': dt, 'peak_MB': peak / 1e6, 'power': p,
                      'lib': la.__file__}))


if __name__ == '__main__':
    main()
