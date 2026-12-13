# validation/perf_traced/agg_breakdown.py -- wall-time breakdown of ONE beam's
# aggregate step (load + re_reference + accumulate + checkpoint) on a finished
# benchmark work directory, by wrapping the library calls with timers.
# USAGE: python agg_breakdown.py --tree T --workdir W --beam m2_m4
#        --ncommon 12288 --dxcommon 0.75e-6 [--row-threads N]
# cp1252-safe ASCII only.
import argparse
import os
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tree', required=True)
    ap.add_argument('--workdir', required=True)
    ap.add_argument('--beam', default='m2_m4')
    ap.add_argument('--ncommon', type=int, default=12288)
    ap.add_argument('--dxcommon', type=float, default=0.75e-6)
    ap.add_argument('--row-threads', type=int, default=None)
    a = ap.parse_args()
    sys.path.insert(0, a.tree)
    import numpy as np

    import lumenairy.propagators.carrier as CAR
    import lumenairy.propagators.carrier_field as CF
    if a.row_threads is not None:
        CAR.ROW_THREADS = a.row_threads
    T = {}

    def wrap(mod, name, label):
        f = getattr(mod, name)

        def w(*x, **k):
            t0 = time.perf_counter()
            try:
                return f(*x, **k)
            finally:
                T[label] = T.get(label, 0.0) + time.perf_counter() - t0
        setattr(mod, name, w)
    wrap(CF, 'angular_spectrum_propagate_mft', 'resample (ASM-MFT z=0)')
    wrap(CF.CarrierSpec, 'phasor_on', 'carrier phasors (2)')
    wrap(CF.CarrierField, 'band_slope', 'band_slope (fft2)')
    wrap(CF.CarrierField, 'support_radius', 'support_radius')
    t0 = time.perf_counter()
    f = CF.load_carrier_field_zarr(os.path.join(a.workdir, 'chains',
                                                f'{a.beam}.zarr'))
    T['load chain zarr'] = time.perf_counter() - t0
    car = CF.CarrierSpec(R=float(f.carrier.R), centre=(0.0, 0.0),
                         tilt=(0.0, 0.0), piston=0.0)
    grid = CF.FieldGrid((a.ncommon, a.ncommon), a.dxcommon, origin=(0.0, 0.0))
    t0 = time.perf_counter()
    res = CF.aggregate([f], car, grid, weights=[0.3 + 0.1j],
                       on_nyquist='error', on_window='warn')
    T['aggregate() total'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    import tempfile
    d = tempfile.mkdtemp(dir=os.path.dirname(a.workdir.rstrip('/\\')))
    CF.save_carrier_field_zarr(os.path.join(d, 's.zarr'), res.field,
                               overwrite=True)
    T['save summed zarr'] = time.perf_counter() - t0
    for k, v in T.items():
        print(f"  {k:28s} {v:8.2f} s")
    import shutil
    shutil.rmtree(d, ignore_errors=True)
    print('AGG_BREAKDOWN_DONE', np.__version__)


if __name__ == '__main__':
    main()
