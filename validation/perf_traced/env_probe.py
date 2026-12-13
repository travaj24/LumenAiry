# validation/perf_traced/env_probe.py -- the numerical-environment fingerprint
# a mesh worker must share with the coordinator.
#
# Prints ONE JSON line.  Run with the interpreter the worker will use and the
# tree it will import:   python env_probe.py --tree <Lumenairy tree>
#
# What it reports and why each item is there:
#   lib_sha / pipeline_sha  the artifact keys hash these; a mismatch means the
#                           worker's checkpoints would be refused (or worse,
#                           computed under different code).
#   python/numpy/scipy/numba versions, numba_available
#                           the traced chain takes a NumPy fallback when numba
#                           is missing (moves the field at ~5e-12) and the
#                           launch-field cache key includes numba_available.
#   pyfftw_loadable         lumenairy routes FFTs through pyFFTW when the
#                           package is FOUND; a found-but-blocked DLL raises at
#                           the first FFT (seen on box B 2026-12-04).
#   zarr_ok, refractiveindex_ok
#                           checkpoint format; CDGM glass route.
#   blas, cpu               not required to match, but they decide whether two
#                           boxes produce the same BITS (kernel dispatch).
#   free_gb                 what the box can hold right now.
# cp1252-safe ASCII only.
import argparse
import json
import os
import platform
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tree', required=True)
    a = ap.parse_args()
    tree = os.path.abspath(a.tree)
    sys.path.insert(0, os.path.join(tree, 'validation'))
    sys.path.insert(0, tree)
    out = {'host': platform.node(), 'python': platform.python_version(),
           'executable': sys.executable, 'tree': tree}
    try:
        import lumenairy
        out['lumenairy_file'] = os.path.abspath(lumenairy.__file__)
        out['lumenairy_version'] = lumenairy.__version__
        from pipeline import artifacts as A
        out['lib_sha'] = A.lumenairy_source_sha()
        out['pipeline_sha'] = A.pipeline_source_sha()
        from lumenairy.elements import _lens_traced
        out['numba_available'] = bool(_lens_traced._NUMBA_AVAILABLE)
    except Exception as exc:                                  # pragma: no cover
        out['import_error'] = f"{type(exc).__name__}: {exc}"
    import numpy
    out['numpy'] = numpy.__version__
    for mod in ('scipy', 'numba', 'numexpr', 'zarr', 'pyfftw'):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, '__version__', 'ok')
        except Exception as exc:
            out[mod] = None
            out[mod + '_error'] = f"{type(exc).__name__}: {str(exc)[:120]}"
    out['pyfftw_loadable'] = out.get('pyfftw') is not None
    try:
        import refractiveindex  # noqa: F401
        out['refractiveindex_ok'] = True
    except Exception:
        out['refractiveindex_ok'] = False
    try:
        from threadpoolctl import threadpool_info
        numpy.ones((64, 64)) @ numpy.ones((64, 64))
        out['blas'] = sorted({f"{d.get('internal_api')}:{d.get('architecture')}"
                              for d in threadpool_info()
                              if d.get('user_api') == 'blas'})
    except Exception:
        out['blas'] = None
    out['cpu'] = platform.processor()
    try:
        import psutil
        out['free_gb'] = psutil.virtual_memory().available / 1e9
        out['total_gb'] = psutil.virtual_memory().total / 1e9
        out['ncpu'] = psutil.cpu_count()
    except Exception:
        pass
    print('ENVPROBE ' + json.dumps(out, sort_keys=True))


if __name__ == '__main__':
    main()
