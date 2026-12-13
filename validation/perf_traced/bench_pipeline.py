# validation/perf_traced/bench_pipeline.py -- a small but representative run of
# the traced staged pipeline, for profiling and for equivalence gates.
#
# WHAT IT RUNS.  Design birch's scaffolding (the closest complete relative of
# design larch): the multi-emitter launch chain to the DOE plane (chain A, one
# congruence per emitter), the DOE order decomposition, one traced chain per
# selected order to the fine-retrace exit, the aggregate onto one common
# carrier, the leg plan and the per-frame readout.  Every stage and every code
# branch of the production run is exercised (tilted orders including the
# corner order, the on-axis order, the multi-emitter launch, leg 'full' or
# 'crop'); only the grid sizes, the emitter count and the order count shrink.
#
# WHICH CODE IT RUNS.  ``--tree`` names a Lumenairy checkout (default: the one
# that contains this file).  lumenairy, the pipeline package and the design
# scaffolding are ALL imported from that tree and the imported paths are
# asserted, so a baseline tree and a modified tree can be run side by side
# (the PYTHONPATH-defeat trap of the 5.4x campaign).  The .zmx and the design
# study runner are read from D_WILLOW_ROOT (default: the mirrored
# <workspace> folder), which is data, not code under test.
#
# OUTPUT.  A normal pipeline work directory plus ``bench_timing.json``: per
# stage wall, process CPU time (-> mean parallelism), peak working set, and,
# with --profile, one cProfile dump per stage (``prof_<stage>.pstats``).
#
# USAGE (examples)
#   python bench_pipeline.py --workdir D:/perf_runs/b0 --ntx 2 \
#       --orders "-2,-4;0,0;1,3" --nfc 8192 --wf 3.5 --ncommon 12288 \
#       --dxcommon 0.75e-6 --leg full --profile
#
# cp1252-safe ASCII only.
from __future__ import annotations

import argparse
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))


def _parse():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tree', default=os.path.abspath(os.path.join(_HERE, '..', '..')))
    ap.add_argument('--workdir', required=True)
    ap.add_argument('--ntx', type=int, default=2)
    ap.add_argument('--orders', default='-2,-4;0,0;1,3')
    ap.add_argument('--nfc', type=int, default=8192)
    ap.add_argument('--wf', type=float, default=3.5)
    ap.add_argument('--rs', type=int, default=1)
    ap.add_argument('--rs-a', type=int, default=1,
                    help='launch-chain (chain A) ray_subsample; held at 1 so '
                         'a --rs scan changes ONE variable')
    ap.add_argument('--na', type=int, default=1024, help='chain-A grid')
    ap.add_argument('--ncommon', type=int, default=12288)
    ap.add_argument('--dxcommon', type=float, default=0.75e-6)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--leg', default='full', choices=('full', 'crop'))
    ap.add_argument('--dz_um', type=float, default=0.0,
                    help='leg-only MSoP shift (um), as run_8x8_birch')
    ap.add_argument('--no-ref-tile', action='store_true')
    ap.add_argument('--profile', action='store_true')
    ap.add_argument('--stages', default=None,
                    help="comma list for driver.run(only=...)")
    ap.add_argument('--through', default=None)
    ap.add_argument('--from-stage', default=None,
                    help='recompute this stage and everything after it')
    ap.add_argument('--chain-workers', type=int, default=None,
                    help='perf branch: concurrent chain processes')
    ap.add_argument('--chain-subset', default=None,
                    help='perf branch: comma list of beam keys (mesh worker)')
    ap.add_argument('--no-share-readout', action='store_true',
                    help='perf branch: per-frame readout loop')
    ap.add_argument('--fft-no-pyfftw', action='store_true')
    ap.add_argument('--c6-off', action='store_true',
                    help='set _lens_traced.REMAP_STATIONARY_PHASE_LAUNCH = '
                         'False in this process (niche C6 off); the launch '
                         'field is then recomputed, never read from a cache '
                         'built with C6 on')
    ap.add_argument('--emitter', default=None,
                    help='ix,iy: launch ONE emitter of the NTX x NTX array '
                         '(perf_emitter.py), for the linear reference')
    ap.add_argument('--row-threads', type=int, default=None,
                    help='perf branch: carrier.ROW_THREADS (1 = whole-grid)')
    ap.add_argument('--spec-extra', default=None,
                    help='JSON dict merged into the spec (advanced)')
    return ap.parse_args()


def main():
    a = _parse()
    tree = os.path.abspath(a.tree)
    os.environ['D_BIRCH_NTX'] = str(a.ntx)
    os.environ.setdefault('D_WILLOW_ROOT',
                          r"<workspace>")
    # --- code under test: ALL from `tree`, asserted -------------------------
    sys.path.insert(0, tree)
    import lumenairy as la
    lp = os.path.dirname(os.path.abspath(la.__file__))
    assert os.path.normcase(lp) == os.path.normcase(os.path.join(tree, 'lumenairy')), lp
    sys.path.insert(0, os.path.join(tree, 'validation'))
    import pipeline
    pp = os.path.dirname(os.path.abspath(pipeline.__file__))
    assert os.path.normcase(pp) == os.path.normcase(
        os.path.join(tree, 'validation', 'pipeline')), pp
    rdir = os.path.join(tree, 'validation', 'repro_traced_carrier_birch')
    sys.path.insert(0, rdir)
    if a.fft_no_pyfftw:
        from lumenairy.propagators import fft_infra
        fft_infra.USE_PYFFTW = False
    if a.row_threads is not None:
        import lumenairy.propagators.carrier as _CARm
        if hasattr(_CARm, 'ROW_THREADS'):
            _CARm.ROW_THREADS = int(a.row_threads)
    from lumenairy.elements import _lens_traced as _LT
    if a.c6_off:
        _LT.REMAP_STATIONARY_PHASE_LAUNCH = False
    import _d_birch_common as C
    if a.c6_off:
        import functools
        C.chain_a = functools.partial(C.chain_a, cache=False)
    assert os.path.normcase(os.path.dirname(os.path.abspath(C.__file__))) == \
        os.path.normcase(rdir)
    import run_8x8_birch as R
    assert os.path.normcase(os.path.dirname(os.path.abspath(R.__file__))) == \
        os.path.normcase(rdir)
    # the scaffolding inserted the MAIN tree into sys.path; the modules above
    # are already bound, re-assert that nothing was rebound.
    import lumenairy as la2
    assert la2 is la
    from pipeline import PipelineSpec, artifacts as A, driver

    if a.orders != 'all':
        os.environ['D_BIRCH_ORDERS'] = a.orders
    os.environ['D_BIRCH_NFC'] = str(a.nfc)
    os.environ['D_BIRCH_NCOMMON'] = str(a.ncommon)
    os.environ['D_BIRCH_DXCOMMON'] = repr(a.dxcommon)
    os.environ['D_BIRCH_BATCH'] = str(a.batch)
    os.environ['D_BIRCH_WORKDIR'] = a.workdir
    os.environ['D_BIRCH_MSOP_DZ_UM'] = repr(a.dz_um)
    spec = R.build_spec()
    d = spec.to_dict()
    d['name'] = 'perf_bench_d_birch'
    d['decompose']['params']['chain_a']['n'] = a.na
    d['decompose']['params']['chain_a']['ray_subsample'] = a.rs_a
    if a.emitter:
        import perf_emitter  # noqa: F401  (registers design_birch_doe_1em)
        d['decompose']['kind'] = 'design_birch_doe_1em'
        d['decompose']['params']['chain_a']['emitter'] = [
            int(v) for v in a.emitter.split(',')]
    d['chain']['ray_subsample'] = a.rs
    d['chain']['window_factor'] = a.wf
    d['leg']['window_factor'] = a.wf
    d['leg']['mode'] = a.leg
    d['chain']['capture_reference_tile'] = not a.no_ref_tile
    if a.spec_extra:
        ex = json.loads(a.spec_extra)
        for sec, kv in ex.items():
            if isinstance(kv, dict):
                d.setdefault(sec, {}).update(kv)
            else:
                d[sec] = kv
    spec = PipelineSpec.from_dict(d)

    # --- per-stage instrumentation (wraps the driver's stage table) --------
    import psutil
    proc = psutil.Process()
    timing = {}
    os.makedirs(a.workdir, exist_ok=True)

    def _wrap(name, fn):
        def w(state, force=False):
            import cProfile
            ct0 = proc.cpu_times()
            t0 = time.perf_counter()
            pr = cProfile.Profile() if a.profile else None
            if pr:
                pr.enable()
            try:
                return fn(state, force=force)
            finally:
                if pr:
                    pr.disable()
                    pr.dump_stats(os.path.join(a.workdir, f'prof_{name}.pstats'))
                wall = time.perf_counter() - t0
                ct1 = proc.cpu_times()
                cpu = (ct1.user - ct0.user) + (ct1.system - ct0.system)
                timing[name] = {'wall': wall, 'cpu': cpu,
                                'mean_threads': cpu / wall if wall > 0 else 0.0,
                                'peak_wset_gb': A.peak_rss_gb()[0]}
                print(f"[bench] stage {name}: wall {wall:.1f}s cpu {cpu:.1f}s "
                      f"(mean {cpu / max(wall, 1e-9):.2f} threads)", flush=True)
        return w

    for k, fn in list(driver._STAGE_FNS.items()):
        driver._STAGE_FNS[k] = _wrap(k, fn)

    print(f"[bench] tree {tree}", flush=True)
    print(f"[bench] REMAP_STATIONARY_PHASE_LAUNCH (niche C6) = "
          f"{_LT.REMAP_STATIONARY_PHASE_LAUNCH}", flush=True)
    print(f"[bench] lumenairy {la.__version__} @ {lp}", flush=True)
    print(f"[bench] lib sha {A.lumenairy_source_sha()[:16]} pipeline sha "
          f"{A.pipeline_source_sha()[:16]}", flush=True)
    t0 = time.perf_counter()
    only = a.stages.split(',') if a.stages else None
    kw = {}
    if a.chain_workers is not None:
        kw['chain_workers'] = a.chain_workers
    if a.chain_subset:
        kw['chain_subset'] = a.chain_subset.split(',')
    if a.no_share_readout and hasattr(driver, 'READOUT_SHARE_PREFIX'):
        driver.READOUT_SHARE_PREFIX = False
    st = driver.run(spec, only=only, through=a.through,
                    from_stage=a.from_stage, **kw)
    total = time.perf_counter() - t0
    try:
        from threadpoolctl import threadpool_info
        tpi = [{k: v for k, v in d_.items() if k in
                ('internal_api', 'num_threads', 'version', 'architecture')}
               for d_ in threadpool_info()]
    except Exception:
        tpi = None
    try:
        import numba
        nb = {'version': numba.__version__,
              'num_threads': numba.config.NUMBA_NUM_THREADS}
    except Exception:
        nb = None
    from lumenairy.propagators import fft_infra as FI
    out = {'args': vars(a), 'total_wall': total, 'stages': timing,
           'peak_wset_gb': A.peak_rss_gb()[0],
           'peak_commit_gb': A.peak_rss_gb()[1],
           'remap_stationary_phase_launch': bool(
               _LT.REMAP_STATIONARY_PHASE_LAUNCH),
           'cpu_count': os.cpu_count(), 'threadpools': tpi, 'numba': nb,
           'fft': {'use_pyfftw': FI.USE_PYFFTW,
                   'pyfftw_available': FI.PYFFTW_AVAILABLE,
                   'fftw_threads': FI.FFTW_THREADS,
                   'scipy_workers': FI.SCIPY_FFT_WORKERS},
           'lib_sha': A.lumenairy_source_sha(),
           'pipeline_sha': A.pipeline_source_sha(),
           'chain_meta': {k: {kk: v.get(kk) for kk in (
               'stage_wall', 't_retrace', 't_readout', 'wall', 'peak_wset_gb',
               'resumed', 'n_ap', 'dx_ap')}
               for k, v in (st.cache.get('chain_meta') or {}).items()}}
    with open(os.path.join(a.workdir, 'bench_timing.json'), 'w') as fh:
        json.dump(out, fh, indent=1, default=str)
    print(f"[bench] TOTAL {total:.1f}s  peak wset {out['peak_wset_gb']:.2f} GB",
          flush=True)
    print('BENCH_EXIT=0', flush=True)


if __name__ == '__main__':
    main()
