"""Pool worker-death scenarios for tests/unit/test_pool_start_guard.py.

Run as a SCRIPT, one scenario per process, under a hard wall-clock limit set
by the test (the test kills this process and its whole tree on expiry, so a
regression to an unbounded wait FAILS instead of hanging the gate):

    python pool_start_scenarios.py <path> <death> [workers]

path   traced     apply_real_lens_traced -> the persistent Newton pool
       multi      propagate_traced_carrier_chain_multi(congruence_workers=)
       pipeline   validation/pipeline driver run(chain_workers=), synthetic
                  plug-ins of tests/unit/test_pipeline.py
       plain      a bare ProcessPoolExecutor on the guarded context (the
                  mechanism alone; 256 KB initargs)
death  start      every worker spawned during the call dies at interpreter
                  start, before reading its spawn payload
       once       only the FIRST worker to start dies (one of three)
       second     only the SECOND worker to start dies (one of three)
       task       the worker's task function exits the process (code 7)
       raise      (traced only) the worker's task function raises its own
                  RuntimeError (the worker process stays healthy)
       hang       (plain only) every worker stays alive without reading its
                  payload; the start limit is 3 s
       slow       (plain only) a task runs 4 s under a 1 s start limit
       none       healthy

Worker death is injected through tests/support/pool_start_site/
sitecustomize.py (on PYTHONPATH; armed by an environment variable set here
after this process started) or, for 'task', by replacing the pool's task
function with :func:`killer` -- the pools are driven through the SAME entry
points production uses.  Every event is one JSON line on stdout.

This module is re-imported by every spawned worker (as ``__mp_main__``), so
its top level imports nothing heavy.
"""
import json
import os
import sys
import time

T0 = time.monotonic()
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def emit(event, **kw):
    kw['event'] = event
    kw['t'] = round(time.monotonic() - T0, 3)
    print(json.dumps(kw, default=str), flush=True)


def killer(*_a, **_k):
    os._exit(7)


def plain_init(_blob):
    pass


def plain_task(x):
    if x == 'sleep':
        time.sleep(4.0)
        return 'slept'
    return 2 * x


def raiser(*_a, **_k):
    raise RuntimeError('engineered: the task raised its own exception')


_LOCK = None
_NTH = None


def _arm(death):
    global _LOCK, _NTH
    if death == 'second':
        import tempfile
        _NTH = os.path.join(tempfile.gettempdir(),
                            f'lumenairy_pool_nth_{os.getpid()}')
        os.environ['LUMENAIRY_TEST_POOL_DIE_NTH'] = f'2|{_NTH}'
    elif death == 'start':
        os.environ['LUMENAIRY_TEST_POOL_DIE_AT_START'] = '1'
    elif death == 'hang':
        os.environ['LUMENAIRY_TEST_POOL_HANG_AT_START'] = '1'
    elif death == 'once':
        import tempfile
        _LOCK = os.path.join(tempfile.gettempdir(),
                             f'lumenairy_pool_once_{os.getpid()}.lock')
        if os.path.exists(_LOCK):
            os.remove(_LOCK)
        os.environ['LUMENAIRY_TEST_POOL_DIE_ONCE'] = _LOCK


def _disarm():
    for v in ('LUMENAIRY_TEST_POOL_DIE_AT_START',
              'LUMENAIRY_TEST_POOL_HANG_AT_START',
              'LUMENAIRY_TEST_POOL_DIE_ONCE', 'LUMENAIRY_TEST_POOL_DIE_NTH'):
        os.environ.pop(v, None)
    if _NTH is not None:
        import glob
        locks = glob.glob(_NTH + '.*')
        emit('die_nth_started', workers_numbered=len(locks))
        for f in locks:
            os.remove(f)
    if _LOCK is not None:
        emit('die_once_fired', fired=os.path.exists(_LOCK))
        if os.path.exists(_LOCK):
            os.remove(_LOCK)


def _pool_guards(fp, name):
    from lumenairy import _fingerprint as F
    return [g for g in F.all_guards(fp) if g.get('guard') == name]


# ---------------------------------------------------------------- traced ----
def _traced_call(la, n_workers):
    import warnings

    import numpy as np
    N, w0 = 512, 1.0e-3
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=3.0e-3)
    dx = 3.2e-3 / N
    x = (np.arange(N) - N / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / w0 ** 2).astype(complex)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.asarray(la.apply_real_lens_traced(
            E, prescription=presc, wavelength=1.31e-6, dx=dx,
            ray_subsample=1, n_workers=n_workers, inverse_map=False,
            parallel_amp=False, newton_fit='polynomial',
            on_poly_fit_residual='ignore', on_undersample='silent'))


def run_traced(death, workers):
    import numpy as np

    import lumenairy as la
    from lumenairy import _fingerprint as F
    from lumenairy.elements import _lens_traced as LT
    # The pool engages at every size and at the requested width (the
    # resource clamp reads live free memory; bypassed so a loaded box still
    # exercises the pool -- it cannot move a number).
    LT._POOL_MIN_PIXELS = 0
    LT._POOL_MIN_PIXELS_WARM = 0
    real_resolve = LT._newton_resolve_workers
    LT._newton_resolve_workers = (
        lambda *a, **k: max(real_resolve(*a, **k), int(a[0])))
    ref = _traced_call(la, 1)
    emit('serial_reference', ok=True)
    real_chunk = LT._newton_invert_chunk
    _arm(death)
    if death == 'task':
        LT._newton_invert_chunk = killer
    elif death == 'raise':
        LT._newton_invert_chunk = raiser
    t = time.monotonic()
    try:
        got = _traced_call(la, workers)
        fp = F.last_numerics_fingerprint()
        emit('call_returned', seconds=round(time.monotonic() - t, 3),
             bit_identical=bool(np.array_equal(got, ref)),
             guards=_pool_guards(fp, 'pool:newton_workers'))
    except Exception as e:                                  # noqa: BLE001
        emit('call_raised', seconds=round(time.monotonic() - t, 3),
             exc=f'{type(e).__name__}: {str(e)[:400]}')
    finally:
        _disarm()
        LT._newton_invert_chunk = real_chunk
    t = time.monotonic()
    got2 = _traced_call(la, workers)
    fp2 = F.last_numerics_fingerprint()
    emit('next_call_returned', seconds=round(time.monotonic() - t, 3),
         bit_identical=bool(np.array_equal(got2, ref)),
         pool_alive=LT._PERSISTENT_POOL is not None,
         guards=_pool_guards(fp2, 'pool:newton_workers'))
    LT.close_worker_pool()


# ----------------------------------------------------------------- multi ----
def _multi_call(la, cw, k, n=128):
    import re
    import warnings

    import numpy as np

    from lumenairy._math.field_resample import policy_scope
    dx = 12e-6 * 128 / n
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=1.2e-3)
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    congr = [{'field': np.exp(-((X - 0.4e-3 * i) ** 2 + Y ** 2)
                              / (0.2e-3) ** 2).astype(complex),
              'carrier': float('inf'), 'name': f'c{i}'} for i in range(k)]
    # the subject is the pool; the third beam's read outside its grid only warns (worker replays included)
    with warnings.catch_warnings(record=True) as caught, policy_scope('warn'):
        warnings.simplefilter('always')
        res = la.propagate_traced_carrier_chain_multi(
            congr, [presc], 1.31e-6, dx,
            output_grid=dict(dx_out=1e-6, N_out=64, n_fine_cap=512),
            final_distance=36e-3, ray_subsample=2, n_workers=1,
            final_leg='exact', on_multi_congruence='ignore',
            on_input_sampling='ignore', congruence_workers=cw,
            congruence_worker_min_free_gb=0.0)
    pool_warn = [str(w.message)[:400] for w in caught
                 if 'congruence_workers=' in str(w.message)]
    resample = sum(1 for w in caught if issubclass(w.category, RuntimeWarning) and re.search(
        r'apply_real_lens_traced: the complex residual is under-resolved'
        r'(?s:.*)OUTSIDE THE SAMPLED FIELD', str(w.message)))
    return res, pool_warn, resample


def run_multi(death, workers):
    import numpy as np

    import lumenairy as la
    from lumenairy.propagators import carrier as C
    k = max(2, workers)
    ref_res, _, ref_resample = _multi_call(la, None, k)
    ref = np.asarray(ref_res.field)
    emit('serial_reference', ok=True, congruences=k, resample_outside=ref_resample)
    real_run = C._multi_worker_run
    _arm(death)
    if death == 'task':
        C._multi_worker_run = killer
    t = time.monotonic()
    try:
        res, pool_warn, _ = _multi_call(la, workers, k)
        emit('call_returned', seconds=round(time.monotonic() - t, 3),
             bit_identical=bool(np.array_equal(np.asarray(res.field), ref)),
             pool_warnings=pool_warn,
             guards=_pool_guards(la.numerics_fingerprint(res),
                                 'pool:congruence_workers'))
    except Exception as e:                                  # noqa: BLE001
        emit('call_raised', seconds=round(time.monotonic() - t, 3),
             exc=f'{type(e).__name__}: {str(e)[:600]}',
             guards=_pool_guards(getattr(e, 'numerics_fingerprint', None),
                                 'pool:congruence_workers'))
    finally:
        _disarm()
        C._multi_worker_run = real_run
    t = time.monotonic()
    res2, pool_warn2, _ = _multi_call(la, workers, k)
    rec2 = la.numerics_fingerprint(res2)
    emit('next_call_returned', seconds=round(time.monotonic() - t, 3),
         bit_identical=bool(np.array_equal(np.asarray(res2.field), ref)),
         pool_warnings=pool_warn2,
         worker_children=len([c for c in rec2['children'] if 'worker' in c]),
         guards=_pool_guards(rec2, 'pool:congruence_workers'))


# -------------------------------------------------------------- pipeline ----
def run_pipeline(death, workers):
    import shutil
    import tempfile
    from pathlib import Path

    import numpy as np
    sys.path.insert(0, os.path.join(REPO, 'tests', 'unit'))
    sys.path.insert(0, os.path.join(REPO, 'validation'))
    import test_pipeline as T
    P, PD = T.P, T.PD
    beams = [T._beam_cfg('a', (0.0, 0.0), (0.0, 0.0)),
             T._beam_cfg('b', (3e-5, 0.0)),
             T._beam_cfg('c', (-2e-5, 1.5e-5), weight=(0.6, -0.3))]
    base = tempfile.mkdtemp(prefix='lumenairy_pool_pipe_')

    def spec(tag):
        return P.PipelineSpec.from_dict(T._spec_dict(Path(base) / tag, beams))

    def frames(st):
        tag = st.cache['agg_tag']
        z = np.load(os.path.join(st.workdir, 'readout', f'{tag}__full',
                                 'frames.npz'))
        return {kk: z[kk] for kk in z.files}

    def same(f, g):
        return set(f) == set(g) and all(np.array_equal(f[kk], g[kk])
                                        for kk in g)

    def manifest(tag):
        with open(os.path.join(base, tag, '_manifest.json'),
                  encoding='cp1252') as fh:
            return json.load(fh)

    def quiet(*_a, **_k):
        return None
    try:
        f_ref = frames(PD.run(spec('serial'), log=quiet))
        emit('serial_reference', ok=True)
        real_worker = PD._chain_worker
        _arm(death)
        if death == 'task':
            PD._chain_worker = killer
        t = time.monotonic()
        try:
            st = PD.run(spec('conc'), log=quiet, chain_workers=workers)
            emit('call_returned', seconds=round(time.monotonic() - t, 3),
                 bit_identical=same(frames(st), f_ref))
        except Exception as e:                              # noqa: BLE001
            emit('call_raised', seconds=round(time.monotonic() - t, 3),
                 exc=f'{type(e).__name__}: {str(e)[:600]}',
                 is_pipeline_error=isinstance(e, PD.PipelineError),
                 is_chain_worker_error=isinstance(
                     e, getattr(PD, 'ChainWorkerError', ())),
                 record=getattr(e, 'record', None),
                 manifest_record=manifest('conc').get(
                     'chain_worker_failure'))
        finally:
            _disarm()
            PD._chain_worker = real_worker
        # RESUME the failed workdir SERIALLY (chain_workers=1): the stale
        # failure record must not survive a run that completed the chains.
        t = time.monotonic()
        st_r = PD.run(spec('conc'), log=quiet, chain_workers=1)
        emit('resume_serial_returned', seconds=round(time.monotonic() - t, 3),
             bit_identical=same(frames(st_r), f_ref),
             manifest_record=manifest('conc').get('chain_worker_failure'))
        t = time.monotonic()
        st2 = PD.run(spec('next'), log=quiet, chain_workers=workers)
        emit('next_call_returned', seconds=round(time.monotonic() - t, 3),
             bit_identical=same(frames(st2), f_ref),
             chains_ran=st2.report['chains']['ran'],
             manifest_record=manifest('next').get('chain_worker_failure'))
    finally:
        shutil.rmtree(base, ignore_errors=True)


# ----------------------------------------------------------------- plain ----
def run_plain(death, workers):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from lumenairy import _pool_start as PS
    limit = {'hang': 3.0, 'slow': 1.0}.get(death)
    ctx = PS.guarded_context(mp.get_context('spawn'), start_timeout_s=limit)
    tasks = ['sleep', 1] if death == 'slow' else list(range(1, workers + 1))
    _arm(death)
    t = time.monotonic()
    try:
        with ProcessPoolExecutor(workers, mp_context=ctx,
                                 initializer=plain_init,
                                 initargs=(b'x' * 262144,)) as ex:
            if death == 'task':
                fs = [ex.submit(killer)] + [ex.submit(plain_task, a)
                                            for a in tasks[1:]]
            else:
                fs = [ex.submit(plain_task, a) for a in tasks]
            out = [f.result() for f in fs]
        emit('call_returned', seconds=round(time.monotonic() - t, 3),
             result=out, start_failures=ctx.start_failures())
    except Exception as e:                                  # noqa: BLE001
        emit('call_raised', seconds=round(time.monotonic() - t, 3),
             exc=f'{type(e).__name__}: {str(e)[:300]}',
             record=PS.failure_record(ctx, e, pool='plain', path='raised',
                                      workers=workers))
    finally:
        _disarm()


def main():
    path, death = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    import lumenairy
    emit('import', lumenairy=lumenairy.__file__, pid=os.getpid(),
         path=path, death=death, workers=workers)
    {'traced': run_traced, 'multi': run_multi, 'pipeline': run_pipeline,
     'plain': run_plain}[path](death, workers)
    emit('done')


if __name__ == '__main__':
    main()
