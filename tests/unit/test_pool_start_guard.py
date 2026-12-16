"""Bounded worker START for the library's spawn pools (s1-pool-start).

THE DEFECT: on Windows a spawn write (prep data + process object) larger than
the ~4 KB anonymous-pipe buffer, to a child that died before reading it,
blocked the parent forever inside ``ProcessPoolExecutor.submit``.  The
multi-congruence chain's pool (0.5-0.8 MB per child) hung for any real input,
also when only one of three workers died; the traced Newton pool (~2.4 KB)
and the pipeline driver's chain pool (~3.0 KB) sat under the buffer, and the
driver let a bare ``BrokenProcessPool`` escape ``run``.

WHAT IS PINNED, for every pool path x {death at start, one of three dying at
start, death in the task}, through the SAME entry points production uses:

* the call ends within its hard wall-clock limit (each scenario runs in its
  own process, killed with its whole tree on expiry -- a regression to an
  unbounded wait FAILS the test instead of hanging the gate);
* it either falls back to the serial path bit-identically (traced pool;
  multi chain for a worker that never started) or raises a NAMED error
  (multi chain for a worker that died after starting: RuntimeError naming
  the death and exit code; pipeline: ChainWorkerError, a PipelineError);
* the fallback / error is recorded ONCE in the result record (numerics
  fingerprint guard ``pool:<name>`` or the pipeline manifest's
  ``chain_worker_failure``) with the reason and the child's exit code;
* the NEXT call on a healthy box uses the pool again and is bit-identical to
  the serial reference, with no failure record.

Plus the mechanism alone (``plain``): a 256 KB payload to a dead child, a
child that never reads its payload (start limit), and a task that runs past
the start limit (which must NOT trip it).

Worker death is injected by ``tests/support/pool_start_site/sitecustomize.py``
(put on the scenarios' PYTHONPATH; armed by an environment variable the
scenario sets after its own start) or by replacing the pool's task function
with one that exits the process.  The library honours no test variable.

The death scenarios are Windows only: the hang and the supervisor are
specific to ``popen_spawn_win32`` (POSIX spawn breaks the pipe on a dead
child instead).  The in-process tests at the end run on every platform.
"""
from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCENARIOS = REPO / 'tests' / 'support' / 'pool_start_scenarios.py'
SITE = REPO / 'tests' / 'support' / 'pool_start_site'

#: Hard wall-clock limit (seconds) on ONE scenario process.  Each scenario
#: measured 1-12 s here (Ryzen 9 5950X, python 3.14.6, serial reference
#: included); the limit leaves room for a loaded gate box while turning an
#: unbounded wait into a failure within minutes.
SCENARIO_LIMIT_S = {'plain': 120.0, 'traced': 240.0, 'multi': 240.0,
                    'pipeline': 240.0}

#: The death SCENARIOS are Windows-only (the spawn-pipe hang and the start
#: supervisor are popen_spawn_win32's); the in-process tests run everywhere.
_WIN_ONLY = ("the spawn-pipe hang and the start supervisor are Windows-only "
             "(popen_spawn_win32)")


def _kill_tree(pid):
    try:
        import psutil
        try:
            proc = psutil.Process(pid)
            kids = proc.children(recursive=True)
        except psutil.Error:
            return
        for k in kids + [proc]:
            try:
                k.kill()
            except psutil.Error:
                pass
    except ImportError:
        subprocess.run(['taskkill', '/T', '/F', '/PID', str(pid)],
                       stdin=subprocess.DEVNULL, capture_output=True,
                       timeout=60)


@functools.lru_cache(maxsize=None)
def _scenario(path, death):
    """Run one scenario in its own process under its hard wall-clock limit;
    return ``(events by name, wall seconds)``."""
    if sys.platform != 'win32':
        pytest.skip(_WIN_ONLY)
    limit = SCENARIO_LIMIT_S[path]
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(
        [str(SITE), str(REPO)]
        + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
    env['MPLBACKEND'] = 'Agg'
    for v in ('LUMENAIRY_TEST_POOL_DIE_AT_START',
              'LUMENAIRY_TEST_POOL_HANG_AT_START',
              'LUMENAIRY_TEST_POOL_DIE_ONCE', 'LUMENAIRY_TEST_POOL_DIE_NTH'):
        env.pop(v, None)
    t0 = time.monotonic()
    p = subprocess.Popen([sys.executable, str(SCENARIOS), path, death],
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT,
                         env=env, cwd=str(SCENARIOS.parent))
    try:
        out, _ = p.communicate(timeout=limit)
    except subprocess.TimeoutExpired:
        _kill_tree(p.pid)
        out, _ = p.communicate(timeout=60)
        tail = out.decode('utf-8', 'replace')[-3000:]
        pytest.fail(f"scenario {path}/{death} exceeded its hard wall-clock "
                    f"limit of {limit:.0f} s -- an unbounded wait on a pool "
                    f"worker.  Output tail:\n{tail}")
    wall = time.monotonic() - t0
    text = out.decode('utf-8', 'replace')
    events = {}
    for line in text.splitlines():
        if line.startswith('{'):
            ev = json.loads(line)
            events[ev['event']] = ev
    assert p.returncode == 0 and 'done' in events, (
        f"scenario {path}/{death} failed (rc {p.returncode}):\n{text[-3000:]}")
    lib = os.path.normcase(os.path.abspath(events['import']['lumenairy']))
    assert lib.startswith(os.path.normcase(str(REPO))), (
        f"scenario imported lumenairy from {lib}, not from {REPO}")
    return events, wall


def _one_guard(ev, name):
    gs = ev['guards']
    assert len(gs) == 1, f"expected ONE {name!r} record, got {len(gs)}: {gs}"
    assert gs[0]['guard'] == name and gs[0]['fired'] is True
    return gs[0]


# ------------------------------------------------------- traced Newton ----
@pytest.mark.parametrize('death', ['start', 'once'])
def test_traced_pool_worker_dead_at_start_falls_back_serially(death):
    ev, _ = _scenario('traced', death)
    r = ev['call_returned']
    assert r['bit_identical'] is True
    g = _one_guard(r, 'pool:newton_workers')
    assert g['disposition'] == 'serial_fallback'
    d = g['detail']
    assert d['path'] == 'serial_fallback'
    assert d['reason'] == 'worker_died_at_start'
    assert d['exit_code'] == 3 and d['pid'] is not None
    if death == 'once':
        assert ev['die_once_fired']['fired'] is True


def test_traced_pool_worker_dead_in_task_falls_back_serially():
    ev, _ = _scenario('traced', 'task')
    r = ev['call_returned']
    assert r['bit_identical'] is True
    d = _one_guard(r, 'pool:newton_workers')['detail']
    assert d['reason'] == 'worker_died' and d['exit_code'] == 7


def test_traced_pool_worker_own_exception_is_named_as_such():
    # A RuntimeError raised BY the task (the worker process is fine) takes
    # the same serial fallback; the record must not call it a pool failure.
    ev, _ = _scenario('traced', 'raise')
    r = ev['call_returned']
    assert r['bit_identical'] is True
    g = _one_guard(r, 'pool:newton_workers')
    assert g['detail']['reason'] == 'worker_exception'
    assert 'raised its own exception' in g['message']
    assert 'engineered' in g['message']
    assert 'process pool failed' not in g['message']


def test_traced_pool_next_call_works():
    ev, _ = _scenario('traced', 'start')
    n = ev['next_call_returned']
    assert n['bit_identical'] is True
    assert n['pool_alive'] is True          # the pool was used again
    assert n['guards'] == []


# ---------------------------------------------------------- multi chain ----
@pytest.mark.parametrize('death', ['start', 'once', 'second'])
def test_multi_chain_worker_dead_at_start_falls_back_serially(death):
    ev, _ = _scenario('multi', death)
    assert ev['serial_reference']['resample_outside'] >= 1   # the scenario's reads ran under 'warn'
    r = ev['call_returned']
    assert r['bit_identical'] is True
    assert len(r['pool_warnings']) == 1
    assert 'SERIALLY' in r['pool_warnings'][0]
    assert 'exit code 3' in r['pool_warnings'][0]
    g = _one_guard(r, 'pool:congruence_workers')
    assert g['disposition'] == 'serial_fallback'
    d = g['detail']
    assert d['reason'] == 'worker_died_at_start' and d['exit_code'] == 3
    if death == 'once':
        assert ev['die_once_fired']['fired'] is True
    if death == 'second':
        # the first worker started (and was torn down), the second died
        assert ev['die_nth_started']['workers_numbered'] >= 2
        assert d['start_failures'][0]['reason'] == 'worker_died_at_start'


def test_multi_chain_worker_dead_in_task_raises_named_error():
    ev, _ = _scenario('multi', 'task')
    assert ev['serial_reference']['resample_outside'] >= 1   # the scenario's reads ran under 'warn'
    r = ev['call_raised']
    assert r['exc'].startswith('RuntimeError:')
    assert 'died after it had started' in r['exc']
    assert 'exit code 7' in r['exc']
    g = _one_guard(r, 'pool:congruence_workers')
    assert g['disposition'] == 'raised'
    assert g['detail']['reason'] == 'worker_died'
    assert g['detail']['exit_code'] == 7


def test_multi_chain_next_call_works():
    ev, _ = _scenario('multi', 'start')
    assert ev['serial_reference']['resample_outside'] >= 1   # the scenario's reads ran under 'warn'
    n = ev['next_call_returned']
    assert n['bit_identical'] is True
    assert n['worker_children'] == 3        # the pool really ran the chains
    assert n['pool_warnings'] == [] and n['guards'] == []


# ------------------------------------------------------ pipeline driver ----
@pytest.mark.parametrize('death,reason,code', [
    ('start', 'worker_died_at_start', 3),
    ('once', 'worker_died_at_start', 3),
    ('task', 'worker_died', 7)])
def test_pipeline_chain_worker_death_raises_chain_worker_error(death, reason,
                                                               code):
    ev, _ = _scenario('pipeline', death)
    r = ev['call_raised']
    assert r['exc'].startswith('ChainWorkerError:')
    assert r['is_pipeline_error'] is True
    assert r['is_chain_worker_error'] is True
    rec = r['record']
    assert rec['reason'] == reason and rec['exit_code'] == code
    assert rec['path'] == 'raised' and rec['pool'] == 'chain_workers'
    # the manifest holds the same record
    m = r['manifest_record']
    assert m is not None
    assert (m['reason'], m['pid'], m['exit_code']) == (
        rec['reason'], rec['pid'], rec['exit_code'])


def test_pipeline_serial_resume_clears_the_failure_record():
    # The failed workdir resumed with chain_workers=1 (the serial path):
    # the chains complete and the stale chain_worker_failure is gone.
    ev, _ = _scenario('pipeline', 'start')
    r = ev['resume_serial_returned']
    assert r['bit_identical'] is True
    assert r['manifest_record'] is None


def test_pipeline_next_call_works():
    ev, _ = _scenario('pipeline', 'start')
    n = ev['next_call_returned']
    assert n['bit_identical'] is True and n['chains_ran'] == 3
    assert n['manifest_record'] is None


# ------------------------------------------------------- the mechanism ----
def test_mechanism_large_payload_to_dead_child_breaks_promptly():
    # 256 KB of initargs: the size the unguarded spawn hung on.
    ev, wall = _scenario('plain', 'start')
    r = ev['call_raised']
    assert r['exc'].startswith('BrokenProcessPool')
    assert r['seconds'] < 30.0
    assert r['record']['reason'] == 'worker_died_at_start'
    assert r['record']['exit_code'] == 3


def test_mechanism_worker_that_never_reads_is_terminated_at_the_start_limit():
    ev, _ = _scenario('plain', 'hang')
    r = ev['call_raised']
    assert r['exc'].startswith('BrokenProcessPool')
    rec = r['record']
    assert rec['reason'] == 'worker_start_timeout'
    assert rec['start_timeout_s'] == 3.0
    # one start limit, not one per worker: the other starts are abandoned
    assert 3.0 <= r['seconds'] < 30.0


def test_mechanism_slow_task_does_not_trip_the_start_limit():
    # a 4 s task under a 1 s START limit: the limit is on starting only
    ev, _ = _scenario('plain', 'slow')
    r = ev['call_returned']
    assert r['result'] == ['slept', 2]
    assert r['start_failures'] == []
    assert r['seconds'] >= 4.0


def test_mechanism_healthy_pool_records_nothing():
    ev, _ = _scenario('plain', 'none')
    r = ev['call_returned']
    assert r['result'] == [2, 4, 6] and r['start_failures'] == []


# ------------------------------------------------------- in-process ----
def test_guarded_context_is_spawn_and_states_its_limit():
    import multiprocessing as mp

    from lumenairy import _pool_start as PS
    ctx = PS.guarded_context(mp.get_context('spawn'))
    assert ctx.get_start_method() == 'spawn'
    assert ctx.start_timeout_s == PS.WORKER_START_TIMEOUT_S
    assert PS.guarded_context(start_timeout_s=7).start_timeout_s == 7.0
    class _Fork:
        def get_start_method(self):
            return 'fork'
    with pytest.raises(ValueError, match="must be 'spawn'"):
        PS.guarded_context(_Fork())


def test_failure_record_names_a_worker_own_exception():
    from concurrent.futures.process import (BrokenProcessPool,
                                            _RemoteTraceback)

    from lumenairy import _pool_start as PS
    exc = RuntimeError('engineered')
    exc.__cause__ = _RemoteTraceback('remote tb')
    rec = PS.failure_record(None, exc, pool='p', path='serial_fallback',
                            workers=2)
    assert rec['reason'] == 'worker_exception'
    assert 'raised its own exception' in PS.describe(rec)
    rec = PS.failure_record(None, RuntimeError('shut down'), pool='p',
                            path='serial_fallback', workers=2)
    assert rec['reason'] == 'pool_error'
    rec = PS.failure_record(None, BrokenProcessPool('x'), pool='p',
                            path='raised', workers=2)
    assert rec['reason'] == 'worker_died'


def test_guarded_process_pickles_as_a_plain_spawn_process():
    # The child unpickles a plain SpawnProcess: it never imports the guard.
    import multiprocessing as mp
    import pickle
    from multiprocessing import context as mpc

    from lumenairy import _pool_start as PS
    ctx = PS.guarded_context(mp.get_context('spawn'))
    p = ctx.Process(target=print, args=(1,))
    # the process's auth key pickles only while a spawn is in progress
    mpc.set_spawning_popen(object())
    try:
        blob = pickle.dumps(p, protocol=5)
    finally:
        mpc.set_spawning_popen(None)
    q = pickle.loads(blob)
    assert type(q) is mpc.SpawnProcess
    assert '_lumenairy_start_guard' not in q.__dict__
    assert q._target is print and q._args == (1,)
