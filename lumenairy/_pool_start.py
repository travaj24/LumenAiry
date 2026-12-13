"""Bounded worker START for the library's spawn process pools.

THE DEFECT THIS CLOSES (Windows, every ``spawn`` pool).  CPython's
``multiprocessing.popen_spawn_win32.Popen`` starts the child and then writes
the spawn payload -- the preparation data and the pickled process object,
which for a ``ProcessPoolExecutor`` worker includes the pool's ``initargs`` --
into an anonymous pipe whose buffer is ~4 KB, with a plain blocking write.  The
parent keeps its own copy of the pipe's READ handle open (the child duplicates
it at start-up), so when the child dies before it has read the payload the
pipe never breaks: a payload larger than the buffer blocks the parent in that
write FOREVER, inside ``Process.start()`` -- i.e. inside
``ProcessPoolExecutor.submit`` -- before the executor's own dead-worker
detection can run.  Measured (python 3.14.6): payloads of 2 000 B to 256 KB to
a child that exits at start-up hang; below the buffer the pool reports
``BrokenProcessPool`` in 0.1-0.3 s.  The multi-congruence chain's pool writes
0.5-0.8 MB per child, so it hung for any real input, also when only one of
several children died.

THE MECHANISM.  :func:`guarded_context` returns a ``spawn`` context whose
process start is supervised:

* the payload is written by a helper thread while the calling thread watches
  the child.  If the child exits before the write completes, or does not
  finish reading within the START LIMIT, the parent closes its copy of the
  read handle -- the blocked write then fails at once with a broken pipe --
  and the start returns normally with the child dead, so the executor's own
  dead-worker detection marks the pool broken (``BrokenProcessPool``) within
  a fraction of a second.  The start never RAISES for a dead child: a start
  may run on the executor's manager thread (a worker replaced after
  ``max_tasks_per_child``), where an exception would kill that thread and
  leave every future pending forever;
* once the write has completed (a payload below the buffer completes before
  the child reads anything), a short-lived watcher thread keeps checking
  until the child has READ the whole payload ("started"): a child that exits
  first is recorded as having died at start, one that is still alive but has
  not read it when the start limit expires is terminated and recorded as a
  start time-out.  That bounds a child that never reports ready, which a
  payload below the buffer could otherwise leave pending without bound;
* once one worker of a pool has failed to start, the pool is broken whatever
  the others do, so a start still in progress on that pool is ended at once
  (recorded ``start_abandoned``) instead of spending a second start limit:
  the whole pool fails within about ONE start limit, not one per worker.

"Started" means the child has read its whole spawn payload out of the pipe
(for a payload larger than the child's 8 KB read buffer that is after spawn
has imported the child's ``__main__`` module).  Nothing after that point is
timed: how long a worker's initializer or TASK runs is never limited here; a
child that dies after it is reported as ``worker_died``.

Every start failure is recorded on the context (:meth:`GuardedSpawnContext.
start_failures`), with the child's pid and exit code, and
:func:`failure_record` turns a pool failure into ONE record (which pool, what
happened, which child, its exit code) that the three pool owners write into
their result record (the numerics fingerprint, or the pipeline manifest) and
their message.

THE START LIMIT is :data:`WORKER_START_TIMEOUT_S` (seconds, read when the
context is built; ``guarded_context(..., start_timeout_s=)`` overrides it per
pool).  It bounds only a child that is ALIVE but has not read its payload; a
child that dies is detected within :data:`_POLL_S` whatever the limit.

POSIX.  ``popen_spawn_posix`` writes the payload after closing the parent's
copy of the child's read end, so a dead child breaks the pipe
(``BrokenPipeError``) instead of hanging; there the plain spawn process is
used unchanged and no start failure is recorded (a pool failure is then
classified ``worker_died`` / ``pool_error``).
"""
from __future__ import annotations

import copyreg
import os
import sys
import threading
import time
from multiprocessing import context as _mpc

__all__ = ['WORKER_START_TIMEOUT_S', 'GuardedSpawnContext', 'guarded_context',
           'failure_record', 'describe', 'note_once', 'START_REASONS']

#: START LIMIT, seconds: the longest a pool worker may stay alive WITHOUT
#: having read its spawn payload before the parent terminates it and records
#: ``worker_start_timeout``.  WHAT THAT COVERS DEPENDS ON THE PAYLOAD SIZE: the
#: child reads up to 8 KB at once before spawn imports its ``__main__``, so
#: for a payload over 8 KB (the multi chain's) the limit covers interpreter
#: start-up, the ``__main__`` import and the read; for one under 8 KB (the
#: Newton pool's, the pipeline's) only interpreter start-up and the read --
#: a death in the later ``__main__`` import / unpickling is still caught by
#: the executor, but a child that hangs ALIVE there is not bounded.  It
#: never limits a task.  A worker that DIES before reading is detected within
#: ``_POLL_S`` regardless.  Healthy starts measured here take 0.1-3 s (a
#: ``__main__`` that imports lumenairy and numpy); 300 s leaves room for a
#: heavily loaded box.  Read once per pool, when :func:`guarded_context`
#: builds the context; pass ``start_timeout_s=`` there to override it.
WORKER_START_TIMEOUT_S = 300.0

#: How often (seconds) the start supervisor checks the child's liveness and
#: the payload's progress.  Bounds the detection latency of a dead child.
_POLL_S = 0.05

#: Bound (seconds) on joining the payload-writer thread after the read handle
#: was closed under it, and on waiting for a terminated child to exit.  The
#: broken-pipe failure is immediate (measured 0.0 s); this only keeps the
#: supervisor bounded if the OS ever behaved otherwise.
_UNBLOCK_S = 5.0

#: Default bound (seconds) of :meth:`GuardedSpawnContext.settle`: how long a
#: pool owner waits for the start watchers to finish classifying after the
#: pool reported broken.  Watchers end within ``_POLL_S`` of their child's
#: exit, and a broken pool's children are terminated by the executor.
_SETTLE_S = 5.0

#: The ``failure_record`` reasons that mean "a worker never started".
START_REASONS = ('worker_died_at_start', 'worker_start_timeout')

# popen_spawn_win32.Popen.terminate's exit code, which Popen.wait reports as
# -SIGTERM; a child the PARENT terminated (the executor's teardown of a broken
# pool, or this module's start limit) carries it.
_TERMINATE = 0x10000


def _exit_code_hex(code):
    if code is None:
        return None
    return f"0x{int(code) & 0xFFFFFFFF:08X}"


class GuardedSpawnContext(_mpc.SpawnContext):
    """A ``spawn`` multiprocessing context whose process START is bounded.

    Use one per pool (``ProcessPoolExecutor(mp_context=ctx)``): the start
    failures and the spawned children it records are that pool's.  See the
    module docstring for the mechanism and :data:`WORKER_START_TIMEOUT_S`
    for the limit."""

    def __init__(self, start_timeout_s=None):
        super().__init__()
        self.start_timeout_s = float(WORKER_START_TIMEOUT_S
                                     if start_timeout_s is None
                                     else start_timeout_s)
        self._lock = threading.Lock()
        self._failures = []
        self._popens = []
        self._watchers = []

    def Process(self, *args, **kwargs):            # noqa: N802 (mp API name)
        p = _GuardedSpawnProcess(*args, **kwargs)
        p._lumenairy_start_guard = self
        return p

    # ---- records ---------------------------------------------------------
    def _note_popen(self, popen):
        with self._lock:
            self._popens.append(popen)

    def _note_failure(self, **rec):
        rec['exit_code_hex'] = _exit_code_hex(rec.get('exit_code'))
        rec['terminated_by_parent'] = rec.get('exit_code') == _TERMINATE
        if rec['terminated_by_parent']:
            rec['exit_code'] = -15
            if rec['reason'] == 'worker_died_at_start':
                # Not a death of its own: the executor terminated it while
                # tearing down a pool another worker had already broken.
                rec['reason'] = 'terminated_before_start'
        rec['start_timeout_s'] = self.start_timeout_s
        with self._lock:
            self._failures.append(rec)

    def _has_failures(self):
        with self._lock:
            return bool(self._failures)

    def _note_watcher(self, th):
        with self._lock:
            self._watchers = [w for w in self._watchers if w.is_alive()]
            self._watchers.append(th)

    def settle(self, timeout=None):
        """Wait (at most ``timeout`` s, default ``_SETTLE_S``) for the start
        watchers to finish, so :meth:`start_failures` is complete.  Returns
        True when every watcher finished."""
        deadline = time.monotonic() + (_SETTLE_S if timeout is None
                                       else float(timeout))
        with self._lock:
            ws = list(self._watchers)
        for w in ws:
            w.join(max(0.0, deadline - time.monotonic()))
        return not any(w.is_alive() for w in ws)

    def start_failures(self):
        """The recorded start failures, in the order they were detected."""
        with self._lock:
            return [dict(r) for r in self._failures]

    def exit_codes(self):
        """``[(pid, exit code or None), ...]`` for every child this context
        started (``None`` = still running or unknown)."""
        with self._lock:
            ps = list(self._popens)
        out = []
        for p in ps:
            code = getattr(p, 'returncode', None)
            # Never poll a handle the finalizer has already closed (its value
            # may since belong to something else).
            if code is None and int(p._handle) in p._lmr_handles:
                try:
                    code = p.poll()
                except (OSError, ValueError):
                    code = getattr(p, 'returncode', None)
            out.append((int(p.pid), code))
        return out


def guarded_context(base=None, *, start_timeout_s=None):
    """A :class:`GuardedSpawnContext` for one pool.

    ``base`` is the ``spawn`` context the caller would otherwise pass
    (``multiprocessing.get_context('spawn')``); it is checked, so a caller can
    never get a different start method through this helper.
    ``start_timeout_s`` overrides :data:`WORKER_START_TIMEOUT_S` for this
    pool."""
    if base is not None and base.get_start_method() != 'spawn':
        raise ValueError(f"guarded_context: the base context must be "
                         f"'spawn', got {base.get_start_method()!r}.")
    return GuardedSpawnContext(start_timeout_s=start_timeout_s)


class _GuardedSpawnProcess(_mpc.SpawnProcess):
    """A spawn process whose start is supervised (Windows).  It is pickled to
    the child as a PLAIN ``SpawnProcess`` -- the child side, and what it
    imports before running, are exactly what an unguarded pool's are."""

    _lumenairy_start_guard = None

    def __reduce_ex__(self, protocol):
        # ``copyreg._reconstructor`` (stdlib, what protocol 0/1 use) builds an
        # ``object.__new__(SpawnProcess)`` and the state goes into its
        # ``__dict__`` -- the same object default pickling makes, but of the
        # plain class, so the child never imports this module to unpickle it.
        state = {k: v for k, v in self.__dict__.items()
                 if k != '_lumenairy_start_guard'}
        return (copyreg._reconstructor, (_mpc.SpawnProcess, object, None),
                state)

    @staticmethod
    def _Popen(process_obj):                       # noqa: N802 (mp API name)
        guard = getattr(process_obj, '_lumenairy_start_guard', None)
        if sys.platform != 'win32' or guard is None:
            return _mpc.SpawnProcess._Popen(process_obj)
        return _GuardedPopen(process_obj, guard)


def _close_listed(handles):
    """Finalizer: close whatever handles are still listed (the supervisor
    removes the read handle from the list when it closes it itself)."""
    import _winapi
    while handles:
        h = handles.pop()
        try:
            _winapi.CloseHandle(h)
        except OSError:
            pass


if sys.platform == 'win32':
    import _winapi
    import msvcrt
    from multiprocessing import (
        popen_spawn_win32 as _pw,
        reduction as _reduction,
        spawn as _spawn,
        util as _util,
    )

    class _GuardedPopen(_pw.Popen):
        """``popen_spawn_win32.Popen`` with a supervised payload write.

        ``__init__`` reproduces CPython's (3.10-3.14: pipe, command line,
        venv redirect, ``CreateProcess``, handle finalizer, the two
        ``reduction.dump`` calls under ``set_spawning_popen``); only the
        WRITE differs -- it runs on a helper thread while this thread watches
        the child.  Every other method is CPython's."""

        def __init__(self, process_obj, guard):
            prep_data = _spawn.get_preparation_data(process_obj._name)
            rhandle, whandle = _winapi.CreatePipe(None, 0)
            wfd = msvcrt.open_osfhandle(whandle, 0)
            cmd = _spawn.get_command_line(parent_pid=os.getpid(),
                                          pipe_handle=rhandle)
            python_exe = _spawn.get_executable()
            env = None
            if (getattr(_pw, 'WINENV', False)
                    and _pw._path_eq(python_exe, sys.executable)):
                cmd[0] = python_exe = sys._base_executable
                env = os.environ.copy()
                env["__PYVENV_LAUNCHER__"] = sys.executable
            cmd = ' '.join('"%s"' % x for x in cmd)
            to_child = open(wfd, 'wb', closefd=True)
            if hasattr(_pw, 'STARTF_FORCEOFFFEEDBACK'):
                si = _pw.STARTUPINFO(dwFlags=_pw.STARTF_FORCEOFFFEEDBACK)
            else:                                   # python < 3.12
                si = None
            try:
                hp, ht, pid, _tid = _winapi.CreateProcess(
                    python_exe, cmd, None, None, False, 0, env, None, si)
                _winapi.CloseHandle(ht)
            except BaseException:
                _winapi.CloseHandle(rhandle)
                to_child.close()
                raise
            self.pid = pid
            self.returncode = None
            self._handle = hp
            self.sentinel = int(hp)
            # A LIST, so the supervisor can take the read handle out when it
            # closes it itself; the finalizer closes what is left.
            self._lmr_handles = [int(hp), int(rhandle)]
            self.finalizer = _util.Finalize(self, _close_listed,
                                            (self._lmr_handles,))
            guard._note_popen(self)
            self._lmr_supervise(guard, process_obj, prep_data, to_child,
                                int(rhandle))

        # ------------------------------------------------------------------
        def _lmr_close_read_handle(self, rh):
            try:
                self._lmr_handles.remove(rh)
            except ValueError:
                return
            try:
                _winapi.CloseHandle(rh)
            except OSError:
                pass

        def _lmr_exit_code(self):
            try:
                return int(_winapi.GetExitCodeProcess(self._handle))
            except OSError:
                return None

        def _lmr_supervise(self, guard, process_obj, prep_data, to_child, rh):
            t0 = time.monotonic()
            deadline = t0 + guard.start_timeout_s
            box = {}

            def _write():
                from multiprocessing.context import set_spawning_popen
                # Thread-local in CPython: the pickling of the pool's queues
                # and auth key checks it, so it is set on THIS thread.
                set_spawning_popen(self)
                try:
                    _reduction.dump(prep_data, to_child)
                    _reduction.dump(process_obj, to_child)
                except BaseException as exc:        # re-raised below
                    box['error'] = exc
                finally:
                    set_spawning_popen(None)
                    try:
                        to_child.close()
                    except OSError:
                        pass

            writer = threading.Thread(target=_write, daemon=True,
                                      name='lumenairy-spawn-write')
            writer.start()
            failure = None
            while True:
                writer.join(_POLL_S)
                if not writer.is_alive():
                    break
                if _winapi.WaitForSingleObject(self._handle, 0) == 0:
                    failure = 'worker_died_at_start'
                    break
                if time.monotonic() > deadline:
                    failure = 'worker_start_timeout'
                    self._lmr_kill()
                    break
                if guard._has_failures():
                    # Another worker of this pool already failed to start,
                    # so the pool is broken whatever this one does: do not
                    # spend a second start limit on it.
                    failure = 'start_abandoned'
                    self._lmr_kill()
                    break
            if failure is not None:
                # Closing the parent's read handle -- the last one, the
                # child being gone -- fails the blocked write at once
                # (BrokenPipeError on the writer thread, swallowed there).
                self._lmr_close_read_handle(rh)
                writer.join(_UNBLOCK_S)
                guard._note_failure(
                    reason=failure, pid=int(self.pid),
                    exit_code=self._lmr_exit_code(),
                    seconds=round(time.monotonic() - t0, 3),
                    during='spawn_write')
                return
            if 'error' in box:
                raise box['error']
            self._lmr_watch_until_read(guard, rh, t0, deadline)

        def _lmr_kill(self):
            try:
                _winapi.TerminateProcess(int(self._handle), _TERMINATE)
            except OSError:
                pass
            _winapi.WaitForSingleObject(self._handle,
                                        int(_UNBLOCK_S * 1000))

        def _lmr_watch_until_read(self, guard, rh, t0, deadline):
            if _unread_bytes(rh) == 0:
                return                              # already started
            cur = _winapi.GetCurrentProcess()
            try:
                r2 = _winapi.DuplicateHandle(cur, rh, cur, 0, False,
                                             _winapi.DUPLICATE_SAME_ACCESS)
                h2 = _winapi.DuplicateHandle(cur, int(self._handle), cur, 0,
                                             False,
                                             _winapi.DUPLICATE_SAME_ACCESS)
            except OSError:
                return
            pid = int(self.pid)

            def _watch():
                try:
                    while True:
                        if _unread_bytes(r2) == 0:
                            return                  # started
                        if _winapi.WaitForSingleObject(
                                h2, int(_POLL_S * 1000)) == 0:
                            if _unread_bytes(r2) > 0:
                                guard._note_failure(
                                    reason='worker_died_at_start', pid=pid,
                                    exit_code=_exit_code_of(h2),
                                    seconds=round(time.monotonic() - t0, 3),
                                    during='payload_read')
                            return
                        if (time.monotonic() > deadline
                                or guard._has_failures()):
                            why = ('worker_start_timeout'
                                   if time.monotonic() > deadline
                                   else 'start_abandoned')
                            try:
                                _winapi.TerminateProcess(h2, _TERMINATE)
                            except OSError:
                                pass
                            _winapi.WaitForSingleObject(
                                h2, int(_UNBLOCK_S * 1000))
                            guard._note_failure(
                                reason=why, pid=pid,
                                exit_code=_exit_code_of(h2),
                                seconds=round(time.monotonic() - t0, 3),
                                during='payload_read')
                            return
                finally:
                    for h in (r2, h2):
                        try:
                            _winapi.CloseHandle(h)
                        except OSError:
                            pass

            th = threading.Thread(target=_watch, daemon=True,
                                  name='lumenairy-spawn-watch')
            guard._note_watcher(th)
            th.start()

    def _unread_bytes(rh):
        """Bytes written to the spawn pipe that the child has not read yet
        (0 also when the pipe is gone: nothing is left to read)."""
        try:
            return int(_winapi.PeekNamedPipe(rh, 0)[0])
        except OSError:
            return 0

    def _exit_code_of(h):
        try:
            return int(_winapi.GetExitCodeProcess(h))
        except OSError:
            return None


def failure_record(ctx, exc, *, pool, path, workers):
    """ONE record of a pool failure, for the result record and the message.

    ``ctx`` is the pool's :class:`GuardedSpawnContext` (anything else is
    treated as one that recorded nothing), ``exc`` the exception the pool
    raised, ``pool`` the pool's name, ``path`` what the owner does about it
    (``'serial_fallback'`` or ``'raised'``), ``workers`` the pool width.

    ``reason`` is ``'worker_died_at_start'`` / ``'worker_start_timeout'``
    when a child failed to START (the first such child -- preferring one the
    parent did not terminate -- names ``pid`` / ``exit_code``), else
    ``'worker_died'`` for a ``BrokenProcessPool`` (the first child with a
    non-zero exit code the parent did not cause names them; ``children``
    lists every child's), else ``'worker_exception'`` for an exception the
    worker's TASK raised (re-raised by ``concurrent.futures`` with the
    worker's traceback as its cause; the process itself was fine), else
    ``'pool_error'``.  ``start_failures`` lists
    every start the pool recorded, including the parent's own
    ``start_abandoned`` / ``terminated_before_start`` teardown of the
    others.  ``exit_code`` -15 = terminated by the parent."""
    from concurrent.futures.process import BrokenProcessPool
    starts, codes, timeout = [], [], None
    if isinstance(ctx, GuardedSpawnContext):
        ctx.settle()
        starts = ctx.start_failures()
        codes = ctx.exit_codes()
        timeout = ctx.start_timeout_s
    rec = {'pool': str(pool), 'path': str(path), 'workers': int(workers),
           'start_timeout_s': timeout,
           'error': f"{type(exc).__name__}: {str(exc)[:240]}"}
    if starts:
        rec['start_failures'] = starts
    # Only a child that died / timed out ON ITS OWN names a start failure;
    # 'start_abandoned' / 'terminated_before_start' are the parent's own
    # teardown of a pool that something else had already broken.
    primary = [s for s in starts if s['reason'] in START_REASONS]
    if primary:
        own = [s for s in primary if not s['terminated_by_parent']]
        first = (own or primary)[0]
        rec.update(reason=first['reason'], pid=first['pid'],
                   exit_code=first['exit_code'],
                   exit_code_hex=first['exit_code_hex'],
                   seconds_to_failure=first['seconds'])
        return rec
    if isinstance(exc, BrokenProcessPool):
        rec['reason'] = 'worker_died'
    elif type(getattr(exc, '__cause__', None)).__name__ == '_RemoteTraceback':
        # concurrent.futures re-raises a worker's OWN exception in the parent
        # with the worker's traceback attached as its cause: the worker
        # process was fine, the task raised.
        rec['reason'] = 'worker_exception'
    else:
        rec['reason'] = 'pool_error'
    dead = [(p, c) for p, c in codes if c not in (None, 0, -15)]
    if dead:
        rec.update(pid=dead[0][0], exit_code=dead[0][1],
                   exit_code_hex=_exit_code_hex(dead[0][1]))
    else:
        rec.update(pid=None, exit_code=None, exit_code_hex=None)
    rec['children'] = [{'pid': p, 'exit_code': c} for p, c in codes]
    return rec


def describe(rec):
    """One sentence for a message: what happened to which child."""
    what = {'worker_died_at_start': 'a worker process died before it '
                                    'started',
            'worker_start_timeout': 'a worker process did not start within '
                                    f"{rec.get('start_timeout_s')} s and was "
                                    'terminated',
            'worker_died': 'a worker process died after it had started (in '
                           'the pool initializer or a task)',
            'worker_exception': 'a worker raised its own exception ('
                                f"{rec.get('error')}); the worker process "
                                'itself did not fail',
            'pool_error': 'the process pool failed ('
                          f"{rec.get('error')})"}.get(rec.get('reason'),
                                                      'the pool failed')
    if rec.get('pid') is not None:
        what += (f" (pid {rec['pid']}, exit code {rec.get('exit_code')}"
                 f"{' = ' + rec['exit_code_hex'] if rec.get('exit_code_hex') else ''})")
    return what


def note_once(guard, rec, *, disposition, message):
    """Write ``rec`` into the active numerics record as the guard verdict
    ``guard`` -- ONCE per record: a second failure of the same pool inside
    the same call does not add a second entry."""
    from . import _fingerprint as _fpr
    cur = _fpr.current_record()
    if cur is None:
        return
    if any(g.get('guard') == guard for g in cur.guards):
        return
    _fpr.note_guard(guard, fired=True, disposition=disposition,
                    message=message, **rec)
