"""Foreign-library guard for the test session (TEST HARNESS ONLY).

THE DEFECT THIS KILLS.  Two test modules put ANOTHER checkout's design runner
directory on ``sys.path`` and imported it; that runner then put its own
library root at ``sys.path[0]``.  The pytest process kept the ``lumenairy`` it
had already imported (the tree under test), so nothing in the parent looked
wrong -- but every child interpreter started afterwards with the
``multiprocessing`` spawn method inherits the parent's ``sys.path`` and
imported the OTHER library.  A pool worker then fails on a name the other
library lacks, hangs, or (worse) computes with different code and returns a
plausible number.  In a serial run the victims happened to run first; under
pytest-xdist the order changed and the leak surfaced on one worker.

WHAT IS CHECKED (``findings``):

* every ``sys.path`` entry through which ``lumenairy`` resolves to a regular
  package or module outside the tree under test;
* ``lumenairy`` not resolving through ``sys.path`` at all (a child would then
  fall through to ``sys.meta_path``, where an editable install may map it to
  another checkout);
* ``LUMENAIRY_ROOT`` set to anything but the tree (design runners import the
  library named there), and ``PYTHONPATH`` entries holding a foreign
  ``lumenairy`` (inherited by every subprocess);
* the session's own ``lumenairy`` module living outside the tree.

IN-PROCESS (``inprocess_findings``): this process's own ``lumenairy`` package
-- its ``__file__``, every ``__path__`` entry, and every ``lumenairy.*``
sub-module already imported -- must lie inside the tree.  This is the case a
``importlib.reload(lumenairy)`` with a foreign root first on ``sys.path``
produces: the package object every test shares is re-executed from the other
checkout, and every sub-module imported afterwards comes from there.

WHEN (all FAIL the run -- an ERROR in the report, never a skip or a warning):

* after each TEST (``pytest_runtest_teardown`` wrapper, after the test's own
  fixtures are torn down): the in-process check; the error is a teardown
  error of the test in which the package or a sub-module left the tree, so it
  names that test (never converted by an ``xfail`` mark).  Each finding is
  reported once; a sub-module first imported later from outside the tree is
  a new finding at the test that imported it;
* after each test module (module-scoped autouse fixture, teardown): names the
  module, then removes the foreign entries so later modules run clean;
* after the collection of each module (``pytest_collectreport``): an import-
  time insert is attributed to the collected node and reported at the next
  module teardown;
* at every process creation (``sys.addaudithook``): a child started while the
  state is foreign is recorded with the running test's id
  (``PYTEST_CURRENT_TEST``) and reported at that module's teardown -- this
  also catches pollution a test inserts and removes again;
* at session end: the state again, plus one real ``spawn`` child that imports
  ``lumenairy`` and reports ``lumenairy.__file__``; the run fails unless that
  file is inside the tree, however the child resolved it.  The parent's and
  the child's library files are printed in the terminal summary;
* last resort (``pytest_sessionfinish``): anything no fixture reported --
  no test of the module ran its setup (all skipped or deselected,
  ``--collect-only``), or a child started after the session fixture -- sets
  the exit status to TESTS_FAILED and is printed in red in the summary (an
  xdist worker passes its lines to the controller).

The tree is derived from THIS file's location (``tests/support`` -> two
folders up) and exported as ``LUMEN_TEST_TREE`` for child-side checks
(:func:`check_lumenairy_in_tree`, :data:`CHILD_CHECK_CODE`).  Nothing here
changes library behaviour: the library never reads ``LUMEN_TEST_TREE``, the
audit hook only records, and the only state the guard changes is removing the
foreign entries it has just reported.

Also usable as a plain plugin (``-p tests.support.syspath_guard``), which is
how the regression test drives it in a separate interpreter.

cp1252-safe ASCII only.
"""
from __future__ import annotations

import importlib
import importlib.machinery
import os
import sys
import threading

import pytest

#: The tree under test: the folder that holds ``tests/`` and ``lumenairy/``.
TREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: Environment variable the guard exports so a child can check its import.
TREE_ENV = 'LUMEN_TEST_TREE'

#: Audit events that create a process.
_PROCESS_EVENTS = frozenset((
    'subprocess.Popen', '_winapi.CreateProcess', 'os.posix_spawn', 'os.spawn',
    'os.exec', 'os.fork', 'os.forkpty', 'os.system', 'os.startfile',
    'pty.spawn'))

_LOCK = threading.RLock()
_STATE = {
    'installed': False,
    'key': None,             # state key the cached findings belong to
    'findings': [],
    'pending': [],           # collection / start-up records, not yet reported
    'violations': [],        # (test id, event, command, findings)
    'reported': 0,           # violations[:reported] are already in a failure
    'unreported': [],        # left for pytest_sessionfinish (no fixture ran)
    'inproc_reported': set(),  # in-process lines already in a failure
    'child': None,           # the session-end child report
    'workers': {},           # xdist controller: worker id -> child report
}


# ---------------------------------------------------------------------------
# path helpers
# ---------------------------------------------------------------------------
def _norm(p):
    return os.path.normcase(os.path.realpath(os.path.abspath(p or os.getcwd())))


def same_path(a, b):
    return _norm(a) == _norm(b)


def inside(path, root=TREE):
    """True if ``path`` is ``root`` or lies below it."""
    if not path:
        return False
    p, r = _norm(path), _norm(root)
    return p == r or p.startswith(r.rstrip(os.sep) + os.sep)


def lumenairy_origin(paths):
    """The file ``import lumenairy`` would load through ``paths`` (path-based
    finders only), or None.  A namespace portion (a bare ``lumenairy`` folder
    without ``__init__.py``) never wins over a regular package and is ignored."""
    try:
        spec = importlib.machinery.PathFinder.find_spec('lumenairy', list(paths))
    except Exception:                                  # noqa: BLE001
        return None
    if spec is None or spec.origin is None or spec.origin == 'namespace':
        return None
    return spec.origin


def findings(tree=TREE, paths=None, environ=None, modules=None):
    """Every way a child (or this process) could reach a ``lumenairy`` that
    is not the tree's.  Empty list = clean.  Pure: reads, never changes."""
    paths = list(sys.path if paths is None else paths)
    environ = os.environ if environ is None else environ
    modules = sys.modules if modules is None else modules
    out = []
    for e in paths:
        o = lumenairy_origin([e])
        if o is not None and not inside(o, tree):
            out.append(f'sys.path entry {e!r} holds a foreign lumenairy ({o})')
    if lumenairy_origin(paths) is None:
        out.append('lumenairy does not resolve through sys.path; a spawned '
                   'child would fall through to sys.meta_path (an editable '
                   'install may map it to another checkout)')
    lr = (environ.get('LUMENAIRY_ROOT') or '').strip()
    if lr and not same_path(lr, tree):
        out.append(f'LUMENAIRY_ROOT={lr!r} is not the tree under test')
    for e in (environ.get('PYTHONPATH') or '').split(os.pathsep):
        if not e.strip():
            continue
        o = lumenairy_origin([e])
        if o is not None and not inside(o, tree):
            out.append(f'PYTHONPATH entry {e!r} holds a foreign lumenairy ({o})')
    mod = modules.get('lumenairy')
    f = getattr(mod, '__file__', None) if mod is not None else None
    if f and not inside(f, tree):
        out.append(f'this process imported lumenairy from {f}')
    return out


#: Prefix of the one in-process line :func:`findings` shares with
#: :func:`inprocess_findings` (reported per test, not per module).
_INPROC_PREFIX = 'this process imported lumenairy from '
_INSIDE_CACHE = {}


def _inside_cached(path, tree):
    key = (path, tree)
    hit = _INSIDE_CACHE.get(key)
    if hit is None:
        hit = _INSIDE_CACHE[key] = inside(path, tree)
    return hit


def inprocess_findings(tree=TREE, modules=None):
    """Every part of THIS process's ``lumenairy`` that lies outside the tree:
    the package ``__file__``, each ``__path__`` entry, each imported
    ``lumenairy.*`` sub-module.  Empty list = clean.  Pure: reads only."""
    modules = sys.modules if modules is None else modules
    out = []
    pkg = modules.get('lumenairy')
    if pkg is not None:
        f = getattr(pkg, '__file__', None)
        if f and not _inside_cached(f, tree):
            out.append(_INPROC_PREFIX + str(f))
        for p in list(getattr(pkg, '__path__', None) or []):
            if not _inside_cached(p, tree):
                out.append(f'lumenairy.__path__ holds {p}, outside the tree')
    for name, m in list(modules.items()):
        if name.startswith('lumenairy.'):
            f = getattr(m, '__file__', None)
            if f and not _inside_cached(f, tree):
                out.append(f'sub-module {name} was loaded from {f}')
    return out


def _not_inproc(lines):
    return [x for x in lines if not x.startswith(_INPROC_PREFIX)]


def _state_key():
    mod = sys.modules.get('lumenairy')
    return (tuple(sys.path), os.environ.get('LUMENAIRY_ROOT'),
            os.environ.get('PYTHONPATH'), getattr(mod, '__file__', None))


def current_findings():
    """:func:`findings` for the live process, cached on the state key."""
    key = _state_key()
    if key != _STATE['key']:
        _STATE['findings'] = findings()
        _STATE['key'] = key
    return list(_STATE['findings'])


def remove_foreign(tree=TREE):
    """Take the foreign entries out of ``sys.path`` / the environment (after
    they have been REPORTED; this only stops a cascade into later modules)."""
    sys.path[:] = [e for e in sys.path
                   if lumenairy_origin([e]) is None
                   or inside(lumenairy_origin([e]), tree)]
    lr = (os.environ.get('LUMENAIRY_ROOT') or '').strip()
    if lr and not same_path(lr, tree):
        del os.environ['LUMENAIRY_ROOT']
    pp = os.environ.get('PYTHONPATH')
    if pp:
        keep = [e for e in pp.split(os.pathsep)
                if lumenairy_origin([e]) is None
                or inside(lumenairy_origin([e]), tree)]
        if keep:
            os.environ['PYTHONPATH'] = os.pathsep.join(keep)
        else:
            del os.environ['PYTHONPATH']
    _STATE['key'] = None


# ---------------------------------------------------------------------------
# child-side check
# ---------------------------------------------------------------------------
def check_lumenairy_in_tree(module=None):
    """Child-side: raise unless ``lumenairy.__file__`` lies inside the tree
    named by ``LUMEN_TEST_TREE`` (default: the tree this file belongs to).
    Returns the file.  Independent of HOW the import resolved (sys.path,
    PYTHONPATH, an editable install's meta-path finder)."""
    if module is None:
        import lumenairy as module
    tree = os.environ.get(TREE_ENV) or TREE
    f = getattr(module, '__file__', None)
    if not inside(f, tree):
        raise RuntimeError(f'child imported lumenairy from {f}, not from the '
                           f'tree under test {tree}')
    return f


#: The same check as a self-contained snippet for ``python -c`` children
#: (needs nothing from ``tests`` on the child's path).  Exit 3 = foreign.
CHILD_CHECK_CODE = (
    "import os, sys\n"
    "import lumenairy\n"
    "t = os.environ.get('" + TREE_ENV + "', '')\n"
    "f = os.path.normcase(os.path.realpath(lumenairy.__file__))\n"
    "r = os.path.normcase(os.path.realpath(t)).rstrip(os.sep) + os.sep if t else ''\n"
    "print('child lumenairy:', lumenairy.__file__, flush=True)\n"
    "sys.exit(0 if (r and f.startswith(r)) else 3)\n")


def tree_child_env(env=None, **extra):
    """The environment for a child INTERPRETER (``subprocess`` with
    ``sys.executable``) that imports ``lumenairy``: the tree first on
    ``PYTHONPATH`` and ``LUMEN_TEST_TREE`` set.  Without it a child resolves
    the name through whatever its start-up gives it -- the current directory
    (``-c`` / ``-m`` only, and only if the run happens to start in the tree),
    or an installed package, which may be another checkout or nothing at all
    (a gate venv without the library).  ``env`` defaults to ``os.environ``;
    ``extra`` is applied last.  A ``PYTHONPATH`` entry in front of
    site-packages also wins over an editable install (its path entry or
    meta-path finder comes after)."""
    env = dict(os.environ if env is None else env)
    rest = [p for p in (env.get('PYTHONPATH') or '').split(os.pathsep)
            if p and not same_path(p, TREE)]
    env['PYTHONPATH'] = os.pathsep.join([TREE] + rest)
    env[TREE_ENV] = TREE
    env.update(extra)
    return env


#: Prefix for a child SCRIPT or ``-c`` code that imports ``lumenairy``:
#: imports it, prints ``LUMENAIRY_FILE <file>`` and exits 3 unless the file
#: lies inside ``LUMEN_TEST_TREE`` (set by :func:`tree_child_env`).  Needs
#: nothing from ``tests`` on the child's path.  It also runs in every
#: ``spawn`` worker that re-executes the child's ``__main__``.
CHILD_TREE_IMPORT = (
    "import os as _gt_os, sys as _gt_sys\n"
    "import lumenairy as _gt_la\n"
    "_gt_t = _gt_os.environ.get('" + TREE_ENV + "', '')\n"
    "_gt_f = _gt_os.path.normcase(_gt_os.path.realpath(_gt_la.__file__))\n"
    "_gt_r = (_gt_os.path.normcase(_gt_os.path.realpath(_gt_t)).rstrip(_gt_os.sep)\n"
    "         + _gt_os.sep) if _gt_t else ''\n"
    "print('LUMENAIRY_FILE', _gt_la.__file__, flush=True)\n"
    "if not (_gt_r and _gt_f.startswith(_gt_r)):\n"
    "    print('LUMENAIRY_FOREIGN', _gt_la.__file__, 'tree', _gt_t, flush=True)\n"
    "    _gt_sys.exit(3)\n")


def fresh_child_import(attrs=(), timeout=300.0):
    """``import lumenairy`` in a FRESH interpreter (the tree first on its
    path) and report ``{'file': ..., 'has': {name: bool}}``.  For import
    smoke tests: re-executing the package inside the shared test process
    (``importlib.reload``) rebinds the package object every test holds --
    and, with another checkout first on ``sys.path``, rebinds it to THAT
    checkout -- so a fresh import is checked in a child instead."""
    import json
    import subprocess
    code = ('import json, sys\n'
            'import lumenairy\n'
            'print(json.dumps({"file": lumenairy.__file__, "has": '
            '{a: hasattr(lumenairy, a) for a in sys.argv[1:]}}))\n')
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(
        [TREE] + [p for p in (env.get('PYTHONPATH') or '').split(os.pathsep) if p])
    env[TREE_ENV] = TREE
    r = subprocess.run([sys.executable, '-c', code, *attrs], cwd=TREE, env=env,
                       capture_output=True, text=True, stdin=subprocess.DEVNULL,
                       timeout=timeout)
    if r.returncode != 0:
        raise AssertionError(f'fresh import failed (rc {r.returncode}):\n'
                             f'{r.stdout[-2000:]}\n{r.stderr[-4000:]}')
    return json.loads(r.stdout.strip().splitlines()[-1])


def _spawned_child_report():
    """Runs IN the spawned child: import lumenairy, report where from."""
    out = {'pid': os.getpid(), 'sys_path_head': list(sys.path[:4])}
    try:
        import lumenairy
        out['file'] = lumenairy.__file__
    except Exception as exc:                           # noqa: BLE001
        out['error'] = f'import lumenairy failed: {exc!r}'
    return out


def spawned_child_report(timeout=300.0):
    """Start ONE ``spawn`` child (the start method every library pool uses;
    it inherits this process's ``sys.path``) and return what it imported."""
    import multiprocessing as mp
    try:
        with mp.get_context('spawn').Pool(1) as pool:
            return pool.apply_async(_spawned_child_report).get(timeout=timeout)
    except Exception as exc:                           # noqa: BLE001
        return {'error': f'the spawned child did not report: {exc!r}'}


# ---------------------------------------------------------------------------
# runner import helper (for tests that use a design runner of THIS tree)
# ---------------------------------------------------------------------------
def tree_path(*parts):
    return os.path.join(TREE, *parts)


# The local design data: ONE rule, in tests/support/design_data.py
# (``LUMENAIRY_PRIVATE_DESIGNS`` or None; no walk-up from the tree).
from tests.support.design_data import design_data_path, design_data_root  # noqa: E402,F401


def import_tree_module(name, directory):
    """Import module ``name`` from ``directory`` (which must lie in the tree
    under test) with ``sys.path`` and ``LUMENAIRY_ROOT`` restored afterwards,
    whatever the module's import did to them.  Refuses a module of that name
    already imported from somewhere else."""
    if not inside(directory, TREE):
        raise ImportError(f'{directory} is not inside the tree under test {TREE}')
    mod = sys.modules.get(name)
    if mod is not None:
        f = getattr(mod, '__file__', None)
        if not (f and same_path(os.path.dirname(f), directory)):
            raise ImportError(f'{name} is already imported from {f}, not from '
                              f'{directory}')
        return mod
    saved_path = list(sys.path)
    saved_env = {k: os.environ.get(k) for k in ('LUMENAIRY_ROOT', 'PYTHONPATH')}
    try:
        sys.path.insert(0, directory)
        return importlib.import_module(name)
    finally:
        sys.path[:] = saved_path
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        _STATE['key'] = None


# ---------------------------------------------------------------------------
# installation, audit hook, pytest wiring
# ---------------------------------------------------------------------------
def _describe(event, args):
    try:
        if event == 'subprocess.Popen':
            cmd = args[1]
        elif event == '_winapi.CreateProcess':
            cmd = args[1] or args[0]
        else:
            cmd = args[0] if args else ''
        if isinstance(cmd, (list, tuple)):
            cmd = ' '.join(str(c) for c in cmd)
        return str(cmd)[:200]
    except Exception:                                  # noqa: BLE001
        return '?'


def _audit(event, args):
    if event not in _PROCESS_EVENTS:
        return
    try:
        with _LOCK:             # re-entrant; nothing under it starts a process
            # the in-process state is reported per test, not per child
            f = _not_inproc(current_findings())
            if not f:
                return
            tid = os.environ.get('PYTEST_CURRENT_TEST', '<outside a test>')
            rec = (tid, event, _describe(event, args), tuple(f))
            v = _STATE['violations']
            # one record per (test, state) since the last report
            if not any(r[0] == rec[0] and r[3] == rec[3]
                       for r in v[_STATE['reported']:]):
                v.append(rec)
    except Exception:                                  # noqa: BLE001
        pass                    # an audit hook must never break the caller


def install():
    """Export ``LUMEN_TEST_TREE``, install the process-creation audit hook,
    and record any foreign state present at start-up.  Idempotent."""
    if _STATE['installed']:
        return
    _STATE['installed'] = True
    os.environ[TREE_ENV] = TREE
    f = _not_inproc(current_findings()) + _take_new_inprocess()
    if f:
        _STATE['pending'].append('present when the session started: '
                                 + '; '.join(f))
        remove_foreign()
    sys.addaudithook(_audit)


def report_header_lines():
    mod = sys.modules.get('lumenairy')
    f = getattr(mod, '__file__', None) if mod is not None else None
    return [f'lumenairy (parent): {f or "not imported yet"}; tree under test: '
            f'{TREE}']


def _format_violation(rec):
    tid, event, cmd, f = rec
    return (f'a child process was started by {tid} ({event}: {cmd}) while: '
            + '; '.join(f))


def _fail(lines):
    pytest.fail('FOREIGN LUMENAIRY REACHABLE (tests/support/syspath_guard.py):'
                '\n  ' + '\n  '.join(lines), pytrace=False)


def _take_unreported_violations():
    """Every recorded child start not yet part of a failure (including those
    recorded between modules, e.g. during collection), marked reported."""
    with _LOCK:
        v = _STATE['violations']
        new = v[_STATE['reported']:]
        _STATE['reported'] = len(v)
    return [_format_violation(r) for r in new]


def _take_new_inprocess():
    """:func:`inprocess_findings` not yet part of a failure, marked reported
    (the package object cannot be put back, so each line is reported once)."""
    new = [x for x in inprocess_findings() if x not in _STATE['inproc_reported']]
    _STATE['inproc_reported'].update(new)
    return new


def pytest_configure(config):              # plugin mode (-p); conftest calls install()
    install()


def pytest_report_header(config):          # plugin mode only (conftest has its own)
    return report_header_lines()


def pytest_collectreport(report):
    """Attribute an import-time insert to the node whose collection made it."""
    f = _not_inproc(current_findings()) + _take_new_inprocess()
    if f:
        _STATE['pending'].append(f'added while collecting {report.nodeid or "<root>"}: '
                                 + '; '.join(f))
        remove_foreign()


@pytest.fixture(autouse=True, scope='module')
def _module_foreign_library_guard(request):
    """Fail the module that leaves a foreign ``lumenairy`` reachable, or in
    which a child process started while one was (see the module docstring)."""
    yield
    lines = []
    if _STATE['pending']:
        lines += _STATE['pending']
        _STATE['pending'] = []
    f = _not_inproc(current_findings())     # in-process: per test (below)
    if f:
        lines.append(f'module {request.module.__name__} left: ' + '; '.join(f))
        remove_foreign()
    lines += _take_unreported_violations()
    if lines:
        _fail(lines)


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item, nextitem):
    """The in-process check, after the test's fixtures are torn down: fail
    the test in which this process's ``lumenairy`` (package or a sub-module)
    left the tree, as a teardown error of that test."""
    res = yield
    new = _take_new_inprocess()
    if new:
        _fail([f'in-process, during {item.nodeid}: ' + x for x in new])
    return res


@pytest.fixture(autouse=True, scope='session')
def _session_foreign_library_guard():
    """Session end: the state once more, and one spawned child's import."""
    yield
    lines = list(_STATE['pending'])
    _STATE['pending'] = []
    f = _not_inproc(current_findings())
    if f:
        lines.append('at session end: ' + '; '.join(f))
    lines += ['in-process, at session end: ' + x for x in _take_new_inprocess()]
    rep = spawned_child_report()
    _STATE['child'] = rep
    if f:
        remove_foreign()
    lines += _take_unreported_violations()
    if rep.get('error'):
        lines.append(f'session-end child check: {rep["error"]}')
    elif not inside(rep.get('file'), TREE):
        lines.append(f'a spawned child imported lumenairy from {rep.get("file")} '
                     f'(sys.path head {rep.get("sys_path_head")}), not from '
                     f'the tree under test {TREE}')
    if lines:
        _fail(lines)


def pytest_sessionfinish(session, exitstatus):
    """Last resort: anything no fixture reported (no test of the module ran
    its setup -- all skipped or deselected, ``--collect-only`` -- or a child
    started after the session fixture) fails the run's exit status and is
    printed in the terminal summary.  An xdist worker hands its lines and its
    child report to the controller."""
    lines = list(_STATE['pending'])
    _STATE['pending'] = []
    lines += _take_unreported_violations()
    f = _not_inproc(current_findings())
    if f:
        lines.append('at session finish: ' + '; '.join(f))
        remove_foreign()
    lines += ['in-process, at session finish: ' + x for x in _take_new_inprocess()]
    _STATE['unreported'] += lines
    wo = getattr(session.config, 'workeroutput', None)
    if wo is not None:
        wo['lumen_syspath_guard_unreported'] = list(lines)
        if _STATE['child'] is not None:
            wo['lumen_syspath_guard_child'] = dict(_STATE['child'])
    _fail_exit_status(session)


def _fail_exit_status(session):
    if _STATE['unreported'] and session.exitstatus in (
            pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):      # pytest-xdist controller only
    wo = getattr(node, 'workeroutput', {}) or {}
    wid = getattr(getattr(node, 'gateway', None), 'id', '?')
    rep = wo.get('lumen_syspath_guard_child')
    if rep is not None:
        _STATE['workers'][wid] = rep
    _STATE['unreported'] += [f'[{wid}] {ln}'
                             for ln in wo.get('lumen_syspath_guard_unreported') or []]


def pytest_terminal_summary(terminalreporter):
    for ln in _STATE['unreported']:
        terminalreporter.write_line(
            'syspath guard: FOREIGN LUMENAIRY REACHABLE, not reported by any '
            'test, FAILING THE RUN: ' + ln, red=True)
    reps = dict(_STATE['workers'])
    if _STATE['child'] is not None:
        reps['main'] = _STATE['child']
    for line in report_header_lines():
        terminalreporter.write_line('syspath guard: ' + line)
    for wid, rep in sorted(reps.items()):
        what = rep.get('file') or rep.get('error')
        ok = (not rep.get('error')) and inside(rep.get('file'), TREE)
        terminalreporter.write_line(
            f'syspath guard: spawned child ({wid}) imported lumenairy from: '
            f'{what} [{"inside" if ok else "OUTSIDE"} the tree]',
            red=not ok)
