"""The foreign-library guard (tests/support/syspath_guard.py) trips.

Two test modules once put another checkout's design runner on ``sys.path``;
importing it put that checkout's library root in front, and every spawn child
started later in the session imported the OTHER library (a pool worker failed
on a name it lacks, another hung for its 300 s timeout).  The guard fails the
module that leaves a foreign ``lumenairy`` reachable, records children started
while one is, and has one spawned child report its import at session end.

Nothing here pollutes this session: the detector is exercised on explicit
path lists and environments, the child-side check and the end-to-end run in
separate interpreters, and every fake library lives under ``tmp_path``.
"""
import os
import subprocess
import sys
import textwrap

import pytest

import lumenairy as la
from tests.support import syspath_guard as G


def _fake_root(base, name='other_checkout', body='WHO = "fake"\n'):
    """A folder that holds a minimal foreign ``lumenairy`` package."""
    root = base / name
    (root / 'lumenairy').mkdir(parents=True)
    (root / 'lumenairy' / '__init__.py').write_text(body)
    return root


def _child_env(**extra):
    env = {k: v for k, v in os.environ.items()
           if k not in ('PYTHONPATH', 'LUMENAIRY_ROOT')}
    env['MPLBACKEND'] = 'Agg'
    env.update(extra)
    return env


def test_the_live_session_is_clean_and_on_this_tree():
    assert G.inside(la.__file__, G.TREE), la.__file__
    assert os.environ.get(G.TREE_ENV) == G.TREE
    assert G.findings() == [], G.findings()


def test_a_foreign_root_on_the_path_is_reported_and_the_tree_is_not(tmp_path):
    fake = _fake_root(tmp_path)
    paths = [G.TREE, str(fake)] + [p for p in sys.path if p and p != G.TREE]
    f = G.findings(paths=paths, environ={}, modules={})
    assert len(f) == 1 and str(fake) in f[0] and 'foreign lumenairy' in f[0], f
    # the tree alone is clean, and a folder without the package is ignored
    assert G.findings(paths=[G.TREE, str(tmp_path)], environ={}, modules={}) == []


def test_a_foreign_root_in_front_of_the_tree_is_reported(tmp_path):
    fake = _fake_root(tmp_path)
    f = G.findings(paths=[str(fake), G.TREE], environ={}, modules={})
    assert any(str(fake) in x for x in f), f
    assert G.lumenairy_origin([str(fake), G.TREE]).startswith(str(fake))


def test_a_path_without_any_lumenairy_is_reported(tmp_path):
    f = G.findings(paths=[str(tmp_path)], environ={}, modules={})
    assert len(f) == 1 and 'does not resolve through sys.path' in f[0], f


def test_the_environment_a_child_inherits_is_checked(tmp_path):
    fake = _fake_root(tmp_path)
    env = {'LUMENAIRY_ROOT': str(fake),
           'PYTHONPATH': os.pathsep.join([str(fake), G.TREE])}
    f = G.findings(paths=[G.TREE], environ=env, modules={})
    assert any(x.startswith('LUMENAIRY_ROOT=') for x in f), f
    assert any(x.startswith('PYTHONPATH entry') for x in f), f
    ok = {'LUMENAIRY_ROOT': G.TREE, 'PYTHONPATH': G.TREE}
    assert G.findings(paths=[G.TREE], environ=ok, modules={}) == []


def test_a_foreign_module_in_this_process_is_reported(tmp_path):
    class _M:
        __file__ = str(tmp_path / 'lumenairy' / '__init__.py')
    f = G.findings(paths=[G.TREE], environ={}, modules={'lumenairy': _M})
    assert len(f) == 1 and 'this process imported lumenairy' in f[0], f


def test_import_tree_module_restores_the_path_and_refuses_another_copy(
        tmp_path, monkeypatch):
    """A runner that edits sys.path and LUMENAIRY_ROOT at import (as the
    design runners do) leaves neither changed; a runner outside the tree, or
    a same-named module already imported from elsewhere, is refused."""
    name = '_sg_probe_runner'
    d = tmp_path / 'runner'
    d.mkdir()
    (d / f'{name}.py').write_text(textwrap.dedent('''
        import os, sys
        sys.path.insert(0, %r)
        os.environ['LUMENAIRY_ROOT'] = %r
        X = 7
    ''' % (str(tmp_path), str(tmp_path))))
    other = tmp_path / 'other'
    other.mkdir()
    before = list(sys.path)
    had = os.environ.get('LUMENAIRY_ROOT')
    sys.modules.pop(name, None)
    # outside the tree under test: refused before anything is imported
    with pytest.raises(ImportError, match='not inside the tree'):
        G.import_tree_module(name, str(d))
    assert name not in sys.modules and sys.path == before
    # treat tmp_path as the tree: the import's own edits are undone
    monkeypatch.setattr(G, 'TREE', str(tmp_path))
    try:
        m = G.import_tree_module(name, str(d))
        assert m.X == 7
        assert sys.path == before, (sys.path[:3], before[:3])
        assert os.environ.get('LUMENAIRY_ROOT') == had
        assert G.import_tree_module(name, str(d)) is m          # cached
        with pytest.raises(ImportError, match='already imported'):
            G.import_tree_module(name, str(other))
    finally:
        sys.modules.pop(name, None)
    monkeypatch.undo()
    assert G.findings() == []


def test_the_child_side_check_fails_outside_the_tree_however_it_resolved(tmp_path):
    fake = _fake_root(tmp_path, body='__version__ = "fake"\n')
    # (1) resolved through PYTHONPATH
    env = _child_env(PYTHONPATH=str(fake), **{G.TREE_ENV: G.TREE})
    r = subprocess.run([sys.executable, '-c', G.CHILD_CHECK_CODE], env=env,
                       cwd=str(tmp_path), capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, timeout=120)
    assert r.returncode == 3, (r.returncode, r.stdout, r.stderr)
    assert str(fake) in r.stdout, r.stdout
    # (2) resolved by a meta-path finder (the shape of an editable install
    # that maps the name to another checkout), ahead of every other finder
    code = textwrap.dedent('''
        import importlib.abc, importlib.util, sys
        _target = sys.argv[1]
        class F(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == 'lumenairy':
                    return importlib.util.spec_from_file_location(
                        name, _target, submodule_search_locations=[])
        sys.meta_path.insert(0, F())
        sys.argv = sys.argv[:1]
    ''') + G.CHILD_CHECK_CODE
    env = _child_env(**{G.TREE_ENV: G.TREE})
    r = subprocess.run([sys.executable, '-c', code,
                        str(fake / 'lumenairy' / '__init__.py')], env=env,
                       cwd=str(tmp_path), capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, timeout=120)
    assert r.returncode == 3, (r.returncode, r.stdout, r.stderr)
    # (3) the helper raises in-process for a foreign module object
    class _M:
        __file__ = str(fake / 'lumenairy' / '__init__.py')
    with pytest.raises(RuntimeError, match='not from the tree under test'):
        G.check_lumenairy_in_tree(_M)
    assert G.check_lumenairy_in_tree(la) == la.__file__


def test_a_child_started_with_tree_child_env_imports_the_tree(tmp_path):
    """A child INTERPRETER (``sys.executable`` script, started outside the
    tree) imports the tree's library through ``tree_child_env`` alone -- not
    through the cwd and not through an installed package -- even when another
    checkout is on the inherited ``PYTHONPATH``; CHILD_TREE_IMPORT says where
    from."""
    fake = _fake_root(tmp_path, body='__version__ = "fake"\n')
    script = tmp_path / 'child.py'
    script.write_text(G.CHILD_TREE_IMPORT + 'print("DONE")\n')
    base = _child_env(PYTHONPATH=str(fake))
    env = G.tree_child_env(base, MPLBACKEND='Agg')
    assert env['PYTHONPATH'].split(os.pathsep)[0] == G.TREE
    assert env[G.TREE_ENV] == G.TREE and env['MPLBACKEND'] == 'Agg'
    assert str(fake) in env['PYTHONPATH']               # kept, but behind
    r = subprocess.run([sys.executable, str(script)], env=env,
                       cwd=str(tmp_path), capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, timeout=300)
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
    files = [ln.split(' ', 1)[1] for ln in r.stdout.splitlines()
             if ln.startswith('LUMENAIRY_FILE ')]
    assert len(files) == 1 and G.inside(files[0], G.TREE), r.stdout
    assert r.stdout.strip().endswith('DONE')


def test_child_tree_import_refuses_a_library_outside_the_tree(tmp_path):
    """The prefix exits 3 (and never reaches the child's own code) when the
    child resolved another checkout's ``lumenairy``."""
    fake = _fake_root(tmp_path, body='__version__ = "fake"\n')
    script = tmp_path / 'child.py'
    script.write_text(G.CHILD_TREE_IMPORT + 'print("DONE")\n')
    env = _child_env(PYTHONPATH=str(fake), **{G.TREE_ENV: G.TREE})
    r = subprocess.run([sys.executable, str(script)], env=env,
                       cwd=str(tmp_path), capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, timeout=120)
    assert r.returncode == 3, (r.returncode, r.stdout, r.stderr)
    assert 'LUMENAIRY_FOREIGN' in r.stdout and str(fake) in r.stdout
    assert 'DONE' not in r.stdout


_POLLUTE_AT_IMPORT = '''
import sys
sys.path.insert(0, {fake!r})


def test_a():
    pass
'''

_POLLUTE_IN_A_TEST = '''
import subprocess
import sys


def test_leaves_a_foreign_root_and_starts_a_child():
    sys.path.insert(0, {fake!r})
    subprocess.run([sys.executable, '-c', 'pass'], check=True,
                   stdin=subprocess.DEVNULL, timeout=120)


def test_after_it_in_the_same_module():
    pass
'''

_CLEAN = '''
import sys


def test_clean():
    assert {fake!r} not in sys.path
'''


def _run_guarded_pytest(proj, *extra):
    """pytest in a separate interpreter with the guard as its only plugin."""
    env = _child_env(PYTHONPATH=G.TREE)
    env.pop(G.TREE_ENV, None)
    return subprocess.run(
        [sys.executable, '-m', 'pytest', '-p', 'tests.support.syspath_guard',
         '-p', 'no:cacheprovider', '-p', 'no:randomly', '-q', '-rfE',
         '--rootdir', str(proj), '-o', 'addopts=', *extra, str(proj)],
        cwd=str(proj), env=env, capture_output=True, text=True,
        stdin=subprocess.DEVNULL, timeout=600)


def test_the_guard_fails_the_polluting_modules_end_to_end(tmp_path):
    """A separate pytest run with the guard as its only plugin: a module that
    inserts a foreign root at import and one that inserts it in a test (and
    starts a child) each get an ERROR naming them; the clean module after them
    passes; the session-end child imports the tree's lumenairy."""
    fake = _fake_root(tmp_path / 'outside')
    proj = tmp_path / 'proj'
    proj.mkdir()
    (proj / 'test_m1_import.py').write_text(_POLLUTE_AT_IMPORT.format(fake=str(fake)))
    (proj / 'test_m2_runtime.py').write_text(_POLLUTE_IN_A_TEST.format(fake=str(fake)))
    (proj / 'test_m3_clean.py').write_text(_CLEAN.format(fake=str(fake)))
    r = _run_guarded_pytest(proj)
    out = r.stdout + r.stderr
    assert r.returncode == 1, out
    assert 'FOREIGN LUMENAIRY REACHABLE' in out, out
    assert 'added while collecting test_m1_import.py' in out, out
    assert 'module test_m2_runtime left' in out, out
    assert ('a child process was started by test_m2_runtime.py::'
            'test_leaves_a_foreign_root_and_starts_a_child') in out, out
    # exactly the two polluting modules error; every test itself passed
    assert '4 passed' in out and '2 errors' in out, out
    assert 'ERROR test_m3_clean' not in out, out
    # the session-end child imported the tree's library, and says so
    want = 'syspath guard: spawned child (main) imported lumenairy from: '
    line = next((ln for ln in out.splitlines() if want in ln), None)
    assert line is not None and '[inside the tree]' in line, out
    assert G.inside(line.split(want, 1)[1].split(' [', 1)[0], G.TREE), line


def test_the_in_process_package_and_its_sub_modules_are_checked(tmp_path):
    """The package file, every ``__path__`` entry and every imported
    sub-module of THIS process must lie in the tree."""
    import types
    fake = _fake_root(tmp_path)
    pkg = types.ModuleType('lumenairy')
    pkg.__file__ = os.path.join(G.TREE, 'lumenairy', '__init__.py')
    pkg.__path__ = [os.path.join(G.TREE, 'lumenairy')]
    sub = types.ModuleType('lumenairy.sub')
    sub.__file__ = os.path.join(G.TREE, 'lumenairy', 'sub.py')
    assert G.inprocess_findings(modules={'lumenairy': pkg, 'lumenairy.sub': sub}) == []
    pkg.__path__ = [str(fake / 'lumenairy')]
    sub.__file__ = str(fake / 'lumenairy' / 'sub.py')
    f = G.inprocess_findings(modules={'lumenairy': pkg, 'lumenairy.sub': sub})
    assert len(f) == 2, f
    assert any('lumenairy.__path__ holds' in x for x in f), f
    assert any(x.startswith('sub-module lumenairy.sub was loaded from') for x in f), f
    pkg.__file__ = str(fake / 'lumenairy' / '__init__.py')
    f = G.inprocess_findings(modules={'lumenairy': pkg})
    assert any(x.startswith('this process imported lumenairy from') for x in f), f
    # the live process is clean
    assert G.inprocess_findings() == [], G.inprocess_findings()


_RELOAD_FROM_ANOTHER_CHECKOUT = '''
import importlib
import sys

import lumenairy


def test_reload_with_another_checkout_first():
    sys.path.insert(0, {fake!r})
    try:
        importlib.reload(lumenairy)
    finally:
        sys.path.remove({fake!r})   # the PATH is clean again; the package is not
'''

_LATER_SUB_MODULE_IMPORT = '''
import importlib


def test_imports_a_sub_module_after_the_reload():
    importlib.import_module('lumenairy.extra')


def test_after_it_nothing_new():
    pass
'''


def test_the_guard_names_the_test_whose_reload_left_the_tree(tmp_path):
    """IN-PROCESS case, separate interpreter: a test reloads ``lumenairy``
    with another checkout first on ``sys.path`` (the path is restored, the
    shared package object is not).  The guard fails THAT test (a teardown
    error naming it), then the later test that imports a sub-module through
    the rebound package, and nothing after; the session-end child still
    imports the tree.  At 44b81ed9 the reload was reported only at the
    module's teardown under the module's name, and the sub-module not at
    all, so this test fails there."""
    fake = _fake_root(tmp_path / 'outside', body='WHO = "fake"\n')
    (fake / 'lumenairy' / 'extra.py').write_text('X = 1\n')
    proj = tmp_path / 'proj'
    proj.mkdir()
    (proj / 'test_r1_reload.py').write_text(
        _RELOAD_FROM_ANOTHER_CHECKOUT.format(fake=str(fake)))
    (proj / 'test_r2_later.py').write_text(_LATER_SUB_MODULE_IMPORT)
    r = _run_guarded_pytest(proj)
    out = r.stdout + r.stderr
    assert r.returncode == 1, out
    assert ('in-process, during test_r1_reload.py::'
            'test_reload_with_another_checkout_first: this process imported '
            'lumenairy from ' + str(fake)) in out, out
    assert ('in-process, during test_r2_later.py::'
            'test_imports_a_sub_module_after_the_reload: sub-module '
            'lumenairy.extra was loaded from ' + str(fake)) in out, out
    assert 'ERROR test_r1_reload.py::test_reload_with_another_checkout_first' in out, out
    assert 'ERROR test_r2_later.py::test_imports_a_sub_module_after_the_reload' in out, out
    assert '3 passed' in out and '2 errors' in out, out
    want = 'syspath guard: spawned child (main) imported lumenairy from: '
    line = next((ln for ln in out.splitlines() if want in ln), None)
    assert line is not None and '[inside the tree]' in line, out


def test_import_smoke_checks_use_a_fresh_child_not_a_reload():
    """The import smoke tests import in a child interpreter (they used to
    ``importlib.reload`` the package every test shares)."""
    rep = G.fresh_child_import(('get_glass_index', 'no_such_name_here'))
    assert G.inside(rep['file'], G.TREE), rep
    assert rep['has'] == {'get_glass_index': True, 'no_such_name_here': False}, rep
    import pathlib
    for f in ('test_v4_16_1_agent_d.py', 'test_v4_15_5_agent_b.py'):
        src = (pathlib.Path(__file__).parent / f).read_text(encoding='utf-8')
        assert 'importlib.reload(lumenairy)' not in src, f


_POLLUTE_AT_IMPORT_ALL_SKIPPED = '''
import sys

import pytest

sys.path.insert(0, {fake!r})
pytestmark = pytest.mark.skip(reason='no test of this module runs its setup')


def test_a():
    pass
'''


@pytest.mark.parametrize('extra', [(), ('--collect-only',)],
                         ids=['all-skipped', 'collect-only'])
def test_the_guard_fails_the_run_when_no_fixture_reports(tmp_path, extra):
    """A polluting module whose tests never run their setup (all skipped; or
    a --collect-only run) gives no fixture a chance to fail: the session
    still exits non-zero and the summary names the module."""
    fake = _fake_root(tmp_path / 'outside')
    proj = tmp_path / 'proj'
    proj.mkdir()
    (proj / 'test_m1_skipped.py').write_text(
        _POLLUTE_AT_IMPORT_ALL_SKIPPED.format(fake=str(fake)))
    r = _run_guarded_pytest(proj, *extra)
    out = r.stdout + r.stderr
    assert r.returncode == 1, out
    line = next((ln for ln in out.splitlines()
                 if 'not reported by any test, FAILING THE RUN' in ln), None)
    assert line is not None, out
    assert 'added while collecting test_m1_skipped.py' in line, line
    assert str(fake) in line, line
