"""numba's on-disk compile cache is machine-local (``lumenairy/_numba_cache.py``).

What is pinned here, each in a CHILD process with a clean environment (no
``NUMBA_CACHE_DIR``, the per-user cache root pointed at ``tmp_path``):

* ``import lumenairy`` points numba at the machine-local default whether numba
  was imported BEFORE or AFTER lumenairy, and a lumenairy kernel's cache
  locator follows it (the lazy kernels decorate after the import);
* a caller's ``NUMBA_CACHE_DIR`` and ``numba.config.CACHE_DIR`` are never
  overridden; ``LUMENAIRY_NUMBA_CACHE=package`` keeps numba's default;
* the default is keyed by the package path (two trees, two directories);
* FOREIGN KERNELS: an index entry written for another CPU (or a stale index)
  makes numba RECOMPILE -- exit 0, right answer -- never load the planted
  payload.  What makes an index stale depends on numba's source-stamp layout
  (``_STAMP_LAYOUTS``: the source mtime and size up to numba 0.65, a hash of
  the source contents in numba 0.68), so the file-sync case -- a source mtime
  truncated to whole seconds -- recompiles under the first and is a correct
  cache hit under the second; both are pinned.  numba does NOT check a
  payload against its index entry (premise test below: a payload swapped
  under a matching entry is loaded as is; with a payload built for an
  instruction set the CPU lacks
  that is an illegal-instruction crash, reproduced by hand on a znver3 box
  with an AVX-512 build, exit 0xC000001D).  That is why the protection is the
  location: two machines ("boxes") with their own cache roots never see each
  other's files;
* the numerics record carries the location (``'numba_cache'``, resources
  tier) and the cache key does not.

The children compile a 5-line kernel from a module written to ``tmp_path``
(about a second each), not a lumenairy kernel, except where a lumenairy
kernel's locator is read (no compilation).
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import shutil
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip('numba')

import lumenairy  # noqa: E402
from lumenairy import _fingerprint as F  # noqa: E402
from lumenairy import _numba_cache as NC  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
PKG = os.path.join(REPO, 'lumenairy')

KERNEL_SRC = textwrap.dedent('''
    import numba


    @numba.njit(cache=True)
    def f(x):
        s = 0.0
        for i in range(x.shape[0]):
            s += x[i] * x[i] + 0.5 * x[i]
        return s
''')
#: sum(x^2 + x/2) for x = 1..100
EXPECTED = 338350.0 + 0.5 * 5050.0

#: Child: compile / load the kernel; report result, cache hits / misses and
#: the cache path numba chose.  argv: kernel source dir.
KERNEL_CHILD = textwrap.dedent('''
    import json, sys
    sys.path.insert(0, sys.argv[1])
    import numpy as np
    import nbk_mod
    r = nbk_mod.f(np.arange(1.0, 101.0))
    st = nbk_mod.f.stats
    print('JSON ' + json.dumps({
        'result': float(r),
        'hits': int(sum(st.cache_hits.values())),
        'misses': int(sum(st.cache_misses.values())),
        'cache_path': nbk_mod.f._cache.cache_path}))
''')


def _clean_env(root, **extra):
    """The test process's environment minus every numba-cache setting, with
    the per-user cache root of this platform pointed at ``root``."""
    env = dict(os.environ)
    for v in (NC.NUMBA_ENV, NC.DEFAULTED_ENV, NC.OPT_OUT_ENV,
              'NUMBA_CPU_NAME', 'NUMBA_CPU_FEATURES'):
        env.pop(v, None)
    env['LOCALAPPDATA'] = str(root)          # Windows
    env['XDG_CACHE_HOME'] = str(root)        # Linux and others
    if sys.platform == 'darwin':
        env['HOME'] = str(root)
    env['PYTHONPATH'] = REPO + os.pathsep + env.get('PYTHONPATH', '')
    env['MPLBACKEND'] = 'Agg'
    env.update(extra)
    return env


def _run(args, env, cwd, timeout=600):
    p = subprocess.run([sys.executable, *args], env=env, cwd=str(cwd),
                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, text=True, timeout=timeout)
    lines = [ln[5:] for ln in p.stdout.splitlines() if ln.startswith('JSON ')]
    return p.returncode, (json.loads(lines[-1]) if lines else None), p.stderr


@pytest.fixture
def kernel(tmp_path):
    """``(source_dir, child_script)``: the kernel module and the child."""
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'nbk_mod.py').write_text(KERNEL_SRC, encoding='ascii')
    child = tmp_path / 'child.py'
    child.write_text(KERNEL_CHILD, encoding='ascii')
    return src, child


def _kernel_run(kernel, cache_dir, cwd, **extra):
    src, child = kernel
    env = _clean_env(cwd, **extra)
    env[NC.NUMBA_ENV] = str(cache_dir)
    rc, out, err = _run([str(child), str(src)], env, cwd)
    assert rc == 0, f'child exited {rc} (a planted kernel was run?): {err[-800:]}'
    assert out is not None, err[-800:]
    return out


def _files(cache_dir):
    return sorted(glob.glob(os.path.join(str(cache_dir), '*', '*.nb[ic]')))


def _read(path):
    with open(path, 'rb') as fh:
        return fh.read()


def _snapshot(cache_dir):
    return {p: (os.stat(p).st_mtime_ns, _read(p)) for p in _files(cache_dir)}


# ---------------------------------------------------------------------------
# import lumenairy applies the default, in both import orders
# ---------------------------------------------------------------------------
IMPORT_CHILD = textwrap.dedent('''
    import json, os, sys
    order, src = sys.argv[1], sys.argv[2]
    if order == 'numba-first':
        import numba
        from numba.core import config
        assert config.CACHE_DIR == '', config.CACHE_DIR
        import lumenairy
    else:
        import lumenairy
        import numba
        from numba.core import config
    from lumenairy import _numba_cache as NC
    from lumenairy.elements import _lens_traced as LT
    k = LT._get_cheb2d_val_grad_numba()       # decorated, not compiled
    sys.path.insert(0, src)
    import numpy as np
    import nbk_mod
    r = nbk_mod.f(np.arange(1.0, 101.0))
    print('JSON ' + json.dumps({
        'expected': NC.default_cache_dir(),
        'env': os.environ.get('NUMBA_CACHE_DIR'),
        'config': config.CACHE_DIR,
        'state': NC.cache_state(),
        'lumenairy_kernel_cache_path': k._cache.cache_path,
        'kernel_cache_path': nbk_mod.f._cache.cache_path,
        'result': float(r)}))
''')


@pytest.mark.parametrize('order', ['lumenairy-first', 'numba-first'])
def test_import_lumenairy_points_numba_at_the_local_cache(order, tmp_path,
                                                          kernel):
    child = tmp_path / 'import_child.py'
    child.write_text(IMPORT_CHILD, encoding='ascii')
    rc, out, err = _run([str(child), order, str(kernel[0])],
                        _clean_env(tmp_path), tmp_path)
    assert rc == 0 and out is not None, err[-1500:]
    exp = out['expected']
    assert os.path.normcase(exp).startswith(os.path.normcase(str(tmp_path)))
    assert out['env'] == exp and out['config'] == exp
    assert out['state'] == {'dir': exp, 'source': 'lumenairy-default',
                            'defaulted': True, 'on_disk': True, 'reason': ''}
    for key in ('lumenairy_kernel_cache_path', 'kernel_cache_path'):
        assert os.path.normcase(out[key]).startswith(os.path.normcase(exp)), (
            key, out[key], exp)
    assert out['result'] == EXPECTED
    # the compiled kernel landed in the local directory, not next to the
    # source
    assert _files(exp)
    assert not glob.glob(str(kernel[0] / '__pycache__' / '*.nb[ic]'))


#: numba imported first and configured IN CODE (not through the environment):
#: ``import lumenairy`` must move the cache directory and nothing else, and a
#: later compilation (numba's compiler re-reads ``NUMBA_*`` first) must not
#: undo the program's settings either.
PROGRAM_CONFIG_CHILD = textwrap.dedent('''
    import json, os, sys
    src = sys.argv[1]
    import numba
    from numba.core import config
    config.THREADING_LAYER = 'workqueue'
    config.BOUNDSCHECK = 1
    config.OPT = config._process_opt_level('1')   # numba's own OPT type

    def settings():
        return {'THREADING_LAYER': config.THREADING_LAYER,
                'BOUNDSCHECK': config.BOUNDSCHECK, 'OPT': int(config.OPT)}

    import lumenairy
    from lumenairy import _numba_cache as NC
    after_import = settings()
    sys.path.insert(0, src)
    import numpy as np
    import nbk_mod                      # decorated AFTER import lumenairy
    r = nbk_mod.f(np.arange(1.0, 101.0))
    print('JSON ' + json.dumps({
        'after_import': after_import, 'after_compile': settings(),
        'expected': NC.default_cache_dir(), 'config_dir': config.CACHE_DIR,
        'kernel_cache_path': nbk_mod.f._cache.cache_path,
        'result': float(r)}))
''')


def test_numba_first_program_settings_survive_import_and_compile(tmp_path,
                                                                 kernel):
    child = tmp_path / 'program_config_child.py'
    child.write_text(PROGRAM_CONFIG_CHILD, encoding='ascii')
    rc, out, err = _run([str(child), str(kernel[0])], _clean_env(tmp_path),
                        tmp_path)
    assert rc == 0 and out is not None, err[-1500:]
    want = {'THREADING_LAYER': 'workqueue', 'BOUNDSCHECK': 1, 'OPT': 1}
    assert out['after_import'] == want
    assert out['after_compile'] == want
    exp = out['expected']
    assert out['config_dir'] == exp
    assert os.path.normcase(out['kernel_cache_path']).startswith(
        os.path.normcase(exp))
    assert _files(exp) and out['result'] == EXPECTED


def test_set_numba_dir_fallback_restores_program_settings():
    """Without numba's private reloader record, the cache directory is set
    by a reload whose every OTHER effect is undone (a stand-in config)."""
    class FakeConfig:
        THREADING_LAYER, BOUNDSCHECK, OPT, CACHE_DIR = 'workqueue', 1, 1, ''

        @staticmethod
        def reload_config():
            FakeConfig.THREADING_LAYER, FakeConfig.BOUNDSCHECK = 'default', None
            FakeConfig.OPT, FakeConfig.CACHE_DIR = 3, 'from-env'

    how = NC._set_numba_dir(FakeConfig, 'mine')
    assert how == 'reload-restored'
    assert (FakeConfig.THREADING_LAYER, FakeConfig.BOUNDSCHECK, FakeConfig.OPT,
            FakeConfig.CACHE_DIR) == ('workqueue', 1, 1, 'mine')


# ---------------------------------------------------------------------------
# an unusable local root: never the source tree
# ---------------------------------------------------------------------------
FALLBACK_CHILD = textwrap.dedent('''
    import json, os, sys, warnings
    src = sys.argv[1]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        import lumenairy
    from lumenairy import _numba_cache as NC
    from lumenairy.elements import _lens_traced as LT
    k = LT._get_cheb2d_val_grad_numba()
    sys.path.insert(0, src)
    import numpy as np
    import nbk_mod
    r = nbk_mod.f(np.arange(1.0, 101.0))
    print('JSON ' + json.dumps({
        'state': NC.cache_state(), 'env': os.environ.get('NUMBA_CACHE_DIR'),
        'warnings': [str(x.message) for x in w
                     if 'numba' in str(x.message).lower()],
        'lumenairy_kernel_cache_path': k._cache.cache_path,
        'kernel_cache_path': nbk_mod.f._cache.cache_path,
        'result': float(r)}))
''')


def test_unusable_local_root_falls_back_to_the_user_temp_dir(tmp_path, kernel):
    """The per-user cache root is a FILE (a scheduled task without a loaded
    profile can have an unusable LOCALAPPDATA): numba would fall back to the
    source tree's __pycache__ silently.  lumenairy warns, uses a per-user
    folder under the temp directory, and records it."""
    bad = tmp_path / 'not_a_dir'
    bad.write_text('x', encoding='ascii')
    tmp = tmp_path / 'tmp'
    tmp.mkdir()
    env = _clean_env(bad, TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp))
    child = tmp_path / 'fallback_child.py'
    child.write_text(FALLBACK_CHILD, encoding='ascii')
    rc, out, err = _run([str(child), str(kernel[0])], env, tmp_path)
    assert rc == 0 and out is not None, err[-1500:]
    st = out['state']
    assert st['source'] == 'lumenairy-default' and st['on_disk'] is True
    assert os.path.normcase(st['dir']).startswith(os.path.normcase(str(tmp)))
    assert 'not usable' in st['reason'] and out['env'] == st['dir']
    assert any('temp' in m for m in out['warnings']), out['warnings']
    for key in ('lumenairy_kernel_cache_path', 'kernel_cache_path'):
        assert os.path.normcase(out[key]).startswith(
            os.path.normcase(st['dir'])), (key, out[key])
    assert _files(st['dir']) and out['result'] == EXPECTED
    assert not glob.glob(str(kernel[0] / '__pycache__' / '*.nb[ic]'))


NO_LOCAL_CHILD = textwrap.dedent('''
    import importlib.util, json, os, sys, warnings
    pkg, temp_root = sys.argv[1], sys.argv[2]
    spec = importlib.util.spec_from_file_location(
        'nc', os.path.join(pkg, '_numba_cache.py'))
    nc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nc)
    nc._tempdir_root = lambda: temp_root
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        got = nc.configure(os.environ, package_dir=pkg)
    print('JSON ' + json.dumps({
        'got': list(got), 'state': nc.cache_state(),
        'kernel_cache': nc.kernel_cache(),
        'env': os.environ.get('NUMBA_CACHE_DIR'),
        'warnings': [str(x.message) for x in w]}))
''')


def _no_local(tmp_path, temp_root, **extra):
    bad = tmp_path / 'not_a_dir'
    if not bad.exists():
        bad.write_text('x', encoding='ascii')
    child = tmp_path / 'no_local_child.py'
    child.write_text(NO_LOCAL_CHILD, encoding='ascii')
    rc, out, err = _run([str(child), PKG, str(temp_root)],
                        _clean_env(bad, **extra), tmp_path)
    assert rc == 0 and out is not None, err[-1500:]
    return out


def test_no_writable_local_folder_disables_on_disk_caching(tmp_path):
    out = _no_local(tmp_path, tmp_path / 'not_a_dir')
    assert out['got'] == [None, 'disabled']
    assert out['state']['on_disk'] is False and out['kernel_cache'] is False
    assert 'not usable' in out['state']['reason']
    assert out['env'] is None
    assert any('without an on-disk cache' in m for m in out['warnings'])


def test_a_temp_fallback_inside_the_package_tree_is_refused(tmp_path):
    """tempfile falls back to the working directory when nothing else is
    writable; a fallback inside the source tree is the hazard itself."""
    out = _no_local(tmp_path, os.path.join(REPO, 'lumenairy'))
    assert out['got'] == [None, 'disabled']
    assert 'inside the source tree' in out['state']['reason']


def test_an_unusable_callers_directory_is_kept_but_not_used_for_lumenairy(
        tmp_path):
    bad = tmp_path / 'callers_file'
    bad.write_text('x', encoding='ascii')
    out = _resolve(tmp_path, NUMBA_CACHE_DIR=str(bad))
    assert out['got'] == [str(bad), 'environment'] and out['env'] == str(bad)
    assert any('without an on-disk cache' in m for m in out['warnings'])


DISABLED_KERNEL_CHILD = textwrap.dedent('''
    import json
    import lumenairy
    from lumenairy import _numba_cache as NC
    from lumenairy.elements import _lens_traced as LT
    NC._RESOLVED = NC._Resolved(None, 'disabled', 'test', False)
    k = LT._get_cheb2d_val_grad_numba()
    print('JSON ' + json.dumps({'cache': type(k._cache).__name__}))
''')


def test_a_lumenairy_kernel_decorated_while_disabled_has_no_disk_cache(
        tmp_path):
    child = tmp_path / 'disabled_kernel_child.py'
    child.write_text(DISABLED_KERNEL_CHILD, encoding='ascii')
    rc, out, err = _run([str(child)], _clean_env(tmp_path), tmp_path)
    assert rc == 0 and out is not None, err[-1500:]
    assert out['cache'] == 'NullCache'


def _njit_cache_sites():
    """``(relpath, lineno, cache_kw_node)`` for every ``*njit(..., cache=...)``
    call in the package."""
    import ast
    sites = []
    for dp, dn, fn in os.walk(PKG):
        dn[:] = [d for d in dn if d != '__pycache__']
        for f in fn:
            if not f.endswith('.py'):
                continue
            p = os.path.join(dp, f)
            with open(p, encoding='utf-8', errors='replace') as fh:
                tree = ast.parse(fh.read())
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                fname = (node.func.attr if isinstance(node.func, ast.Attribute)
                         else getattr(node.func, 'id', ''))
                if not fname.endswith('njit'):
                    continue
                for kw in node.keywords:
                    if kw.arg == 'cache':
                        sites.append((os.path.relpath(p, REPO), node.lineno,
                                      kw.value))
    return sites


def test_every_lumenairy_kernel_asks_the_cache_switch():
    """A ``cache=True`` literal would write to whatever numba falls back to
    when no machine-local folder is usable; every kernel asks
    ``_numba_cache.kernel_cache()`` instead."""
    import ast
    sites = _njit_cache_sites()
    assert len(sites) >= 13, sites           # the kernels this was written on
    bad = [(rel, ln) for rel, ln, v in sites
           if not (isinstance(v, ast.Call)
                   and getattr(v.func, 'id', '') == '_kernel_cache')]
    assert not bad, bad


# ---------------------------------------------------------------------------
# what is never overridden, and the opt-out (module loaded by path: the
# resolution logic itself, without the package import)
# ---------------------------------------------------------------------------
RESOLVE_CHILD = textwrap.dedent('''
    import importlib.util, json, os, sys
    pkg, numba_first = sys.argv[1], sys.argv[2] == '1'
    if numba_first:
        import numba
        from numba.core import config
        if os.environ.get('SET_CONFIG'):
            config.CACHE_DIR = os.environ['SET_CONFIG']
    spec = importlib.util.spec_from_file_location(
        'nc', os.path.join(pkg, '_numba_cache.py'))
    nc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nc)
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        got = nc.configure(os.environ, package_dir=pkg)
    out = {'got': list(got), 'env': os.environ.get('NUMBA_CACHE_DIR'),
           'marker': os.environ.get('LUMENAIRY_NUMBA_CACHE_DIR_DEFAULTED'),
           'expected_default': nc.default_cache_dir(pkg),
           'warnings': [str(x.message) for x in w]}
    if numba_first:
        from numba.core import config
        out['config'] = config.CACHE_DIR
    print('JSON ' + json.dumps(out))
''')


def _resolve(tmp_path, numba_first=False, cwd=None, **extra):
    child = tmp_path / 'resolve_child.py'
    child.write_text(RESOLVE_CHILD, encoding='ascii')
    rc, out, err = _run([str(child), PKG, '1' if numba_first else '0'],
                        _clean_env(tmp_path, **extra), cwd or tmp_path)
    assert rc == 0 and out is not None, err[-1500:]
    return out


def test_a_callers_numba_cache_dir_is_never_overridden(tmp_path):
    mine = str(tmp_path / 'mine')
    for numba_first in (False, True):
        out = _resolve(tmp_path, numba_first, NUMBA_CACHE_DIR=mine)
        assert out['got'] == [mine, 'environment']
        assert out['env'] == mine
        if numba_first:
            assert out['config'] == mine


def test_numba_config_set_before_lumenairy_is_respected(tmp_path):
    mine = str(tmp_path / 'set_in_numba_config')
    out = _resolve(tmp_path, True, SET_CONFIG=mine)
    assert out['got'] == [mine, 'numba-config']
    assert out['env'] is None and out['config'] == mine


def test_numba_config_file_cache_dir_is_respected(tmp_path):
    wd = tmp_path / 'wd'
    wd.mkdir()
    (wd / '.numba_config.yaml').write_text('cache_dir: somewhere\n',
                                           encoding='ascii')
    out = _resolve(tmp_path, cwd=wd)
    assert out['got'] == [None, 'numba-config-file'] and out['env'] is None


def test_opt_out_keeps_numbas_package_default(tmp_path):
    for numba_first in (False, True):
        out = _resolve(tmp_path, numba_first, LUMENAIRY_NUMBA_CACHE='package')
        assert out['got'] == [None, 'package'] and out['env'] is None
        if numba_first:
            assert out['config'] == ''


def _inherited(tmp_path, other_tree=False):
    """The environment a child inherits from a parent whose lumenairy (or
    conftest) DEFAULTED the folder -- for this tree or another one."""
    env = {'LOCALAPPDATA': str(tmp_path), 'XDG_CACHE_HOME': str(tmp_path)}
    pkg = (str(tmp_path / 'some_other_tree' / 'lumenairy') if other_tree
           else PKG)
    d = NC.default_cache_dir(pkg, env)
    return {NC.NUMBA_ENV: d, NC.DEFAULTED_ENV: d}


def test_opt_out_is_honoured_under_an_inherited_default(tmp_path):
    inh = _inherited(tmp_path)
    for numba_first in (False, True):
        out = _resolve(tmp_path, numba_first, LUMENAIRY_NUMBA_CACHE='package',
                       **inh)
        assert out['got'] == [None, 'package']
        assert out['env'] is None and out['marker'] is None
        if numba_first:
            assert out['config'] == ''


def test_a_child_on_another_tree_derives_its_own_folder(tmp_path):
    inh = _inherited(tmp_path, other_tree=True)
    for numba_first in (False, True):
        out = _resolve(tmp_path, numba_first, **inh)
        own = out['expected_default']
        assert own != inh[NC.NUMBA_ENV]
        assert out['got'] == [own, 'lumenairy-default']
        assert out['env'] == own and out['marker'] == own
        if numba_first:
            assert out['config'] == own


def test_a_child_on_the_same_tree_keeps_the_inherited_folder(tmp_path):
    inh = _inherited(tmp_path)
    out = _resolve(tmp_path, True, **inh)
    assert out['got'] == [inh[NC.NUMBA_ENV], 'lumenairy-default']
    assert out['config'] == inh[NC.NUMBA_ENV]


def test_unknown_opt_out_value_warns_and_uses_the_local_default(tmp_path):
    out = _resolve(tmp_path, LUMENAIRY_NUMBA_CACHE='shared')
    assert out['got'][1] == 'lumenairy-default'
    assert out['got'][0] == out['env']
    assert any('LUMENAIRY_NUMBA_CACHE' in m for m in out['warnings'])


def test_default_is_keyed_by_the_package_path(tmp_path):
    env = {'LOCALAPPDATA': str(tmp_path), 'XDG_CACHE_HOME': str(tmp_path)}
    a = NC.default_cache_dir(str(tmp_path / 'tree_a' / 'lumenairy'), env)
    b = NC.default_cache_dir(str(tmp_path / 'tree_b' / 'lumenairy'), env)
    a2 = NC.default_cache_dir(str(tmp_path / 'tree_a' / 'lumenairy'), env)
    assert a == a2 and a != b
    assert os.path.dirname(a) == os.path.dirname(b)
    if sys.platform != 'darwin':
        assert os.path.normcase(a).startswith(os.path.normcase(str(tmp_path)))


#: The longest file stem numba writes for a lumenairy kernel (module +
#: qualname with ``<locals>`` -> ``locals`` + line + Python tag), measured by
#: the review on numba 0.65.1.
_LONGEST_STEM = ('_merit_jit._get_multi_field_kernels.locals.'
                 '_multi_field_tilt_phasor_masked_c128-107.py314')


def test_worst_case_cache_path_fits_without_long_path_support():
    """numba re-raises a non-EACCES OSError when it saves, so a path over the
    Windows 259-character limit fails the kernel call on a box without
    LongPathsEnabled.  Worst case: a 25-character tree name, the longest
    LOCALAPPDATA seen on the mesh (30 characters), numba's per-folder
    subdirectory and its atomic-write temp name.  The folder name does not
    depend on the tree name at all."""
    import ntpath
    root = 'C:\\Users\\_build_\\AppData\\Local'
    assert len(root) == 30
    d25 = NC.default_cache_dir('D:\\x\\' + 'w' * 25 + '\\lumenairy',
                               {'LOCALAPPDATA': root, 'XDG_CACHE_HOME': root})
    d3 = NC.default_cache_dir('D:\\x\\abc\\lumenairy',
                              {'LOCALAPPDATA': root, 'XDG_CACHE_HOME': root})
    assert len(d25) == len(d3)
    if sys.platform.startswith('win'):
        tmp = ntpath.join(d25, 'optimize_' + '0' * 40,
                          _LONGEST_STEM + '.1.nbc') + '.tmp.' + '0' * 16
        assert len(tmp) < 240, (len(tmp), tmp)


def test_this_test_process_uses_a_cache_outside_the_tree():
    """The conftest default reached this process (unless the caller chose a
    directory or opted out) and it is not the package ``__pycache__``."""
    st = NC.cache_state()
    if st['source'] == 'package':
        pytest.skip('LUMENAIRY_NUMBA_CACHE=package: numba default by request')
    assert st['dir'] == os.environ.get(NC.NUMBA_ENV)
    if st['defaulted']:
        assert st['dir'] == NC.default_cache_dir(PKG)
        assert not os.path.normcase(st['dir']).startswith(
            os.path.normcase(REPO))


# ---------------------------------------------------------------------------
# foreign kernels: recompile, never crash
# ---------------------------------------------------------------------------
def _host_cpu():
    import llvmlite.binding as ll
    return ll.get_host_cpu_name()


@pytest.mark.parametrize('foreign', [
    {'NUMBA_CPU_NAME': 'generic'},
    # the host's CPU NAME with a different feature set: the key holds both
    {'NUMBA_CPU_NAME': '<host>', 'NUMBA_CPU_FEATURES': '+64bit'},
], ids=['other-cpu', 'other-features'])
def test_a_foreign_cpu_index_and_payload_are_recompiled(tmp_path, kernel,
                                                        foreign):
    foreign = {k: (_host_cpu() if v == '<host>' else v)
               for k, v in foreign.items()}
    built = tmp_path / 'built_elsewhere'
    out = _kernel_run(kernel, built, tmp_path, **foreign)
    assert out['misses'] == 1 and out['result'] == EXPECTED
    planted = _files(built)
    assert len(planted) == 2                        # one .nbi + one .nbc
    here = tmp_path / 'this_box'
    shutil.copytree(built, here)
    out = _kernel_run(kernel, here, tmp_path)
    assert (out['hits'], out['misses']) == (0, 1), out
    assert out['result'] == EXPECTED
    # the foreign payload is untouched; the host build is a SECOND entry
    nbc = sorted(p for p in _files(here) if p.endswith('.nbc'))
    assert len(nbc) == 2
    (p_nbc,) = [p for p in planted if p.endswith('.nbc')]
    same = os.path.join(os.path.dirname(nbc[0]), os.path.basename(p_nbc))
    assert _read(same) == _read(p_nbc)
    # and the next run on this box is served from its own entry
    out = _kernel_run(kernel, here, tmp_path)
    assert (out['hits'], out['misses']) == (1, 0)


#: The two source-stamp layouts numba has written into its ``.nbi`` index.
#: The index is ``pickle(numba version)`` followed by ``pickle((stamp,
#: overloads))``; the STAMP is what changed:
#:
#: * ``'mtime-size'`` (numba 0.65 and earlier): ``(st_mtime, st_size)`` of the
#:   source file, so a changed modification time alone makes the index stale;
#: * ``'content-hash'`` (numba 0.68): the SHA-256 digest (32 raw bytes) of the
#:   source file's contents, so only a change of contents does.
_STAMP_LAYOUTS = ('mtime-size', 'content-hash')


def _read_index(idx):
    """``(numba version, stamp, overloads)`` of a ``.nbi`` index file."""
    with open(idx, 'rb') as f:
        version = pickle.load(f)
        stamp, overloads = pickle.loads(f.read())
    return version, stamp, overloads


def _write_index(idx, version, stamp, overloads):
    """Write an index the way numba does (``IndexDataCacheFile._save_index``).
    """
    with open(idx, 'wb') as f:
        pickle.dump(version, f, protocol=-1)
        f.write(pickle.dumps((stamp, overloads), protocol=-1))


def _stamp_layout(stamp, source):
    """Which layout ``stamp`` is, CHECKED against the source file it was
    written for: an unknown layout fails here, by name, instead of letting a
    test edit something it does not understand."""
    import hashlib
    if isinstance(stamp, tuple) and len(stamp) == 2:
        st = os.stat(source)
        assert stamp == (st.st_mtime, st.st_size), (stamp, st)
        return 'mtime-size'
    if isinstance(stamp, bytes):
        assert stamp == hashlib.sha256(_read(source)).digest(), stamp
        return 'content-hash'
    import numba
    pytest.fail(f'numba {numba.__version__} writes an index stamp of a layout '
                f'this test does not know ({type(stamp).__name__}: '
                f'{stamp!r}); see _STAMP_LAYOUTS.')


def _compiled_index(kernel, d, tmp_path):
    """Compile the kernel into cache ``d``; return its index path, contents
    and stamp layout."""
    out = _kernel_run(kernel, d, tmp_path)
    assert out['misses'] == 1 and out['result'] == EXPECTED
    (idx,) = [p for p in _files(d) if p.endswith('.nbi')]
    version, stamp, overloads = _read_index(idx)
    layout = _stamp_layout(stamp, kernel[0] / 'nbk_mod.py')
    return idx, version, stamp, overloads, layout


def test_a_stale_index_is_recompiled(tmp_path, kernel):
    """An index whose source stamp does not match the source file is read as
    stale: numba recompiles (and answers correctly) instead of loading the
    payload the index points at.  The stale stamp is written in the layout
    this numba uses: a TRUNCATED source mtime for the mtime-size layout (what
    a sync tool that drops sub-second times produced there), the digest of
    DIFFERENT source contents for the content-hash layout (an index written
    for another version of the file)."""
    import hashlib
    d = tmp_path / 'cache'
    idx, version, stamp, overloads, layout = _compiled_index(kernel, d,
                                                             tmp_path)
    if layout == 'mtime-size':
        mtime, size = stamp
        truncated = float(int(mtime))
        if truncated == mtime:      # a filesystem with whole-second times
            truncated -= 1.0
        stale = (truncated, size)
    else:
        src = _read(kernel[0] / 'nbk_mod.py')
        stale = hashlib.sha256(src + b'\n# an earlier version\n').digest()
    assert stale != stamp
    _write_index(idx, version, stale, overloads)
    out = _kernel_run(kernel, d, tmp_path)
    assert (out['hits'], out['misses']) == (0, 1), (layout, out)
    assert out['result'] == EXPECTED


def test_a_synced_source_mtime_alone_is_handled_by_the_stamp_layout(
        tmp_path, kernel):
    """The file-sync case itself, on the SOURCE file: its modification time
    truncated to whole seconds (what a sync tool that drops sub-second times
    writes), its contents unchanged.  Under the mtime-size layout numba reads
    the index as stale and recompiles; under the content-hash layout the
    index still matches and the payload -- built from these very contents on
    this machine -- is loaded.  Either way the answer is right; which of the
    two happens is pinned per layout, so a numba that changes it again fails
    here by name."""
    d = tmp_path / 'cache'
    _idx, _v, _s, _o, layout = _compiled_index(kernel, d, tmp_path)
    src = kernel[0] / 'nbk_mod.py'
    st = os.stat(src)
    truncated_ns = (st.st_mtime_ns // 10 ** 9) * 10 ** 9
    if truncated_ns == st.st_mtime_ns:  # a filesystem with whole-second times
        truncated_ns -= 10 ** 9
    os.utime(src, ns=(st.st_atime_ns, truncated_ns))
    assert os.stat(src).st_mtime_ns != st.st_mtime_ns
    out = _kernel_run(kernel, d, tmp_path)
    want = (0, 1) if layout == 'mtime-size' else (1, 0)
    assert (out['hits'], out['misses']) == want, (layout, out)
    assert out['result'] == EXPECTED


def test_premise_numba_loads_a_swapped_payload_without_a_check(tmp_path,
                                                               kernel):
    """WHY the location is the protection.  A payload replaced under a
    matching index entry -- what two machines sharing one ``__pycache__`` do
    to each other -- is LOADED: numba reports a cache hit and runs the planted
    bytes.  Planted here: a build for the portable 'generic' CPU, which runs
    anywhere; a build for an instruction set the CPU lacks crashes the
    process instead.  If this starts failing, numba has begun to check
    payloads; the local cache stays correct either way."""
    host = tmp_path / 'host'
    gen = tmp_path / 'generic'
    _kernel_run(kernel, host, tmp_path)
    _kernel_run(kernel, gen, tmp_path, NUMBA_CPU_NAME='generic')
    (h_nbc,) = [p for p in _files(host) if p.endswith('.nbc')]
    (g_nbc,) = [p for p in _files(gen) if p.endswith('.nbc')]
    assert _read(h_nbc) != _read(g_nbc)
    shutil.copyfile(g_nbc, h_nbc)
    out = _kernel_run(kernel, host, tmp_path)
    assert (out['hits'], out['misses']) == (1, 0), out
    assert out['result'] == EXPECTED


TWO_BOX_CHILD = textwrap.dedent('''
    import importlib.util, json, os, sys
    pkg, src = sys.argv[1], sys.argv[2]
    spec = importlib.util.spec_from_file_location(
        'nc', os.path.join(pkg, '_numba_cache.py'))
    nc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nc)
    d, source = nc.configure(os.environ, package_dir=pkg)
    sys.path.insert(0, src)
    import numpy as np
    import nbk_mod
    r = nbk_mod.f(np.arange(1.0, 101.0))
    st = nbk_mod.f.stats
    print('JSON ' + json.dumps({
        'dir': d, 'source': source, 'result': float(r),
        'hits': int(sum(st.cache_hits.values())),
        'misses': int(sum(st.cache_misses.values())),
        'cache_path': nbk_mod.f._cache.cache_path}))
''')


def test_two_boxes_never_see_each_others_kernels(tmp_path, kernel):
    """Two machines = two per-user cache roots, the SAME synced source path.
    Each box's default directory lives under its own root; box A's compile
    leaves box B's root empty, box B compiles for itself, and box A's files
    are not touched by it."""
    child = tmp_path / 'two_box_child.py'
    child.write_text(TWO_BOX_CHILD, encoding='ascii')
    src = str(kernel[0])

    def box(root):
        rc, out, err = _run([str(child), PKG, src], _clean_env(root), tmp_path)
        assert rc == 0 and out is not None, err[-1500:]
        assert out['source'] == 'lumenairy-default'
        assert os.path.normcase(out['cache_path']).startswith(
            os.path.normcase(str(root)))
        assert out['result'] == EXPECTED
        return out

    root_a, root_b = tmp_path / 'box_a', tmp_path / 'box_b'
    root_a.mkdir()
    root_b.mkdir()
    a = box(root_a)
    assert (a['hits'], a['misses']) == (0, 1)
    files_a = _snapshot(a['dir'])
    assert files_a
    assert not glob.glob(os.path.join(str(root_b), '**', '*.nb[ic]'),
                         recursive=True)
    b = box(root_b)
    assert (b['hits'], b['misses']) == (0, 1)
    assert a['dir'] != b['dir']
    assert _snapshot(a['dir']) == files_a
    a2 = box(root_a)
    assert (a2['hits'], a2['misses']) == (1, 0)


# ---------------------------------------------------------------------------
# the numerics record
# ---------------------------------------------------------------------------
def test_the_record_carries_the_cache_location_and_the_key_does_not():
    env = F.numerics_environment()
    assert dict(env['numba_cache']) == NC.cache_state()
    assert set(env['numba_cache']) == set(F._NUMBA_CACHE_ITEM_TIERS)
    assert set(F._NUMBA_CACHE_ITEM_TIERS.values()) == {'resources'}
    assert 'numba_cache' not in F.numerics_cache_key()
    assert F._numba_cache_environment(tiers=F.KEY_TIERS) == {}
    # set by the package import, before any submodule
    assert lumenairy._numba_cache.cache_state()['source'] != 'unresolved'
