"""The local design data is found through ONE rule (tests/support/design_data.py).

Tests and validation scripts that read design files outside the repository
find them through the environment variable ``LUMENAIRY_PRIVATE_DESIGNS`` and
nothing else: no other variable is read, no folder is searched for, and with
the variable unset every data path lies under a folder that never exists, so
the data-dependent checks skip.  The foreign-library guard re-exports the same
function, so the tests and the guard cannot disagree.

Every check runs against both import locations (the rule's own module and the
guard's re-export); the modules are imported inside the tests.
"""
import importlib
import os
import types

import pytest

ENV = 'LUMENAIRY_PRIVATE_DESIGNS'
WHERE = ('tests.support.design_data', 'tests.support.syspath_guard')


def _mod(where):
    return importlib.import_module(where)


@pytest.mark.parametrize('where', WHERE)
def test_unset_gives_none(where, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert _mod(where).design_data_root() is None


@pytest.mark.parametrize('where', WHERE)
@pytest.mark.parametrize('blank', ['', '   ', '\t'])
def test_blank_gives_none(where, blank, monkeypatch):
    monkeypatch.setenv(ENV, blank)
    assert _mod(where).design_data_root() is None


@pytest.mark.parametrize('where', WHERE)
def test_set_gives_the_stripped_value(where, tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, f'  {tmp_path}  ')
    assert _mod(where).design_data_root() == str(tmp_path)


class _RecordingEnviron(dict):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.read = []

    def get(self, key, default=None):
        self.read.append(key)
        return super().get(key, default)

    def __getitem__(self, key):
        self.read.append(key)
        return super().__getitem__(key)


def _fake_os(environ):
    """An ``os`` stand-in whose environment records every read and whose
    file system says every folder exists (so any search would succeed)."""
    path = types.SimpleNamespace(**{k: getattr(os.path, k)
                                    for k in dir(os.path)
                                    if not k.startswith('__')})
    path.isdir = path.exists = path.isfile = lambda p: True
    fake = types.SimpleNamespace(**{k: getattr(os, k) for k in dir(os)
                                    if not k.startswith('__')})
    fake.environ = environ
    fake.path = path
    return fake


@pytest.mark.parametrize('where', WHERE)
def test_only_the_one_variable_is_read_and_nothing_is_searched(where,
                                                               monkeypatch):
    m = _mod(where)
    env = _RecordingEnviron({'UNRELATED': 'x'})
    fake = _fake_os(env)
    # Patch ``os`` in the module that DEFINES the function (its globals), so
    # the check holds whichever module owns it.
    owner = importlib.import_module(m.design_data_root.__module__)
    monkeypatch.setattr(owner, 'os', fake)
    assert m.design_data_root() is None, (
        'with the variable unset nothing may be found, even when every '
        'folder exists')
    assert set(env.read) == {ENV}, f'variables read: {env.read}'
    env[ENV] = 'R'
    assert m.design_data_root() == 'R'


def test_the_guard_re_exports_the_one_rule():
    dd = _mod('tests.support.design_data')
    guard = _mod('tests.support.syspath_guard')
    assert guard.design_data_root is dd.design_data_root
    assert guard.design_data_path is dd.design_data_path
    assert dd.DESIGN_DATA_ENV == ENV


@pytest.mark.parametrize('bad', ['', 'x', '..', 'designs/..', 'Designs'])
def test_a_path_must_start_with_a_legal_sub_folder(bad, monkeypatch):
    dd = _mod('tests.support.design_data')
    monkeypatch.setenv(ENV, 'R')
    with pytest.raises(ValueError):
        dd.design_data_path(bad, 'a')


@pytest.mark.parametrize('sub', ['designs', 'crosscheck', 'scratch'])
def test_a_path_is_root_sub_folder_parts(sub, tmp_path, monkeypatch):
    dd = _mod('tests.support.design_data')
    monkeypatch.setenv(ENV, str(tmp_path))
    assert dd.design_data_path(sub, 'a', 'b.zmx') == \
        os.path.join(str(tmp_path), sub, 'a', 'b.zmx')


def test_unset_paths_lie_in_a_folder_that_never_exists(monkeypatch):
    dd = _mod('tests.support.design_data')
    monkeypatch.delenv(ENV, raising=False)
    p = dd.design_data_path('designs', 'a', 'b.zmx')
    assert p == os.path.join(dd.UNSET_ROOT, 'designs', 'a', 'b.zmx')
    assert not os.path.exists(dd.UNSET_ROOT)
    assert not os.path.exists(p)
    assert os.path.dirname(dd.UNSET_ROOT) == dd.TREE
