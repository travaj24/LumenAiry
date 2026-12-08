"""A NumPy input never makes the library import JAX or CuPy.

``backend.array.is_jax_array`` / ``is_cupy_array`` and
``backend._optional.is_cupy_array`` answer "is this a JAX / CuPy array?" on
every dispatch, including the first propagation call on a plain NumPy
field.  They used to import the package to look its array type up, so with
jax and cupy installed that first call imported both (about 600 modules
with their dependencies, about 43 MiB resident under tracemalloc and about
2 s) only to answer False.  An object cannot be a JAX or CuPy array unless
that package has been imported, and a NumPy array (subclasses included)
never is one, so the predicates now answer those cases without importing
anything.

What is pinned here:

* in a fresh interpreter, the first NumPy-input calls of the main entry
  points do not make any ``lumenairy`` module import ``jax`` or ``cupy``
  (the importer is recorded by a meta-path hook; a third-party import is
  not the library's doing -- pyFFTW's ``interfaces`` package imports dask,
  which imports cupy when installed);
* real JAX arrays, JAX tracers and CuPy arrays still dispatch to their
  backend, and mixing them with NumPy still raises;
* NumPy subclasses, 0-d arrays, NumPy scalars, Python scalars, lists and
  ``None`` keep the answers they had.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys
import warnings

import numpy as np
import pytest

from lumenairy.backend import _optional as O
from lumenairy.backend import array as A

_REPO = pathlib.Path(__file__).resolve().parents[2]

#: Child: record WHO imports ``PKG``, then run first calls on NumPy input.
#: Only a real import of ``PKG`` counts -- the import machinery between the
#: hook and the requester holds a ``_find_and_load`` frame for that very
#: name.  The ``importlib.util.find_spec`` availability probes at
#: ``import lumenairy`` also reach meta-path finders but import nothing.
#: The requester is the first frame outside the import machinery.
_CHILD = r"""
import json, sys
PKG, MODE = sys.argv[1], sys.argv[2]
requesters = []


def _machinery(f):
    return (f.f_code.co_filename.startswith('<frozen')
            or f.f_globals.get('__name__', '').startswith('importlib'))


class _Recorder:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name != PKG:
            return None
        f = sys._getframe(1)
        loading = False
        while f is not None and _machinery(f):
            if (f.f_code.co_name in ('_find_and_load', '_find_and_load_unlocked')
                    and f.f_locals.get('name') == PKG):
                loading = True
            f = f.f_back
        if loading:
            requesters.append(f.f_globals.get('__name__', '?') if f else '?')
        return None


sys.meta_path.insert(0, _Recorder)
import numpy as np
import lumenairy as la
from lumenairy.backend import array as A, to_numpy
at_import = PKG in sys.modules
wl, dx = 1.31e-6, 2e-6
E = np.ones((64, 64), complex)
if MODE == 'first_calls':
    la.angular_spectrum_propagate(E, 0.01, wl, dx)
    la.angular_spectrum_propagate(np.ones((512, 512), complex), 0.05, wl, dx)
    la.fresnel_propagate(E, 0.01, wl, dx)
    la.angular_spectrum_propagate_mft(E, 0.01, wl, dx, dx, 32)
    la.apply_thin_lens(E, f=0.05, wavelength=wl, dx=dx)
    la.apply_aperture(E, dx, 'circular', {'diameter': 100e-6})
    la.beam_power(E, dx)
    A.array_namespace(E)
    to_numpy(E)
else:   # 'helpers': namespace helpers given a JAX namespace or a NumPy array
    import jax.numpy as jnp
    A.backend_name(jnp)
    A.to_backend(E, jnp)
    from lumenairy.elements import _lens_traced as LT
    LT._get_array_module(E)
print(json.dumps({'at_import': at_import, 'requesters': requesters,
                  'imported': PKG in sys.modules}))
"""


@pytest.mark.parametrize('pkg', ['jax', 'cupy'])
def test_numpy_first_calls_do_not_import_optional_backends(pkg):
    if importlib.util.find_spec(pkg) is None:
        pytest.skip(f'{pkg} is not installed: nothing could import it')
    got = _run_child(pkg, 'first_calls')
    assert not got['at_import'], f'import lumenairy imported {pkg}'
    ours = _ours(got)
    assert not ours, (
        f'a NumPy-input first call made {ours} import {pkg} (all requesters: '
        f'{got["requesters"]}); deciding that a NumPy array is not a {pkg} '
        f'array must not need {pkg}.')


def _run_child(pkg, mode):
    proc = subprocess.run(
        [sys.executable, '-c', _CHILD, pkg, mode], cwd=str(_REPO),
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _ours(got):
    return [r for r in got['requesters']
            if r == 'lumenairy' or r.startswith('lumenairy.')]


def test_namespace_helpers_do_not_import_cupy_to_compare_against_it():
    """``backend_name`` / ``to_backend`` given ``jax.numpy`` and the traced
    lens's ``_get_array_module`` given a NumPy array compared against CuPy
    by importing it."""
    for pkg in ('jax', 'cupy'):
        if importlib.util.find_spec(pkg) is None:
            pytest.skip(f'{pkg} is not installed')
    got = _run_child('cupy', 'helpers')
    assert not _ours(got), (
        f'{_ours(got)} imported cupy to name or convert to a JAX namespace '
        f'or to classify a NumPy array (all requesters: {got["requesters"]})')


def test_jax_arrays_and_tracers_still_dispatch_to_jax():
    jax = pytest.importorskip('jax')
    if not A.JAX_AVAILABLE:
        pytest.skip('JAX disabled for this process (LUMENAIRY_DISABLE_JAX)')
    jnp = jax.numpy
    x = jnp.ones((4, 4))
    assert A.is_jax_array(x) and not A.is_cupy_array(x)
    assert A.array_namespace(x) is jnp
    assert A.array_namespace(jnp.asarray(1.0)) is jnp
    seen = {}

    def f(t):
        seen['jax'] = A.is_jax_array(t)
        seen['xp'] = A.array_namespace(t)
        return t * 2

    jax.jit(f)(jnp.ones(3))
    assert seen['jax'] is True and seen['xp'] is jnp
    with pytest.raises(TypeError, match='multiple'):
        A.array_namespace(np.ones(2), x)


def test_cupy_arrays_still_dispatch_to_cupy():
    cp = pytest.importorskip('cupy')
    try:
        x = cp.ones((4, 4))
    except Exception as e:  # noqa: BLE001 -- no usable CUDA device here
        pytest.skip(f'cupy is installed but cannot allocate: {type(e).__name__}')
    assert A.is_cupy_array(x) and O.is_cupy_array(x) and not A.is_jax_array(x)
    assert A.array_namespace(x) is cp
    with pytest.raises(TypeError, match='multiple'):
        A.array_namespace(np.ones(2), x)


# Built here, with NumPy's PendingDeprecationWarning for the matrix class
# silenced: a parametrize argument is created at collection, outside any
# per-test warning filter.
with warnings.catch_warnings():
    warnings.simplefilter('ignore', PendingDeprecationWarning)
    _MATRIX = np.matrix([[1.0, 2.0]])


@pytest.mark.parametrize('x,is_numpy', [
    (np.ones((3, 3), complex), True),
    (np.array(1.0), True),                                  # 0-d
    (np.ma.masked_array([1.0, 2.0], mask=[0, 1]), True),    # ndarray subclass
    (_MATRIX, True),                                        # ndarray subclass
    (np.float64(1.0), False),
    (1.5, False),
    (1 + 2j, False),
    ([1.0, 2.0], False),
    ((1.0, 2.0), False),
    (None, False),
])
def test_numpy_like_inputs_keep_their_answers(x, is_numpy):
    assert A.is_jax_array(x) is False
    assert A.is_cupy_array(x) is False
    assert O.is_cupy_array(x) is False
    assert A.is_numpy_array(x) is is_numpy
    assert A.array_namespace(x) is np
