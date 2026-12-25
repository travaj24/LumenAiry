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

* in a fresh interpreter per entry point, the first NumPy-input call of
  each of the main entry points (propagators, lenses, the carrier chain,
  ``RandomState``, the namespace helpers) makes no ``lumenairy`` module
  import ``jax`` or ``cupy`` (the importer is recorded by a meta-path hook;
  a third-party import is not the library's doing -- pyFFTW's
  ``interfaces`` package imports dask, which imports cupy when installed);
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

#: Child: run ONE entry point on NumPy input in a fresh interpreter and
#: record WHO imports each watched package.  Only a real import counts -- the
#: import machinery between the hook and the requester holds a
#: ``_find_and_load`` frame for that very name; the ``importlib.util.find_spec``
#: availability probes at ``import lumenairy`` also reach meta-path finders
#: but import nothing.  The requester is the first frame outside the import
#: machinery.
#:
#: One entry point per child, because the hook sees only the FIRST import of
#: a package: once anything has loaded it (pyFFTW's ``interfaces`` package
#: imports dask, which imports cupy), a later ``import cupy`` anywhere is a
#: dictionary lookup that no finder sees.  In a fresh child the only code
#: that runs before the entry point is ``import lumenairy`` and building a
#: NumPy array, so every library import of jax or cupy the call makes is the
#: first one.  The single remaining blind spot is inside ONE call that plans
#: a pyFFTW transform (``asm512``): an import placed after the plan would be
#: masked.  The dispatch code of that call runs before the plan, and the same
#: entry point also runs at N = 64 (``asm64``), where no plan is made.
_CHILD = r"""
import json, sys
CASE, PKGS = sys.argv[1], sys.argv[2].split(',')
requesters = {p: [] for p in PKGS}


def _machinery(f):
    return (f.f_code.co_filename.startswith('<frozen')
            or f.f_globals.get('__name__', '').startswith('importlib'))


class _Recorder:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name not in requesters:
            return None
        f = sys._getframe(1)
        loading = False
        while f is not None and _machinery(f):
            if (f.f_code.co_name in ('_find_and_load', '_find_and_load_unlocked')
                    and f.f_locals.get('name') == name):
                loading = True
            f = f.f_back
        if loading:
            requesters[name].append(f.f_globals.get('__name__', '?') if f else '?')
        return None


sys.meta_path.insert(0, _Recorder)
import warnings
import numpy as np
import lumenairy as la
from lumenairy.backend import array as A, to_numpy
at_import = [p for p in PKGS if p in sys.modules]
wl, dx = 1.31e-6, 2e-6
E = np.ones((64, 64), complex)
presc = {
    'wavelength': wl, 'aperture_diameter': 8e-3,
    'surfaces': [
        {'radius': 51.68e-3, 'thickness': 5e-3, 'glass_before': 'air',
         'glass_after': 'N-BK7', 'semi_diameter': 4e-3},
        {'radius': -51.68e-3, 'thickness': 0.0,
         'glass_before': 'N-BK7', 'glass_after': 'air', 'semi_diameter': 4e-3}],
    'thicknesses': [5e-3], 'stop_index': 0}
if CASE == 'asm64':
    la.angular_spectrum_propagate(E, 0.01, wl, dx)
elif CASE == 'asm512':
    la.angular_spectrum_propagate(np.ones((512, 512), complex), 0.05, wl, dx)
elif CASE == 'fresnel':
    la.fresnel_propagate(E, 0.01, wl, dx)
elif CASE == 'mft':
    la.angular_spectrum_propagate_mft(E, 0.01, wl, dx, dx, 32)
elif CASE == 'thin_lens':
    la.apply_thin_lens(E, f=0.05, wavelength=wl, dx=dx)
elif CASE == 'spherical_lens':
    la.apply_spherical_lens(E, R1=0.05, R2=-0.05, d=0.003, n_lens=1.5,
                            wavelength=wl, dx=dx)
elif CASE == 'aperture':
    la.apply_aperture(E, dx, 'circular', {'diameter': 100e-6})
elif CASE == 'beam_power':
    la.beam_power(E, dx)
elif CASE == 'namespace':
    A.array_namespace(E)
    to_numpy(E)
elif CASE == 'carrier_referenced':
    from lumenairy.propagators import carrier as C
    # a smooth beam held by its window (w 0.06 mm on the 0.512 mm grid,
    # window reading 4.4e-6): the flat-top E wraps (reading 0.55) and is
    # refused by the window guard before the leg runs, which would hide every
    # import the leg itself makes
    x = (np.arange(64) - 32) * 8e-6
    G = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / 0.06e-3 ** 2).astype(complex)
    C.propagate_carrier_referenced(G, 50e-3, 1e-3, wl, 8e-6)
elif CASE == 'traced_carrier_chain':
    from lumenairy.propagators import carrier as C
    # a smooth beam held by its window (w 0.06 mm on the 0.512 mm grid; the
    # legs read 4.4e-6 / 4.2e-6): the flat-top E reads Q_eff 0.167 on the
    # final leg and w 0.12 mm wraps its first gap (reading 0.016); either is
    # refused before the leg runs, which would hide every import the leg
    # itself makes
    x = (np.arange(64) - 32) * 8e-6
    G = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / 0.06e-3 ** 2).astype(complex)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        C.propagate_traced_carrier_chain(
            G, [{'prescription': presc, 'gap_before': 2e-3}], wl, 8e-6,
            r_in=np.inf, ray_subsample=4, final_distance=40e-3)
elif CASE == 'random_state':
    from lumenairy.backend.random import RandomState
    try:
        RandomState(np.random.RandomState(0))      # rejected, as always
    except TypeError:
        pass
elif CASE == 'helpers':
    # namespace helpers given a JAX namespace, and the traced lens's
    # array-module lookup given a NumPy array
    import jax.numpy as jnp
    A.backend_name(jnp)
    A.to_backend(E, jnp)
    from lumenairy.elements import _lens_traced as LT
    LT._get_array_module(E)
else:
    raise SystemExit('unknown case ' + CASE)
print(json.dumps({'at_import': at_import, 'requesters': requesters}))
"""

_CASES = ['asm64', 'asm512', 'fresnel', 'mft', 'thin_lens', 'spherical_lens',
          'aperture', 'beam_power', 'namespace', 'carrier_referenced',
          'traced_carrier_chain', 'random_state', 'helpers']


def _run_child(case, pkgs):
    proc = subprocess.run(
        [sys.executable, '-c', _CHILD, case, ','.join(pkgs)], cwd=str(_REPO),
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize('case', _CASES)
def test_numpy_first_call_does_not_import_optional_backends(case):
    """A NumPy-input first call of ``case`` makes no ``lumenairy`` module
    import jax or cupy (``helpers`` imports jax.numpy itself, so there only
    cupy is watched).  Skipped only where nothing could be imported."""
    pkgs = [p for p in ('jax', 'cupy')
            if importlib.util.find_spec(p) is not None]
    if case == 'helpers':
        if 'jax' not in pkgs:
            pytest.skip('jax is not installed: the helper case needs it')
        pkgs = [p for p in pkgs if p == 'cupy']
    if not pkgs:
        pytest.skip('neither jax nor cupy is watchable here')
    got = _run_child(case, pkgs)
    assert not got['at_import'], f'import lumenairy imported {got["at_import"]}'
    ours = {p: [r for r in reqs if r == 'lumenairy' or r.startswith('lumenairy.')]
            for p, reqs in got['requesters'].items()}
    ours = {p: r for p, r in ours.items() if r}
    assert not ours, (
        f'{case}: a NumPy-input first call made {ours} import that package '
        f'(all requesters: {got["requesters"]}); deciding that a NumPy value '
        f'is not a JAX / CuPy one must not need the package.')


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
