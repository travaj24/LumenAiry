"""
The numerics fingerprint: what a result was ACTUALLY computed with.
===================================================================

ONE function family, ONE schema.  Every instrumented entry point (the lens
elements, the traced carrier chain, ``re_reference`` / ``aggregate``, the focus
readouts, the system walker and ``evaluate``, the free-space kernels and the
dispatcher, the GBD / HFPI entry points) builds its record through this module
and nowhere else, so the record cannot drift between call sites.

WHY IT EXISTS (census H1, H6, H7, H8 -- ``PROPAGATION_OPTIONS_CENSUS.md``).
Three kinds of state change a returned number without appearing in any record:

1. **Wrapper substitution.**  ``propagate_traced_carrier_chain`` replaces four
   ``apply_real_lens_traced`` defaults (``amplitude_model``,
   ``preserve_input_phase``, ``fit_radius_beam_factor``, ``remap_sampling``)
   and passes its own ``ray_subsample``.  A record of the CALLER's keywords
   says nothing about that; the fingerprint records every keyword the callee
   actually ran with, and lists each value that differs from the callee's own
   default together with who supplied it (``substitutions``).
2. **Module-level switches and process-global knobs.**  The upper-case
   SCALAR module constants of the 19 propagation modules in
   :data:`FLAG_MODULES` (``REMAP_STATIONARY_PHASE_LAUNCH``,
   ``TRACED_INVERSE_MAP``, the FFT dispatch set, ...) and the ``_knobs``
   registry (default wave propagator, dtypes, FFT threads, ...).  Constants
   in other modules and non-scalar constants are NOT scanned -- see
   :func:`module_flag_state` for the exact scope.
3. **The environment.**  Which FFT backend actually ran, whether numba is
   present, the library version and a hash of its source, the BLAS build and
   thread count, numpy's SIMD dispatch, and a digest of the material tables.

Plus the guard verdicts: every warning a lumenairy module emitted from the
calling thread during the call, untruncated, and the measured value /
threshold / disposition of the instrumented guards (``guards``) -- recorded
whether the guard warned, raised or was silenced.

WARNINGS: WHAT IS CAPTURED AND WHAT IS NOT (review F6).  CAPTURED: every call
of the Python-level ``warnings.warn`` / ``warnings.warn_explicit`` made while
a record is active in the CALLING thread, from a frame whose module name
starts with ``lumenairy`` (for ``warn_explicit`` also when the module or
filename it is given names lumenairy).  The copy is taken before the filters
run, so a warning the caller silenced, one Python's once-per-location rule
would swallow, and one turned into an exception by ``-W error`` are all in
the record.  NOT CAPTURED -- each of these is still delivered to the caller
exactly as it would be without the record:

* Warnings raised from C code through the C API (``PyErr_WarnEx``), which
  never calls the Python ``warnings.warn`` the hook wraps: numpy's
  floating-point error reports under ``np.seterr`` mode ``'warn'``
  (``RuntimeWarning: divide by zero / overflow / invalid value encountered in
  <ufunc>``), numpy's ``ComplexWarning`` (imaginary part discarded), and any
  warning from compiled scipy, pyFFTW or numba code.  A floating-point error
  under mode ``'ignore'`` (numpy's default for underflow, and inside the
  library's own ``np.errstate(...='ignore')`` blocks) raises no warning at
  all and leaves nothing to capture.
* Python-level warnings issued by OTHER packages: the hook sees them but keeps
  only lumenairy frames -- e.g. scipy.linalg's ``LinAlgWarning`` for an
  ill-conditioned solve, numpy or numba deprecation warnings, a warning from a
  user callback such as ``progress=``.
* Warnings issued in any OTHER thread: records are per thread, so a worker
  thread started by an instrumented call (row-band or Newton pools, ...)
  records nothing.  Worker PROCESSES are recorded only where their record is
  adopted (the parallel multi-chain, :func:`adopt_child`).

Why numpy's floating-point errors are not captured: the only per-call hook
numpy offers, ``np.seterr(...='call')`` with ``np.seterrcall``, REPLACES the
RuntimeWarning the caller would get (the callback receives the error kind,
not the ufunc name, so the original warning cannot be re-issued unchanged);
and a hook on the display path (``warnings._showwarnmsg``) sees only warnings
that pass the filters and the once-per-location registry, so the record
would depend on process history.  The first changes warning behaviour, the
second contradicts capture-before-filters, so neither is done.
``tests/unit/test_numerics_fingerprint_propagators.py`` pins each limit.

SCHEMA (``SCHEMA`` = ``'lumenairy.numerics_fingerprint/1'``) -- a JSON-safe dict::

    {
      'schema':  'lumenairy.numerics_fingerprint/1',
      'entry':   'lumenairy.propagators.carrier.propagate_traced_carrier_chain',
      'params':  {keyword: value, ...},   # every bound argument after defaults
      'resolved': {name: value, ...},     # internal resolutions (None -> value,
                                          #  'auto' -> choice, alias -> canon)
      'substitutions': [ {param, callee, callee_default, used, source}, ... ],
      'guards':  [ {guard, fired, disposition, value, threshold, message}, ...],
      'warnings': [ {category, message, where}, ... ],   # untruncated
      'fft':     {'pyfftw': n, 'scipy': n, 'numpy': n, 'cupy': n, ...},
      'children': [ <same record minus environment>, ... ],
      'environment': {                    # top-level record only
         'library': {'version', 'source_sha256', 'path'},
         'python', 'numpy', 'scipy', 'numba_available',
         'fft': {pyfftw_available, pyfftw_importable, use_pyfftw,
                 use_scipy_fft, pyfftw_fallback_on_error, fftw_threads, ...},
         'flags': {'module.NAME': value, ...},
         'era_flags': traced_flag_state(),
         'knobs': _knobs.snapshot(),
      },
      'error': '<repr>'                   # only if building the record failed
    }

``params`` summarises an array by its shape and dtype; an array of at most
``_SMALL_ARRAY`` (64) elements is a parameter, not data, and is inlined
verbatim.  The record says HOW a result was computed, not what it was
computed FROM: a field array is an INPUT (a pipeline keys its artifacts on
its inputs), so its CONTENT is not hashed by default (package 1c; it cost
0.1 ms at 64^2 and 1.6 ms at 256^2 per call).  Content hashing is an opt-in:
``with recording_numerics(hash_arrays=True):`` for the calls in that block,
or the process-wide switch :data:`HASH_ARRAYS` -- either adds
``'sha256_16'`` (the first 16 hex digits of the SHA-256 of the array's
C-order bytes) for arrays of at most ``_HASH_ARRAY`` (65536) elements.  The
switch cannot change a result and is not keyed.  The material-table digest
always hashes.  Leading-underscore out-parameters (``_period_out`` ...) are
recorded only as given / not given.

LAZY ENVIRONMENT (package 1c).  At call time a top-level record keeps
REFERENCES to the raw state its environment is built from -- the flag
values that are plain scalars, strings or tuples of them (review F10: every
other upper-case name of a flag module, a cache, lock, array or module, is
SKIPPED, never referenced, and listed with its type name under
``environment['snapshot_skipped']``), every knob value, the material tables
frozen as tuples, the
resolved-glass cache entries, the live BLAS thread counts, a copy of the
pyFFTW probe -- and serialises them only when the record is READ (any dict
access to ``environment``, ``json.dumps``, ``pickle``, ``copy``).  Reading
late equals reading at call time because every value kept is immutable or a
copy the snapshot made for itself; the test suite enumerates the live
registries and fails on a mutable one.  The environment of a record read
later is therefore the environment AT THE CALL, not at the read.
Consecutive records with equal snapshots share their sections (``flags``,
``knobs``, ...), so the environment is READ-ONLY, enforced (review F1):
every section is a frozen dict / list and an edit raises ``TypeError``.
``copy.deepcopy``, ``pickle`` and ``json`` round trips give a plain,
mutable copy that is the caller's own.

OPT-OUT (package 1c): ``with numerics_unrecorded():`` runs instrumented calls
of that block, in that thread, without a record -- for hot loops.  It is
explicit and visible: where the fingerprint would be, a result made there
carries ``{'schema', 'entry', 'numerics': 'numerics not recorded'}``
(:data:`NOT_RECORDED`); ``numerics_cache_key()`` raises inside the block;
the staged pipeline refuses to key or store such a result
(:func:`contains_unrecorded`).  There is deliberately no module switch.

COST (review F6).  A recorded TOP-LEVEL call pays a fixed cost that does not
depend on the grid, about 0.12 ms: measured by the review on
``angular_spectrum_propagate`` at 64x64, one variant per process, under
41-76 % box load, the undecorated call took 189-200 us, the recorded call
313-317 us and the call inside ``numerics_unrecorded()`` 146-180 us (the
base cost, within the noise).  It is mostly the call-time snapshot, the
parameter summary and the record itself.  At 64x64 that is more than the
computation (about 1.6x the base under that load); at 256x256 it is a few
percent; at 1024x1024 nothing is measurable.  A nested call (a child
record) pays less: no snapshot.  For a hot loop of small calls,
``with numerics_unrecorded():`` removes it.

MATERIALS IN THE KEY.  The digest covers the bundled tables and every user
registration (``register_fixed_glass``, ``load_material``, a direct table
edit): those can change a result, and a worker process that does not
inherit one is REFUSED by its parent's key check rather than served a
different index.  It leaves out the content-derived pseudo-glasses
(``'__spherical_<n>'`` / ``'__aspheric_<n>'``) that building a lens
registers on demand: the name is the value, so they cannot change a result,
and counting them made the key depend on which lenses the process had
happened to build (G1).  A CALLABLE glass (``GLASS_REGISTRY[g] = lambda
wl: ...``) is recorded by its qualified name only, so two different
callables could share a key (review F5): the key REFUSES a callable glass
without an identity, :func:`lumenairy.glass.identified_glass` gives it one
(name + version token, which enter the key), and a record lists every
callable glass under ``materials['callable_glasses']`` with its identity or
``'anonymous'``.

WHERE TO FIND IT.
* Result objects that can carry an attribute get ``.numerics_fingerprint``:
  :class:`TracedCarrierChainResult`, :class:`TracedCarrierChainMultiResult`,
  :class:`AggregateResult` (and its field), the :class:`CarrierField` that
  ``re_reference`` returns.  :func:`numerics_fingerprint` reads it.
* Entry points that return a bare ``ndarray`` (the lens elements, the
  readouts) cannot carry one without changing the returned type.  Their record
  is (a) a CHILD of the calling instrumented entry point's record, (b)
  :func:`last_numerics_fingerprint` in the calling thread, and (c) collected by
  ``with recording_numerics() as recs:``.

CACHE KEYS.  :func:`numerics_cache_key` is the part of the ENVIRONMENT that can
change a returned bit: tiers ``'model'`` (switches that change the model or a
route) and ``'arithmetic'`` (things that change only the rounding: the FFT
backend that will run, the pyFFTW planner, the BLAS build and its thread
count as CONFIGURED at import -- never the live count, which a concurrent cap
moves --, numpy's SIMD dispatch, the pyFFTW / numba versions), minus the
``'resources'`` tier (FFT thread counts -- measured bitwise neutral -- cache
sizes, pools, storage, RAM-cache budgets, warned-once state, lazily
resolved latches and the location of numba's compile cache, the record's
``'numba_cache'`` section), which cannot change a result.  The material tables enter
as a digest.  The key never depends on process history or import order: the
owners of every flag and knob are imported first and latches are excluded.
``validation/pipeline`` puts it in every stage key.
:func:`flag_tier` / :func:`knob_tier` give the classification; an
unclassified name is ``'model'`` (the conservative side: an unknown switch
orphans a cache rather than serving a stale one).

THREADING.  Records are kept per THREAD.  An instrumented entry point called
from a worker thread that its instrumented parent started is recorded as a
top-level record in that thread, not as a child.  FFT backend counts are
process-global counters read before and after the call, so a concurrent FFT
in another thread is counted too (over-reports, never under-reports).

A DIAGNOSTIC MUST NEVER KILL A PROPAGATION.  Every step that builds a record
is guarded; a failure lands in ``'error'`` and the computation proceeds.

Author: Andrew Traverso
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import importlib
import inspect
import json
import math
import operator
import os
import sys
import threading
import warnings
from typing import Any, Callable, Dict, Iterator, List, Optional

from ._cache_registry import register_cache_clearer as _register_cache_clearer

__all__ = [
    'SCHEMA',
    'numerics_fingerprint',
    'last_numerics_fingerprint',
    'recording_numerics',
    'numerics_environment',
    'numerics_cache_key',
    'library_source_sha256',
    'flag_tier',
    'knob_tier',
    'all_warnings',
    'all_guards',
    'numerics_unrecorded',
    'NOT_RECORDED',
    'is_unrecorded',
    'contains_unrecorded',
]

SCHEMA = 'lumenairy.numerics_fingerprint/1'

#: ONE lock for every memo table of this module (the ``*_CACHE`` globals,
#: ``_DTYPE_NAMES``, ``_ERA_MODULES``, ``_TP_CONTROLLER``,
#: ``_DIST_VERSIONS``).  Each table is read without it (a dict / list read
#: is atomic) and WRITTEN under it, re-checking first, so concurrent first
#: uses cannot double-fill or tear a slice assignment.  Only the store is
#: held under the lock, never the computation, so no write path nests it.
#: The tables are drained by ``clear_all_registered_caches`` (enrolled at the
#: end of this module).
_RECORD_CACHE_LOCK = threading.Lock()

#: The propagation modules whose upper-case module constants are recorded --
#: the 19 modules of the options census (``PROPAGATION_OPTIONS_CENSUS_
#: module_flags.csv``), which between them hold all 274 switches and
#: calibration constants the census found.  Discovered, not enumerated per
#: name: a constant added tomorrow is recorded tomorrow.
FLAG_MODULES = (
    'lumenairy.elements._lens_traced',
    'lumenairy.elements._lens_imap',
    'lumenairy.elements._lens_real',
    'lumenairy.elements._lens_traced_multibranch',
    'lumenairy.elements._lens_traced_uniform',
    'lumenairy.elements.lenses_maslov',
    'lumenairy.elements.lenses_gbd',
    'lumenairy.propagators.carrier',
    'lumenairy.propagators.carrier_field',
    'lumenairy.propagators.fft_infra',
    'lumenairy.propagators._bluestein',
    'lumenairy.propagators.asm',
    'lumenairy.propagators.rs',
    'lumenairy.propagators.gbd',
    'lumenairy.propagators.fga',
    'lumenairy.propagators.asymptotic_maslov',
    'lumenairy.propagators.system',
    'lumenairy.propagators.hf',
    'lumenairy.propagators.hfpi',
    # stage 2: the ONE complex-field resampler's order / guard constants
    'lumenairy._math.field_resample',
)

# ---------------------------------------------------------------------------
# The one broad except
# ---------------------------------------------------------------------------
def _safely(fn, *args, **kwargs):
    """``(True, fn(*args, **kwargs))``, or ``(False, '<Type>: <message>')``.

    THE ONLY broad ``except`` in this module, and the reason it is broad: a
    record is built from ARBITRARY objects (a caller's keyword values, a
    registered knob getter, a result object) whose failure modes are not a
    declared type set, and a diagnostic must never be the thing that kills a
    propagation.  The failure is not swallowed -- it lands in the record's
    ``'error'`` field (or the value's ``'error'`` key)."""
    try:
        return True, fn(*args, **kwargs)
    except Exception as exc:                         # noqa: BLE001
        return False, f'{type(exc).__name__}: {exc}'[:300]


# ---------------------------------------------------------------------------
# Tier classification
# ---------------------------------------------------------------------------
#: Flags that change only the ROUNDING of a result (which FFT library, which
#: compiled kernel, which planner).  Still keyed: the user's standing rule is
#: that a run's final numbers come from ONE configuration, and splicing
#: rounding-different chains is an explicit, opt-in act.
_ARITHMETIC_FLAGS = frozenset({
    'USE_PYFFTW', 'USE_SCIPY_FFT', 'FFTW_MIN_SIZE', '_PYFFTW_PLAN_FLAGS',
    '_PYFFTW_AUTO_PROMOTE', '_PYFFTW_AUTO_PROMOTE_SHIPPED',
    '_PYFFTW_AUTO_PROMOTE_THRESHOLD', '_MASLOV_USE_NUMBA',
    '_NUMEXPR_MIN_SIZE', '_NE_MIN_SIZE', 'SCIPY_FFT_AVAILABLE',
    'NUMEXPR_AVAILABLE',
})

#: Flags that cannot change a returned bit, named one by one (the fragment
#: rule below catches the rest).
#:
#: * FFT THREAD COUNTS.  Measured bitwise identical: pyFFTW 1 vs 8 threads
#:   (FFTW_ESTIMATE) and scipy workers 1 vs -1, at 256^2 and 1024^2 and on
#:   ``tangent_facet`` at 1024^2 (review F7).  Keying them made boxes with
#:   different core counts (or affinity masks) disagree for nothing.
#: * AVAILABILITY PROBES whose deterministic answer is keyed elsewhere:
#:   ``PYFFTW_AVAILABLE`` is a ``find_spec`` answer (the key carries the
#:   import probe's ``importable`` instead); ``CUPY_AVAILABLE`` is consulted
#:   only by a GPU call, whose ``use_gpu`` keyword is in the call's params.
#: * ``PYFFTW_FALLBACK_ON_ERROR`` acts only when pyFFTW FAILS at run time;
#:   which backend then ran is in the record's ``fft`` counts.
#: * ``_PYFFTW_PLAN_MAX_BYTES_PER_BUFFER`` is a plan-cache limit scaled from
#:   the box's RAM.
#: * LAZILY RESOLVED LATCHES: module globals that start as ``None`` and are
#:   filled on first use (a compiled regex, a kernel table, the numba probe,
#:   a recorded import failure).  Keying them made the key depend on whether
#:   the calling process had already run that route (review F1b: after the
#:   first FGA call ``fga._NUMBA`` went None -> True and ``fga._KERNELS``
#:   left the scalar scan).  ``tests/unit/test_numerics_fingerprint.py``
#:   lists every upper-case global a flag module assigns inside a function,
#:   so a new latch cannot slip into the key unclassified.
_RESOURCE_FLAGS = frozenset({
    'SCIPY_FFT_WORKERS', 'FFTW_THREADS', '_FFTW_DEFAULT_THREAD_CAP',
    'PYFFTW_AVAILABLE', 'CUPY_AVAILABLE', 'PYFFTW_FALLBACK_ON_ERROR',
    '_PYFFTW_PLAN_MAX_BYTES_PER_BUFFER',
    '_GUARD_NAME_RE', '_KERNELS', '_NUMBA', '_PYFFTW_IMPORT_ERROR',
    '_PYFFTW_PROBE', 'HASH_ARRAYS',
})

#: Name fragments marking a constant that cannot change a returned bit:
#: caches, pools, timeouts, counters, warned-once latches, memory accounting
#: for worker sizing.  Matched against the name with leading underscores
#: stripped.
_RESOURCE_FRAGMENTS = (
    'CACHE', 'POOL', 'TIMEOUT', 'WARNED', 'LOGGED', 'HITS', 'INFLIGHT',
    'REGISTERED', 'REFUSED', 'FIRST_FFT_THREAD', 'SHARED_BUFFERS_UNSAFE',
    'DOUBLE_BUFFER', 'NEWTON_WORKER_', 'PERSISTENT', 'PARALLEL_AMP',
    'ATEXIT', 'PAYLOAD_KEY', 'DEFERRED_', 'GENERATION',
    # perf/traced-pipeline row-band threading: measured bit-identical to the
    # serial loop (elementwise bands), and resolved lazily from None to the
    # CPU count on first use, so keying it would orphan caches by call order.
    'ROW_THREADS',
)

#: Knob tiers.  Unknown knobs are 'model'.  Thread knobs are resources (see
#: ``_RESOURCE_FLAGS``); the BLAS pool the process actually runs with is
#: keyed from ``threadpoolctl`` in the ``'arithmetic'`` section instead of
#: from the RCWA cap request (which is ``None`` = untouched by default).
_KNOB_TIERS = {
    'default_complex_dtype': 'model',
    'default_real_dtype': 'model',
    'default_wave_propagator': 'model',
    'default_dy': 'model',
    'lens_sag_dtype': 'model',
    'max_ram': 'model',
    'pyfftw_planner': 'arithmetic',
    'fft_auto_promote': 'arithmetic',
    'fft_threads': 'resources',
    'blas_threads': 'resources',
    'fft_fallback': 'resources',
    'fft_double_buffer': 'resources',
    'fft_plan_cache_size': 'resources',
    'fft_plan_max_bytes_per_buffer': 'resources',
    'asm_cache_size': 'resources',
    'cache_budget': 'resources',
    'pointwise_cos_grid_cache_budget': 'resources',
    'lens_parallel_amp': 'resources',
    'storage_backend': 'resources',
    'library_path': 'resources',
    'low_memory_prior': 'resources',
}

#: EVERY module that registers a knob (``register_knob``).  A cache key
#: imports all of them first and keys ONLY knobs registered by one of them,
#: so the key cannot depend on which modules the calling process happened to
#: import (review F1b: ``import lumenairy.elements.rcwa`` used to add the
#: ``blas_threads`` knob to the key).  The test suite checks this list
#: against every ``register_knob`` call site in the tree.
_KEY_KNOB_OWNERS = (
    'lumenairy.propagators.fft_infra',
    'lumenairy.elements._lens_real',
    'lumenairy.elements._lens_traced',
    'lumenairy.memory',
    'lumenairy.cache',
    'lumenairy.io.storage',
    'lumenairy.user_library',
    'lumenairy.elements.rcwa._blas',
)

KEY_TIERS = ('model', 'arithmetic')


def flag_tier(name: str) -> str:
    """``'model'``, ``'arithmetic'`` or ``'resources'`` for a module constant
    NAME (module-independent)."""
    if name in _RESOURCE_FLAGS:
        return 'resources'
    if name in _ARITHMETIC_FLAGS:
        return 'arithmetic'
    core = name.lstrip('_')
    for frag in _RESOURCE_FRAGMENTS:
        if frag in core:
            return 'resources'
    return 'model'


def knob_tier(name: str) -> str:
    """Tier of a registered ``_knobs`` knob; unknown knobs are ``'model'``."""
    return _KNOB_TIERS.get(name, 'model')


# ---------------------------------------------------------------------------
# JSON-safe summaries
# ---------------------------------------------------------------------------
_MAX_DEPTH = 6
_MAX_ITEMS = 256
_SMALL_ARRAY = 64          # elements inlined verbatim
_HASH_ARRAY = 1 << 16      # elements hashed WHEN hashing is on (see below)

#: Opt-in content hashing of array arguments (package 1c decision: OFF).
#: ``True`` adds ``'sha256_16'`` to the summary of every array of
#: ``_SMALL_ARRAY < size <= _HASH_ARRAY`` elements.  Process-wide; for a
#: scoped opt-in use ``recording_numerics(hash_arrays=True)``.  Classified
#: 'resources' (it cannot change a result) and not keyed.
HASH_ARRAYS = False


def _hashing() -> bool:
    v = getattr(_TLS, 'hash_arrays', None)
    return HASH_ARRAYS if v is None else v


@contextlib.contextmanager
def _hash_arrays_scope(value):
    """Set the calling thread's array-hashing override for a block
    (``None`` = follow :data:`HASH_ARRAYS`); restores the previous one."""
    prev = getattr(_TLS, 'hash_arrays', None)
    _TLS.hash_arrays = value
    try:
        yield
    finally:
        _TLS.hash_arrays = prev


def _float(v: float):
    return v if math.isfinite(v) else repr(v)


def jsonable(v: Any, _depth: int = 0) -> Any:
    """A deterministic JSON-safe summary of ``v``.

    Never raises, never embeds a memory address, never converts a large array
    (or a device array) to a list."""
    t = type(v)
    if t is bool or t is str or v is None:          # exact types: fast path,
        return v                                     # same output as below
    if t is int:
        return v
    if t is float:
        return v if math.isfinite(v) else repr(v)
    ok, out = _safely(_jsonable, v, _depth)
    return out if ok else {'unrepresentable': type(v).__name__, 'error': out}


def _jsonable(v, d):
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float):
        return _float(v)
    if isinstance(v, complex):
        return {'complex': [_float(v.real), _float(v.imag)]}
    np = sys.modules.get('numpy')
    if np is not None:
        if isinstance(v, np.generic):
            return _jsonable(v.item(), d)
        if isinstance(v, np.dtype):
            return {'dtype': str(v)}
        if isinstance(v, type) and issubclass(v, np.generic):
            return {'dtype': str(np.dtype(v))}
        if isinstance(v, np.ndarray):
            return _array_summary(v, np)
    if d >= _MAX_DEPTH:
        return {'type': type(v).__name__, 'truncated': 'depth'}
    if isinstance(v, dict):
        items = list(v.items())
        out = {str(k): _jsonable(x, d + 1) for k, x in items[:_MAX_ITEMS]}
        if len(items) > _MAX_ITEMS:
            out['__truncated_items__'] = len(items)
        return out
    if isinstance(v, (list, tuple)):
        if hasattr(v, '_asdict'):                    # NamedTuple
            return {'type': type(v).__name__,
                    'fields': _jsonable(dict(v._asdict()), d + 1)}
        out = [_jsonable(x, d + 1) for x in list(v)[:_MAX_ITEMS]]
        if len(v) > _MAX_ITEMS:
            out.append({'__truncated_items__': len(v)})
        return out
    if isinstance(v, (set, frozenset)):
        return sorted((_jsonable(x, d + 1) for x in v), key=repr)
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        fl = {}
        for f in dataclasses.fields(v):
            try:
                fl[f.name] = _jsonable(getattr(v, f.name), d + 1)
            except AttributeError:
                fl[f.name] = 'unreadable'
        return {'type': type(v).__name__, 'fields': fl}
    if callable(v):
        out = {'callable': f"{getattr(v, '__module__', '?')}."
                           f"{getattr(v, '__qualname__', type(v).__name__)}"}
        ident = getattr(v, '__lumenairy_glass_identity__', None)
        if isinstance(ident, tuple) and len(ident) == 2:
            out['identity'] = [str(ident[0]), str(ident[1])]
        return out
    # device / foreign arrays: shape and dtype only, never a host copy
    if hasattr(v, 'shape') and hasattr(v, 'dtype'):
        try:
            return {'array': type(v).__module__ + '.' + type(v).__name__,
                    'shape': [int(s) for s in v.shape], 'dtype': str(v.dtype)}
        except (TypeError, ValueError, AttributeError):
            return {'array': type(v).__name__}
    r = repr(v)
    if ' at 0x' in r:
        r = type(v).__name__
    return {'object': type(v).__module__ + '.' + type(v).__name__,
            'repr': r[:300]}


_DTYPE_NAMES: Dict[Any, str] = {}


def dtype_name(dt) -> str:
    """``str(dt)`` for a numpy dtype, cached (numpy formats a dtype's name in
    Python, ~4 us a time; a small call's record formats two)."""
    try:
        return _DTYPE_NAMES[dt]
    except (KeyError, TypeError):
        pass
    s = str(dt)
    try:
        with _RECORD_CACHE_LOCK:
            if len(_DTYPE_NAMES) < 256:
                _DTYPE_NAMES[dt] = s
    except TypeError:                     # unhashable dtype-like
        pass
    return s


def _array_summary(a, np):
    out = {'ndarray': [int(s) for s in a.shape], 'dtype': dtype_name(a.dtype)}
    if a.size <= _SMALL_ARRAY:
        out['values'] = _jsonable(a.tolist(), 1)
    elif a.size <= _HASH_ARRAY and _hashing():
        # Hashed through the buffer protocol: the same bytes, hence the same
        # digest, as hashing ``.tobytes()``, without the full copy (1c: ~1 ms
        # of the per-call cost of a 256^2 free-space call).
        h = hashlib.sha256(np.ascontiguousarray(a).view(np.uint8))
        out['sha256_16'] = h.hexdigest()[:16]
    return out


# ---------------------------------------------------------------------------
# Library identity
# ---------------------------------------------------------------------------
_LIB_SHA: Optional[str] = None
_LIB_SHA_LOCK = threading.Lock()


def library_source_sha256() -> str:
    """SHA-256 over every ``lumenairy/**/*.py`` (relative path + bytes, sorted,
    ``__pycache__`` pruned) -- the same algorithm as the staged pipeline's
    ``lumenairy_source_sha``.  Computed once per process: a process that edits
    the tree mid-run keeps the hash of the code it imported."""
    global _LIB_SHA
    if _LIB_SHA is None:
        with _LIB_SHA_LOCK:
            if _LIB_SHA is None:
                root = os.path.dirname(os.path.abspath(__file__))
                h = hashlib.sha256()
                for dirpath, dirnames, filenames in os.walk(root):
                    dirnames[:] = sorted(x for x in dirnames
                                         if x != '__pycache__')
                    for name in sorted(filenames):
                        if not name.endswith('.py'):
                            continue
                        p = os.path.join(dirpath, name)
                        h.update(os.path.relpath(p, root).replace(
                            '\\', '/').encode())
                        # in 64 KiB blocks: the same digest as hashing the
                        # whole file, without a transient copy of the
                        # largest module (~1 MB) inside the first
                        # instrumented call's memory peak (1c: it pushed
                        # the measured cold ASM peak past its estimate)
                        with open(p, 'rb') as fh:
                            for block in iter(lambda: fh.read(1 << 16),
                                              b''):
                                h.update(block)
                _LIB_SHA = h.hexdigest()
    return _LIB_SHA


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
_TYPES_CACHE: Optional[tuple] = None


def _flag_types():
    global _TYPES_CACHE
    if _TYPES_CACHE is None:
        import numpy as np
        with _RECORD_CACHE_LOCK:
            _TYPES_CACHE = (bool, int, float, str, type(None), type,
                            np.dtype)
    return _TYPES_CACHE


#: Per-module candidate names (upper-case, not dunder), re-derived when the
#: module's namespace changes size.  Reading ~400 values by name is ~10x
#: cheaper than walking every module dict on each record (review F4).
_NAME_CACHE: Dict[str, tuple] = {}


def _candidate_names(mn: str, mod) -> list:
    d = vars(mod)
    hit = _NAME_CACHE.get(mn)
    if hit is not None and hit[0] == len(d) and hit[1] is d:
        return hit[2]
    names = []
    for n in list(d):
        if n.startswith('__'):
            continue
        core = n.lstrip('_')
        if core and core.isupper():
            names.append(n)
    entry = (len(d), d, names, _tuple_getter(names))
    with _RECORD_CACHE_LOCK:
        _NAME_CACHE[mn] = entry
    return names


def _tuple_getter(names):
    """A C-level reader of ``names`` from a dict that always returns a
    tuple (``itemgetter`` returns a bare value for one name)."""
    import operator
    if not names:
        return lambda d: ()
    g = operator.itemgetter(*names)
    if len(names) == 1:
        return lambda d: (g(d),)
    return g


def _module_values(mn: str, mod) -> tuple:
    """``(names, values)`` of a flag module's candidate names; raises
    ``KeyError`` if a cached name was deleted."""
    names = _candidate_names(mn, mod)
    return names, _NAME_CACHE[mn][3](vars(mod))


def _raw_flags(modules, import_missing: bool, tiers) -> list:
    """``[(qualified_name, value), ...]`` for every upper-case module-level
    scalar in ``modules`` (unconverted; see :func:`module_flag_state`)."""
    types = _flag_types()
    np = sys.modules.get('numpy')
    out = []
    for mn in modules:
        mod = sys.modules.get(mn)
        if mod is None and import_missing:
            mod = importlib.import_module(mn)
        if mod is None:
            continue
        d = vars(mod)
        for n in _candidate_names(mn, mod):
            if n not in d:
                continue
            v = d[n]
            if not isinstance(v, types):
                continue
            if isinstance(v, type) and (np is None
                                        or not issubclass(v, np.generic)):
                continue
            if tiers is not None and flag_tier(n) not in tiers:
                continue
            out.append((f'{mn}.{n}', v))
    return out


def module_flag_state(modules=None, *, import_missing=False,
                      tiers=None) -> Dict[str, Any]:
    """``{'module.NAME': jsonable(value)}`` for every upper-case module-level
    scalar (bool / int / float / str / None / numpy scalar type / dtype) in
    ``modules``.

    SCOPE, exactly (review F2d): the 19 :data:`FLAG_MODULES` only, and only
    SCALAR values.  Upper-case constants in the other ~120 lumenairy modules a
    call can load (``raytrace.*``, ``memory.*``, ``glass.*``, the backends)
    are not scanned, and neither are non-scalar constants inside the 19
    (tuples such as ``_PYFFTW_PLAN_FLAGS`` -- covered in practice by the
    ``pyfftw_planner`` knob -- dicts, compiled objects).  The material tables
    are keyed separately (``materials``).

    The discovery rule is the test suite's niche-C11 leak guard's rule
    (``tests/conftest.py``), so the two cannot disagree about what a flag is.
    ``import_missing=False`` reads only modules already imported -- a module
    that was never imported cannot have influenced the call.  A CACHE KEY
    passes ``True`` so the key does not depend on import history.  ``tiers``
    filters by :func:`flag_tier`.  ``modules=None`` reads
    :data:`FLAG_MODULES` at call time."""
    if modules is None:
        modules = FLAG_MODULES
    return {k: jsonable(v) for k, v in _raw_flags(modules, import_missing,
                                                   tiers)}


def _knob_state(tiers=None, for_key=False) -> Dict[str, Any]:
    """Knob values.  ``for_key``: import every owner first, keep only knobs
    an owner in :data:`_KEY_KNOB_OWNERS` registered, and let a failing getter
    RAISE (a key must never carry an error string in place of a value)."""
    if for_key:
        for mn in _KEY_KNOB_OWNERS:
            importlib.import_module(mn)
    from . import _knobs
    out = {}
    for name in _knobs.knobs():
        if tiers is not None and knob_tier(name) not in tiers:
            continue
        getter = _knobs._REGISTRY[name].getter
        if for_key:
            if getattr(getter, '__module__', None) not in _KEY_KNOB_OWNERS:
                continue
            out[name] = jsonable(getter())
            continue
        ok, val = _safely(getter)
        out[name] = jsonable(val) if ok else {'error': val}
    return out


#: Tier of each entry of the environment's ``fft`` section; ``KEY_TIERS``
#: filters it like everything else (review F7: the tier split was decorative
#: while this section re-entered the key whole).
_FFT_ITEM_TIERS = {
    'use_pyfftw': 'arithmetic',
    'use_scipy_fft': 'arithmetic',
    'scipy_fft_available': 'arithmetic',
    'fftw_min_size': 'arithmetic',
    'pyfftw_importable': 'arithmetic',
    'configured_2d_backend': 'arithmetic',
    'pyfftw_available': 'resources',
    'pyfftw_fallback_on_error': 'resources',
    'fftw_threads': 'resources',
    'scipy_fft_workers': 'resources',
    'pyfftw_import': 'resources',
}


def _fft_probe(fi) -> Dict[str, Any]:
    probe = getattr(fi, 'pyfftw_import_state', None)
    if not callable(probe):
        return {}
    # ``attempt=True`` is cached once per process inside fft_infra, so this
    # is one dict build after the first call (review F8).
    ok, val = _safely(probe, attempt=True)
    return dict(val) if ok and isinstance(val, dict) else {'error': val}


def _fft_environment(tiers=None, import_owner=False, values=None,
                     probe=None) -> Dict[str, Any]:
    """The FFT section.  ``values`` / ``probe``: fft_infra's candidate
    values and import probe as taken by a record's snapshot (``values=None``
    reads the live module)."""
    if values is None:
        fi = sys.modules.get('lumenairy.propagators.fft_infra')
        if fi is None:
            if not import_owner:
                return {}
            fi = importlib.import_module('lumenairy.propagators.fft_infra')
        values = vars(fi)
        probe = _fft_probe(fi)
    imp = probe or {}
    get = values.get
    importable = imp.get('importable')
    out = {
        'pyfftw_available': bool(get('PYFFTW_AVAILABLE', False)),
        'pyfftw_importable': importable,
        'use_pyfftw': bool(get('USE_PYFFTW', False)),
        'use_scipy_fft': bool(get('USE_SCIPY_FFT', False)),
        'scipy_fft_available': bool(get('SCIPY_FFT_AVAILABLE', False)),
        'pyfftw_fallback_on_error': bool(
            get('PYFFTW_FALLBACK_ON_ERROR', False)),
        'fftw_threads': int(get('FFTW_THREADS', 0)),
        'scipy_fft_workers': jsonable(get('SCIPY_FFT_WORKERS', None)),
        'fftw_min_size': int(get('FFTW_MIN_SIZE', 0)),
        # ``loaded`` is process HISTORY (has an FFT run yet?): record only.
        'pyfftw_import': imp,
    }
    # What the CPU 2-D dispatch will select for a large complex array -- from
    # IMPORTABILITY, not ``find_spec``: on a box whose pyFFTW DLL is blocked
    # the dispatch falls back to scipy, and so must this (review F8).
    if out['use_pyfftw'] and out['pyfftw_available'] and importable:
        out['configured_2d_backend'] = 'pyfftw'
    elif out['use_scipy_fft'] and out['scipy_fft_available']:
        out['configured_2d_backend'] = 'scipy'
    else:
        out['configured_2d_backend'] = 'numpy'
    if tiers is not None:
        out = {k: v for k, v in out.items()
               if _FFT_ITEM_TIERS.get(k, 'model') in tiers}
    return out


def _numba_available() -> Optional[bool]:
    lt = sys.modules.get('lumenairy.elements._lens_traced')
    if lt is not None and hasattr(lt, '_NUMBA_AVAILABLE'):
        return bool(lt._NUMBA_AVAILABLE)
    try:
        import importlib.util as _ilu
        return _ilu.find_spec('numba') is not None
    except (ImportError, ValueError):
        return None


#: Item tiers of the ``'numba_cache'`` section (as :data:`_FFT_ITEM_TIERS`
#: for the FFT section): where numba's on-disk compile cache lives and how
#: that was chosen (``lumenairy._numba_cache``).  It cannot change a result:
#: numba's index key carries the CPU name and features, so a kernel served
#: from a cache only this machine writes is the kernel this machine compiles.
#: Every item is 'resources', so the section is never keyed (and not added to
#: the key as an empty section either, which would move every existing key).
_NUMBA_CACHE_ITEM_TIERS = {
    'dir': 'resources',
    'source': 'resources',
    'defaulted': 'resources',
    'on_disk': 'resources',
    'reason': 'resources',
}


def _numba_cache_environment(tiers=None) -> Dict[str, Any]:
    """The ``'numba_cache'`` section: ``{'dir', 'source', 'defaulted'}`` as
    resolved when lumenairy was imported (fixed for the life of the
    process).  ``tiers``: keep only the items of those tiers."""
    nc = sys.modules.get('lumenairy._numba_cache')
    if nc is None:
        return {}
    ok, val = _safely(nc.cache_state)
    out = dict(val) if ok and isinstance(val, dict) else {'error': val}
    if tiers is not None:
        out = {k: v for k, v in out.items()
               if _NUMBA_CACHE_ITEM_TIERS.get(k, 'model') in tiers}
    return out


_DIST_VERSIONS: Dict[str, Optional[str]] = {}


def _dist_version(dist: str) -> Optional[str]:
    """Installed distribution version, without importing the package (cached:
    ``importlib.metadata`` costs ~60 ms on its first call)."""
    if dist not in _DIST_VERSIONS:
        from importlib import metadata as _md
        # PackageNotFoundError, or a broken dist-info: "not installed" is the
        # only answer either can give.
        ok, ver = _safely(_md.version, dist)
        with _RECORD_CACHE_LOCK:
            _DIST_VERSIONS[dist] = ver if ok else None
    return _DIST_VERSIONS[dist]


_TP_CONTROLLER: List[Any] = []

#: Environment variables that CONFIGURE a BLAS / OpenMP pool's size.
_BLAS_THREAD_ENV_VARS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                         'MKL_NUM_THREADS', 'BLIS_NUM_THREADS',
                         'GOTO_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')

#: The CONFIGURED BLAS thread count -- the thread-count variables that were
#: set, or ``'default'`` (the library's own default, one thread per core) --
#: read ONCE, when THIS process imports lumenairy, i.e. next to the moment
#: numpy's BLAS sizes its pool from the same variables.  This, not the live
#: count, is what a cache key carries (review N5): on OpenBLAS a thread cap is
#: PROCESS-WIDE and the library applies its own caps around RCWA / PMM sweeps,
#: so a key derived while another thread held a 1-thread cap read 1 instead
#: of 24; and the default live count follows each machine's core count.  The
#: value is in every record's and key's ``arithmetic`` section.
#:
#: NOT WRITTEN TO THE ENVIRONMENT (refactor 1b review, condition 5i).  An
#: interim version wrote the first capture to an environment variable at
#: import so that every spawned child would state its PARENT's configuration
#: (a parent that set OMP / OPENBLAS variables after importing lumenairy, as
#: two test modules did at collection, read 'default' while its workers read
#: the values).  That mutated the process environment on import (inherited by
#: any unrelated subprocess a user started later), and it made a child whose
#: BLAS really initialised under the later variables claim the parent's key.
#: Each process now states ITS OWN configuration: a parent and a worker that
#: run with different BLAS pools have different keys because they are
#: different configurations.  To compare a parent with a worker under one
#: configuration, spawn the worker with the parent's variables (the test
#: suite does, tests/unit/numerics_isolation.py).
#:
#: KNOWN LIMIT: two boxes on 'default' with different core counts share a key
#: and may differ at ~1e-13 on Maslov results (the traced element and the
#: chain are bitwise identical at 1 vs 24 threads).
_BLAS_THREADS_CONFIGURED = (
    {v: os.environ[v] for v in _BLAS_THREAD_ENV_VARS if os.environ.get(v)}
    or 'default')


def _blas_controller():
    """The per-process threadpoolctl controller (enumerated once), or
    ``None`` without threadpoolctl."""
    if not _TP_CONTROLLER:
        try:
            import threadpoolctl
        except ImportError:
            return None
        ctl = threadpoolctl.ThreadpoolController()
        with _RECORD_CACHE_LOCK:
            if not _TP_CONTROLLER:
                _TP_CONTROLLER.append(ctl)
    return _TP_CONTROLLER[0]


def _blas_threads_now():
    """Live thread count of every BLAS pool, in controller order."""
    ctl = _blas_controller()
    if ctl is None:
        return None
    return tuple(int(lib.num_threads) for lib in ctl.lib_controllers
                 if getattr(lib, 'user_api', None) == 'blas')


def _blas_state(fresh: bool, threads=None) -> Any:
    """The BLAS pools loaded in this process: vendor, version, threading
    layer and CPU kernel architecture, plus -- in a RECORD only -- the thread
    count they run with NOW (``fresh`` = a cache key, which carries the
    configured count instead; see :data:`_BLAS_THREADS_CONFIGURED`).

    ``fresh`` re-enumerates the libraries after importing ``scipy.linalg``,
    so the set does not depend on whether scipy's own BLAS was loaded yet; a
    record reuses one controller per process (enumeration costs ~10 ms) and
    reads the live thread counts from it.  ``None`` when ``threadpoolctl`` is
    not installed (then not recorded or keyed -- a known limit).
    ``threads``: the live counts as a record's snapshot took them."""
    try:
        import threadpoolctl
    except ImportError:
        return None
    if fresh:
        importlib.import_module('scipy.linalg')
        ctl = threadpoolctl.ThreadpoolController()
    else:
        ctl = _blas_controller()
    out = []
    it = iter(threads) if threads is not None else None
    for lib in ctl.lib_controllers:
        if getattr(lib, 'user_api', None) != 'blas':
            continue
        out.append({'internal_api': getattr(lib, 'internal_api', None),
                    'prefix': getattr(lib, 'prefix', None),
                    'version': getattr(lib, 'version', None),
                    'threading_layer': getattr(lib, 'threading_layer', None),
                    'architecture': getattr(lib, 'architecture', None)})
        if not fresh:
            out[-1]['num_threads'] = (int(lib.num_threads) if it is None
                                      else next(it))
    return sorted(out, key=lambda e: json.dumps(e, sort_keys=True,
                                                default=str))


_SIMD_CACHE: List[Any] = []


def _numpy_simd() -> Dict[str, Any]:
    """numpy's compiled baseline and the dispatch targets ENABLED on this CPU
    (``__cpu_dispatch__`` intersected with ``__cpu_features__``, which
    honours ``NPY_DISABLE_CPU_FEATURES``).  MEASURED (review F2c): disabling
    X86_V3 moves a thin-lens field by 2.05e-16, so two boxes with the same
    versions and different CPUs (AVX2 vs AVX-512) must not share a key.
    Fixed for the life of the process, so computed once."""
    if not _SIMD_CACHE:
        m = None
        for mn in ('numpy._core._multiarray_umath',
                   'numpy.core._multiarray_umath'):
            try:
                m = importlib.import_module(mn)
                break
            except ImportError:
                continue
        if m is None:
            val = None
        else:
            feats = dict(getattr(m, '__cpu_features__', {}) or {})
            disp = list(getattr(m, '__cpu_dispatch__', []) or [])
            val = {
                'baseline': sorted(getattr(m, '__cpu_baseline__', []) or []),
                'dispatch_enabled': sorted(f for f in disp if feats.get(f))}
        with _RECORD_CACHE_LOCK:
            if not _SIMD_CACHE:
                _SIMD_CACHE.append(val)
    return _SIMD_CACHE[0]


def _arithmetic_environment(fresh: bool, threads=None) -> Dict[str, Any]:
    """Everything outside lumenairy's own switches that changes the ROUNDING
    of a result: the BLAS build and thread count, numpy's SIMD dispatch, and
    the versions of the compiled FFT / JIT libraries (review F2b, F2c).  The
    BLAS thread count enters a key as CONFIGURED at import, a record also
    carries the live count (review N5)."""
    simd = _numpy_simd()
    return {'blas': _blas_state(fresh, threads),
            'blas_threads_configured': jsonable(_BLAS_THREADS_CONFIGURED),
            'numpy_simd': (None if simd is None else
                           {k: list(v) for k, v in simd.items()}),
            'versions': {'pyfftw': _dist_version('pyFFTW'),
                         'numba': _dist_version('numba')}}


_MATERIAL_CACHE: List[Any] = []


#: Name stems of the content-derived pseudo-glasses
#: ``raytrace.trace.surfaces_from_elements`` registers on demand (the rest of
#: the name is the index, written as ``repr(float(n))``).
_CONTENT_DERIVED_GLASS_PREFIXES = ('__spherical_', '__aspheric_')


def _content_derived_glass(name: str, n: Any) -> bool:
    for p in _CONTENT_DERIVED_GLASS_PREFIXES:
        if isinstance(name, str) and name.startswith(p):
            try:
                return float(name[len(p):]) == float(n)
            except (TypeError, ValueError):
                return False
    return False


def _without_content_derived(tabs: Dict[str, Any]) -> Dict[str, Any]:
    """``tabs`` minus the content-derived pseudo-glasses (see
    :func:`_materials`)."""
    fixed = tabs.get('FIXED_INDEX') or {}
    drop = {k for k, v in fixed.items() if _content_derived_glass(k, v)}
    if not drop:
        return tabs
    out = dict(tabs)
    out['FIXED_INDEX'] = {k: v for k, v in fixed.items() if k not in drop}
    reg = tabs.get('GLASS_REGISTRY')
    if isinstance(reg, dict):
        out['GLASS_REGISTRY'] = {k: v for k, v in reg.items()
                                 if k not in drop}
    return out


def _material_signature(tabs: Dict[str, Any]) -> tuple:
    """What the memoised material digest is keyed on: every table's keys
    AND values, compared by CONTENT (``==``, identity first), never by
    object id -- a value edited in place keeps its id (review F2).  The
    values a record holds are frozen (see :func:`_frozen_table_values`), so
    the memo cannot be served a later edit."""
    return tuple((t, tuple(tab), tuple(tab.values()))
                 for t, tab in sorted(tabs.items()) if t != 'FIXED_INDEX') + (
        tuple(sorted(tabs.get('FIXED_INDEX', {}).items())),)


def _same_material_signature(a, b) -> bool:
    ok, same = _safely(lambda: bool(a == b))
    return ok and same


#: Types a table value can hold that cannot change after it is taken.
_IMMUTABLE_LEAVES = (bool, int, float, complex, str, bytes, type(None))


def _deep_immutable(v, _d=0) -> bool:
    if _d > 8:
        return False
    if isinstance(v, _IMMUTABLE_LEAVES):
        return True
    t = type(v)
    if t is tuple or t is frozenset:
        return all(_deep_immutable(x, _d + 1) for x in v)
    np = sys.modules.get('numpy')
    if np is not None and isinstance(v, (np.generic, np.dtype)):
        return True
    # a function / class is held by identity and recorded by name (the
    # callable-glass rule decides whether that is enough for a key)
    return inspect.isfunction(v) or inspect.isbuiltin(v) or isinstance(v, type)


def _frozen_copy(v, _d=0):
    """An immutable copy of a table value: lists / tuples -> tuples, dicts ->
    frozen dicts, sets -> frozensets, arrays -> nested tuples of their
    elements (re-check R1: a read-only array COPY compared elementwise under
    ``==``, so two equal snapshots could not be compared and every later
    record's environment became an error).  Anything else is kept as it
    is."""
    if _d > 8 or _deep_immutable(v):
        return v
    if isinstance(v, (list, tuple)):
        return tuple(_frozen_copy(x, _d + 1) for x in v)
    if isinstance(v, dict):
        return _FrozenDict({k: _frozen_copy(x, _d + 1) for k, x in v.items()})
    if isinstance(v, (set, frozenset)):
        return frozenset(_frozen_copy(x, _d + 1) for x in v)
    np = sys.modules.get('numpy')
    if np is not None and isinstance(v, np.ndarray):
        return _frozen_copy(v.tolist(), _d + 1)
    return v


#: Per material table: ``(values, indices of the mutable values)`` of the last
#: snapshot (review F2).
_TABLE_VERDICT_CACHE: Dict[str, tuple] = {}


def _frozen_table_values(name, tab) -> tuple:
    """The values of one material table AT THIS CALL: immutable values by
    reference, every mutable one as a frozen copy (review F2: a user entry
    such as a list of Sellmeier coefficients edited in place after the call
    must not change the call's record).  Which values are mutable is
    re-derived only when a value is a different OBJECT: an object keeps its
    type, so an in-place edit cannot turn a mutable value immutable or back,
    and every mutable value is copied afresh on each call anyway.  The
    bundled tables cost one tuple and one C-level identity pass per call."""
    vals = tuple(tab.values())
    hit = _TABLE_VERDICT_CACHE.get(name)
    if (hit is not None and len(hit[0]) == len(vals)
            and all(map(operator.is_, hit[0], vals))):
        mut = hit[1]
    else:
        mut = tuple(i for i, v in enumerate(vals) if not _deep_immutable(v))
        with _RECORD_CACHE_LOCK:
            _TABLE_VERDICT_CACHE[name] = (vals, mut)
    if not mut:
        return vals
    out = list(vals)
    for i in mut:
        out[i] = _frozen_copy(vals[i])
    return tuple(out)


def _materials(fresh: bool, tabs=None) -> Dict[str, Any]:
    """``{'digest', 'counts'}`` of the run-mutable material tables
    (``glass.material_tables``: Sellmeier / polynomial coefficients, the
    registry, validity ranges, the user-fixed indices).

    MEASURED (review F2a): re-registering a fixed glass from n = 1.50 to 1.52
    moved a field by relative L2 1.23 with no change of fingerprint or key.
    A cache key hashes the tables in full on every derivation; a record
    reuses the last digest while no table entry has been replaced (object
    identity of every entry, plus the fixed indices by value).  Limit: a
    MODEL glass registered as a callable is hashed by its qualified name,
    not by its code.  ``tabs``: the tables as a record's snapshot froze
    them.

    CONTENT-DERIVED pseudo-glasses are left out (G1 finding: the key moved
    with process history).  ``surfaces_from_elements`` registers
    ``'__spherical_<n>'`` / ``'__aspheric_<n>'`` the first time a lens of
    index n is built; the name IS the value, so such an entry cannot change
    a result, and a fresh process (a spawned worker) re-creates it on
    demand.  Counted in, it made the key depend on which lenses the process
    had happened to build (GLASS_REGISTRY 284 -> 78 between a suite parent
    and its spawned child).  An entry under such a name whose index differs
    from its name stays in.  Every other user registration
    (``register_fixed_glass``, ``load_material``, a direct table edit) stays
    in: it can change a result, and a worker that does not inherit it must
    be refused, not served (see the module docstring)."""
    if tabs is None:
        from . import glass as _glass
        live = _glass.material_tables()
        # Hash what a record's snapshot holds -- every mutable value frozen
        # (lists and arrays as nested tuples) -- so the key and a record of
        # the same tables carry the same digest (re-check R1).
        tabs = {t: (dict(zip(tab, _frozen_table_values(t, tab)))
                    if t != 'FIXED_INDEX' and isinstance(tab, dict) else tab)
                for t, tab in live.items()}
    tabs = _without_content_derived(tabs)
    callables = _callable_glasses(tabs)
    if fresh and any(v == 'anonymous' for v in callables.values()):
        anon = sorted(k for k, v in callables.items() if v == 'anonymous')
        raise ValueError(
            f"numerics_cache_key: the material tables hold callable glass(es) "
            f"{anon} without an identity.  A callable is recorded by its "
            f"qualified name only, so two different callables (n = 1.50 and "
            f"n = 1.52 from the same lambda factory) would share a cache key "
            f"(review F5).  Register it as "
            f"GLASS_REGISTRY[name] = lumenairy.glass.identified_glass(fn, "
            f"name=..., version=...) -- the identity enters the key -- or "
            f"use a tabulated / Sellmeier entry.")
    sig = None if fresh else _material_signature(tabs)
    cached = _MATERIAL_CACHE[:]
    if sig is not None and cached and _same_material_signature(cached[0],
                                                               sig):
        return _material_section(cached[1])
    # The digest must see table CONTENT whatever the array-hashing setting.
    with _hash_arrays_scope(True):
        blob = json.dumps(jsonable(tabs), sort_keys=True,
                          separators=(',', ':'), default=str)
    out = {'digest': hashlib.sha256(blob.encode('utf-8')).hexdigest(),
           'counts': {k: len(v) for k, v in sorted(tabs.items())}}
    if callables:
        out['callable_glasses'] = callables
    if sig is None:
        sig = _material_signature(tabs)
    with _RECORD_CACHE_LOCK:
        _MATERIAL_CACHE[:] = [sig, out]
    return _material_section(out)


def _material_section(out) -> Dict[str, Any]:
    sec = {'digest': out['digest'], 'counts': dict(out['counts'])}
    if 'callable_glasses' in out:
        sec['callable_glasses'] = {k: (list(v) if isinstance(v, (list, tuple))
                                       else v)
                                   for k, v in out['callable_glasses'].items()}
    return sec


#: The attribute :func:`lumenairy.glass.identified_glass` sets on a callable
#: glass: ``(name, version)``, which enters the key (review F5).
GLASS_IDENTITY_ATTR = '__lumenairy_glass_identity__'


def _callable_glasses(tabs) -> Dict[str, Any]:
    """``{glass name: [name, version] or 'anonymous'}`` for every CALLABLE
    value in the material tables (empty when there is none)."""
    out = {}
    for t, tab in sorted(tabs.items()):
        if t == 'FIXED_INDEX' or not isinstance(tab, dict):
            continue
        for k, v in tab.items():
            if callable(v) and not isinstance(v, type):
                ident = getattr(v, GLASS_IDENTITY_ATTR, None)
                key = str(k) if t == 'GLASS_REGISTRY' else f'{t}[{k}]'
                out[key] = (list(ident) if isinstance(ident, tuple)
                            and len(ident) == 2 else 'anonymous')
    return out


def _scalar_flag(v, types, np) -> bool:
    """Whether a record's ``flags`` section keeps ``v`` (the rule of
    :func:`_raw_flags`).  Every kept type is immutable, which is what lets a
    record hold the RAW values and serialise them late (package 1c,
    tested)."""
    if not isinstance(v, types):
        return False
    return not (isinstance(v, type)
                and (np is None or not issubclass(v, np.generic)))


class _GetterFailed:
    """A knob getter that raised at call time (its message, for the
    record)."""
    __slots__ = ('message',)

    def __init__(self, message):
        self.message = message

    def __eq__(self, other):
        return (isinstance(other, _GetterFailed)
                and other.message == self.message)

    __hash__ = None


def _plain_value(v, np, depth: int = 0) -> bool:
    """Whether the snapshot may hold ``v`` by reference (review F10): a
    plain scalar (``None``, bool, int, float, complex, str, bytes, a numpy
    scalar or dtype, a numpy scalar TYPE), or a tuple of them.  Everything
    else (dicts, lists, sets, arrays, locks, modules, caches, classes) is
    skipped and listed in the record's ``snapshot_skipped``."""
    if v is None or isinstance(v, (bool, int, float, complex, str, bytes)):
        return True
    if np is not None:
        if isinstance(v, np.dtype):
            return True
        if isinstance(v, np.generic):
            return not isinstance(v, np.void)     # a void scalar is writable
        if isinstance(v, type) and issubclass(v, np.generic):
            return True
    return (depth == 0 and type(v) is tuple
            and all(_plain_value(x, np, 1) for x in v))


#: Per flag module, how its candidate names split into the plain values the
#: snapshot keeps and the rest it skips (review F10).  A plan holds NAMES and
#: TYPES only, never a skipped value: ``(namespace, size, getter, types,
#: n_kept, tuple_getter, tuples, kept_names, skipped_pairs)``, where
#: ``getter`` reads the kept names then the skipped ones in one C-level
#: call and ``types`` are their types at plan time.  It is valid while the
#: namespace (identity and size), every value's type and the identity of the
#: kept tuples are unchanged; ``tuple_getter`` is ``None`` when no kept
#: value is a tuple.  The skipped values are read only for their types and
#: dropped at once.
_PLAIN_PLAN: Dict[str, tuple] = {}


def _plain_plan(mn, mod) -> tuple:
    """Build (and cache) the F10 plan of one flag module from its live
    namespace; candidate names re-derived from scratch."""
    np = sys.modules.get('numpy')
    d = mod.__dict__
    with _RECORD_CACHE_LOCK:
        _NAME_CACHE.pop(mn, None)
    names = _candidate_names(mn, mod)
    keep, tup, skip, pairs = [], [], [], []
    for n in names:
        v = d[n]
        if _plain_value(v, np):
            if type(v) is tuple:
                tup.append(len(keep))
            keep.append(n)
        else:
            skip.append(n)
            pairs.append((f'{mn}.{n}', type(v).__name__))
    g = _tuple_getter(keep + skip)
    vals = g(d)
    nk = len(keep)
    tg = _tuple_getter(tup) if tup else None
    plan = (d, len(d), g, tuple(map(type, vals)), nk, tg,
            tg(vals[:nk]) if tg is not None else (), tuple(keep),
            tuple(pairs))
    with _RECORD_CACHE_LOCK:
        _PLAIN_PLAN[mn] = plan
    return plan


def _plain_module(mn, mod, skipped: list) -> tuple:
    """``(module_name, kept_names, kept_values)`` of one flag module, its
    skipped ``(qualified_name, type_name)`` pairs appended to ``skipped``
    (review F10).  Inlined in :func:`_take_snapshot` (hot)."""
    d = mod.__dict__
    p = _PLAIN_PLAN.get(mn)
    kept = None
    if p is not None and p[0] is d and p[1] == len(d):
        try:
            got = p[2](d)
        except KeyError:                       # a name was deleted
            pass
        else:
            if tuple(map(type, got)) == p[3]:
                kept = got[:p[4]]
                if p[5] is not None and not all(
                        map(operator.is_, p[5](kept), p[6])):
                    kept = None
    if kept is None:
        p = _plain_plan(mn, mod)
        kept = p[2](d)[:p[4]]
    if p[8]:
        skipped.append(p[8])
    return (mn, p[7], kept)


def _take_snapshot() -> tuple:
    """Everything a record's environment is built from that can change
    during a process, as RAW references taken at call time (package 1c,
    the lazy environment).  Serialising them waits until the record is read
    (:class:`_LazyEnvironment`); reading late cannot differ from reading now
    because every value kept is immutable or frozen here:

    * flag values: ONLY plain scalars, strings and tuples of them
      (:func:`_plain_value`, review F10); every other candidate value
      (caches, locks, arrays, modules, ...) is SKIPPED, never referenced,
      and its name and type are listed in ``snapshot_skipped``;
    * knob values (immutable; ``tests/unit/test_numerics_fingerprint_
      propagators.py`` enumerates the live registry and fails on a mutable
      one);
    * the material tables, FROZEN here as tuples of their keys and of their
      (immutable, tested) values, plus the user-fixed indices;
    * the live BLAS thread counts and a copy of the pyFFTW import probe.

    The rest of the environment is fixed for the life of the process.  The
    era-flag modules are imported here if they were not yet, as the eager
    record did, after the flag scan (so they join ``era_flags``, not
    ``flags``)."""
    modules = sys.modules
    fm = FLAG_MODULES
    # The probe FIRST: its first call resolves the ``_PYFFTW_PROBE`` latch,
    # and the flag scan must see the state the probe leaves (as the eager
    # environment, which built its FFT section before its flags, did).
    fi = modules.get('lumenairy.propagators.fft_infra')
    probe = _fft_probe(fi) if fi is not None else None
    flags = []
    skipped: list = []
    plans = _PLAIN_PLAN
    is_ = operator.is_
    for mn in fm:                      # _plain_module, inlined (hot)
        mod = modules.get(mn)
        if mod is None:
            continue
        d = mod.__dict__
        p = plans.get(mn)
        kept = None
        if p is not None and p[0] is d and p[1] == len(d):
            try:
                got = p[2](d)
            except KeyError:
                pass
            else:
                if tuple(map(type, got)) == p[3]:
                    kept = got[:p[4]]
                    if p[5] is not None and not all(
                            map(is_, p[5](kept), p[6])):
                        kept = None
        if kept is None:
            p = _plain_plan(mn, mod)
            kept = p[2](d)[:p[4]]
        if p[8]:
            skipped.append(p[8])
        flags.append((mn, p[7], kept))
    extra = []
    have = {f[0] for f in flags} if len(flags) < len(fm) else None
    if have is not None:
        for mn in _era_modules():
            if mn not in have:
                extra.append(_plain_module(
                    mn, importlib.import_module(mn), skipped))
    kn = modules.get('lumenairy._knobs')
    if kn is None:
        from . import _knobs as kn
    reg = list(kn._REGISTRY.items())
    # One guarded pass (the common case); if any getter raised, a second
    # pass guards each getter alone so its failure is recorded, as the eager
    # record did, never raised.  Both go through _safely -- this module's
    # one broad except.
    ok, knobs = _safely(lambda: [(name, ent.getter()) for name, ent in reg])
    if not ok:
        knobs = []
        for name, ent in reg:
            got, v = _safely(ent.getter)
            knobs.append((name, v if got else _GetterFailed(v)))
    for i, (name, v) in enumerate(knobs):
        t = type(v)
        if t is dict:                  # e.g. asm_cache_size: freeze a private
            knobs[i] = (name, dict(v))  # copy (values immutable, tested)
        elif t is list:                # same JSON either way
            knobs[i] = (name, tuple(v))
    tables = None
    gl = modules.get('lumenairy.glass')
    if gl is not None:
        tabs = []
        for name in gl.MATERIAL_TABLE_NAMES:
            tab = getattr(gl, name, None)
            if isinstance(tab, dict):
                tabs.append((name, tuple(tab),
                             _frozen_table_values(name, tab)))
        # The resolved-glass cache, as references (one C-level copy): the
        # user-fixed indices are read from it when the record is read.  A
        # user-fixed entry is an object built once per registration, its
        # ``_n`` set at construction (registering again builds a NEW entry,
        # tested), so the reference freezes the call-time index.  Reading
        # ``_n`` here instead cost ~0.1 ms per call in a process that had
        # built ~200 distinct lens indices.
        with gl._GLASS_CACHE_LOCK:
            cached = tuple(gl._glass_cache.items())
        tables = (tuple(tabs), cached)
    blas = None
    if _TP_CONTROLLER:                         # _blas_threads_now, inlined
        blas = tuple(int(lib.num_threads)
                     for lib in _TP_CONTROLLER[0].lib_controllers
                     if lib.user_api == 'blas')
    elif _blas_controller() is not None:
        blas = _blas_threads_now()
    return (fm, tuple(flags), tuple(extra), tuple(knobs), tables, blas,
            probe, _LIB_SHA or library_source_sha256(), tuple(skipped))


_ERA_MODULES: List[Any] = []


def _era_modules() -> tuple:
    if not _ERA_MODULES:
        from .elements import _traced_flags as _tf
        mods = tuple(sorted({f.module for f in _tf._TRACED_ERA_FLAGS}))
        with _RECORD_CACHE_LOCK:
            if not _ERA_MODULES:
                _ERA_MODULES.append(mods)
    return _ERA_MODULES[0]


def _same_snapshot(a, b) -> bool:
    """Equal snapshots build equal environments: ``==`` throughout (identity
    first, in C), and the TYPES of flag and knob values too (``1 == True``,
    but a flag rebound from 1 to True is a change).  A comparison that
    RAISES counts as "different" (re-check R1): the environment is then
    rebuilt, never replaced by the error."""
    ok, same = _safely(lambda: bool(a == b))
    if not (ok and same):
        return False
    for x, y in zip(a[1] + a[2], b[1] + b[2]):
        if tuple(map(type, x[2])) != tuple(map(type, y[2])):
            return False
    return (tuple(type(v) for _n, v in a[3])
            == tuple(type(v) for _n, v in b[3]))


#: ``(snapshot, environment)`` of the last materialised environment.
_MAT_CACHE: Optional[tuple] = None


def _materialise(snap) -> Dict[str, Any]:
    """The environment a snapshot describes, DEEP-FROZEN (review F1): equal
    snapshots share the same frozen sections, so an edit raises instead of
    rewriting every other record."""
    global _MAT_CACHE
    hit = _MAT_CACHE
    if hit is not None and _same_snapshot(snap, hit[0]):
        return hit[1]
    env = _freeze(_build_environment(snap))
    with _RECORD_CACHE_LOCK:
        _MAT_CACHE = (snap, env)
    return env


def _fixed_index_from(tabs, cached) -> Dict[str, Any]:
    """``FIXED_INDEX`` as ``glass.material_tables`` builds it, from frozen
    tables and the frozen resolved-glass cache of a snapshot."""
    from . import glass as _glass
    sentinel = _glass._USER_FIXED_SENTINEL
    reg = tabs.get('GLASS_REGISTRY') or {}
    return {str(name): getattr(entry, '_n', repr(type(entry)))
            for name, entry in cached if reg.get(name) == sentinel}


def _build_environment(snap) -> Dict[str, Any]:
    import platform
    _fm, flags, extra, knobs, tables, blas, probe, sha, skipped = snap
    np = sys.modules.get('numpy')
    try:
        from . import __version__ as _v
    except ImportError:
        _v = None
    env: Dict[str, Any] = {
        'library': {'version': _v, 'source_sha256': sha,
                    'path': os.path.dirname(os.path.abspath(__file__))},
        'python': platform.python_version(), 'host': platform.node()}
    env['numpy'] = getattr(np, '__version__', None)
    sp = sys.modules.get('scipy')
    if sp is None:
        try:
            import scipy as sp
        except ImportError:
            sp = None
    env['scipy'] = getattr(sp, '__version__', None)
    by_mod = {mn: dict(zip(names, vals))
              for mn, names, vals in flags + extra}
    lt = by_mod.get('lumenairy.elements._lens_traced')
    if lt is not None and '_NUMBA_AVAILABLE' in lt:
        env['numba_available'] = bool(lt['_NUMBA_AVAILABLE'])
    else:
        env['numba_available'] = _numba_available()
    env['numba_cache'] = _numba_cache_environment()
    env['arithmetic'] = _arithmetic_environment(fresh=False, threads=blas)
    if tables is not None:
        tabs = {name: dict(zip(keys, vals)) for name, keys, vals in tables[0]}
        tabs['FIXED_INDEX'] = _fixed_index_from(tabs, tables[1])
        env['materials'] = _materials(fresh=False, tabs=tabs)
    else:
        env['materials'] = _materials(fresh=False)
    fi = by_mod.get('lumenairy.propagators.fft_infra')
    env['fft'] = ({} if fi is None else
                  _fft_environment(values=fi, probe=probe))
    types = _flag_types()
    env['flags'] = {f'{mn}.{n}': jsonable(v)
                    for mn, names, vals in flags
                    for n, v in zip(names, vals)
                    if _scalar_flag(v, types, np)}
    from .elements import _traced_flags as _tf
    # Review F10: the candidate names the snapshot did NOT hold (not a plain
    # scalar, string or tuple of them), with their types -- said, not hidden
    skipped_map = dict(sorted(
        pair for per_module in skipped for pair in per_module))
    era = {}
    for f in _tf._TRACED_ERA_FLAGS:
        vals = by_mod.get(f.module)
        q = f'{f.module}.{f.name}'
        if vals is not None and f.name in vals:
            era[q] = jsonable(vals[f.name])
        elif q in skipped_map:         # never read late from the live module
            era[q] = {'skipped': skipped_map[q]}
        else:
            era[q] = jsonable(
                getattr(importlib.import_module(f.module), f.name))
    env['era_flags'] = era
    env['knobs'] = {name: ({'error': v.message} if isinstance(v, _GetterFailed)
                           else jsonable(v))
                    for name, v in sorted(knobs, key=lambda kv: kv[0])}
    env['snapshot_skipped'] = skipped_map
    return env


# ---------------------------------------------------------------------------
# Frozen containers (review F1): a record's environment is READ-ONLY
# ---------------------------------------------------------------------------
def _read_only(*_a, **_k):
    raise TypeError(
        'a numerics record environment is read-only: consecutive records '
        'share its sections, so an edit would rewrite every other record '
        'of the process.  Edit a copy (copy.deepcopy(env), or the result '
        'of pickle / json round trips, both plain and mutable).')


class _FrozenDict(dict):
    """A dict whose every mutator raises (``_read_only``).  JSON, pickle and
    ``copy.deepcopy`` give a plain dict (the caller's own, mutable)."""
    __slots__ = ()
    __setitem__ = __delitem__ = _read_only
    pop = popitem = setdefault = update = clear = _read_only
    __ior__ = _read_only
    __hash__ = None

    def __reduce_ex__(self, protocol):
        return (dict, (dict(dict.items(self)),))

    def __reduce__(self):
        return self.__reduce_ex__(2)


class _FrozenList(list):
    """A list whose every mutator raises; see :class:`_FrozenDict`."""
    __slots__ = ()
    __setitem__ = __delitem__ = _read_only
    append = extend = insert = pop = remove = clear = _read_only
    sort = reverse = _read_only
    __iadd__ = __imul__ = _read_only
    __hash__ = None

    def __reduce_ex__(self, protocol):
        return (list, (list(list.__iter__(self)),))

    def __reduce__(self):
        return self.__reduce_ex__(2)


def _freeze(v):
    """Deep-frozen copy of a JSON-safe value (dicts / lists frozen, tuples
    kept, scalars as they are)."""
    t = type(v)
    if t is dict or t is _FrozenDict:
        return _FrozenDict({k: _freeze(x) for k, x in v.items()})
    if t is list or t is _FrozenList:
        return _FrozenList([_freeze(x) for x in v])
    if t is tuple:
        return tuple(_freeze(x) for x in v)
    return v


_LAZY_LOCK = threading.RLock()
_PENDING = '__numerics_environment_pending__'


class _LazyEnvironment(_FrozenDict):
    """A record's ``environment``: a dict that serialises its call-time
    snapshot on first use (package 1c).  Every read -- indexing, iteration,
    ``len``, ``in``, ``==``, ``repr``, ``json.dumps``, ``pickle`` / ``copy``
    (which give a plain dict) -- materialises it first.  Until then the
    underlying storage holds one placeholder key, so a C reader that checks
    emptiness first (``json``'s encoder) still asks for the items."""
    __slots__ = ('_snap',)

    def __init__(self, snap):
        dict.__init__(self, ((_PENDING, True),))
        self._snap = snap

    def _ensure(self):
        if self._snap is not None:
            with _LAZY_LOCK:
                snap = self._snap
                if snap is not None:
                    ok, env = _safely(_materialise, snap)
                    dict.clear(self)
                    dict.update(self, env if ok else {'error': env})
                    self._snap = None
        return self

    def materialised(self) -> bool:
        return self._snap is None

    def __getitem__(self, k):
        return dict.__getitem__(self._ensure(), k)

    def __iter__(self):
        return dict.__iter__(self._ensure())

    def __reversed__(self):
        return dict.__reversed__(self._ensure())

    def __len__(self):
        return dict.__len__(self._ensure())

    def __contains__(self, k):
        return dict.__contains__(self._ensure(), k)

    def __eq__(self, other):
        return dict.__eq__(self._ensure(), other)

    def __ne__(self, other):
        return dict.__ne__(self._ensure(), other)

    __hash__ = None

    def __repr__(self):
        return dict.__repr__(self._ensure())

    def __or__(self, other):
        return dict(self._ensure()) | other

    def __ror__(self, other):
        return other | dict(self._ensure())

    def __ior__(self, other):
        _read_only()

    def __setitem__(self, k, v):
        _read_only()

    def __delitem__(self, k):
        _read_only()

    def __reduce_ex__(self, protocol):
        return (dict, (dict(dict.items(self._ensure())),))

    def __reduce__(self):
        return self.__reduce_ex__(2)

    def keys(self):
        return dict.keys(self._ensure())

    def values(self):
        return dict.values(self._ensure())

    def items(self):
        return dict.items(self._ensure())

    def get(self, k, default=None):
        return dict.get(self._ensure(), k, default)

    def copy(self):
        return dict(dict.items(self._ensure()))

    def pop(self, *a):
        _read_only()

    def popitem(self):
        _read_only()

    def setdefault(self, k, default=None):
        _read_only()

    def update(self, *a, **k):
        _read_only()

    def clear(self):
        _read_only()


def numerics_environment(*, for_key: bool = False) -> Dict[str, Any]:
    """The process state that can change a returned number.

    ``for_key=False`` (a RECORD): everything, every tier, only modules already
    imported.  ``for_key=True``: what :func:`numerics_cache_key` hashes --
    every flag module and every knob owner is imported first so the result
    does not depend on import history, the ``'resources'`` tier is dropped
    from every section, and nothing is served from a cache.

    A RECORD's environment is, by construction, the materialisation of the
    snapshot :func:`_take_snapshot` takes (what a lazy record holds), so the
    two cannot disagree."""
    if not for_key:
        return _materialise(_take_snapshot())
    tiers = KEY_TIERS
    env: Dict[str, Any] = {}
    try:
        from . import __version__ as _v
    except ImportError:
        _v = None
    env['library'] = {'version': _v,
                      'source_sha256': library_source_sha256()}
    try:
        import numpy as np
        env['numpy'] = np.__version__
    except ImportError:
        env['numpy'] = None
    try:
        import scipy
        env['scipy'] = scipy.__version__
    except ImportError:
        env['scipy'] = None
    env['numba_available'] = _numba_available()
    env['arithmetic'] = _arithmetic_environment(fresh=True)
    env['materials'] = _materials(fresh=True)
    env['fft'] = _fft_environment(tiers=tiers, import_owner=True)
    env['flags'] = module_flag_state(import_missing=True, tiers=tiers)
    env['knobs'] = _knob_state(tiers=tiers, for_key=True)
    return env


def _record_environment() -> Dict[str, Any]:
    """The top-level record's environment: a :class:`_LazyEnvironment` over
    the call-time snapshot (package 1c), serialised on first read."""
    return _LazyEnvironment(_take_snapshot())


def numerics_cache_key() -> Dict[str, Any]:
    """The environment slice a result cache must key on (tiers
    :data:`KEY_TIERS`).  JSON-safe and deterministic: independent of which
    lumenairy modules the process imported and of which routes it already
    ran (tested in a fresh subprocess against a process that imported every
    submodule and called every instrumented entry point).  Equal in two
    processes exactly when every model- or arithmetic-tier item is equal,
    within the scope :func:`module_flag_state` states.

    Raises ``RuntimeError`` inside :func:`numerics_unrecorded`: a key derived
    there would key results that carry no record (package 1c)."""
    if getattr(_TLS, 'unrecorded', 0):
        raise RuntimeError(
            'numerics_cache_key() was called inside numerics_unrecorded(): '
            'results produced there carry no numerics record ("numerics not '
            'recorded"), and a cache must not key or store them.  Leave the '
            'numerics_unrecorded() block to derive a key.')
    return numerics_environment(for_key=True)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------
_TLS = threading.local()


class _Record:
    __slots__ = ('entry', 'params', 'resolved', 'substitutions', 'guards',
                 'warnings', 'children', 'fft0', 'error',
                 'unrecorded_inputs')

    def __init__(self, entry):
        self.entry = entry
        self.params: Dict[str, Any] = {}
        self.resolved: Dict[str, Any] = {}
        self.substitutions: List[dict] = []
        self.guards: List[dict] = []
        self.warnings: List[dict] = []
        self.children: List[dict] = []
        self.fft0 = _fft_counts()
        self.error: Optional[str] = None
        self.unrecorded_inputs: Optional[List[str]] = None

    def as_dict(self):
        d = {'schema': SCHEMA, 'entry': self.entry, 'params': self.params,
             'resolved': self.resolved, 'substitutions': self.substitutions,
             'guards': self.guards, 'warnings': self.warnings,
             'fft': _fft_delta(self.fft0, _fft_counts()),
             'children': self.children}
        if self.unrecorded_inputs:
            # review F4: this call CONSUMED a result made inside
            # numerics_unrecorded(); its own record does not make the
            # result recorded, and contains_unrecorded says so.
            d['unrecorded_inputs'] = list(self.unrecorded_inputs)
        if self.error:
            d['error'] = self.error
        return d


# ---------------------------------------------------------------------------
# Propagating the "numerics not recorded" mark (review F4)
# ---------------------------------------------------------------------------
_PLAIN_ARG_TYPES: List[Any] = []


def _plain_arg_types() -> tuple:
    if not _PLAIN_ARG_TYPES:
        types = [bool, int, float, complex, str, bytes, type(None), dict]
        np = sys.modules.get('numpy')
        if np is not None:
            types += [np.ndarray, np.float64, np.complex128, np.int64]
        with _RECORD_CACHE_LOCK:
            if not _PLAIN_ARG_TYPES:
                _PLAIN_ARG_TYPES.append(frozenset(types))
    return _PLAIN_ARG_TYPES[0]


def _marked_value(v, plain, _depth=0) -> bool:
    """Whether an ARGUMENT carries the "numerics not recorded" mark: a
    result whose fingerprint contains it, or an object (a CarrierField)
    whose ``provenance`` was stamped with it; exact lists / tuples of such
    are looked into once (``aggregate`` takes a list of fields)."""
    t = type(v)
    if t in plain:
        return False
    if t is list or t is tuple:
        return _depth == 0 and any(_marked_value(x, plain, 1)
                                   for x in v[:256])
    fp = getattr(v, 'numerics_fingerprint', None)
    if isinstance(fp, dict) and contains_unrecorded(fp):
        return True
    prov = getattr(v, 'provenance', None)
    return isinstance(prov, dict) and prov.get('numerics') == NOT_RECORDED


def _marked_inputs(f, args, kwargs) -> Optional[List[str]]:
    plain = _plain_arg_types()
    # the common call (arrays, numbers, strings only): two C-level passes
    if (plain.issuperset(map(type, args))
            and plain.issuperset(map(type, kwargs.values()))):
        return None
    out = []
    names = _param_plan(_signature(f))[1]
    for i, v in enumerate(args):
        if _marked_value(v, plain):
            out.append(names[i] if i < len(names) else f'arg{i}')
    for k, v in kwargs.items():
        if _marked_value(v, plain):
            out.append(str(k))
    return out or None


def _stamp_unrecorded(result) -> None:
    """Stamp ``provenance['numerics'] = NOT_RECORDED`` on a result (and on
    its ``.field``) that carries a provenance mapping -- a CarrierField.
    Provenance travels with the field through ``re_reference``,
    ``aggregate``, ``with_provenance``, ``dataclasses.replace`` and a zarr
    save / load, so the mark is not lost one step downstream (review F4)."""
    for obj in (result, getattr(result, 'field', None)):
        prov = getattr(obj, 'provenance', None)
        if isinstance(prov, dict) and prov.get('numerics') != NOT_RECORDED:
            new = dict(prov)
            new['numerics'] = NOT_RECORDED
            try:
                object.__setattr__(obj, 'provenance', new)
            except (AttributeError, TypeError):
                pass


def _stack() -> list:
    st = getattr(_TLS, 'stack', None)
    if st is None:
        st = _TLS.stack = []
    return st


def current_record() -> Optional[_Record]:
    st = getattr(_TLS, 'stack', None)
    return st[-1] if st else None


def _fft_counts():
    fi = sys.modules.get('lumenairy.propagators.fft_infra')
    c = getattr(fi, '_FFT_BACKEND_COUNTS', None) if fi is not None else None
    return dict(c) if c else {}


def _fft_delta(a, b):
    if a == b:
        return {}
    return {k: int(b.get(k, 0)) - int(a.get(k, 0))
            for k in sorted(set(a) | set(b))
            if int(b.get(k, 0)) - int(a.get(k, 0))}


def note_resolved(**values) -> None:
    """Record internal resolutions (``None`` -> value, ``'auto'`` -> choice,
    alias -> canonical) on the active record.  No-op without one."""
    rec = current_record()
    if rec is None:
        return
    for k, v in values.items():
        rec.resolved[str(k)] = jsonable(v)          # jsonable never raises


def note_guard(guard: str, *, fired: Optional[bool],
               disposition: Optional[str] = None,
               value: Any = None, threshold: Any = None,
               message: Optional[str] = None, **detail) -> None:
    """Record one guard verdict on the active record (untruncated).

    Called WHATEVER the disposition -- a guard the caller silenced is still
    recorded with its measured value (review F3); only the warning is
    suppressed.  ``fired=None`` means the guard was not measured on this call
    (switched off, so its measurement was skipped); ``message`` then says
    why."""
    rec = current_record()
    if rec is None:
        return
    g = {'guard': str(guard),
         'fired': None if fired is None else bool(fired),
         'disposition': disposition, 'value': jsonable(value),
         'threshold': jsonable(threshold)}
    if message is not None:
        g['message'] = str(message)
    if detail:
        g['detail'] = jsonable(detail)
    rec.guards.append(g)


def adopt_child(fp: Optional[Dict[str, Any]], **marker) -> None:
    """Append ``fp`` -- a record produced in ANOTHER process (a worker) -- to
    the active record as a child, tagged with ``marker`` (e.g. ``worker={
    'congruence': k, 'ram_budget_bytes': ...}``).  The worker's environment
    is kept: it is the environment that child really ran in (review F5).
    No-op without an active record or without ``fp``."""
    rec = current_record()
    if rec is None or not fp:
        return
    child = dict(fp)
    for k, v in marker.items():
        child[str(k)] = jsonable(v)
    rec.children.append(child)


_SIG_CACHE: Dict[Any, inspect.Signature] = {}


def _signature(fn):
    key = getattr(fn, '__wrapped__', fn)
    s = _SIG_CACHE.get(key)
    if s is None:
        s = inspect.signature(key)
        with _RECORD_CACHE_LOCK:
            s = _SIG_CACHE.setdefault(key, s)
    return s


def callee_defaults(fn) -> Dict[str, Any]:
    return {n: p.default for n, p in _signature(fn).parameters.items()
            if p.default is not inspect.Parameter.empty}


def _same(a, b) -> bool:
    if a is b:
        return True
    ok, r = _safely(lambda: a == b)
    if not ok:
        return False
    if isinstance(r, bool):
        return r
    np = sys.modules.get('numpy')
    if np is not None and isinstance(r, np.bool_):
        return bool(r)
    return False                     # arrays, NotImplemented-ish: "differs"


def note_substitutions(callee, used: Dict[str, Any], source: str,
                       *, keys=None) -> None:
    """Record every keyword in ``used`` (restricted to ``keys`` if given) whose
    value differs from ``callee``'s own signature default -- i.e. every place
    a wrapper silently overrides the element it calls."""
    rec = current_record()
    if rec is None:
        return
    ok, dft = _safely(callee_defaults, callee)
    if not ok:
        rec.error = rec.error or dft
        return
    cname = (f"{getattr(callee, '__module__', '?')}."
             f"{getattr(callee, '__qualname__', '?')}")
    for k in (keys if keys is not None else used):
        if k not in used or k not in dft or k.startswith('_'):
            continue
        if not _same(used[k], dft[k]):
            rec.substitutions.append({
                'param': k, 'callee': cname,
                'callee_default': jsonable(dft[k]),
                'used': jsonable(used[k]), 'source': str(source)})


# ---------------------------------------------------------------------------
# Warning capture
# ---------------------------------------------------------------------------
_HOOK_LOCK = threading.Lock()
#: Code objects of the ``records_numerics`` wrappers (one shared code object
#: in practice); the warning hook steps over these frames.
_WRAPPER_CODES: set = set()


def _caller_module(stacklevel: int) -> str:
    try:
        f = sys._getframe(stacklevel + 1)
    except ValueError:
        return ''
    return f.f_globals.get('__name__', '') or ''


def _capture(message, category, where):
    rec = current_record()
    if rec is None:
        return
    if isinstance(message, Warning):
        category = type(message)
    ok, text = _safely(str, message)
    cat = getattr(category, '__name__', str(category)) if category \
        else 'UserWarning'
    rec.warnings.append({'category': cat, 'where': where,
                         'message': text if ok else f'<unprintable: {text}>'})


def _install_warning_hook() -> None:
    """Wrap :func:`warnings.warn` / :func:`warnings.warn_explicit` once so a
    warning issued from a ``lumenairy`` module while a record is active is
    copied into it (then delivered exactly as before).

    Both wrappers forward EXACTLY the arguments they receive (positional as
    positional, keyword as keyword, nothing omitted is supplied); the one
    change is ``warn``'s stacklevel, which counts the wrapper frame, so the
    attribution a caller sees is unchanged.  Delivery is identical with and
    without the hook for every argument spelling (tested; G1 found an
    omitted ``module`` turned into an explicit ``None``, which Python 3.14's
    ``warn_explicit`` silently drops).  The copy is taken BEFORE the
    filters run, so a warning the caller has silenced, or that Python's
    once-per-location rule would swallow, is still in the record -- that is
    the point (census H8).

    Idempotent, and SELF-HEALING: if something replaced ``warnings.warn``
    since (a test's ``monkeypatch``), the replacement is wrapped in turn, so a
    patch made before the first instrumented call cannot switch the capture
    off for the rest of the process, and undoing that patch restores the
    previously installed hook."""
    if getattr(warnings.warn, '_lumenairy_fingerprint_hook', False) and \
            getattr(warnings.warn_explicit, '_lumenairy_fingerprint_hook',
                    False):
        return
    with _HOOK_LOCK:
        if getattr(warnings.warn, '_lumenairy_fingerprint_hook', False) and \
                getattr(warnings.warn_explicit,
                        '_lumenairy_fingerprint_hook', False):
            return
        orig_warn = warnings.warn
        orig_explicit = warnings.warn_explicit
        if getattr(orig_warn, '_lumenairy_fingerprint_hook', False):
            orig_warn = orig_warn.__wrapped__
        if getattr(orig_explicit, '_lumenairy_fingerprint_hook', False):
            orig_explicit = orig_explicit.__wrapped__

        # Both wrappers forward EXACTLY the arguments they were given --
        # positional stays positional, keyword stays keyword, nothing
        # omitted is supplied -- except warn's stacklevel, which must count
        # the wrapper frame.  Supplying defaults is not neutral: on Python
        # 3.14 an EXPLICIT ``module=None`` to the C ``warn_explicit``
        # delivers nothing where an omitted one delivers the warning (G1
        # finding; RCWA's closure-failure re-emit was silently dropped once
        # any instrumented call had installed this hook).
        def warn(*args, **kw):
            if getattr(_TLS, 'excluded', 0) and \
                    _caller_module(1).startswith('lumenairy'):
                return None                # excluded(): not delivered
            message = args[0] if args else kw.get('message')
            category = args[1] if len(args) > 1 else kw.get('category')
            if len(args) > 2:
                stacklevel = args[2]
            else:
                stacklevel = kw.get('stacklevel', 1)
            # ``skip_file_prefixes`` makes the C implementation raise the
            # stacklevel to at least 2 BEFORE counting; counted from this
            # wrapper frame that floor would land one frame shallower than
            # without the wrapper, so apply the floor here first (review F6).
            try:
                if kw.get('skip_file_prefixes') and stacklevel < 2:
                    stacklevel = 2
                level = stacklevel + 1
            except TypeError:              # a bad stacklevel: let C refuse it
                return orig_warn(*args, **kw)
            if getattr(_TLS, 'stack', None):
                mod = _caller_module(1)
                if mod.startswith('lumenairy'):
                    _capture(message, category, mod)
                # A LITERAL ``stacklevel`` written to point at the user's frame
                # now lands on a ``records_numerics`` wrapper frame instead
                # (the wrapper sits between the entry point and its caller).
                # Step over wrapper frames AT THE LANDING POINT only: a level
                # COMPUTED by ``caller_stacklevel`` already walks past every
                # package frame (the wrapper is one) and never lands on one,
                # so it is left exactly as computed.
                try:
                    f = sys._getframe(max(int(stacklevel), 1))
                    while f is not None and f.f_code in _WRAPPER_CODES:
                        f = f.f_back
                        level += 1
                except (ValueError, AttributeError, TypeError):
                    level = stacklevel + 1
            if len(args) > 2:
                args = args[:2] + (level,) + args[3:]
            else:
                kw['stacklevel'] = level
            return orig_warn(*args, **kw)

        _EXPLICIT = ('message', 'category', 'filename', 'lineno', 'module',
                     'registry', 'module_globals', 'source')

        def warn_explicit(*args, **kw):
            if getattr(_TLS, 'excluded', 0):
                got = dict(zip(_EXPLICIT, args))
                got.update(kw)
                mg = got.get('module_globals')
                if _caller_module(1).startswith('lumenairy') or \
                        (isinstance(mg, dict) and str(
                            mg.get('__name__', '')).startswith('lumenairy')):
                    return None            # excluded(): not delivered
            if getattr(_TLS, 'stack', None):
                got = dict(zip(_EXPLICIT, args))
                got.update(kw)
                module_globals = got.get('module_globals')
                mod = (module_globals.get('__name__', '')
                       if isinstance(module_globals, dict) else '')
                filename = got.get('filename')
                caller = _caller_module(1)
                if caller.startswith('lumenairy') or \
                        str(mod).startswith('lumenairy') or \
                        'lumenairy' in str(filename):
                    _capture(got.get('message'), got.get('category'),
                             f"{filename}:{got.get('lineno')}")
            return orig_explicit(*args, **kw)

        functools.update_wrapper(warn, orig_warn)
        functools.update_wrapper(warn_explicit, orig_explicit)
        warn._lumenairy_fingerprint_hook = True
        warn_explicit._lumenairy_fingerprint_hook = True
        warnings.warn = warn
        warnings.warn_explicit = warn_explicit


# ---------------------------------------------------------------------------
# The decorator
# ---------------------------------------------------------------------------
_RECORDINGS_ATTR = 'recordings'


_P = inspect.Parameter
_NO_DEFAULT = inspect.Parameter.empty


def _param_plan(sig):
    """``(params, positional_names, named, positional_only, has_varargs)``
    of a signature, cached on it: what :func:`_summarise_params_fast` needs
    to reproduce ``bind_partial`` + ``apply_defaults`` without them."""
    # keyed by identity: hashing a Signature walks every parameter (~10 us);
    # the signatures come from _SIG_CACHE, so they live as long as the cache
    hit = _PLAN_CACHE.get(id(sig))
    plan = hit[1] if hit is not None and hit[0] is sig else None
    if plan is None:
        params = tuple((n, p.kind, p.default)
                       for n, p in sig.parameters.items())
        positional = tuple(n for n, k, _d in params
                           if k in (_P.POSITIONAL_ONLY,
                                    _P.POSITIONAL_OR_KEYWORD))
        named = frozenset(n for n, k, _d in params
                          if k in (_P.POSITIONAL_OR_KEYWORD, _P.KEYWORD_ONLY))
        pos_only = frozenset(n for n, k, _d in params
                             if k is _P.POSITIONAL_ONLY)
        varkw = any(k is _P.VAR_KEYWORD for _n, k, _d in params)
        plan = (params, positional, named, pos_only, varkw)
        with _RECORD_CACHE_LOCK:
            _PLAN_CACHE[id(sig)] = (sig, plan)
    return plan


_PLAN_CACHE: Dict[Any, tuple] = {}


def _summarise_params(sig, args, kwargs):
    """Every bound argument after defaults, summarised (see the module
    docstring).  A fast path covers the common call shapes -- no surplus
    positional arguments, no keyword naming a positional-only parameter, no
    keyword given twice -- and produces exactly what ``bind_partial`` +
    ``apply_defaults`` would; anything else takes that route itself
    (package 1c: binding was ~25 us of a small call's record)."""
    params, positional, named, pos_only, varkw = _param_plan(sig)
    if len(args) <= len(positional):
        filled = positional[:len(args)]
        ok = True
        for k in kwargs:
            if k in pos_only or k in filled or (k not in named and not varkw):
                ok = False
                break
        if ok:
            given = dict(zip(filled, args))
            out = {}
            for name, kind, default in params:
                if kind is _P.VAR_KEYWORD:
                    for k, v in kwargs.items():
                        if k not in named:
                            out[str(k)] = jsonable(v)
                    continue
                if kind is _P.VAR_POSITIONAL:
                    out[name] = []
                    continue
                if name in given:
                    val = given[name]
                elif name in kwargs:
                    val = kwargs[name]
                elif default is not _NO_DEFAULT:
                    val = default
                else:
                    continue                      # unbound, as bind_partial
                if name.startswith('_'):
                    out[name] = {'given': val is not None}
                else:
                    out[name] = jsonable(val)
            return out
    return _summarise_params_bound(sig, args, kwargs)


def _summarise_params_bound(sig, args, kwargs):
    ba = sig.bind_partial(*args, **kwargs)
    ba.apply_defaults()
    out = {}
    for name, val in ba.arguments.items():
        p = sig.parameters[name]
        if p.kind is inspect.Parameter.VAR_KEYWORD:
            for k, v in (val or {}).items():
                out[str(k)] = jsonable(v)
            continue
        if p.kind is inspect.Parameter.VAR_POSITIONAL:
            out[name] = [jsonable(v) for v in val]
            continue
        if name.startswith('_'):
            out[name] = {'given': val is not None}
            continue
        out[name] = jsonable(val)
    return out


def _attach(result, fp):
    """Attach ``fp`` to ``result`` where the type allows it, without changing
    the type, equality or pickling of the result."""
    try:
        d = getattr(result, '__dict__', None)
        if d is not None:
            object.__setattr__(result, 'numerics_fingerprint', fp)
            # an AggregateResult also tags its field
            inner = getattr(result, 'field', None)
            if inner is not None and getattr(inner, '__dict__', None) \
                    is not None and not isinstance(inner, type):
                try:
                    object.__setattr__(inner, 'numerics_fingerprint', fp)
                except (AttributeError, TypeError):
                    pass
    except (AttributeError, TypeError):
        pass


def records_numerics(fn: Optional[Callable] = None, *,
                     entry: Optional[str] = None):
    """Decorate a public entry point so every call is recorded.

    The wrapper is transparent: same signature (``functools.wraps``), same
    return value and type, same exceptions (an exception additionally carries
    ``numerics_fingerprint`` when it accepts attributes)."""
    def deco(f):
        name = entry or f"{f.__module__}.{f.__qualname__}"

        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            if getattr(_TLS, 'unrecorded', 0):
                return _run_unrecorded(f, name, args, kwargs)
            _install_warning_hook()
            st = _stack()
            rec = _Record(name)
            ok, val = _safely(_summarise_params, _signature(f), args, kwargs)
            if ok:
                rec.params = val
            else:
                rec.error = val
            ok, val = _safely(_marked_inputs, f, args, kwargs)
            if ok:
                rec.unrecorded_inputs = val
            st.append(rec)
            ok = False
            try:
                result = f(*args, **kwargs)
                ok = True
            except BaseException as exc:
                st.pop()
                fp = _finish(rec, st)
                try:
                    exc.numerics_fingerprint = fp
                except (AttributeError, TypeError):
                    pass
                raise
            finally:
                if ok:
                    st.pop()
            fp = _finish(rec, st)
            _attach(result, fp)
            if rec.unrecorded_inputs:
                _stamp_unrecorded(result)
            return result

        wrapper._lumenairy_records_numerics = name
        _WRAPPER_CODES.add(wrapper.__code__)
        return wrapper

    return deco(fn) if fn is not None else deco


#: What stands where a fingerprint would be, for a call made inside
#: :func:`numerics_unrecorded` (package 1c).
NOT_RECORDED = 'numerics not recorded'


@contextlib.contextmanager
def excluded() -> Iterator[None]:
    """Run a block whose effects on this thread's numerics records are
    discarded and whose ``lumenairy`` warnings are not delivered -- for a
    library-internal computation that only CHECKS or REPEATS work whose own
    record and warnings were already made (the landing frame's second run of
    a leg and its sampling readings).

    On exit the active record gets back its guards, warnings, resolutions,
    substitutions, children, ``error`` and ``unrecorded_inputs`` as they were
    on entry, and every record on this thread's stack has the block's FFT
    calls taken out of its count (once: nested blocks are counted by the
    outermost one).  A warning issued from a ``lumenairy``
    module inside the block is neither captured nor delivered.  Per THREAD:
    the flag lives in this module's thread-local state and is read where the
    package's warning hook is (every ``warnings.warn`` /
    ``warnings.warn_explicit`` passes it once a record has been opened), so a
    chain on another thread is not silenced.  The FFT counters themselves
    are process-wide (:data:`lumenairy.propagators.fft_infra.
    _FFT_BACKEND_COUNTS`), so FFTs another thread runs during the block are
    taken out of this thread's records too.  Warnings from other packages
    (NumPy's own) are delivered as usual.  An exception leaving the block
    propagates; the record is restored first."""
    _install_warning_hook()
    rec = current_record()
    snap = None
    if rec is not None:
        snap = (list(rec.guards), list(rec.warnings), dict(rec.resolved),
                list(rec.substitutions), list(rec.children), rec.error,
                None if rec.unrecorded_inputs is None
                else list(rec.unrecorded_inputs))
    c0 = _fft_counts()
    _TLS.excluded = getattr(_TLS, 'excluded', 0) + 1
    try:
        yield
    finally:
        _TLS.excluded -= 1
        # Only the OUTERMOST block takes its FFT calls out of the counts: its
        # span contains every nested block's, so a nested block subtracting
        # its own as well took those calls out twice.
        if _TLS.excluded == 0:
            c1 = _fft_counts()
            d = {k: int(c1.get(k, 0)) - int(c0.get(k, 0))
                 for k in set(c0) | set(c1)}
            for r in list(getattr(_TLS, 'stack', None) or ()):
                for k, v in d.items():
                    if v:
                        r.fft0[k] = int(r.fft0.get(k, 0)) + v
        if rec is not None:
            rec.guards[:] = snap[0]
            rec.warnings[:] = snap[1]
            rec.resolved.clear()
            rec.resolved.update(snap[2])
            rec.substitutions[:] = snap[3]
            rec.children[:] = snap[4]
            rec.error = snap[5]
            rec.unrecorded_inputs = snap[6]


@contextlib.contextmanager
def numerics_unrecorded() -> Iterator[None]:
    """Run instrumented calls in this block, in this thread, WITHOUT a
    numerics record -- the explicit opt-out for hot loops (package 1c)::

        with la.numerics_unrecorded():
            for z in zs:
                E = la.angular_spectrum_propagate(E0, z, lam, dx)

    Visible by construction: a result made here carries, where its
    fingerprint would be (``numerics_fingerprint(result)``,
    ``last_numerics_fingerprint()``, a ``recording_numerics`` bucket, a
    recorded parent's ``children``), ``{'schema', 'entry', 'numerics':
    'numerics not recorded'}``.  ``numerics_cache_key()`` raises inside the
    block, and the staged pipeline refuses to key or store such a result.
    There is no module switch for this, on purpose.

    The block is per THREAD (a helper thread started inside it records as
    usual), but every instrumented call made inside one, in any thread, is
    counted process-wide (:func:`unrecorded_call_count`); the pipeline
    driver compares the count before and after each plug-in, so an
    unrecorded call in a helper thread of a plug-in refuses the stage as
    one in its own thread does (re-check R3).

    Documented limits -- what the pipeline's refusal does NOT see:

    * a call made in a CHILD PROCESS (a process pool the plug-in starts):
      its count and its markers live in that process;
    * an array computed unrecorded BEFORE the pipeline runs and read by a
      plug-in: a bare array carries no mark;
    * a marked field taken through numpy arithmetic (``np.asarray(f.envelope)
      * 2`` and the like): the result is a bare array, and the mark stays on
      the field object it came from.

    Each needs a deliberate opt-out by the user."""
    _TLS.unrecorded = getattr(_TLS, 'unrecorded', 0) + 1
    try:
        yield
    finally:
        _TLS.unrecorded -= 1


#: Instrumented calls made inside :func:`numerics_unrecorded`, in ANY thread
#: of this process (re-check R3); read by :func:`unrecorded_call_count`.
_UNRECORDED_COUNT: List[int] = [0]
_UNRECORDED_COUNT_LOCK = threading.Lock()


def unrecorded_call_count() -> int:
    """How many top-level instrumented calls have run inside
    :func:`numerics_unrecorded` in this process, in any thread.  The staged
    pipeline compares it before and after a plug-in."""
    return _UNRECORDED_COUNT[0]


def _unrecorded_marker(name: str) -> Dict[str, Any]:
    return {'schema': SCHEMA, 'entry': name, 'numerics': NOT_RECORDED}


def _publish_unrecorded(name: str) -> Dict[str, Any]:
    marker = _unrecorded_marker(name)
    st = getattr(_TLS, 'stack', None)
    if st:                       # a recorded parent: the hole shows in it
        st[-1].children.append(marker)
        return marker
    _TLS.last = marker
    for bucket in getattr(_TLS, _RECORDINGS_ATTR, ()) or ():
        bucket.append(marker)
    return marker


def _run_unrecorded(f, name, args, kwargs):
    """An instrumented call inside :func:`numerics_unrecorded`: no record,
    no warning hook; the outermost such call publishes the marker."""
    depth = getattr(_TLS, 'unrecorded_depth', 0)
    if depth == 0:
        with _UNRECORDED_COUNT_LOCK:
            _UNRECORDED_COUNT[0] += 1
    _TLS.unrecorded_depth = depth + 1
    try:
        result = f(*args, **kwargs)
    except BaseException as exc:
        _TLS.unrecorded_depth = depth
        if depth == 0:
            try:
                exc.numerics_fingerprint = _publish_unrecorded(name)
            except (AttributeError, TypeError):
                pass
        raise
    _TLS.unrecorded_depth = depth
    if depth == 0:
        _attach(result, _publish_unrecorded(name))
        _stamp_unrecorded(result)
    return result


def is_unrecorded(fp: Any) -> bool:
    """Whether ``fp`` is the marker of a call made inside
    :func:`numerics_unrecorded`."""
    return isinstance(fp, dict) and not isinstance(fp, _LazyEnvironment) \
        and fp.get('numerics') == NOT_RECORDED


def contains_unrecorded(obj: Any, _depth: int = 0) -> bool:
    """Whether ``obj`` -- a fingerprint, a payload of nested dicts / lists /
    tuples, or an object carrying ``.numerics_fingerprint`` /
    ``.provenance`` -- contains a "numerics not recorded" marker anywhere
    (a recorded call's children included).  What a cache checks before it
    keys or stores a result (package 1c)."""
    if _depth > 16 or isinstance(obj, (str, bytes, int, float, _LazyEnvironment)):
        return False
    # ATTRIBUTES FIRST (review F3): the chain / multi-chain / aggregate
    # results and CarrierReferencedField are NamedTuple subclasses that carry
    # the marker as an attribute, and walking them as a tuple first missed it
    # (exact dict / list / tuple instances cannot carry one).
    if type(obj) not in (dict, list, tuple):
        for attr in ('numerics_fingerprint', 'provenance'):
            v = getattr(obj, attr, None)
            if isinstance(v, (dict, list, tuple)) and contains_unrecorded(
                    v, _depth + 1):
                return True
    if isinstance(obj, dict):
        if is_unrecorded(obj) or (obj.get('unrecorded_inputs')
                                  and obj.get('schema') == SCHEMA):
            return True
        return any(contains_unrecorded(v, _depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(contains_unrecorded(v, _depth + 1) for v in obj)
    return False


def failed_environment(obj: Any, _depth: int = 0) -> Optional[str]:
    """The error of the first numerics record in ``obj`` whose ENVIRONMENT
    failed to build (``environment == {'error': ...}``), else ``None``.
    Walks ``obj`` as :func:`contains_unrecorded` does (attributes first,
    then dicts / lists / tuples).  Such a record has lost its flags, knobs
    and material digest, so a cache must not key or store the result it
    describes (re-check R1); reading the environment here materialises it."""
    if _depth > 16 or isinstance(obj, (str, bytes, int, float,
                                       _LazyEnvironment)):
        return None
    if type(obj) not in (dict, list, tuple):
        for attr in ('numerics_fingerprint', 'provenance'):
            v = getattr(obj, attr, None)
            if isinstance(v, (dict, list, tuple)):
                err = failed_environment(v, _depth + 1)
                if err is not None:
                    return err
    if isinstance(obj, dict):
        if obj.get('schema') == SCHEMA and 'environment' in obj:
            env = obj['environment']
            if isinstance(env, dict) and 'error' in env:
                return str(env.get('error'))
        vals = (v for k, v in obj.items() if k != 'environment')
    elif isinstance(obj, (list, tuple)):
        vals = iter(obj)
    else:
        return None
    for v in vals:
        err = failed_environment(v, _depth + 1)
        if err is not None:
            return err
    return None


def _finish(rec: _Record, st: list):
    ok, d = _safely(rec.as_dict)
    if not ok:
        d = {'schema': SCHEMA, 'entry': rec.entry, 'error': d}
    if st:
        st[-1].children.append(d)
        return d
    ok, env = _safely(_record_environment)
    d['environment'] = env if ok else {'error': env}
    _TLS.last = d
    for bucket in getattr(_TLS, _RECORDINGS_ATTR, ()) or ():
        bucket.append(d)
    return d


# ---------------------------------------------------------------------------
# Public accessors
# ---------------------------------------------------------------------------
def last_numerics_fingerprint() -> Optional[Dict[str, Any]]:
    """The fingerprint of the most recent TOP-LEVEL instrumented call in this
    thread (``None`` before the first)."""
    return getattr(_TLS, 'last', None)


@contextlib.contextmanager
def recording_numerics(*, hash_arrays: Optional[bool] = None
                       ) -> Iterator[List[Dict[str, Any]]]:
    """Collect the fingerprint of every top-level instrumented call made in
    this thread inside the block::

        with la.recording_numerics() as recs:
            E = la.apply_real_lens(E, presc, lam, dx)
        recs[0]['params']['surface_model']        # 'thin'

    ``hash_arrays=True`` opts the calls of this block (this thread) into
    content hashing of array arguments (``'sha256_16'``); ``False`` forces it
    off; ``None`` (default) follows :data:`HASH_ARRAYS` (off)."""
    bucket: List[Dict[str, Any]] = []
    stack = getattr(_TLS, _RECORDINGS_ATTR, None)
    if stack is None:
        stack = []
        setattr(_TLS, _RECORDINGS_ATTR, stack)
    stack.append(bucket)
    try:
        if hash_arrays is None:
            yield bucket
        else:
            with _hash_arrays_scope(bool(hash_arrays)):
                yield bucket
    finally:
        stack.remove(bucket)


def numerics_fingerprint(result: Any = None) -> Optional[Dict[str, Any]]:
    """The numerics fingerprint of ``result`` (a chain / multi-chain /
    aggregate result or a ``CarrierField`` returned by ``re_reference``), or,
    with no argument, of the most recent top-level instrumented call in this
    thread.  See the module docstring for the schema."""
    if result is None:
        return last_numerics_fingerprint()
    return getattr(result, 'numerics_fingerprint', None)


def _walk(fp, field):
    if not isinstance(fp, dict):
        return
    for item in fp.get(field) or ():
        yield {**item, 'entry': fp.get('entry')}
    for ch in fp.get('children') or ():
        yield from _walk(ch, field)


def all_warnings(fp: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every warning in ``fp`` AND its children, depth-first, each tagged with
    the ``entry`` that recorded it.  A nested element's warnings live in
    ``children[i]['warnings']``, not at the top level (review F6)."""
    return list(_walk(fp, 'warnings'))


def all_guards(fp: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every guard verdict in ``fp`` and its children (see
    :func:`all_warnings`)."""
    return list(_walk(fp, 'guards'))


def fingerprint_digest(fp: Dict[str, Any]) -> str:
    """SHA-256 of a fingerprint's canonical JSON (for logs and filenames)."""
    blob = json.dumps(fp, sort_keys=True, separators=(',', ':'),
                      allow_nan=False, default=str)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


# ---------------------------------------------------------------------------
# Cache registry enrolment
# ---------------------------------------------------------------------------
def _clear_record_caches() -> None:
    """Drain this module's memo tables (``clear_all_registered_caches``).

    Drained: names, signatures, parameter plans, dtype names, the material
    digest and the last materialised environment -- all rebuilt on the next
    record, so clearing changes no record.  KEPT, on purpose: the library
    source hash (a process keeps the hash of the code it imported; a
    recompute after an edit of the tree would be a different library), and
    the process-fixed facts (flag types, SIMD dispatch, the BLAS controller,
    distribution versions, the era-flag module list), which a drain could
    only re-derive identically."""
    global _MAT_CACHE
    with _RECORD_CACHE_LOCK:
        _TABLE_VERDICT_CACHE.clear()
        _NAME_CACHE.clear()
        _PLAIN_PLAN.clear()
        _SIG_CACHE.clear()
        _PLAN_CACHE.clear()
        _DTYPE_NAMES.clear()
        del _MATERIAL_CACHE[:]
        _MAT_CACHE = None


_register_cache_clearer('numerics_fingerprint', _clear_record_caches)
