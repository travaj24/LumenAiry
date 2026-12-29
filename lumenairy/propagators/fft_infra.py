"""
FFT backend / cache / default-config infrastructure for the propagator family.
==============================================================================

Shared infrastructure layer for the ``lumenairy.propagators``
submodules.  This module owns:

* Backend availability flags + lazy loaders (CuPy / pyFFTW / scipy.fft).
* FFT backend configuration globals + their setters / getters
  (``set_fft_threads`` / ``set_pyfftw_planner`` / etc.).
* The multi-slot pyFFTW plan cache + double-buffer ping-pong.
* The ASM transfer-function / frequency-grid / band-limit LRU caches.
* The unified ``_fft2`` / ``_ifft2`` / ``_fft2_nd`` / ``_ifft2_nd``
  dispatchers (CuPy / pyFFTW / scipy.fft / numpy).
* The four library-wide ``DEFAULT_*`` knobs and their setters / getters.
* JAX dtype resolvers (``_resolve_jax_complex_dtype`` /
  ``_resolve_jax_real_dtype``).
* The shared ``_validate_propagator_inputs`` guard.

Public API contract: every name previously importable from
``lumenairy.propagators.propagation`` is re-exported there unchanged
(see ``propagation.py``).

Version history for this module -- what each audit changed and why --
lives in ``docs/history/fft_infra.md``.

Author:  Andrew Traverso
"""

from __future__ import annotations

# ============================================================================
# Optional backend imports
# ============================================================================
# GPU acceleration via CuPy (lazy-loaded -- ~150 ms init cost on
# CUDA-equipped boxes, none of which is needed for the NumPy / pyFFTW
# default path).
import threading
from collections import OrderedDict
from typing import Any, Dict, Optional

import numpy as np

# The probe, the first-use import and the isinstance test live in ONE place
# (audit 2026-09-11 TESTS-ARCH P2-9; docs/history/fft_infra.md).
from ..backend._optional import CUPY_AVAILABLE
from ..backend._optional import ensure_cupy as _ensure_cupy
from ..backend._optional import is_cupy_array as _optional_is_cupy_array

cp = None  # this module's alias for the cupy module; see _ensure_cupy_loaded


def _ensure_cupy_loaded():
    """Load CuPy on first use; return True iff it is available.

    Keeps this module's ``cp`` alias populated because the CuPy branches
    here read the module-level name directly (``cp.fft.fft2(x)``,
    ``cp.arange(...)``); the import itself and its cache live in
    :mod:`lumenairy.backend._optional`.
    """
    global cp
    if cp is None:
        cp = _ensure_cupy()
    return cp is not None


def _is_cupy_array(x):
    """
    Reliable CuPy array check.

    ``isinstance`` against the real CuPy type, never ``hasattr(x, 'device')``:
    NumPy 2.x ``ndarray`` exposes ``.device`` as part of the Python Array API,
    so the duck-type test sends every NumPy array down the (unusable without
    CUDA) CuPy FFT path.
    """
    if not CUPY_AVAILABLE:
        # Local short-circuit, not a delegation: this runs once per FFT and
        # the CuPy-absent answer must stay one global read.
        return False
    if not _optional_is_cupy_array(x):
        return False
    _ensure_cupy_loaded()   # a True answer implies ``cp`` is live -- bind it
    return True

# Multi-threaded FFT via pyFFTW (lazy-loaded -- pyFFTW pulls in a
# substantial native lib at import time, so we only load it when
# something actually wants the pyFFTW path).
import importlib.util as _importlib_util

PYFFTW_AVAILABLE = _importlib_util.find_spec('pyfftw') is not None
pyfftw = None  # populated lazily by _ensure_pyfftw_loaded()

#: Which FFT backend actually ran, counted per dispatch (numerics fingerprint,
#: census H6/H9).  Process-global counters; ``lumenairy._fingerprint`` reads
#: them before and after an instrumented call and records the difference.
#: ``'pyfftw_failed'`` counts pyFFTW attempts that fell back.  The increment is
#: not locked: under concurrent threads a count may be LOST, never invented,
#: and a backend that ran at least once in a call is always visible.
_FFT_BACKEND_COUNTS = {'pyfftw': 0, 'scipy': 0, 'numpy': 0, 'cupy': 0,
                       'pyfftw_failed': 0}


def _note_fft(backend):
    _FFT_BACKEND_COUNTS[backend] = _FFT_BACKEND_COUNTS.get(backend, 0) + 1


#: The import probe's verdict, cached once per process: ``None`` until
#: :func:`pyfftw_import_state` has attempted the import, then
#: ``(importable, import_error)``.  A FAILED import is cached too, so a box
#: whose pyFFTW DLL is blocked by Application Control does not retry the
#: blocked load every time a record or a cache key is built (review F8).
_PYFFTW_PROBE = None


def pyfftw_import_state(attempt=False):
    """``{'available', 'loaded', 'importable', 'import_error'}`` for pyFFTW.

    ``available`` is the CURRENT availability (the import-time ``find_spec``
    answer, turned False by a failed import); ``loaded`` whether the module
    object has been imported in this process (process HISTORY -- never part
    of a cache key).  ``importable`` is ``True`` / ``False`` once known,
    ``None`` before any attempt.  ``attempt=True`` performs the lazy import
    now if it has not happened yet, through the same path the dispatcher uses
    -- so a DLL blocked by Application Control marks pyFFTW unavailable here
    exactly as the first large FFT would (refactor 1b, census H9), and the
    answer describes the backend that will really run.  The verdict is cached
    (``_PYFFTW_PROBE``), so a blocked box does not retry the load on every
    record or cache key (review F8)."""
    global _PYFFTW_PROBE
    if (attempt and PYFFTW_AVAILABLE and pyfftw is None
            and _PYFFTW_PROBE is None):
        _ensure_pyfftw_loaded()
        _PYFFTW_PROBE = (pyfftw is not None, _PYFFTW_IMPORT_ERROR)
    st = {'available': bool(PYFFTW_AVAILABLE), 'loaded': pyfftw is not None,
          'importable': None, 'import_error': _PYFFTW_IMPORT_ERROR}
    if pyfftw is not None:
        st['importable'] = True
    elif _PYFFTW_IMPORT_ERROR is not None or not PYFFTW_AVAILABLE:
        st['importable'] = False
    elif _PYFFTW_PROBE is not None:
        st['importable'], st['import_error'] = _PYFFTW_PROBE
    return st


#: The first pyFFTW import failure of this process (``'<Type>: <message>'``),
#: or ``None``.  Census H9: on two of the user's boxes the pyFFTW DLL is
#: blocked by Application Control; ``find_spec`` still finds the package, so
#: before refactor 1b every FFT of size >= FFTW_MIN_SIZE raised ImportError
#: (the dispatchers' fallback did not catch it) and runners set module
#: globals by hand to survive.
_PYFFTW_IMPORT_ERROR = None


class _PyfftwUnavailable(RuntimeError):
    """pyFFTW cannot be imported in this process (already warned once)."""


def _ensure_pyfftw_loaded():
    """Import pyFFTW on first use.  ``True`` when it is usable.

    An import failure (ImportError / OSError -- a blocked or missing DLL)
    marks pyFFTW UNAVAILABLE for the rest of the process
    (``PYFFTW_AVAILABLE = USE_PYFFTW = False``), emits ONE warning naming the
    error and the fallback, records it (``_PYFFTW_IMPORT_ERROR``, and the
    numerics fingerprint's FFT environment) and returns ``False``; every
    dispatcher then takes scipy.fft / numpy.fft."""
    global pyfftw, PYFFTW_AVAILABLE, USE_PYFFTW, _PYFFTW_IMPORT_ERROR
    if not PYFFTW_AVAILABLE:
        return False
    if pyfftw is None:
        try:
            import pyfftw as _p
        except (ImportError, OSError) as exc:
            _PYFFTW_IMPORT_ERROR = f'{type(exc).__name__}: {exc}'
            PYFFTW_AVAILABLE = False
            USE_PYFFTW = False
            import warnings
            warnings.warn(
                f"pyFFTW is installed but cannot be imported in this process "
                f"({_PYFFTW_IMPORT_ERROR}).  It is marked unavailable for the "
                f"rest of the process and every FFT falls back to "
                f"{'scipy.fft' if (USE_SCIPY_FFT and SCIPY_FFT_AVAILABLE) else 'numpy.fft'}"
                f"; results agree with the pyFFTW path to rounding.  (A DLL "
                f"blocked by Application Control produces exactly this.)  The "
                f"backend that ran is recorded in every numerics fingerprint.",
                RuntimeWarning, stacklevel=2)
            return False
        # S5-8 (perf, no-loss): deliberately DO NOT call
        # ``pyfftw.interfaces.cache.enable()``.  lumenairy drives every FFT
        # through raw ``pyfftw.FFTW`` plans held in ``_PYFFTW_PLAN_CACHE`` (see
        # ``_get_or_make_plan``), never through the ``pyfftw.interfaces.*``
        # wrapper API, so the interfaces cache never stores a plan for us --
        # enabling it only spins up an idle ``PyFFTWCacheThread`` keep-alive
        # daemon that pollutes every profile with no benefit.
        pyfftw = _p
    return True

# SciPy FFT (multi-threaded via the ``workers`` parameter), lazy-loaded for
# the same reason pyFFTW above is, and for a larger number.  ``import
# scipy.fft`` costs ~396 ms cumulative on this box -- not because the FFT
# bindings are large but because ``scipy/fft/_fftlog_backend.py`` does ``from
# ..special import loggamma, poch``, and ``scipy.special`` drags in the shared
# ``numpy.f2py`` (108 ms) / ``numpy.testing`` (97 ms) / ``charset_normalizer``
# (77 ms) prefix.  ``import lumenairy`` reaches this module unconditionally
# (``analysis.coherence`` -> ``elements.lenses`` -> here), so an eager import
# here is ~400 ms on the import path of every caller, including the ones that
# never take an FFT at all.
#
# ``find_spec`` answers the availability question without executing the
# module.  It does import the PARENT package, but plain ``scipy`` is 28 ms
# with NumPy already loaded, against the ~396 ms for ``scipy.fft``.
try:
    SCIPY_FFT_AVAILABLE = _importlib_util.find_spec('scipy.fft') is not None
except (ImportError, ValueError):
    # ``find_spec`` on a dotted name imports the parent, so a scipy that is
    # absent (ImportError) or broken mid-install (ValueError, __spec__ is
    # None) answers here rather than at the first FFT.
    SCIPY_FFT_AVAILABLE = False

#: One-slot cache holding the ``scipy.fft`` module once something has actually
#: needed it.  A CONTAINER that gets mutated, deliberately, and not a module
#: global that gets rebound: ``propagation.py`` has to live-forward every
#: rebound ``fft_infra`` global through PEP 562 (``_LIVE_FORWARD_NAMES``)
#: because an import-time ``from .fft_infra import X`` snapshot goes stale the
#: moment ``X`` is rebound.  A list that is appended to cannot go stale, so
#: this handle needs no forwarding entry and cannot acquire the bug that
#: contract exists to prevent.
_SCIPY_FFT_MODULE = []


def _ensure_scipy_fft_loaded():
    """Return the ``scipy.fft`` module, importing it on first use.

    Returns ``None`` when SciPy is not installed -- the same answer
    :data:`SCIPY_FFT_AVAILABLE` gives, so a caller that has already tested the
    flag can use the result directly.
    """
    if not SCIPY_FFT_AVAILABLE:
        return None
    if not _SCIPY_FFT_MODULE:
        import scipy.fft as _sf
        _SCIPY_FFT_MODULE.append(_sf)
    return _SCIPY_FFT_MODULE[0]


def __getattr__(name):
    """PEP 562: keep ``fft_infra._scipy_fft`` resolving to the module.

    The name is read from outside this file -- ``propagators/_bluestein.py``
    reaches ``_fi._scipy_fft.fft`` / ``.ifft`` for the Bluestein transform's
    1-D pair -- and reading it performs the same first-use import the accessor
    does.  So the attribute behaves exactly as the old module-level ``import
    scipy.fft as _scipy_fft`` binding did, while the import itself stays off
    the ``import lumenairy`` path.
    """
    if name == '_scipy_fft':
        module = _ensure_scipy_fft_loaded()
        if module is not None:
            return module
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}: SciPy is not "
            f"installed on this interpreter, so SCIPY_FFT_AVAILABLE is False "
            f"and every FFT dispatches to numpy.fft.  Test that flag before "
            f"reaching for this handle.")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Affinity-aware CPU count -- respects cgroups / taskset / Python 3.13+
# process_cpu_count so we don't oversubscribe a restricted machine.
# ``_ram_scaled_cap``: the RAM-scaled default byte caps of the caches below.
from ..memory import _ram_scaled_cap
from ..memory import available_cpus as _available_cpus

# Every process-global knob below is registered with the central registry:
# registration is what makes ``lumenairy.override(...)`` and the suite's
# autouse snapshot/restore fixture reach them (audit 2026-09-11 P2-5).
from .._knobs import register_knob as _register_knob

# ============================================================================
# FFT backend configuration
# ============================================================================

# Number of threads for pyFFTW.  Initialised once at import time from
# :func:`lumenairy._backends.available_cpus`, capped at the oversubscription
# knee (see below); pass a positive int to :func:`set_fft_threads` to override.
#
# The cap is there because libfftw3 OVERSUBSCRIBES a single 2-D transform past
# ~8 threads (it is memory-bandwidth bound from there on, and the extra threads
# only add butterfly / barrier contention): measured 11-18 % FASTER at 8 threads
# than at all 24 on 1024^2..2048^2 complex128.  It applies to the DEFAULT only --
# a different thread count moves the FFT reduction order at the LSB (~1e-15
# relative) -- so ``set_fft_threads(n)`` still pins ANY count, all cores
# included via ``set_fft_threads(<available_cpus()>)``.
# (S5-8c, audit AUDIT_V5_24_2; docs/history/fft_infra.md.)
_FFTW_DEFAULT_THREAD_CAP = 8


def _default_fftw_threads() -> int:
    """Affinity-aware CPU count, capped at the oversubscription knee
    (:data:`_FFTW_DEFAULT_THREAD_CAP`).  Used for the import-time default and
    the ``set_fft_threads(None)`` / ``set_fft_threads(0)`` reset."""
    return max(1, min(int(_available_cpus()), _FFTW_DEFAULT_THREAD_CAP))


FFTW_THREADS = _default_fftw_threads()

# Master switch -- route CPU FFTs through pyFFTW when the library is
# installed.  On a 4096x4096 complex128 FFT, pyFFTW + 24 threads is
# measured ~10x faster than NumPy's single-threaded pocketfft and
# ~6x faster than SciPy's ``workers=-1`` pocketfft.  Plan caching is
# enabled above, so repeated calls at the same shape hit a cached plan
# and don't re-plan.
#
# Memory overhead: pyFFTW allocates an aligned workspace per (shape,
# dtype) pair.  On typical optics grids (<= 8192) this is a few hundred
# MB; set ``USE_PYFFTW = False`` if memory is tighter than throughput.
USE_PYFFTW = PYFFTW_AVAILABLE

# Master switch -- set True to route CPU FFTs through scipy.fft.
# Used when pyFFTW is unavailable.  scipy.fft supports multi-threading
# via the ``workers`` parameter and is always available with scipy.
USE_SCIPY_FFT = True

# Number of threads for scipy.fft (-1 = all available cores).  Memory
# usage is unchanged by threading -- pocketfft splits a single FFT
# across cores sharing the same input/output buffers, not by
# allocating per-thread copies.
SCIPY_FFT_WORKERS = -1

# Minimum grid dimension (along axis-0) before pyFFTW is invoked.
# Below this size the single-thread dispatch avoids the planning /
# buffer-alignment overhead that dominates for tiny FFTs.  256 is
# empirically where pyFFTW + plan cache starts to beat NumPy.
FFTW_MIN_SIZE = 256

# Plan keys that have failed pyFFTW allocation once in this process.  On
# subsequent calls we skip straight to the scipy fallback for those
# keys rather than eating the allocation failure repeatedly and
# thrashing the plan cache.  Gets reset when the user explicitly
# flushes via ``reset_fft_backend()``.
#
# Entries are ``(shape, dtype.str, direction)`` triples, NOT bare shapes: keyed
# on the shape alone, one complex128 MemoryError at (512, 512) also blacklisted
# complex64 at that shape -- half the memory, likely to succeed -- and the
# inverse direction, which has its own plan and buffer.  The key matches the
# plan cache's own ``(direction, shape, dtype, threads)`` minus ``threads`` (an
# allocation failure is not thread-count-specific).  The NAME is kept for the
# reset / snapshot machinery and the tests that reference it.
# (K7, audit 2026-09-11; docs/history/fft_infra.md.)
_PYFFTW_BAD_SHAPES: set[tuple] = set()


def _pyfftw_bad_key(shape, dtype, direction):
    """Blacklist key for a pyFFTW plan: ``(shape, dtype.str, direction)``.

    ``direction`` is ``'fwd'`` / ``'inv'``, matching
    :func:`_get_or_make_plan`.
    """
    return (tuple(shape), np.dtype(dtype).str, str(direction))

# Single toggle: when True, ``_fft2`` / ``_ifft2`` wrap the pyFFTW call
# in try/except and fall back to scipy.fft (or numpy.fft) on any
# exception.  Allocation failures on large grids (contiguous aligned
# buffer can't fit in free RAM) are the common case, but the
# wrapper also catches plan-cache eviction races and thread-pool
# exhaustion.  Disable via ``set_fft_fallback(False)`` if you want
# pyFFTW errors to propagate (e.g. to detect genuine bugs in the
# backend rather than silently degrading performance).
PYFFTW_FALLBACK_ON_ERROR = True

# Default complex dtype for functions that need to allocate a fresh
# complex array when the caller passes a real input.  Functions that
# operate on an input complex field (e.g. :func:`apply_real_lens`,
# :func:`angular_spectrum_propagate`) infer the target dtype from
# ``E_in.dtype`` and only fall back to this default when the input is
# not complex.  Flip to ``np.complex64`` for ~2x memory + throughput
# at the cost of ~80 dB (not ~140 dB) effective cumulative dynamic
# range; the in-library kernel-phase and phase-screen mitigations
# keep ASM and lens accuracy at single-precision-FFT noise-floor
# levels rather than degrading further with phase magnitude.
DEFAULT_COMPLEX_DTYPE = np.complex128


def set_default_complex_dtype(dtype: Any) -> None:
    """Set the default complex precision used when functions need to
    allocate a fresh complex array (e.g. when callers pass real-valued
    inputs).  Functions that operate on already-complex inputs preserve
    the caller's dtype, so this affects only the "no input dtype"
    paths and any code that deliberately reads ``DEFAULT_COMPLEX_DTYPE``.

    Pass ``np.complex64`` for ~1.6x FFT throughput and ~2x memory
    headroom.  The library carries explicit kernel-phase mod-2pi
    folding everywhere accuracy depends on the absolute kernel
    argument, so single-precision propagation stays at the float32
    noise floor (~80 dB cumulative dynamic range) rather than
    degrading further with phase magnitude.

    Pass ``np.complex128`` to revert (this is the library default).
    """
    global DEFAULT_COMPLEX_DTYPE
    dt = np.dtype(dtype)
    if dt not in (np.dtype(np.complex64), np.dtype(np.complex128)):
        raise ValueError(
            f"set_default_complex_dtype: dtype must be np.complex64 or "
            f"np.complex128, got {dt!r}.")
    DEFAULT_COMPLEX_DTYPE = dt
    # Switching precision invalidates the H cache (different storage
    # dtype keys all the cached entries); the freq-grid / band-limit
    # caches are dtype-independent so leave them alone.
    with _ASM_CACHE_LOCK:
        _H_CACHE.clear()


def get_default_complex_dtype() -> Any:
    """Return the currently-configured default complex dtype."""
    return DEFAULT_COMPLEX_DTYPE


_register_knob(
    'default_complex_dtype',
    getter=get_default_complex_dtype, setter=set_default_complex_dtype,
    doc="Complex dtype used when a function must allocate a fresh complex "
        "array (np.complex128 shipped).  Changing it clears the ASM H cache.")


# ---------------------------------------------------------------------------
# Library-wide default-config knobs
# ---------------------------------------------------------------------------
#
# Parallel to ``set_default_complex_dtype`` above.  Each knob:
#   * stores its value in a module-level global,
#   * has a paired ``get_default_*`` accessor,
#   * is validated at set-time (raises ValueError on bad input),
#   * is consumed via the canonical resolver function (e.g.
#     ``_resolve_default_dy``) at function entry rather than via the
#     def-time default-value evaluation pattern (which would freeze
#     the global at import time and ignore later ``set_default_*``
#     calls).
#
# Consumers honour the knob via the resolver pattern::
#
#     def apply_xxx(field, *, dy=None, ...):
#         dy = _resolve_default_dy(dy)
#         ...
#
# Multiprocess / fork notes
# --------------------------------------------------------------------
# STILL TRUE, and the reason ``snapshot_fft_state`` / ``restore_fft_state``
# exist.  The three ``DEFAULT_*`` module-level globals below are PLAIN PYTHON
# globals -- they live in the parent process's import of this module.
# Two correctness corollaries follow:
#
# 1. **Pickle / fork-safety**: under
#    ``multiprocessing.get_context('spawn')`` (the only context that
#    works portably on Windows + macOS Python 3.8+) child workers
#    RE-IMPORT this module from scratch.  Each child sees the
#    library-default ``DEFAULT_*`` values -- NOT whatever the parent
#    set them to via the ``set_default_*`` accessors.  A parent that
#    calls ``set_default_real_dtype(np.float32)`` then submits work to
#    a ``ProcessPoolExecutor`` (default = spawn on Windows / macOS)
#    silently loses the override in each worker.  Carry the configuration
#    across the boundary with ``snapshot_fft_state`` / ``restore_fft_state``,
#    re-call ``set_default_*`` at the top of each worker callable, or pass
#    the value explicitly per call.
# 2. **One-shot latch fork-safety**: the
#    ``_DEFAULT_WAVE_PROPAGATOR_NO_CONSUMER_WARNED`` and
#    ``_DEFAULT_DY_NO_CONSUMER_WARNED`` latches (and the sibling
#    ``_MULTIWL_AVG_WARNED`` in ``optimize.core``) reset
#    to ``False`` per worker on spawn.  An optimisation loop running
#    ``differential_evolution(workers=8)`` will see each worker re-emit
#    the one-shot warning the first time it triggers the underlying
#    condition -- up to N copies of the warning across N workers
#    instead of one across the process tree.  Not a correctness bug
#    (each emission is still capped at one per worker process) but
#    documented here so the user isn't surprised.
#
# Neither limitation is fixed.  The fixes require either a
# ``multiprocessing.Manager``-backed shared dict (heavy) or a stamped
# environment-variable handshake (fragile across the spawn boundary).
#
# Which consumer honours which knob, and when each was wired:
# docs/history/fft_infra.md.

DEFAULT_REAL_DTYPE = np.float64

DEFAULT_WAVE_PROPAGATOR = 'asm'

# The SHIPPED value of the knob above, frozen at import and never reassigned.
# ``propagate()`` compares against it to tell "the caller moved the library
# default" from "nobody touched it, so the value is still the factory one" -- it
# honours the knob only in the first case, because resolving it unconditionally
# would silently retire ``propagate``'s far-field auto-selection for every caller
# who never asked for that.  A CONSTANT rather than a "setter was called" latch
# on purpose: comparison is stateless, so restoring the knob with
# ``set_default_wave_propagator('asm')`` restores the behaviour with no
# cross-call or cross-process residue.  ``propagate_through_system`` is
# unaffected -- it resolves the knob unconditionally.
# (audit W9-8; docs/history/fft_infra.md.)
DEFAULT_WAVE_PROPAGATOR_SHIPPED = DEFAULT_WAVE_PROPAGATOR

DEFAULT_DY = None  # None means "match dx"

# Module-level latches that once gated a one-shot "API-only, no consumer yet"
# UserWarning from the wave_propagator / dy setters.  The resolvers are wired
# now, so the setters never reach the emission branch; the globals are kept
# (pinned permanently to ``True``) for code that introspects this module's
# attribute surface, and flipping them back to ``False`` does NOT revive the
# warning.  (audit P2-NEW-F1-4; docs/history/fft_infra.md.)
_DEFAULT_WAVE_PROPAGATOR_NO_CONSUMER_WARNED = True
_DEFAULT_DY_NO_CONSUMER_WARNED = True


def set_default_real_dtype(dtype: Any) -> None:
    """Set the library-wide default real precision.

    Parallel to :func:`set_default_complex_dtype` for real-valued
    arrays (slope grids, intensity accumulators, OPD maps).  Pass
    ``np.float32`` for ~2x memory headroom (matches the float32 noise
    floor of the FFT kernels), or ``np.float64`` for double-precision
    accumulators (the library default).

    The change applies to subsequent allocations; existing arrays
    keep their dtype.

    Consumer scope:

    * :func:`lumenairy.propagate_ensemble` -- the no-input-dtype
      real-accumulator fallback (the canonical ``in_dtype is None``
      path).

    Other user-facing entry points correctly DERIVE their real
    dtype from the input complex array's real counterpart (e.g.
    ``complex64 -> float32``) and therefore do NOT need a default
    knob.  The library follows the convention "match the input's
    precision" wherever a complex input array is present; the
    default-real-dtype knob fills the gap only at sites that
    allocate a fresh real array with no complex parent.
    """
    global DEFAULT_REAL_DTYPE
    dt = np.dtype(dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError(
            f"set_default_real_dtype: dtype must be np.float32 or "
            f"np.float64, got {dt!r}.")
    DEFAULT_REAL_DTYPE = dt


def get_default_real_dtype() -> Any:
    """Return the currently-configured default real dtype."""
    return DEFAULT_REAL_DTYPE


_register_knob(
    'default_real_dtype',
    getter=get_default_real_dtype, setter=set_default_real_dtype,
    doc="Real dtype used when a function allocates a fresh real array with "
        "no complex parent (np.float64 shipped).")


def set_default_wave_propagator(name: str) -> None:
    """Set the library-wide default ``wave_propagator`` choice.

    Avoids having to pass ``wave_propagator='fresnel'`` (or any
    non-ASM choice) to every entry point.  Valid names: ``'asm'``,
    ``'sas'``, ``'fresnel'``, ``'rayleigh_sommerfeld'``, ``'rs'``.

    Consumers that honour this default:

    * :func:`lumenairy.apply_real_lens` -- the analytic split-step
      real-lens propagator.  ``wave_propagator=None`` (the new
      default) resolves via :func:`get_default_wave_propagator`.
      Pass ``wave_propagator=<name>`` per-call to override.
    * :func:`lumenairy.apply_real_lens_traced` -- the per-pixel
      ray-traced real-lens propagator.  Same resolution rule.
    * :func:`lumenairy.propagate_through_system` -- the ``method=``
      argument (``method='asm'`` was the legacy hardcoded default;
      ``method=None`` now resolves via the library default).  Note:
      ``propagate_through_system`` natively supports the
      ``'asm' / 'sas' / 'fresnel'`` subset; if the library default
      resolves to ``'rs'`` / ``'rayleigh_sommerfeld'`` the call
      raises ``ValueError`` with a clear migration recipe.
    """
    global DEFAULT_WAVE_PROPAGATOR
    _VALID = ('asm', 'sas', 'fresnel', 'rayleigh_sommerfeld', 'rs')
    if not isinstance(name, str):
        raise ValueError(
            f"set_default_wave_propagator: name must be str, got "
            f"{type(name).__name__}: {name!r}.")
    if name not in _VALID:
        raise ValueError(
            f"set_default_wave_propagator: unknown propagator "
            f"{name!r}.  Valid choices: {_VALID}.")
    DEFAULT_WAVE_PROPAGATOR = name


def get_default_wave_propagator() -> str:
    """Return the currently-configured default wave_propagator name."""
    return DEFAULT_WAVE_PROPAGATOR


_register_knob(
    'default_wave_propagator',
    getter=get_default_wave_propagator, setter=set_default_wave_propagator,
    doc="Library-wide default wave_propagator name ('asm' shipped).  A "
        "PHYSICS mode: it changes every propagation in the process.")


def set_default_dy(value: Any) -> None:
    """Set the library-wide default ``dy`` (anamorphic grid spacing).

    Pass ``None`` (the library default) to mean "match ``dx``" -- the
    classic isotropic-grid behavior.  Pass a positive float to set a
    library-wide anamorphic spacing without per-call kwarg.

    Consumers that honour this default:

    * :func:`lumenairy.apply_real_lens` -- ``dy=None`` (the default)
      resolves via ``get_default_dy()``; if the resolved value is
      still ``None``, it falls back to ``dx`` (the classic isotropic
      grid).  Pass ``dy=<float>`` per-call to override.
    * :func:`lumenairy.apply_real_lens_traced` -- same resolution
      chain.  Note: the traced variant requires square pixels and
      raises ``ValueError`` if the resolved ``dy`` differs from
      ``dx`` more than 1e-15 relative; this guard is preserved from
      v4.x.
    """
    global DEFAULT_DY
    if value is None:
        DEFAULT_DY = None
    else:
        try:
            v = float(value)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"set_default_dy: value must be None or a positive float, "
                f"got {type(value).__name__}: {value!r} ({e!s}).") from None
        if not (v > 0.0 and np.isfinite(v)):
            raise ValueError(
                f"set_default_dy: value must be None or a positive finite "
                f"float, got {v!r}.")
        DEFAULT_DY = v


def get_default_dy() -> Any:
    """Return the currently-configured default ``dy`` (None means
    "match dx").
    """
    return DEFAULT_DY


_register_knob(
    'default_dy',
    getter=get_default_dy, setter=set_default_dy,
    doc="Library-wide default anamorphic row pitch dy in metres; None "
        "(shipped) means 'match dx'.")


def _resolve_jax_complex_dtype(dtype: Any = None) -> Any:
    """Resolve a JAX complex dtype that honours ``set_default_complex_dtype``.

    Centralises the NumPy-default-dtype -> JAX-dtype mapping so every JAX entry
    point obeys :func:`set_default_complex_dtype`.  A JAX kernel that hard-casts
    to ``jnp.complex64`` (or reads ``jax.config.jax_enable_x64`` directly)
    silently overrides that setting and returns float32-precision answers with
    no warning.  (audit L2; ``docs/history/fft_infra.md``.)

    Parameters
    ----------
    dtype : numpy / jax complex dtype, optional
        When given, takes precedence (per-call override).  Must resolve
        to ``np.complex64`` or ``np.complex128``.  Pass ``None`` (the
        default) to read the library-wide default via
        :func:`get_default_complex_dtype`.

    Returns
    -------
    jax_dtype : ``jnp.complex64`` or ``jnp.complex128``

    Notes
    -----
    Imports ``jax.numpy`` lazily so this module stays importable
    without JAX.  ``ImportError`` is raised when JAX is unavailable
    and the caller asks for a JAX dtype.

    When ``complex128`` is requested but JAX's ``jax_enable_x64`` is
    False, auto-enable it with a one-shot :class:`RuntimeWarning`
    (matches the long-standing behaviour in
    :func:`fit_canonical_polynomials_jax` -- without ``x64`` enabled
    JAX silently truncates every ``complex128`` allocation back to
    ``complex64``).
    """
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        raise ImportError(
            "_resolve_jax_complex_dtype: JAX is not installed."
        ) from exc
    target = np.dtype(dtype) if dtype is not None else np.dtype(
        DEFAULT_COMPLEX_DTYPE)
    if target == np.dtype(np.complex64):
        return jnp.complex64
    if target == np.dtype(np.complex128):
        if not jax.config.jax_enable_x64:
            import warnings as _warnings
            _warnings.warn(
                "_resolve_jax_complex_dtype: complex128 requested but "
                "jax_enable_x64 is False.  JAX silently truncates "
                "complex128 to complex64 unless x64 is enabled.  "
                "Auto-enabling via jax.config.update('jax_enable_x64', "
                "True) for the rest of this Python session so "
                "set_default_complex_dtype(np.complex128) actually "
                "yields double precision on the JAX path.",
                RuntimeWarning, stacklevel=2,
            )
            jax.config.update('jax_enable_x64', True)
        return jnp.complex128
    raise ValueError(
        f"_resolve_jax_complex_dtype: dtype must resolve to "
        f"np.complex64 or np.complex128, got {target!r}.")


def _resolve_jax_real_dtype(dtype: Any = None) -> Any:
    """Resolve a JAX real dtype paired with the default complex dtype.

    The precision twin of :func:`_resolve_jax_complex_dtype` for real-valued
    JAX kernels (phase arrays, masks, prefactors): ``jnp.float64`` when the
    default complex dtype is ``np.complex128``, ``jnp.float32`` for
    ``np.complex64``.

    Parameters mirror :func:`_resolve_jax_complex_dtype`.  Auto-
    enables ``jax_enable_x64`` (with a one-shot warning) when the
    request needs float64.
    """
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        raise ImportError(
            "_resolve_jax_real_dtype: JAX is not installed."
        ) from exc
    target = np.dtype(dtype) if dtype is not None else np.dtype(
        DEFAULT_COMPLEX_DTYPE)
    if target == np.dtype(np.complex64):
        return jnp.float32
    if target == np.dtype(np.complex128):
        if not jax.config.jax_enable_x64:
            import warnings as _warnings
            _warnings.warn(
                "_resolve_jax_real_dtype: float64 paired with complex128 "
                "requested but jax_enable_x64 is False.  Auto-enabling "
                "for the rest of this Python session.",
                RuntimeWarning, stacklevel=2,
            )
            jax.config.update('jax_enable_x64', True)
        return jnp.float64
    raise ValueError(
        f"_resolve_jax_real_dtype: dtype must resolve to "
        f"np.complex64 or np.complex128, got {target!r}.")


# ----------------------------------------------------------------------------
# Multi-slot pyFFTW plan cache
# ----------------------------------------------------------------------------
# An LRU dict keyed by ``(direction, shape, dtype, threads)`` keeps several
# recently-used plans resident, with bounded memory because old entries fall out
# the back.  ONE plan per direction would thrash for any caller that works at
# more than one shape -- optimisation loops, JonesField (Ex/Ey at one shape, then
# a 3-D batch shape), Maslov (the input grid plus per-axis 1-D FFTs) -- because
# every call between two shapes reallocates the bound buffer and re-plans.
#
# Entry layout (double-buffer ping-pong):
#   OrderedDict[key] = {
#       'plans':   [plan_a, plan_b],   # one in-place pyFFTW plan per slot
#       'bufs':    [buf_a,  buf_b],    # aligned workspaces, plan_i bound to bufs[i]
#       'locks':   [Lock(), Lock()],   # one per slot (audit K4)
#       'idx':     int,                # next slot to use, toggled each call
#       'flag':    'FFTW_ESTIMATE' | 'FFTW_MEASURE' | ... (per-entry planner)
#       'calls':   int,                # call count for auto-promote tracking
#       'promoted':bool,               # True once promoted to MEASURE
#   }
# The two-buffer ping-pong lets ``_fft2`` / ``_ifft2`` return ``bufs[idx]``
# directly instead of paying for a buf.copy(); the next call at the same
# key writes into ``bufs[1 - idx]`` so the previous caller's reference
# stays valid until they release it (or call _fft2/_ifft2 again at the
# same key, in which case they MUST have consumed the prior result -- see
# the docstring on _fft2 / _ifft2).
_PYFFTW_PLAN_CACHE: 'OrderedDict[tuple, dict]' = OrderedDict()
_PYFFTW_PLAN_CACHE_SIZE = 8       # # of plans to keep resident
_PYFFTW_PLAN_LOCK = threading.Lock()

# Ping-pong buffers may only be handed out as VIEWS while ONE thread is
# issuing FFTs.  The contract above ("your slot stays valid until the call
# after next") is a single-threaded statement: with T threads issuing calls
# at the same key in arbitrary order, a caller's slot can be recycled while
# it still holds the reference, and the caller then multiplies a stale or
# half-written spectrum -- a silent 100 %-wrong field, not a crash.
#
# So: latch the first thread that reaches the plan cache; the instant a
# SECOND thread issues an FFT, every subsequent pyFFTW return privatises
# its buffer (``buf.copy()``) for the rest of the process.  Single-threaded
# callers -- the overwhelmingly common case, and the one the double buffer
# was built for -- keep the zero-copy path unchanged and bit-identical.
# The latch is set inside ``_get_or_make_plan``, i.e. BEFORE the second
# thread executes its plan, and the slot index has already been advanced,
# so the first thread's outstanding view is on the alternate slot and
# survives.  It is deliberately one-way: nothing resets it, because a
# process that has been multi-threaded once may be again.
# (Measured evidence: docs/history/fft_infra.md.)
_PYFFTW_FIRST_FFT_THREAD = None
_PYFFTW_SHARED_BUFFERS_UNSAFE = False


def _note_fft_thread():
    """Latch ``_PYFFTW_SHARED_BUFFERS_UNSAFE`` once a second thread issues
    an FFT.  Returns the flag.  Called from :func:`_get_or_make_plan`."""
    global _PYFFTW_FIRST_FFT_THREAD, _PYFFTW_SHARED_BUFFERS_UNSAFE
    if _PYFFTW_SHARED_BUFFERS_UNSAFE:
        return True
    ident = threading.get_ident()
    if _PYFFTW_FIRST_FFT_THREAD is None:
        _PYFFTW_FIRST_FFT_THREAD = ident
    elif ident != _PYFFTW_FIRST_FFT_THREAD:
        _PYFFTW_SHARED_BUFFERS_UNSAFE = True
        return True
    return False

# pyFFTW planner flag.  FFTW_ESTIMATE (default) takes ~1 ms to plan
# and gives "good enough" performance.  FFTW_MEASURE takes
# ~0.1-1 s to plan but produces ~20% faster execution; worth opting
# into for production runs that re-use the same shapes thousands of
# times.  FFTW_PATIENT (~10-60 s plan) gives a few more % beyond
# MEASURE.  Switch at runtime via ``set_pyfftw_planner()``.
_PYFFTW_PLAN_FLAGS = ('FFTW_ESTIMATE',)

# Auto-promote: when an ESTIMATE-flagged plan key gets called this
# many times, the plan is evicted and rebuilt with FFTW_MEASURE so the
# steady-state hot path benefits from the better planner.  Below the
# threshold the one-shot MEASURE planning cost (~0.2-11 s, 256^2..4096^2
# measured) isn't recouped, so we stay with ESTIMATE.
#
# The DEFAULT is False -- auto-promote is OPT-IN -- because it is not
# reproducible.  IN-PROCESS the plan swaps MID-SESSION at whichever call crosses
# the per-key counter, so one FIXED input returns different bits before and
# after (~2.8e-15 measured), and the counter is global per (direction, shape,
# dtype, threads), so an UNRELATED earlier caller at the same shape moves the
# boundary.  ACROSS PROCESSES FFTW_MEASURE picks its algorithm by TIMING
# candidate plans, so the winner varies with machine noise (4 fresh processes,
# 4 distinct post-promotion bit patterns; ESTIMATE gave one).  Only ESTIMATE is
# a deterministic planner.
#
# Neither result is "more correct" (both are valid FFTs, differing at the
# ULP), so the tie-break is reproducibility: a physics library must return
# the same bits for the same inputs on the same box.  The throughput is
# still one call away, and BOTH opt-in routes are in-process deterministic
# because they plan at FIRST use and never swap mid-run:
#
#   set_pyfftw_planner('FFTW_MEASURE')  -- plan every key with MEASURE from
#       call 1 (recommended; also skips the wasted ESTIMATE warm-up phase).
#   set_fft_auto_promote(True)          -- the threshold behaviour, boundary and
#       all.
#
# Measured ESTIMATE -> MEASURE steady-state execution speedup on this box
# (complex128, 8 threads): 1.39x @256^2, 2.22x @512^2, 2.04x @1024^2,
# 3.67x @2048^2, 4.55x @4096^2 -- so the opt-in is well worth it for
# long-running production sweeps.
#
# ``_PYFFTW_AUTO_PROMOTE_SHIPPED`` is the immutable source-declared default
# (mirroring ``DEFAULT_WAVE_PROPAGATOR_SHIPPED``).  ``_PYFFTW_AUTO_PROMOTE``
# is the live, setter-mutable value.  Keeping the two separate lets
# ``memory.py``'s ``_LOW_MEMORY_SHIPPED_DEFAULTS`` and the audit-W9 pin
# assert the shipped contract without depending on whatever the current
# process last set -- deliberately NOT in ``__all__``, same as the live
# global and the other FFT backend-config knobs.
_PYFFTW_AUTO_PROMOTE_SHIPPED = False
_PYFFTW_AUTO_PROMOTE = _PYFFTW_AUTO_PROMOTE_SHIPPED
_PYFFTW_AUTO_PROMOTE_THRESHOLD = 5


def set_pyfftw_planner(planner: str = 'FFTW_ESTIMATE') -> None:
    """Configure the pyFFTW planning effort.

    Parameters
    ----------
    planner : ``'FFTW_ESTIMATE'`` (default) / ``'FFTW_MEASURE'`` /
              ``'FFTW_PATIENT'`` / ``'FFTW_EXHAUSTIVE'``
        Higher-effort planners take longer to build plans but produce
        ~20-30% faster FFT execution.  Note that planning measures
        actually overwrite the supplied buffer, so plan rebuilds may
        clobber whatever was in the buffer.

    Notes
    -----
    Switching the planner clears the existing plan cache so that
    subsequent calls re-plan with the new flag.  For optimisation
    runs that hit a small number of shapes, calling this once at
    script start with ``'FFTW_MEASURE'`` is the recommended
    production setup -- planning at first use keeps the whole process
    on ONE algorithm per key, so results stay internally consistent
    (unlike :func:`set_fft_auto_promote`, which swaps mid-session).

    .. warning::
        Switching **back** to ``'FFTW_ESTIMATE'`` does not restore the
        bits you had before.  Clearing the plan cache does
        not clear libfftw3's process-global *wisdom*: once MEASURE has
        planned a given problem size, later ESTIMATE plans at that size
        reuse the wisdom-recorded algorithm.  Measured on a 256^2
        complex128 transform -- the post-switch ESTIMATE result matched
        the MEASURE result, not the clean-process ESTIMATE result.  A
        higher-effort planner is therefore a one-way door within a
        process; start a fresh process (or
        ``pyfftw.forget_wisdom()``) to get the deterministic ESTIMATE
        baseline back.
    """
    global _PYFFTW_PLAN_FLAGS, _PYFFTW_AUTO_PROMOTE_LOGGED
    valid = {'FFTW_ESTIMATE', 'FFTW_MEASURE',
             'FFTW_PATIENT', 'FFTW_EXHAUSTIVE'}
    if planner not in valid:
        raise ValueError(
            f"set_pyfftw_planner: planner must be one of {sorted(valid)}, "
            f"got {planner!r}.")
    _PYFFTW_PLAN_FLAGS = (planner,)
    # Clear the plan cache so subsequent calls re-plan with the new flag.
    with _PYFFTW_PLAN_LOCK:
        _PYFFTW_PLAN_CACHE.clear()
    # Reset the auto-promote log gate: a user-driven planner change
    # is the start of a fresh planning regime, so any subsequent
    # promotion (which will only fire if the user re-selected
    # ESTIMATE) should be announced again.
    _PYFFTW_AUTO_PROMOTE_LOGGED = False


def reset_fft_backend() -> None:
    """Clear the pyFFTW plan cache and the bad-shape blacklist.

    Useful after a transient memory crunch has passed (e.g. one big
    allocation has since been freed) so subsequent large FFTs can
    retry the fast pyFFTW path instead of staying pinned to the
    scipy fallback.  Also drops every cached plan, freeing all
    aligned workspaces.
    """
    global _PYFFTW_AUTO_PROMOTE_LOGGED
    # Clear the bad-shapes set IN PLACE under the plan lock rather than
    # rebinding the global, so a concurrent _handle_pyfftw_failure cannot add to
    # an orphaned set that is then GC'd -- silently dropping the entry.
    with _PYFFTW_PLAN_LOCK:
        _PYFFTW_BAD_SHAPES.clear()
        _PYFFTW_PLAN_CACHE.clear()
    # Reset the auto-promote one-shot log gate so that the next
    # ESTIMATE->MEASURE promotion (if any) is announced again --
    # useful when a long-running notebook session calls
    # reset_fft_backend() between experiments.
    _PYFFTW_AUTO_PROMOTE_LOGGED = False
    # Also flush the H / kxky / bandlimit caches -- they are sized
    # for "what was just being computed" so dropping them on backend
    # reset matches the user's mental model.
    clear_asm_caches()
    # Deliberately NOT toggling ``pyfftw.interfaces.cache``: the real plan
    # buffers live in ``_PYFFTW_PLAN_CACHE`` (cleared above under the lock), and
    # lumenairy never uses the ``pyfftw.interfaces.*`` wrapper API, so that cache
    # is always empty for us.  (S5-8; docs/history/fft_infra.md.)


def set_fft_plan_cache_size(n: int) -> None:
    """Set the maximum number of pyFFTW plans kept resident.  Default
    is 8.  Pass ``1`` to mimic the legacy single-slot behaviour."""
    global _PYFFTW_PLAN_CACHE_SIZE
    _PYFFTW_PLAN_CACHE_SIZE = max(1, int(n))
    with _PYFFTW_PLAN_LOCK:
        while len(_PYFFTW_PLAN_CACHE) > _PYFFTW_PLAN_CACHE_SIZE:
            _PYFFTW_PLAN_CACHE.popitem(last=False)


def get_fft_plan_cache_size() -> int:
    """Return the current maximum number of resident pyFFTW plans.

    Each resident plan key holds up to a two-buffer ping-pong of aligned
    full-grid workspaces, so this bounds the persistent FFT memory:
    ``min(#distinct keys, size) * n_bufs * N*N*itemsize`` bytes, with
    ``n_bufs`` 2 or 1 per :func:`_plan_entry_n_bufs` (1 above
    :func:`get_fft_plan_max_bytes_per_buffer`, or whenever
    :func:`set_fft_double_buffer` is off).  The estimator
    (:func:`lumenairy.estimate_sim_memory`) reads both to size the ASM-step
    plan-buffer term."""
    return int(_PYFFTW_PLAN_CACHE_SIZE)


_register_knob(
    'fft_plan_cache_size',
    getter=get_fft_plan_cache_size, setter=set_fft_plan_cache_size,
    doc="Maximum number of resident pyFFTW plans (8 shipped).  Lowering it "
        "evicts oldest-first immediately.")


# Opt-out for the two-buffer ping-pong.  With the ping-pong, ``_fft2``/``_ifft2``
# return one of two live workspace buffers with no copy (speed), at the cost of a
# SECOND resident full-grid aligned buffer per plan key (16 GiB/key at N=32768
# complex128).  ``set_fft_double_buffer(False)`` keeps a single buffer per key;
# the dispatchers then return ``buf.copy()`` so results stay private --
# byte-identical values, one extra array copy per FFT (priced in the byte-cap
# note below, which measured it: it is NOT the "~1-3 %" this comment used to
# claim).
#
# SCOPE OF "byte-identical" (audit 2026-09-11 WAVE5-E / VERIFY-WP-B14 D4).  The
# accurate statement is: **the transform's values are byte-identical either way;
# the object handed back is a live workspace view in one mode and a private copy
# in the other, which NumPy's temporary elision can distinguish.**  ``temp_elide``
# claims an operand only when it is an unreferenced, NumPy-OWNED temporary, so
# the ping-pong's non-owning view is never elided while ``buf.copy()`` is --
# and on some NumPy builds (measured: Linux numpy 2.4.6) a right-elided
# complex128 multiply does not give the same last bits as the named form.
#
# This library is NOT exposed: no in-library site that multiplies a dispatcher
# result hands the elision anything it can claim.  An AST walk over all 236
# modules (2026-09-19, VERIFY-WAVE5-E D6) finds TEN such sites, in both
# spellings -- the dispatcher called inline, and its result held under a name,
# which a grep for ``_fft2(`` misses:
#
#     asm.py:919      _fft2(E_in) * H                              NAME
#     asm.py:922      _fft2(ifftshift(E_in)) * H                   NAME
#     asm.py:1147     _fft2_nd(...) * H[None, :, :]                basic-slice VIEW
#     asm.py:1391     _fft2(ifftshift(E_demod)) * H                NAME
#     carrier.py:1401 _fft2(E) * H                                 NAME
#     carrier.py:7126 _fft2(_e) * ramp                             NAME
#     carrier.py      W * exp(..)[:, None], W = _ifft2(O)          basic-slice VIEW
#                     (the landing frame's parity sub-lattice sum, an
#                     eleventh site added by s1-landing-frame)
#     fresnel.py:216  _fft2(...) * H                               NAME
#     fresnel.py      _fft2(...) * H                               NAME
#                     (the same product on the branch whose distance
#                     is a symmetric 2x2 form, a twelfth site)
#     rs.py:936/939/942   E_fft * H, where E_fft = _fft2(...)      NAME
#
# (This list used to name six of the ten and say "every"; the four it omitted
# are ``asm.py:1147`` and the three ``rs.py`` sites.  ``H[None, :, :]`` is a
# fresh object but a VIEW -- ``owndata`` False -- so ``temp_elide`` cannot
# claim it either; an ADVANCED index at the same place would be elidable,
# which is why the property is classified by elidability and not by syntax.
# The three ``rs.py`` sites are the more fragile shape, because the
# dispatcher's non-owning result is held under a name and the next edit to
# that line has no ``_fft2(`` in front of it.)
#
# THE LIST IS NOT MAINTAINED BY HAND.  The property and the census are pinned
# structurally, on every build, by ``tests/unit/test_verify_wave5_e.py::
# test_no_in_library_fft_product_spells_an_elidable_operand`` -- which walks
# the source rather than restating this table, so a new site is a test failure
# with the site named, not a stale comment.  Nothing is elided with the
# ping-pong on and only the LEFT operand is with it off -- and left-elided
# equals named on every build measured.  Measured over
# four entry points x three shapes x both builds: byte-identical across the
# switch, 12 of 12 cells (``validation/probe_fft_elision/e1_decision_*.json``).
# A CALLER that writes ``_fft2(E) * np.exp(1j*P)`` -- right operand a fresh
# temporary -- is exposed, at rel 3.4e-16..4.0e-16 on the Linux build and 0.0 on
# the Windows one; such a caller names the operand or sets
# ``set_fft_double_buffer(False)``.
#
# Privatising every return instead was MEASURED and rejected: it costs +18.6 %
# to +22.1 % of ``angular_spectrum_propagate`` at 512^2..2048^2 on Windows and
# +13.0 % at 2048^2 on Linux (the raw copy is 0.30-0.42 of one forward
# transform on both builds -- ``e1_copy_cost_*.json``), to remove a difference
# no library output exhibits.
_PYFFTW_DOUBLE_BUFFER = True

# PER-KEY BYTE CAP on the ping-pong.  ``_PYFFTW_DOUBLE_BUFFER`` above is an
# all-or-nothing process switch; this is the per-key bound.  MEASURED resident
# after ONE design-willow order, before the cap existed:
#
#     fwd+inv @ 16384^2   17.18 GB
#     fwd+inv @  9216^2    5.44 GB
#     fwd     @  8192^2    2.15 GB
#     ------------------  -------
#                         24.77 GB, of which the SECOND buffer of each key
#                         is 12.4 GB
#
# on a run whose thread-free peak was 98.85 GB of a 137.4 GB box.  This cap
# bounds the RESIDENT bytes of ONE key: above it the entry is built with a
# single buffer and the dispatchers hand back ``buf.copy()`` instead of the
# live workspace -- exactly what ``set_fft_double_buffer(False)`` does
# globally, which the library's own ``set_low_memory()`` classes in its SAFE
# set ("all byte-identical to a default run -- memory/speed trade only").  The
# VALUES are unchanged; the cost is one array copy per FFT, and only at the
# shapes where the second buffer is worth gigabytes.
#
# The cap is PER WORKSPACE, which is ``_H_CACHE_MAX_BYTES_PER_ENTRY``'s
# semantic (that cap bounds one ARRAY, and one workspace is the array here).
#
# 2 GB is where the MEASURED trade turns, and the trade is NOT the "~1-3 % of a
# large transform" the ping-pong note above used to claim; measured on this box
# (complex128, warm plan, best of 5):
#
#     N = 4096  (0.268 GB/buffer)   fft2 184 ms -> 160 ms    (no copy: still
#                                                             double-buffered)
#     N = 8192  (1.074 GB/buffer)   fft2 597 ms -> 985 ms    +388 ms, 1.65x
#
# i.e. the copy costs ~65 % of the transform at N = 8192, not 1-3 % -- it is a
# ~2.8 GB/s first-touch page-fault cost, so it scales with the buffer and is
# the SAME order as the FFT itself at every large shape.  A cap that bound at
# 8192 would therefore tax the most common large shape in this library 1.65x
# to buy 1.07 GB.  A cap of 2 GB binds at **N >= 11181** (11180^2 x 16 =
# 1.99988e9, 11181^2 x 16 = 2.00024e9), i.e. in practice the 16384^2 family,
# where the design-willow order does ~3 transforms and pays ~1.6 s of a ~900 s
# order (0.2 %) -- 3 x the MEASURED +524.2 ms at 16384 -- to give back 8.59 GB
# of a 98.85 GB peak (8.7 %).  Decimal 2e9 rather than 2 GiB deliberately:
# 8192^2 complex128 is EXACTLY 1 GiB, so a power-of-two threshold would decide
# a common shape on the direction of a ``<=``.  (2 GiB would bind at N >= 11586
# instead; the constant is decimal, so 11181 is the one that is true.)
#
# On the production order, with the separable readout (row 6) removing the
# 9216^2 plans from existence entirely, the resident plan buffers go
# 24.77 GB -> 10.74 GB:
#
#     fwd+inv @ 16384   17.18 GB -> 8.59 GB   (capped, single workspace)
#     fwd+inv @  9216    5.44 GB -> 0.00 GB   (never planned -- separable)
#     fwd     @  8192    2.15 GB -> 2.15 GB   (under the cap, ping-pong kept)
#
# The 2 GB is the cap on a machine with 32 GB of RAM or more.  Below that the
# default is 1/16 of total RAM (``memory._ram_scaled_cap``): on a 16 GB
# machine 1.0e9, which puts 8192^2 complex128 (1.07e9 per workspace) on a
# single workspace and halves its resident plan bytes, 4.3 GB -> 2.15 GB for
# a forward + inverse pair.  The 1.65x per-transform copy cost above is what
# that machine pays at N = 8192 instead of keeping a quarter of its RAM in
# plan workspaces.
_PYFFTW_PLAN_MAX_BYTES_PER_BUFFER = _ram_scaled_cap(2_000_000_000, 1.0 / 16)


def _plan_entry_n_bufs(shape_t, dt) -> int:
    """How many workspaces one plan key at ``(shape_t, dt)`` may hold.

    ``2`` (the ping-pong) only when the double buffer is enabled AND one
    workspace fits ``_PYFFTW_PLAN_MAX_BYTES_PER_BUFFER``; ``1`` otherwise.
    Single source of truth for the build site and for the dispatchers'
    copy-or-not decision, so the two can never disagree -- a single-buffer
    entry whose caller believed it was double-buffered would hand out a
    workspace the next call at that key overwrites, which is a wrong ANSWER,
    not a memory regression.
    """
    if not _PYFFTW_DOUBLE_BUFFER:
        return 1
    nbytes = int(np.dtype(dt).itemsize)
    for s in shape_t:
        nbytes *= int(s)
    return 2 if float(nbytes) <= float(_PYFFTW_PLAN_MAX_BYTES_PER_BUFFER) else 1


def set_fft_plan_max_bytes_per_buffer(nbytes) -> None:
    """Set the byte cap on ONE resident pyFFTW workspace (default 2 GB, or
    1/16 of total RAM when that is smaller).

    A plan key whose workspace exceeds this is built with a SINGLE workspace
    instead of the two-buffer ping-pong, halving its resident cost in exchange
    for one array copy per FFT at that shape -- byte-identical values either
    way, with the elision scope :func:`set_fft_double_buffer` documents (the
    same trade it makes globally, and in the same "safe set"
    :func:`lumenairy.set_low_memory` documents).  Pass
    ``float('inf')`` to ping-pong at every shape, whatever its size.
    Clears the plan cache so every resident entry matches the new bound."""
    global _PYFFTW_PLAN_MAX_BYTES_PER_BUFFER
    _PYFFTW_PLAN_MAX_BYTES_PER_BUFFER = (
        float('inf') if nbytes == float('inf') else max(0, int(nbytes)))
    with _PYFFTW_PLAN_LOCK:
        _PYFFTW_PLAN_CACHE.clear()


def get_fft_plan_max_bytes_per_buffer():
    """Return the byte cap on one resident pyFFTW workspace."""
    return _PYFFTW_PLAN_MAX_BYTES_PER_BUFFER


_register_knob(
    'fft_plan_max_bytes_per_buffer',
    getter=get_fft_plan_max_bytes_per_buffer,
    setter=set_fft_plan_max_bytes_per_buffer,
    doc="Byte cap on ONE resident pyFFTW workspace (2 GB shipped, 1/16 of "
        "total RAM below 32 GB of RAM); a plan "
        "key above it drops to a single buffer.  Changing it clears the "
        "plan cache.")


def set_fft_double_buffer(enabled: bool) -> None:
    """Enable/disable the pyFFTW two-buffer ping-pong (default enabled).

    Disabling halves the resident aligned-workspace memory (one full-grid
    buffer per plan key instead of two) in exchange for one array copy per
    FFT.  Clears the plan cache so every resident entry matches the new
    mode.

    Scope of the byte-identity claim (WAVE5-E): the transform's values are
    byte-identical either way; the object handed back is a live workspace
    view in one mode and a private copy in the other, which NumPy's
    temporary elision can distinguish.  Every in-library consumer names the
    other operand of the multiply, so no lumenairy entry point moves across
    this switch on any build measured; a caller that multiplies the result
    by a fresh unnamed temporary may see the last bits move on some NumPy
    builds.  See the ``_PYFFTW_DOUBLE_BUFFER`` note in this module for the
    mechanism, the measurements and why the dispatchers do not privatise."""
    global _PYFFTW_DOUBLE_BUFFER
    _PYFFTW_DOUBLE_BUFFER = bool(enabled)
    with _PYFFTW_PLAN_LOCK:
        _PYFFTW_PLAN_CACHE.clear()


def get_fft_double_buffer() -> bool:
    """Return whether the pyFFTW two-buffer ping-pong is enabled."""
    return bool(_PYFFTW_DOUBLE_BUFFER)


_register_knob(
    'fft_double_buffer',
    getter=get_fft_double_buffer, setter=set_fft_double_buffer,
    doc="pyFFTW two-buffer ping-pong on/off (True shipped).  Off halves the "
        "resident workspace for one array copy per FFT.  The transform's "
        "values are byte-identical either way; the object handed back is a "
        "live workspace view in one mode and a private copy in the other, "
        "which NumPy's temporary elision can distinguish.  Changing it "
        "clears the plan cache.")


def warmup_fft_plans(shapes: Any, dtype: Optional[Any] = None, threads: Optional[int] = None) -> int:
    """Pre-build pyFFTW plans for the given shapes so the first
    propagation at each shape pays the planning cost only once at
    warmup, not inside a hot loop.

    The first ``angular_spectrum_propagate`` / ``apply_real_lens`` /
    similar call at a new shape spends ~100-1000 ms inside FFTW's
    plan optimiser.  Subsequent calls at the same shape reuse the
    cached plan in ~10-100 ms.  For optimisation runs and parameter
    sweeps that hit the same handful of shapes thousands of times
    this is a no-op (the cache warms itself on the first iter); for
    interactive sessions where the user wants the first call to be
    fast, call this once at script start.

    Parameters
    ----------
    shapes : iterable of tuple
        2-D shapes ``(Ny, Nx)`` (or higher-D batched shapes) to
        plan for.  Both forward and inverse plans are pre-built.
    dtype : numpy dtype, optional
        Complex dtype for the planned buffers.  Defaults to
        ``np.complex128``.  Pass ``np.complex64`` for the
        single-precision path used by the JAX/CuPy paths.
    threads : int, optional
        Threads per plan.  Defaults to the live :data:`FFTW_THREADS` global
        that :func:`_fft2` / :func:`_ifft2` dispatch on -- the plan-cache key
        includes the thread count, so any other default would build plans
        under a key the runtime never queries (audit F-32).

    Returns
    -------
    n_plans : int
        Number of plans built (2 per requested shape; both
        directions).  ``0`` if pyFFTW is not installed.

    Examples
    --------
    Pre-warm a typical optimisation grid::

        import lumenairy as la
        la.warmup_fft_plans([(1024, 1024)])
        # Subsequent ASM calls at N=1024 hit the cached plan immediately.
    """
    if not PYFFTW_AVAILABLE or not _ensure_pyfftw_loaded():
        return 0
    if dtype is None:
        dtype = np.complex128
    if threads is None:
        # Default to the FFTW_THREADS global that _fft2/_ifft2 actually
        # dispatch on, NOT _available_cpus(): the plan cache key includes the
        # thread count, so after set_fft_threads(k) a warmup built at
        # _available_cpus() threads lands under a key the runtime never
        # queries -- a silent no-op.  (audit F-32.)
        threads = max(1, int(FFTW_THREADS))
    n = 0
    for shape in shapes:
        for direction in ('fwd', 'inv'):
            _get_or_make_plan(direction, tuple(shape), dtype,
                                int(threads))
            n += 1
    return n


# The FFT/precision dispatch globals below are plain module globals, so a
# spawn-based worker re-imports this module at library defaults and silently
# loses any parent ``set_default_*`` / ``set_fft_*`` overrides.
# ``snapshot_fft_state`` / ``restore_fft_state`` carry the parent's
# configuration across the spawn boundary.  (audit P3-16.)
_FFT_STATE_KEYS = (
    'DEFAULT_COMPLEX_DTYPE', 'DEFAULT_REAL_DTYPE', 'DEFAULT_WAVE_PROPAGATOR',
    'DEFAULT_DY', 'FFTW_THREADS', 'SCIPY_FFT_WORKERS', 'USE_PYFFTW',
    '_PYFFTW_PLAN_FLAGS', '_PYFFTW_AUTO_PROMOTE',
    # Setter-backed globals a spawned worker must inherit too -- without these
    # a worker silently reverts to double-buffered plans / default cache budgets,
    # i.e. ~2x the FFT workspace the parent's knobs were set to prevent.
    # restore_fft_state tolerates snapshots that lack these keys (mixed-version
    # worker pools).  (audit P3-54.)
    'USE_SCIPY_FFT',                 # raw toggle (peer of USE_PYFFTW)
    'PYFFTW_FALLBACK_ON_ERROR',      # set_fft_fallback
    '_PYFFTW_DOUBLE_BUFFER',         # set_fft_double_buffer (v5.16.2)
    '_PYFFTW_PLAN_CACHE_SIZE',       # set_fft_plan_cache_size
    # The per-key byte cap on the ping-pong: a worker that missed it would
    # rebuild double-buffered plans at the very shapes the parent capped.
    '_PYFFTW_PLAN_MAX_BYTES_PER_BUFFER',   # set_fft_plan_max_bytes_per_buffer
    '_H_CACHE_SIZE', '_FREQ_GRID_CACHE_SIZE', '_BANDLIMIT_CACHE_SIZE',
    '_H_CACHE_MAX_BYTES_PER_ENTRY', '_H_CACHE_MAX_TOTAL_BYTES',
    # ^ the five set_asm_cache_size bounds
)

# Keys that must be restored THROUGH their setters, not by raw global
# write: the setters carry required side effects (flipping the ping-pong
# mode clears plans built in the other mode; tightening a cache bound
# trims already-resident entries).  In a fresh spawn worker the caches
# are empty so the side effects are no-ops, but restore_fft_state is
# also callable in a warm process.  (audit P3-54.)
_FFT_STATE_SETTER_KEYS = frozenset((
    '_PYFFTW_DOUBLE_BUFFER', '_PYFFTW_PLAN_CACHE_SIZE',
    '_PYFFTW_PLAN_MAX_BYTES_PER_BUFFER',
    '_H_CACHE_SIZE', '_FREQ_GRID_CACHE_SIZE', '_BANDLIMIT_CACHE_SIZE',
    '_H_CACHE_MAX_BYTES_PER_ENTRY', '_H_CACHE_MAX_TOTAL_BYTES',
))


def snapshot_fft_state() -> dict:
    """Capture the FFT / precision dispatch globals this process has set
    (via the ``set_default_*`` / ``set_fft_*`` / ``set_pyfftw_*`` setters).

    Returns a plain, pickleable ``dict`` suitable for handing to a spawned
    Returns a plain, pickleable ``dict`` suitable for handing to a spawned
    worker.  See :func:`restore_fft_state`.
    """
    g = globals()
    return {k: g[k] for k in _FFT_STATE_KEYS}


def restore_fft_state(state: dict) -> None:
    """Restore the globals captured by :func:`snapshot_fft_state` in THIS
    process.  Use as the per-worker initializer for a spawn-based pool::

        from lumenairy.propagators.fft_infra import (
            snapshot_fft_state, restore_fft_state)
        state = snapshot_fft_state()
        with ProcessPoolExecutor(
                initializer=restore_fft_state, initargs=(state,)) as ex:
            ...

    so each worker runs at the parent's precision / thread / planner
    settings instead of the library defaults.  Unknown / missing keys are
    ignored (forward-compatible).
    """
    if not state:
        return
    g = globals()
    for k in _FFT_STATE_KEYS:
        # Missing keys (a snapshot from an older library version in a
        # mixed-version worker pool) leave this process's value alone;
        # unknown extra keys in ``state`` are ignored.
        if k in state and k not in _FFT_STATE_SETTER_KEYS:
            g[k] = state[k]
    # The remaining keys go through their setters
    # so the side effects fire (plan-cache clear on a ping-pong flip;
    # LRU trim on tightened bounds).  No-ops in a fresh spawn worker.
    if '_PYFFTW_DOUBLE_BUFFER' in state:
        # Only flip through the setter when the mode actually changes:
        # set_fft_double_buffer clears the plan cache, and a warm process
        # restoring an identical snapshot should keep its plans.
        if bool(state['_PYFFTW_DOUBLE_BUFFER']) != bool(g['_PYFFTW_DOUBLE_BUFFER']):
            set_fft_double_buffer(bool(state['_PYFFTW_DOUBLE_BUFFER']))
    if '_PYFFTW_PLAN_CACHE_SIZE' in state:
        set_fft_plan_cache_size(state['_PYFFTW_PLAN_CACHE_SIZE'])
    if '_PYFFTW_PLAN_MAX_BYTES_PER_BUFFER' in state:
        # Same "only when it actually changes" rule as the ping-pong flip:
        # the setter clears the plan cache.
        if (state['_PYFFTW_PLAN_MAX_BYTES_PER_BUFFER']
                != g['_PYFFTW_PLAN_MAX_BYTES_PER_BUFFER']):
            set_fft_plan_max_bytes_per_buffer(
                state['_PYFFTW_PLAN_MAX_BYTES_PER_BUFFER'])
    if any(k in state for k in ('_H_CACHE_SIZE', '_FREQ_GRID_CACHE_SIZE',
                                '_BANDLIMIT_CACHE_SIZE',
                                '_H_CACHE_MAX_BYTES_PER_ENTRY',
                                '_H_CACHE_MAX_TOTAL_BYTES')):
        # set_asm_cache_size treats None as "leave unchanged", which is
        # exactly the right behaviour for keys absent from an old snapshot.
        set_asm_cache_size(
            h_cache=state.get('_H_CACHE_SIZE'),
            freq_cache=state.get('_FREQ_GRID_CACHE_SIZE'),
            bandlimit_cache=state.get('_BANDLIMIT_CACHE_SIZE'),
            h_max_bytes_per_entry=state.get('_H_CACHE_MAX_BYTES_PER_ENTRY'),
            h_max_total_bytes=state.get('_H_CACHE_MAX_TOTAL_BYTES'),
        )


# Whether we have emitted the first-promote info log this process.
_PYFFTW_AUTO_PROMOTE_LOGGED = False


def _build_plan_entry(direction, shape_t, dt, threads, flag):
    """Build a fresh plan entry (double-buffered by default).

    Allocates two aligned workspaces and one in-place pyFFTW plan per
    buffer (each plan is bound to its own buffer so the two can be
    used in alternation without any ``update_arrays`` overhead).
    Returns the cache-entry dict; the caller is responsible for
    storing it under the appropriate key.

    A SINGLE buffer + plan is built instead -- halving the resident
    aligned-workspace memory -- in two cases: when
    :func:`set_fft_double_buffer` has disabled the ping-pong globally, and,
    per key, when the ping-pong would exceed
    :data:`_PYFFTW_PLAN_MAX_BYTES_PER_BUFFER` (see :func:`_plan_entry_n_bufs`).
    ``_fft2`` / ``_ifft2`` then return ``buf.copy()`` instead of the live
    buffer, so results stay private: byte-identical values, one extra copy per
    FFT.  The dispatchers read the entry's buffer COUNT, not the global switch,
    so a byte-capped key and a globally-disabled one behave identically.

    Note: on ``flag = 'FFTW_MEASURE'`` (or stronger), the pyFFTW
    constructor runs the planner against the supplied buffer, which
    overwrites its contents.  That's fine here because the buffers
    are freshly allocated by this function and aren't visible to any
    caller until we return.
    """
    if len(shape_t) <= 2:
        axes = (0, 1)
    else:
        axes = (len(shape_t) - 2, len(shape_t) - 1)
    direction_flag = 'FFTW_FORWARD' if direction == 'fwd' else 'FFTW_BACKWARD'

    n_bufs = _plan_entry_n_bufs(shape_t, dt)
    bufs = [pyfftw.empty_aligned(shape_t, dtype=dt) for _ in range(n_bufs)]
    plans = [
        pyfftw.FFTW(
            b, b,
            axes=axes,
            direction=direction_flag,
            flags=(flag,),
            threads=max(1, int(threads)),
        )
        for b in bufs
    ]
    return {
        'plans': plans,
        'bufs': bufs,
        # ONE LOCK PER SLOT, not one per entry (audit K4).  Each pyFFTW plan is
        # bound to its own buffer and the slot index is advanced under
        # ``_PYFFTW_PLAN_LOCK``, so two threads at the same key always receive
        # DIFFERENT plans and DIFFERENT buffers.  An entry-wide lock serialised
        # them anyway and the double buffer could never deliver any concurrency
        # at all.  The per-slot lock still guards the one real hazard --
        # ``pyfftw.FFTW.__call__`` on the SAME buffer -- which only arises when
        # two callers wrap around to the same slot.
        'locks': [threading.Lock() for _ in bufs],
        'idx': 0,
        'flag': str(flag),
        'calls': 0,
        'promoted': False,
    }


def _promote_entry_to_measure(direction, shape_t, dt, threads):
    """Rebuild the cache entry under FFTW_MEASURE in-place.

    Returns the new entry (a fresh dict produced by
    :func:`_build_plan_entry`).  Caller holds ``_PYFFTW_PLAN_LOCK`` and
    is responsible for updating the cache.  Emits a one-time info log
    so users see "lumenairy: promoting (..., MEASURE) ..." the first
    time any key promotes.

    .. versionchanged:: 5.30
        Dropped the leading ``entry`` parameter, which was never read (audit
        P13).  Module-private, so no public signature changed.
    """
    import logging
    _log = logging.getLogger('lumenairy')
    if not _PYFFTW_AUTO_PROMOTE_LOGGED:
        _log.info(
            "lumenairy: promoting (%s, %s, %s, %d-thread) FFT plan from "
            "ESTIMATE to MEASURE (will pay one-shot planning cost; "
            "disable with lumenairy.set_fft_auto_promote(False))",
            shape_t, direction, dt.str, int(threads))
        # Mark logged so subsequent promotions at other keys don't
        # spam (one info per key family is enough to make the
        # behaviour visible).  Promoted keys are tracked individually
        # via entry['promoted'] = True so we don't promote twice.
        globals()['_PYFFTW_AUTO_PROMOTE_LOGGED'] = True
    new_entry = _build_plan_entry(direction, shape_t, dt, threads,
                                    'FFTW_MEASURE')
    new_entry['promoted'] = True
    return new_entry


def _get_or_make_plan(direction, shape, dtype, threads):
    """Return a cached in-place pyFFTW plan slot for ``direction``
    ('fwd' or 'inv') at the requested ``shape`` / ``dtype`` /
    ``threads``.

    Multi-slot LRU: each (direction, shape, dtype, threads) combination
    has its own resident entry with **two** aligned workspaces (a
    double-buffer ping-pong).  Each call alternates between slots, so
    the buffer returned to the previous caller is not clobbered by
    the current call -- the wrapper can return ``buf`` directly
    instead of paying for a ``.copy()``.

    An entry may hold ONE workspace instead of two -- when
    :func:`set_fft_double_buffer` disabled the ping-pong globally, or when
    this key's two workspaces would exceed
    :data:`_PYFFTW_PLAN_MAX_BYTES_PER_BUFFER`.  The returned ``n_bufs`` is what
    the caller must branch on: with one workspace the very next call at this
    key overwrites it, so the caller MUST return ``buf.copy()``.

    Returns
    -------
    plan : pyfftw.FFTW
        The plan bound to ``buf`` for this call.  In-place transform.
    buf : ndarray
        Aligned workspace for this call.  Caller must
        ``np.copyto(buf, data)`` before executing ``plan()``.  The
        returned ``buf`` IS the result after ``plan()``; callers may
        return it directly to their own callers without ``.copy()``
        **as long as they accept that this buffer will be overwritten
        on the *second* subsequent call at the same key** (the first
        such call writes into the alternate slot and leaves this one
        alone).
    lock : threading.Lock
        Per-key lock; serialises concurrent execution at this key.
        Two threads at the same key still don't get to interleave on
        the same slot.
    n_bufs : int
        Number of workspaces this entry holds (2 = ping-pong, 1 = single
        buffer).  ``1`` means the paragraph above does NOT apply: the next
        call at this key overwrites ``buf``, so the caller must copy.

    Notes
    -----
    Callers that hold the returned buffer reference across more than
    one subsequent FFT call at the same key (e.g. caching the raw
    pyFFTW output for long-term reuse) must explicitly ``buf.copy()``
    or otherwise materialise an independent array before the third
    call.  See :func:`_fft2` / :func:`_ifft2` docstrings for the
    contract.

    Auto-promote: when ``_PYFFTW_AUTO_PROMOTE`` is True (OPT-IN,
    default False), an entry whose plan was built with ``FFTW_ESTIMATE``
    is rebuilt with ``FFTW_MEASURE`` after its 5th call -- which changes
    the output bits mid-session at whichever caller crosses the shared
    per-key counter.  See :func:`set_fft_auto_promote`.
    """
    shape_t = tuple(int(s) for s in shape)
    dt = np.dtype(dtype)
    key = (str(direction), shape_t, dt.str, int(threads))

    # Detect multi-threaded FFT use BEFORE this call executes its plan, so
    # the newcomer's own result is already privatised (see the latch's
    # comment at ``_PYFFTW_SHARED_BUFFERS_UNSAFE``).
    _note_fft_thread()

    with _PYFFTW_PLAN_LOCK:
        if key in _PYFFTW_PLAN_CACHE:
            entry = _PYFFTW_PLAN_CACHE[key]
            _PYFFTW_PLAN_CACHE.move_to_end(key)
            # Sanity check: buffer must still have the requested shape
            # / dtype.  Should never fail, but if it does (rare,
            # defensive) we drop and rebuild.
            buf0 = entry['bufs'][0]
            if buf0.shape == shape_t and buf0.dtype == dt:
                # Bump call count and check for auto-promote.  The
                # explicit user planner override
                # (set_pyfftw_planner(...)) is honored ahead of
                # auto-promote: if the user has globally selected a
                # planner stronger than (or equal to) MEASURE, we
                # don't promote ESTIMATE entries built before that
                # user override -- but since set_pyfftw_planner
                # clears the cache, the next call after the override
                # will rebuild under the new flag and we won't enter
                # this branch with a stale ESTIMATE entry anyway.
                entry['calls'] += 1
                if (_PYFFTW_AUTO_PROMOTE
                        and not entry['promoted']
                        and entry['flag'] == 'FFTW_ESTIMATE'
                        and _PYFFTW_PLAN_FLAGS[0] == 'FFTW_ESTIMATE'
                        and entry['calls'] >= _PYFFTW_AUTO_PROMOTE_THRESHOLD):
                    # Promote: build MEASURE plans, swap into the
                    # cache, and use the new entry for this call.
                    # Promotion is one-shot; subsequent hits at this
                    # key use the MEASURE plan without re-planning.
                    #
                    # KNOWN LIMITATION (perf, not correctness, audit P3-13):
                    # the FFTW_MEASURE planner here can take 100-1000 ms on 4k+
                    # grids and runs while holding _PYFFTW_PLAN_LOCK, so every
                    # concurrent _fft2/_ifft2 blocks for that window.  The fix is
                    # a double-checked lock (stash a "promote requested" marker,
                    # drop the lock, build, reacquire and swap only if the slot
                    # is unchanged); single-thread / single-process callers are
                    # unaffected.
                    _ensure_pyfftw_loaded()
                    new_entry = _promote_entry_to_measure(
                        direction, shape_t, dt, threads)
                    new_entry['calls'] = entry['calls']
                    _PYFFTW_PLAN_CACHE[key] = new_entry
                    entry = new_entry
                # Advance ping-pong slot under the cache lock so two
                # threads contending at the same key can't both grab
                # the same slot.  Length-aware so single-buffer entries
                # (set_fft_double_buffer(False)) always serve slot 0.
                _nb = len(entry['bufs'])
                slot = entry['idx'] % _nb
                entry['idx'] = (slot + 1) % _nb
                return (entry['plans'][slot], entry['bufs'][slot],
                        entry['locks'][slot], _nb)
            # Buffer mutated under us (rare; defensive); fall through
            # and rebuild.
            del _PYFFTW_PLAN_CACHE[key]

    # Fresh allocation + plan.  FFTW_ESTIMATE keeps planning cost
    # negligible; speedup vs scipy.fft comes from buffer reuse and
    # the threaded kernel.  pyfftw.FFTW.__call__ on the same buf is
    # not thread-safe -- the per-plan lock guards that.
    if not _ensure_pyfftw_loaded():
        # A RuntimeError subclass: the dispatchers' fallback catches it and
        # takes scipy/numpy; the import failure has already warned once.
        raise _PyfftwUnavailable(_PYFFTW_IMPORT_ERROR or 'pyFFTW unavailable')
    new_entry = _build_plan_entry(direction, shape_t, dt, threads,
                                    _PYFFTW_PLAN_FLAGS[0])
    new_entry['calls'] = 1
    with _PYFFTW_PLAN_LOCK:
        _PYFFTW_PLAN_CACHE[key] = new_entry
        while len(_PYFFTW_PLAN_CACHE) > _PYFFTW_PLAN_CACHE_SIZE:
            _PYFFTW_PLAN_CACHE.popitem(last=False)
        _nb = len(new_entry['bufs'])
        slot = new_entry['idx'] % _nb
        new_entry['idx'] = (slot + 1) % _nb
    return (new_entry['plans'][slot], new_entry['bufs'][slot],
            new_entry['locks'][slot], _nb)


# ----------------------------------------------------------------------------
# ASM transfer-function and frequency-grid caches
# ----------------------------------------------------------------------------
# ``angular_spectrum_propagate`` builds three scalar/vector grids on
# every call: kx_sq[Nx], ky_sq[Ny], the band-limit masks bl_x[Nx] /
# bl_y[Ny], and finally the (Ny x Nx) transfer function H = exp(1j *
# kz * z) (band-limited).  The caches below short-circuit those
# rebuilds when the geometry repeats:
#
# * ``_FREQ_GRID_CACHE``   -- (kx_sq, ky_sq) keyed by (Ny, Nx, dy, dx,
#                              cdtype) so any two ASM calls on the
#                              same grid share the spatial-frequency
#                              vectors regardless of z / wavelength.
# * ``_BANDLIMIT_CACHE``   -- (bl_x, bl_y) keyed by the additional
#                              (lambda, |z|) pair (the fx_max, fy_max
#                              cutoffs depend on those).
# * ``_H_CACHE``           -- the full transfer function H, keyed by
#                              (Ny, Nx, dy, dx, lambda, z, bandlimit,
#                              cdtype).  Hits avoid the entire
#                              chunked construction loop -- typically
#                              30-50% of ASM call time on 2k+ grids.
#
# All three are bounded LRU dicts so peak memory stays controlled
# even if user code propagates at many distinct (z, lambda) pairs.

_FREQ_GRID_CACHE: 'OrderedDict[tuple, tuple]' = OrderedDict()
_FREQ_GRID_CACHE_SIZE = 16

_BANDLIMIT_CACHE: 'OrderedDict[tuple, tuple]' = OrderedDict()
_BANDLIMIT_CACHE_SIZE = 16

_H_CACHE: 'OrderedDict[tuple, np.ndarray]' = OrderedDict()
_H_CACHE_SIZE = 8

# Per-entry size cap.  At N=32768 each H is 16 GB
# complex128; without this cap, an 8-entry cache can hold up to
# 128 GB of transfer functions and starve apply_real_lens of the
# few GB it needs for its own sag intermediates.  Above this
# threshold the cache transparently skips storage (lookups still
# work for any small entries already cached).
_H_CACHE_MAX_BYTES_PER_ENTRY = 2 * 1024 * 1024 * 1024   # 2 GB
# Total budget across all entries -- the cache evicts the oldest
# entries until total bytes fits this bound, regardless of count.
# Set generous enough that typical N <= 4k workflows fill up the
# count limit before the bytes limit; at larger N the bytes limit
# kicks in first.
# 8 GB on a machine with 64 GB of RAM or more, 1/8 of total RAM below that
# (``memory._ram_scaled_cap``): a fixed 8 GB let this one cache keep half of
# a 16 GB machine after an N = 8192 run.
_H_CACHE_MAX_TOTAL_BYTES = _ram_scaled_cap(8 * 1024 * 1024 * 1024, 1.0 / 8)

_ASM_CACHE_LOCK = threading.Lock()


def _clear_local_asm_caches() -> None:
    """Drop the local propagation.py LRU caches under
    :data:`_ASM_CACHE_LOCK`.

    Called by the central cache-clearer registry (registered as
    ``'asm_local'``).  Drains:

    - ``_FREQ_GRID_CACHE``  : kx_sq / ky_sq frequency-grid pairs.
    - ``_BANDLIMIT_CACHE``  : ASM band-limit filter pairs.
    - ``_H_CACHE``          : ASM transfer function H per shape/wavelength/z.
    - ``_PYFFTW_PLAN_CACHE``: jit-built pyFFTW plans.
    - ``_PYFFTW_BAD_SHAPES``: pyFFTW "skip this shape" memo.

    Public API users should call :func:`clear_asm_caches` instead so
    every sibling cache is drained in the same operation.

    The two pyFFTW structures are cleared under ``_PYFFTW_PLAN_LOCK`` -- the
    lock that serialises every other mutation of them -- NOT under
    ``_ASM_CACHE_LOCK``, which let this clearer empty the plan cache between
    ``_get_or_make_plan``'s membership check and its indexing and raise an
    uncaught ``KeyError`` out of ``_fft2``.  The two locks are acquired
    SEQUENTIALLY, never nested, so no lock order is established with any other
    holder.  (audit P3-55; ``docs/history/fft_infra.md``.)
    """
    with _ASM_CACHE_LOCK:
        _FREQ_GRID_CACHE.clear()
        _BANDLIMIT_CACHE.clear()
        _H_CACHE.clear()
    with _PYFFTW_PLAN_LOCK:
        _PYFFTW_PLAN_CACHE.clear()
        _PYFFTW_BAD_SHAPES.clear()


# The local-ASM clearer is registered with the central registry at import time;
# ``clear_asm_caches`` walks the registry rather than enumerating clear calls.
# The entry is a LATE-BINDING lambda on purpose: it re-resolves
# ``_clear_local_asm_caches`` from the module namespace at call time, so a test
# that ``mock.patch.object``s the clear function still sees its counter move.
# It resolves the attribute on the ``propagation`` module namespace first, so
# the legacy patch path
# ``lumenairy.propagators.propagation._clear_local_asm_caches`` stays intact.
# (docs/history/fft_infra.md.)
import sys as _sys

from .._cache_registry import (
    clear_all_registered_caches as _clear_all_registered_caches,
)
from .._cache_registry import (
    register_cache_clearer as _register_cache_clearer,
)


def _resolve_asm_clearer():
    """Resolve the current ``_clear_local_asm_caches`` callable.

    Looks up the attribute on the ``propagation`` module first (that is the
    legacy monkey-patch point) and falls back to this module's local function
    if propagation has not been imported yet.
    """
    prop_mod = _sys.modules.get(__name__.rsplit('.', 1)[0] + '.propagation')
    if prop_mod is not None and hasattr(prop_mod, '_clear_local_asm_caches'):
        return prop_mod._clear_local_asm_caches
    return _clear_local_asm_caches


_register_cache_clearer(
    'asm_local',
    lambda: _resolve_asm_clearer()(),
)


def clear_asm_caches() -> None:
    """Drop every propagator-adjacent cache the library can grow.

    Each cache-owning module registers its own clear function at import time
    via :func:`lumenairy.register_cache_clearer`, and this function walks the
    registry (see :mod:`lumenairy._cache_registry`).  The narrowed-except
    classes (``ImportError``, ``RuntimeError``, ``AttributeError``) are
    swallowed so a partial install does not strand the rest of the chain.

    Caches drained on a typical install:

    **Local (propagation.py) caches** -- registered as ``'asm_local'``:

    - ``_FREQ_GRID_CACHE``  : kx_sq / ky_sq frequency-grid pairs.
    - ``_BANDLIMIT_CACHE``  : ASM band-limit filter pairs.
    - ``_H_CACHE``          : ASM transfer function H per shape/wavelength/z.
    - ``_PYFFTW_PLAN_CACHE``: jit-built pyFFTW plans.
    - ``_PYFFTW_BAD_SHAPES``: pyFFTW "skip this shape" memo.

    **Sibling-module caches** -- each registered at the owning
    module's import time.  Cross-references to the underlying
    clear-function names are kept for grep-discoverability:

    - LG / HG mode-stack cache (``'lg_mode_stack'`` --
      :func:`lumenairy.propagators.asymptotic.clear_lg_mode_stack_cache`).
    - LG polynomial coefficient cache (``'lg_polynomial_items'`` --
      :func:`lumenairy.propagators.asymptotic.clear_lg_polynomial_cache`).
    - optimize/core wrapper-merit meshgrid cache
      (``'wrapper_merit_meshgrid'`` --
      :func:`lumenairy.optimize.core._clear_wrapper_merit_cache`).
    - Zernike basis cache (``'zernike_basis'`` --
      :func:`lumenairy.analysis.core.clear_zernike_basis_cache`).
    - Through-focus JAX scan cache (``'through_focus_scan_jax'`` --
      :func:`lumenairy.analysis.through_focus.clear_through_focus_scan_jax_cache`).
    - Propagate-through-system JAX cache (``'propagate_system_jax'``
      -- :func:`lumenairy.propagators.system.clear_propagate_system_jax_cache`).
    - Phase-retrieval GS / ER / HIO kernel caches
      (``'phase_retrieval_kernels'`` --
      :func:`lumenairy.analysis.phase_retrieval.clear_phase_retrieval_caches`).
    - Ray-trace JAX kernel cache (``'trace_jax'`` --
      :func:`lumenairy.raytrace.jax_trace.clear_trace_jax_cache`).

    Use :func:`lumenairy.list_registered_cache_clearers` to introspect
    the live registry contents (useful for the meta-pin
    ``test_all_known_caches_are_registered``).
    """
    _clear_all_registered_caches()


def set_asm_cache_size(
    h_cache: Optional[int] = None,
    freq_cache: Optional[int] = None,
    bandlimit_cache: Optional[int] = None,
    h_max_bytes_per_entry: Optional[int] = None,
    h_max_total_bytes: Optional[int] = None,
) -> None:
    """Tune the per-cache LRU bounds.  Pass ``None`` to leave a
    bound unchanged.

    Parameters
    ----------
    h_cache, freq_cache, bandlimit_cache : int, optional
        Maximum number of entries.
    h_max_bytes_per_entry : int, optional
        Per-entry size cap for the H cache.  An H above this
        threshold is not stored.  Default 2 GB; at N=32768 each H
        is 16 GB so the cache transparently skips storage.
    h_max_total_bytes : int, optional
        Total bytes budget across all H entries.  Oldest entries
        are evicted until total bytes fit.  Default 8 GB, or 1/8 of
        total RAM when that is smaller.
    """
    global _H_CACHE_SIZE, _FREQ_GRID_CACHE_SIZE, _BANDLIMIT_CACHE_SIZE
    global _H_CACHE_MAX_BYTES_PER_ENTRY, _H_CACHE_MAX_TOTAL_BYTES
    with _ASM_CACHE_LOCK:
        if h_cache is not None:
            _H_CACHE_SIZE = max(1, int(h_cache))
        if h_max_bytes_per_entry is not None:
            _H_CACHE_MAX_BYTES_PER_ENTRY = int(h_max_bytes_per_entry)
        if h_max_total_bytes is not None:
            _H_CACHE_MAX_TOTAL_BYTES = int(h_max_total_bytes)
        # Apply count + bytes bounds together.  _entry_bytes handles
        # both single-array and tuple-bundle entries (the latter is
        # used by SAS to cache delta_H + H1 + H2 jointly).
        total = sum(_entry_bytes(v) for v in _H_CACHE.values())
        while (len(_H_CACHE) > _H_CACHE_SIZE
               or total > _H_CACHE_MAX_TOTAL_BYTES):
            try:
                _, dropped = _H_CACHE.popitem(last=False)
                total -= _entry_bytes(dropped)
            except KeyError:
                break
        if freq_cache is not None:
            _FREQ_GRID_CACHE_SIZE = max(1, int(freq_cache))
            while len(_FREQ_GRID_CACHE) > _FREQ_GRID_CACHE_SIZE:
                _FREQ_GRID_CACHE.popitem(last=False)
        if bandlimit_cache is not None:
            _BANDLIMIT_CACHE_SIZE = max(1, int(bandlimit_cache))
            while len(_BANDLIMIT_CACHE) > _BANDLIMIT_CACHE_SIZE:
                _BANDLIMIT_CACHE.popitem(last=False)


def _get_or_make_freq_grids(Ny, Nx, dy, dx, xp_is_numpy):
    """Cached (kx_sq, ky_sq) 1-D float64 grids for the current shape /
    pixel pitch.  CuPy callers skip the cache (device arrays don't
    survive a host-side dict).

    Layout contract
    ---------------
    The vectors are in CENTRED layout: element ``j`` is the bin that
    ``fftshift`` puts at centred index ``j``, and every consumer either
    ``ifftshift``-es them (``_get_asm_H_natural``, ``fresnel_tf_propagate``)
    or multiplies them against an ``fftshift``-ed spectrum
    (``through_focus_scan``).  ``fftshift``/``ifftshift`` anchor DC at the
    INTEGER index ``N // 2`` for every N, so the centred bin index must be
    offset by ``N // 2`` -- NOT by the float ``N / 2``.  The two agree
    exactly for even N (bit-identical grids), but for ODD N the float
    anchor puts DC half a bin off the lattice: ``ifftshift`` of
    ``(arange(N) - N/2)*df`` gives ``f[0] = -0.5*df`` instead of ``0``, so
    every transfer function is evaluated at ``f_true - df/2``.  For the
    ASM / Fresnel-TF kernels that half-bin offset is a linear phase in f,
    i.e. a lateral walk of the propagated field by
    ``-lambda*z/(2*N*dx)`` -- measured -3.8916 px (rel err 2.6e-1 vs the
    Gaussian-ABCD oracle) at N=257, dx=1 um, lambda=1 um, z=2 mm.
    ``N // 2`` reproduces ``np.fft.fftshift(np.fft.fftfreq(N, dx))``
    exactly for both parities.
    """
    if not xp_is_numpy:
        kx_sq = (2 * np.pi * (cp.arange(Nx) - Nx // 2)
                 * (1.0 / (Nx * dx))) ** 2
        ky_sq = (2 * np.pi * (cp.arange(Ny) - Ny // 2)
                 * (1.0 / (Ny * dy))) ** 2
        # Note: matches the integer arithmetic of the legacy code,
        # which used `(arange(N) - N//2) * (1/(N*dx))` then squared.
        return kx_sq, ky_sq
    key = (int(Ny), int(Nx), float(dy), float(dx))
    with _ASM_CACHE_LOCK:
        if key in _FREQ_GRID_CACHE:
            _FREQ_GRID_CACHE.move_to_end(key)
            return _FREQ_GRID_CACHE[key]
    dfx = 1.0 / (Nx * dx)
    dfy = 1.0 / (Ny * dy)
    # Integer DC anchor (see the layout contract above).
    fx = (np.arange(Nx) - Nx // 2) * dfx
    fy = (np.arange(Ny) - Ny // 2) * dfy
    kx_sq = (2 * np.pi * fx) ** 2
    ky_sq = (2 * np.pi * fy) ** 2
    with _ASM_CACHE_LOCK:
        _FREQ_GRID_CACHE[key] = (kx_sq, ky_sq)
        while len(_FREQ_GRID_CACHE) > _FREQ_GRID_CACHE_SIZE:
            _FREQ_GRID_CACHE.popitem(last=False)
    return kx_sq, ky_sq


def _get_or_make_bandlimit(Ny, Nx, dy, dx, wavelength, abs_z, xp_is_numpy):
    """Cached 1-D band-limit masks.  Both axes share a single key.

    Same CENTRED layout + integer DC anchor (``N // 2``) contract as
    :func:`_get_or_make_freq_grids` -- the masks are multiplied against
    an H built from those very grids, so the two must label the bins
    identically.  Bit-identical for even N.

    What the cutoff ``L / (2*lambda*|z|)`` actually is  (audit P12)
    --------------------------------------------------------------
    This is the **z -> infinity asymptote** of the Matsushima &
    Shimobaba (2009) band-limited-ASM criterion, NOT the exact criterion
    the paper derives.  Requiring the local frequency of the ASM chirp
    ``exp(i*z*sqrt(k^2 - (2 pi f)^2))`` to stay under the grid's Nyquist
    over the source extent ``L = N*dx`` gives the exact limit

        f_lim = 1 / (lambda * sqrt((2*z / L)^2 + 1)) ,

    whose large-``z`` behaviour is ``f_lim -> L / (2*lambda*z)``.  Every
    band-limit site in this library (this function,
    :func:`lumenairy.propagators.asm._build_asm_H_square`,
    ``_get_asm_H_natural``, the tilted-ASM builder,
    :func:`lumenairy.propagators.rs.rayleigh_sommerfeld_propagate` on the
    padded extent, and
    :func:`lumenairy.propagators.mft.angular_spectrum_propagate_mft`)
    applies the asymptote.

    The substitution is **one-sided safe**: since
    ``sqrt((2z/L)^2 + 1) > 2z/L``, the asymptote is always LARGER than
    the exact limit, so it keeps every frequency the exact criterion
    would keep and can only be too permissive -- it never over-filters a
    legitimate band.  The over-width factor is
    ``sqrt(1 + (L / (2 z))^2)``; measured (any ``L``, since the factor
    depends only on ``z/L``):

    ========  ================  ==================  ==============
    ``z/L``   exact ``f_lim``   asymptote           asym / exact
    ========  ================  ==================  ==============
    0.25      1.412997e+06      3.159558e+06        2.236068
    0.50      1.117072e+06      1.579779e+06        1.414214
    1.00      7.064986e+05      7.898894e+05        1.118034
    2.00      3.831526e+05      3.949447e+05        1.030776
    5.00      1.571939e+05      1.579779e+05        1.004988
    20.0      3.948213e+04      3.949447e+04        1.000312
    ========  ================  ==================  ==============

    (``lambda = 633 nm``; the ``f_lim`` columns are in 1/m.)  So the two
    agree to <0.5% for ``z >= 5 L`` and the asymptote is up to ~2.2x too
    wide in the deep near field ``z ~ L/4`` -- where the un-filtered ASM
    is anyway the accurate choice.  The cutoff is deliberately left as the
    asymptote: it is the pinned, one-sided-safe behaviour.

    References
    ----------
    Matsushima, K. and Shimobaba, T. (2009). "Band-limited angular
    spectrum method for numerical simulation of free-space propagation in
    far and near fields." Opt. Express 17(22): 19662-19673.
    """
    if abs_z == 0:
        return None, None
    if not xp_is_numpy:
        Lx = Nx * dx
        Ly = Ny * dy
        fx_max = Lx / (2 * wavelength * abs_z)
        fy_max = Ly / (2 * wavelength * abs_z)
        fx = (cp.arange(Nx) - Nx // 2) * (1.0 / (Nx * dx))
        fy = (cp.arange(Ny) - Ny // 2) * (1.0 / (Ny * dy))
        return cp.abs(fx) < fx_max, cp.abs(fy) < fy_max
    key = (int(Ny), int(Nx), float(dy), float(dx),
           float(wavelength), float(abs_z))
    with _ASM_CACHE_LOCK:
        if key in _BANDLIMIT_CACHE:
            _BANDLIMIT_CACHE.move_to_end(key)
            return _BANDLIMIT_CACHE[key]
    Lx = Nx * dx
    Ly = Ny * dy
    fx_max = Lx / (2 * wavelength * abs_z)
    fy_max = Ly / (2 * wavelength * abs_z)
    # Integer DC anchor, matching _get_or_make_freq_grids -- and the SAME
    # multiply-by-reciprocal expression, not a division.  These masks label the
    # bins of an H built from ``_get_or_make_freq_grids``, and the two forms
    # differ by up to 1 ULP whenever ``1/(N*d)`` is not exactly representable,
    # which would be a mask/kernel label mismatch.  (audit K8.)
    fx = (np.arange(Nx) - Nx // 2) * (1.0 / (Nx * dx))
    fy = (np.arange(Ny) - Ny // 2) * (1.0 / (Ny * dy))
    bl_x = np.abs(fx) < fx_max
    bl_y = np.abs(fy) < fy_max
    with _ASM_CACHE_LOCK:
        _BANDLIMIT_CACHE[key] = (bl_x, bl_y)
        while len(_BANDLIMIT_CACHE) > _BANDLIMIT_CACHE_SIZE:
            _BANDLIMIT_CACHE.popitem(last=False)
    return bl_x, bl_y


def _h_cache_lookup(key):
    with _ASM_CACHE_LOCK:
        if key in _H_CACHE:
            _H_CACHE.move_to_end(key)
            return _H_CACHE[key]
    return None


def _entry_bytes(v):
    """Bytes accounting that handles both single arrays (the ASM H
    case) and tuples of arrays (the SAS case, where the cache entry
    bundles ``(delta_H, H1, H2_or_None)`` under one key).  Anything
    without ``.nbytes`` and not a tuple/list is treated as zero
    bytes -- safe since the eviction loop only undercounts, which
    can lead to a slightly larger working set but never to incorrect
    behaviour."""
    if isinstance(v, (tuple, list)):
        return sum(int(getattr(a, 'nbytes', 0))
                   for a in v if a is not None)
    return int(getattr(v, 'nbytes', 0))


def _h_cache_store(key, H):
    """Store H in the cache, honoring both count and byte bounds.

    Per-entry cap (`_H_CACHE_MAX_BYTES_PER_ENTRY`): if H is bigger
    than this, skip storage entirely.  At N=32768 a complex128 H is
    16 GB; caching it would starve every other allocator on the
    machine.  Lookups for that key will miss, the kernel rebuilds
    H, and the caller still works correctly -- just without the
    speedup (which the cache could never have meaningfully delivered
    on a memory-tight grid anyway).

    Total cap (`_H_CACHE_MAX_TOTAL_BYTES`): after insertion, evict
    oldest entries until total bytes fits.  Keeps the cache useful
    on intermediate grids (e.g. N=4096 at ~256 MB per H, holds 32+
    entries within the budget) without ballooning at large N.

    ``H`` may be a single ndarray (the ASM / RS / tilted-ASM /
    ASM-MFT case) or a tuple of arrays (the SAS case, which bundles
    ``delta_H``, ``H1``, and ``H2`` -- all sharing one geometry --
    into a single cache entry).  Sizing uses :func:`_entry_bytes`
    so tuple bundles are budgeted by their summed array bytes.
    """
    h_bytes = _entry_bytes(H)
    if h_bytes > _H_CACHE_MAX_BYTES_PER_ENTRY:
        return  # too big to cache; lookups will miss + rebuild
    # ``_h_cache_lookup`` hands the STORED array back by reference (no copy --
    # that is the point of the cache) and the internal consumers hold the live
    # object, so "callers must not mutate it in place" is enforced rather than
    # merely documented.  The public ``get_asm_transfer_function`` already
    # copies, so its return stays writeable.  (audit K8.)
    for _a in (H if isinstance(H, (tuple, list)) else (H,)):
        try:
            if _a is not None and getattr(_a, 'flags', None) is not None:
                _a.flags.writeable = False
        except (AttributeError, ValueError):
            # Non-NumPy entry (CuPy/JAX never reach this cache) or a view
            # that does not own its buffer -- the convention still holds,
            # it just cannot be enforced for that entry.
            pass
    with _ASM_CACHE_LOCK:
        _H_CACHE[key] = H
        # Drop oldest entries until count and total-bytes fit.
        total = sum(_entry_bytes(v) for v in _H_CACHE.values())
        while (len(_H_CACHE) > _H_CACHE_SIZE
               or total > _H_CACHE_MAX_TOTAL_BYTES):
            try:
                _, dropped = _H_CACHE.popitem(last=False)
                total -= _entry_bytes(dropped)
            except KeyError:
                break


def set_fft_fallback(enabled: bool) -> None:
    """Enable / disable the automatic pyFFTW -> scipy.fft fallback on
    allocation or runtime errors."""
    global PYFFTW_FALLBACK_ON_ERROR
    PYFFTW_FALLBACK_ON_ERROR = bool(enabled)


def _get_fft_fallback() -> bool:
    """Return whether the pyFFTW -> scipy.fft fallback is enabled.

    Module-private on purpose: :func:`set_fft_fallback` is the only half of
    this pair that was ever public, and adding a public ``get_fft_fallback``
    would be new public API for the sake of the knob registry.  The knob
    registration below uses this accessor so a snapshot/restore round trip
    covers the flag."""
    return bool(PYFFTW_FALLBACK_ON_ERROR)


_register_knob(
    'fft_fallback',
    getter=_get_fft_fallback, setter=set_fft_fallback,
    doc="Automatic pyFFTW -> scipy.fft fallback on allocation / runtime "
        "errors (True shipped).  Off makes pyFFTW errors propagate.")


def set_fft_threads(n: Optional[int]) -> None:
    """Override the thread count used by the pyFFTW / scipy.fft path.

    Pass a positive int to pin to that many threads (useful inside a
    process pool where you don't want each worker to spin up its own
    thread farm -- ``set_fft_threads(1)`` gives each worker a
    single-threaded FFT and avoids oversubscription).  Pass ``0`` or
    ``None`` to restore the affinity-aware default -- the
    :func:`lumenairy._backends.available_cpus` count capped at the
    S5-8c oversubscription knee (:data:`_FFTW_DEFAULT_THREAD_CAP`).  To
    force all cores regardless of the cap, pass the count explicitly,
    e.g. ``set_fft_threads(os.cpu_count())``.
    """
    global FFTW_THREADS, SCIPY_FFT_WORKERS
    if n is None or n == 0:
        FFTW_THREADS = _default_fftw_threads()
        SCIPY_FFT_WORKERS = -1
    else:
        FFTW_THREADS = max(1, int(n))
        SCIPY_FFT_WORKERS = max(1, int(n))


def get_fft_threads() -> int:
    """Return the current pyFFTW thread count.

    Mirrors :func:`set_fft_threads`.  Returns the effective integer
    actually being passed to pyFFTW (affinity-aware default or the
    user override).  Companion accessor to :func:`lumenairy.lumenairy_context`,
    which needs it to snapshot / restore state.
    """
    return int(FFTW_THREADS)


def _fft_threads_state() -> Optional[int]:
    """The ``fft_threads`` knob's value as a ROUND-TRIPPABLE state.

    ``None`` while BOTH counts are at their shipped defaults (pyFFTW at the
    affinity-aware capped count, scipy.fft at ``workers=-1``), else the pinned
    pyFFTW count.  ``set_fft_threads(_fft_threads_state())`` is then a true
    no-op.  Registering :func:`get_fft_threads` instead broke the registry's
    round-trip contract: it returns the default COUNT (e.g. 8), and
    ``set_fft_threads(8)`` pins scipy.fft to 8 workers -- so every
    ``override(fft_threads=...)`` block, every ``lumenairy_context`` and the
    test suite's snapshot/restore left ``SCIPY_FFT_WORKERS`` at 8 instead of
    the shipped -1 (found by the numerics-fingerprint cache-key test,
    2026-12-05; throughput only, the transforms are bitwise identical)."""
    if FFTW_THREADS == _default_fftw_threads() and SCIPY_FFT_WORKERS == -1:
        return None
    return int(FFTW_THREADS)


_register_knob(
    'fft_threads',
    getter=_fft_threads_state, setter=set_fft_threads,
    doc="pyFFTW / scipy.fft thread count; 0 or None restores the "
        "affinity-aware default capped at the oversubscription knee.")


def get_pyfftw_planner() -> str:
    """Return the current pyFFTW planner flag.

    Mirrors :func:`set_pyfftw_planner`.  Returns one of
    ``'FFTW_ESTIMATE'`` (the import-time default), ``'FFTW_MEASURE'``,
    ``'FFTW_PATIENT'``, ``'FFTW_EXHAUSTIVE'``.  Companion accessor to
    :func:`lumenairy.lumenairy_context`.
    """
    return _PYFFTW_PLAN_FLAGS[0]


_register_knob(
    'pyfftw_planner',
    getter=get_pyfftw_planner, setter=set_pyfftw_planner,
    doc="pyFFTW planning effort: 'FFTW_ESTIMATE' (shipped) / 'FFTW_MEASURE' "
        "/ 'FFTW_PATIENT' / 'FFTW_EXHAUSTIVE'.  Changing it clears the plan "
        "cache; note libfftw3 WISDOM is not restored by putting it back.")


def set_fft_auto_promote(enabled: bool) -> None:
    """Enable or disable automatic ESTIMATE -> MEASURE plan promotion.

    When enabled, the pyFFTW plan cache tracks the call count for
    every ``(direction, shape, dtype, threads)`` key that was built
    under :data:`_PYFFTW_PLAN_FLAGS` = ``'FFTW_ESTIMATE'`` (i.e. the
    library default).  After the 5th call at the same key, the plan is
    rebuilt with ``FFTW_MEASURE`` so that the steady-state hot path
    benefits from FFTW's more aggressive algorithm choice (measured
    1.4x @256^2 to 4.6x @4096^2 faster execution on complex128 optics
    shapes, in exchange for a one-shot ~0.2-11 s planning cost at the
    promotion call).

    Promotion is one-shot per key and survives until the next
    :func:`reset_fft_backend` / :func:`set_pyfftw_planner` /
    :func:`set_fft_plan_cache_size` call that clears the cache.
    Eviction from the LRU restarts the call counter from zero, so a
    rarely-used key won't keep paying the MEASURE cost on rebuild.

    .. versionchanged:: 5.30.1
        **The default is now** ``False`` **(opt-in)**.  Auto-promote is not
        reproducible: the plan swaps MID-SESSION at whichever call crosses a
        per-key counter that unrelated callers also advance, and
        ``FFTW_MEASURE`` picks its algorithm by timing candidates, so the
        output bits vary with machine noise across processes.  Neither
        result is more accurate; the default favours reproducibility.
        (Measurements: ``docs/history/fft_infra.md``.)

    To get the throughput back, prefer ``set_pyfftw_planner(
    'FFTW_MEASURE')`` over ``set_fft_auto_promote(True)``: it plans
    every key with MEASURE at FIRST use, so the process is internally
    byte-consistent from call 1 and skips the wasted ESTIMATE warm-up
    phase entirely.  Both opt-ins trade run-to-run reproducibility for
    speed -- that is inherent to a timing-based planner, not a
    lumenairy limitation.

    Companion to :func:`get_fft_auto_promote`.  No-op when pyFFTW
    is not installed.
    """
    global _PYFFTW_AUTO_PROMOTE
    _PYFFTW_AUTO_PROMOTE = bool(enabled)


def get_fft_auto_promote() -> bool:
    """Return whether auto-promote of ESTIMATE -> MEASURE is on.

    Mirrors :func:`set_fft_auto_promote`.  Defaults to ``False`` at
    import time.

    .. versionchanged:: 5.30.1
        The import-time default flipped ``True`` -> ``False`` (audit W9):
        auto-promote is opt-in because it is not reproducible.  See
        :func:`set_fft_auto_promote`.
    """
    return bool(_PYFFTW_AUTO_PROMOTE)


_register_knob(
    'fft_auto_promote',
    getter=get_fft_auto_promote, setter=set_fft_auto_promote,
    doc="Automatic ESTIMATE -> MEASURE pyFFTW plan promotion (False shipped "
        "since v5.30.1).  On, the plan swaps mid-session and the output bits "
        "change at the threshold call.")


def get_asm_cache_size() -> Dict[str, int]:
    """Return the current ASM-cache bounds as a dict.

    Returns the four knobs that :func:`set_asm_cache_size` accepts:

    - ``h_cache`` : max H-cache entries (default 8)
    - ``h_max_bytes_per_entry`` : per-entry byte cap (default 2 GB)
    - ``h_max_total_bytes`` : total bytes across all H entries (default 8 GB)
    - ``freq_cache`` / ``bandlimit_cache`` : entry counts on the two
      ancillary caches

    Snapshot-friendly: ``set_asm_cache_size(**get_asm_cache_size())``
    is a round-trip, which is what :func:`lumenairy.lumenairy_context` uses.
    """
    return {
        'h_cache': int(_H_CACHE_SIZE),
        'h_max_bytes_per_entry': int(_H_CACHE_MAX_BYTES_PER_ENTRY),
        'h_max_total_bytes': int(_H_CACHE_MAX_TOTAL_BYTES),
        'freq_cache': int(_FREQ_GRID_CACHE_SIZE),
        'bandlimit_cache': int(_BANDLIMIT_CACHE_SIZE),
    }


_register_knob(
    'asm_cache_size',
    getter=get_asm_cache_size,
    setter=lambda d: set_asm_cache_size(**d),
    doc="The five ASM-cache bounds as the dict get_asm_cache_size() returns "
        "(h_cache / h_max_bytes_per_entry / h_max_total_bytes / freq_cache "
        "/ bandlimit_cache).  The one knob whose value is a mapping; its "
        "getter returns a fresh dict per call, so a snapshot is safe.")


# ============================================================================
# FFT helper functions
# ============================================================================

def _scipy_or_numpy_fft2(x):
    """Used by the fallback path (and by small-grid calls)."""
    if USE_SCIPY_FFT and SCIPY_FFT_AVAILABLE:
        _note_fft('scipy')
        return _ensure_scipy_fft_loaded().fft2(x, workers=SCIPY_FFT_WORKERS)
    _note_fft('numpy')
    return np.fft.fft2(x)


def _scipy_or_numpy_ifft2(x):
    if USE_SCIPY_FFT and SCIPY_FFT_AVAILABLE:
        _note_fft('scipy')
        return _ensure_scipy_fft_loaded().ifft2(x, workers=SCIPY_FFT_WORKERS)
    _note_fft('numpy')
    return np.fft.ifft2(x)


def _handle_pyfftw_failure(x, op_name, exc):
    """Record a bad shape and emit a one-time warning.

    Called from ``_fft2`` / ``_ifft2`` when a pyFFTW call raises (most
    commonly ``MemoryError`` from an inability to allocate the
    aligned contiguous plan buffer on large grids with tight RAM).
    """
    if isinstance(exc, _PyfftwUnavailable):
        # The whole backend is gone (import failure, warned once); nothing to
        # blacklist per shape and nothing more to say.
        return
    shape = tuple(x.shape)
    # K7: blacklist the (shape, dtype, direction) that actually failed --
    # a complex128 allocation failure says nothing about complex64 at the
    # same shape, nor about the opposite direction's own plan + buffer.
    direction = 'inv' if op_name.startswith('ifft') else 'fwd'
    key = _pyfftw_bad_key(shape, x.dtype, direction)
    # The read-test-then-add must be atomic under the plan lock, else two
    # threads failing on the same key both observe was_new=True (duplicate
    # warnings) and a concurrent reset can swap the binding underfoot.  This
    # handler runs OUTSIDE the plan-lookup lock (it is called from the
    # _fft2/_ifft2 execution except-blocks), so acquiring the (non-reentrant)
    # lock here does not deadlock.  (audit P3-14.)
    with _PYFFTW_PLAN_LOCK:
        was_new = key not in _PYFFTW_BAD_SHAPES
        _PYFFTW_BAD_SHAPES.add(key)
    if was_new:
        import warnings
        # ``pyfftw.interfaces.cache`` is deliberately NOT toggled here: it
        # belongs to the ``pyfftw.interfaces.*`` wrapper API, which lumenairy
        # never uses, so it is always empty for us.  This key is recorded in
        # ``_PYFFTW_BAD_SHAPES`` above, so subsequent calls at this shape route
        # straight to scipy/numpy; call ``reset_fft_backend()`` to drop the
        # resident aligned plan buffers once the memory pressure has passed.
        # (S5-8.)
        warnings.warn(
            f'pyFFTW {op_name} failed on shape {shape} '
            f'(dtype {np.dtype(x.dtype).str}, direction {direction}): '
            f'{type(exc).__name__}: {exc}.  Falling back to '
            f'scipy.fft for that shape/dtype/direction.  (Likely cause: aligned '
            f'contiguous buffer allocation failed under memory '
            f'pressure.)  Call '
            f'lumenairy.propagation.reset_fft_backend() '
            f'after the large allocation is freed to re-enable '
            f'pyFFTW for future calls at this key.',
            RuntimeWarning, stacklevel=3)


def _fft2(x):
    """
    2-D FFT dispatcher.

    Priority order:
        1. CuPy (if input is a CuPy array)
        2. pyFFTW via the multi-slot cached plan (if USE_PYFFTW, array
           large enough, shape not in the bad-shape blacklist).  Hits
           :func:`_get_or_make_plan` which reuses an existing plan
           when ``(shape, dtype, threads)`` matches exactly, otherwise
           reallocates.
        3. SciPy FFT (if USE_SCIPY_FFT)
        4. NumPy FFT (fallback)

    pyFFTW calls are wrapped in try/except so a failed aligned-buffer
    allocation (common on very large grids under memory pressure)
    falls back to scipy.fft rather than propagating the error.  See
    :data:`PYFFTW_FALLBACK_ON_ERROR`.

    Returned-buffer ownership
    -------------------------
    On the pyFFTW path the returned array IS one of the two ping-pong
    workspace buffers held inside the plan cache, not a fresh
    allocation.  This skips the ~256 MB-1 GB per-call copy at 4k-8k
    grids in exchange for one constraint on callers:

    * **The returned buffer stays stable across exactly ONE
      subsequent FFT call at the same (direction, shape, dtype,
      threads) key**.  The next call writes into the alternate slot
      and leaves yours untouched.  The call *after* that recycles
      your slot.

    * Almost every in-library caller consumes the result immediately
      (multiply, IFFT, or fftshift) before issuing another FFT call
      at the same key, so the contract is satisfied for free.

    * Callers that need a longer-lived independent copy (e.g. caching
      the raw FFT output for reuse across many subsequent FFTs, as
      :func:`rayleigh_sommerfeld_propagate` does with its kernel
      transfer function) must explicitly ``.copy()`` the result
      themselves.  The scipy / numpy fallback path always returns a
      fresh array, so a defensive ``.copy()`` is a no-op on
      non-pyFFTW backends.
    """
    if _is_cupy_array(x):
        _note_fft('cupy')
        return cp.fft.fft2(x)
    shape = tuple(x.shape)
    # Complex-only gate (audit W5 P2-26): the pyFFTW path is
    # complex-to-complex, and a real-dtype input reaching _get_or_make_plan
    # fails with a ValueError that poisons the _PYFFTW_BAD_SHAPES blacklist
    # for every dtype at that shape.  Real input routes straight to the
    # scipy/numpy fallback instead.
    if (USE_PYFFTW and PYFFTW_AVAILABLE
            and np.iscomplexobj(x)
            and x.shape[0] >= FFTW_MIN_SIZE
            and _pyfftw_bad_key(shape, x.dtype, 'fwd')
            not in _PYFFTW_BAD_SHAPES):
        threads = FFTW_THREADS if FFTW_THREADS > 0 else 1
        try:
            plan, buf, lock, _nbufs = _get_or_make_plan('fwd', shape, x.dtype, threads)
            # Hold the lock across copy-in and execute so a
            # concurrent ``_fft2`` / ``_ifft2`` caller at the same
            # key can't race on this slot's buffer.  The ping-pong
            # slot index has already been advanced under the cache
            # lock, so the next caller at this key receives the
            # ALTERNATE buffer; this slot stays valid until the call
            # after next.  See module docstring for the contract.
            with lock:
                np.copyto(buf, x, casting='no')
                plan()
                # Single-buffer mode -- set_fft_double_buffer(False), or this
                # key's ping-pong exceeding
                # _PYFFTW_PLAN_MAX_BYTES_PER_BUFFER.  Privatise the result so
                # the next call at this key can't clobber the caller's
                # reference.  Branching on the ENTRY's buffer count rather than
                # on the global switch is what makes the byte cap safe: a capped
                # key hands back a copy even while the global ping-pong is on.
                # A second thread has issued an FFT in this process, so the
                # ping-pong slot can be recycled while this caller still holds
                # its reference -- privatise (see _PYFFTW_SHARED_BUFFERS_UNSAFE).
                _note_fft('pyfftw')
                return (buf if (_nbufs > 1
                                and not _PYFFTW_SHARED_BUFFERS_UNSAFE)
                        else buf.copy())
        except (RuntimeError, MemoryError, ValueError, TypeError,
                AttributeError) as e:
            # pyFFTW failure modes: RuntimeError (planner internal
            # error), MemoryError (aligned-buffer allocation failed
            # under pressure), ValueError (shape/stride/dtype
            # rejected), TypeError (passing a non-ndarray), and
            # AttributeError (pyfftw.FFTW callable lost across a
            # plan-cache reset under threads).  Anything else is a
            # real upstream bug we want to propagate.
            if not PYFFTW_FALLBACK_ON_ERROR:
                raise
            _note_fft('pyfftw_failed')
            _handle_pyfftw_failure(x, 'fft2', e)
            # fall through to scipy/numpy
    return _scipy_or_numpy_fft2(x)


def _ifft2(x):
    """
    2-D inverse FFT dispatcher.

    Same priority as :func:`_fft2`.  Uses a separate cache slot for
    the inverse direction; ``pyfftw.FFTW`` with
    ``direction='FFTW_BACKWARD'`` normalises by ``N`` by default,
    matching ``numpy.fft.ifft2`` semantics.

    Returned-buffer ownership: same contract as :func:`_fft2` -- the
    pyFFTW path returns a reference to one of two ping-pong
    workspace buffers, stable across exactly one subsequent
    ``_ifft2`` call at the same key.  Callers caching the result for
    multiple subsequent FFT calls must ``.copy()``.
    """
    if _is_cupy_array(x):
        _note_fft('cupy')
        return cp.fft.ifft2(x)
    shape = tuple(x.shape)
    # Complex-only gate; see _fft2.
    if (USE_PYFFTW and PYFFTW_AVAILABLE
            and np.iscomplexobj(x)
            and x.shape[0] >= FFTW_MIN_SIZE
            and _pyfftw_bad_key(shape, x.dtype, 'inv')
            not in _PYFFTW_BAD_SHAPES):
        threads = FFTW_THREADS if FFTW_THREADS > 0 else 1
        try:
            plan, buf, lock, _nbufs = _get_or_make_plan('inv', shape, x.dtype, threads)
            with lock:
                np.copyto(buf, x, casting='no')
                plan()
                # Single-buffer mode -- set_fft_double_buffer(False), or this
                # key's ping-pong exceeding
                # _PYFFTW_PLAN_MAX_BYTES_PER_BUFFER.  Privatise the result; see
                # _fft2 for why the branch reads the entry, not the global.
                # A second thread has issued an FFT in this process, so the
                # ping-pong slot can be recycled while this caller still holds
                # its reference -- privatise (see _PYFFTW_SHARED_BUFFERS_UNSAFE).
                _note_fft('pyfftw')
                return (buf if (_nbufs > 1
                                and not _PYFFTW_SHARED_BUFFERS_UNSAFE)
                        else buf.copy())
        except (RuntimeError, MemoryError, ValueError, TypeError,
                AttributeError) as e:
            # Same pyFFTW failure spectrum as ``_fft2``; see comment
            # there for the rationale.
            if not PYFFTW_FALLBACK_ON_ERROR:
                raise
            _note_fft('pyfftw_failed')
            _handle_pyfftw_failure(x, 'ifft2', e)
    return _scipy_or_numpy_ifft2(x)


def _fft2_nd(x):
    """N-D forward 2-D FFT over the last two axes.  Uses pyFFTW for
    contiguous (B, Ny, Nx) shapes when large enough; falls back to
    scipy.fft / numpy for everything else.

    Returned-buffer ownership follows the same double-buffer
    contract as :func:`_fft2`: the pyFFTW path returns a reference
    to one of two ping-pong workspace buffers.  Callers caching the
    result across multiple subsequent FFT calls at this shape must
    ``.copy()`` defensively."""
    if _is_cupy_array(x):
        _note_fft('cupy')
        return cp.fft.fft2(x, axes=(-2, -1))
    shape = tuple(x.shape)
    # Complex-only gate; see _fft2.
    if (USE_PYFFTW and PYFFTW_AVAILABLE and len(shape) >= 2
            and np.iscomplexobj(x)
            and shape[-2] >= FFTW_MIN_SIZE
            and _pyfftw_bad_key(shape, x.dtype, 'fwd')
            not in _PYFFTW_BAD_SHAPES):
        threads = FFTW_THREADS if FFTW_THREADS > 0 else 1
        try:
            plan, buf, lock, _nbufs = _get_or_make_plan(
                'fwd', shape, x.dtype, threads)
            with lock:
                np.copyto(buf, x, casting='no')
                plan()
                # Single-buffer mode -- set_fft_double_buffer(False), or this
                # key's ping-pong exceeding
                # _PYFFTW_PLAN_MAX_BYTES_PER_BUFFER.  Privatise the result; see
                # _fft2 for why the branch reads the entry, not the global.
                # A second thread has issued an FFT in this process, so the
                # ping-pong slot can be recycled while this caller still holds
                # its reference -- privatise (see _PYFFTW_SHARED_BUFFERS_UNSAFE).
                _note_fft('pyfftw')
                return (buf if (_nbufs > 1
                                and not _PYFFTW_SHARED_BUFFERS_UNSAFE)
                        else buf.copy())
        except (RuntimeError, MemoryError, ValueError, TypeError,
                AttributeError) as e:
            if not PYFFTW_FALLBACK_ON_ERROR:
                raise
            _note_fft('pyfftw_failed')
            _handle_pyfftw_failure(x, 'fft2_nd', e)
    if USE_SCIPY_FFT and SCIPY_FFT_AVAILABLE:
        _note_fft('scipy')
        return _ensure_scipy_fft_loaded().fft2(
            x, axes=(-2, -1), workers=SCIPY_FFT_WORKERS)
    _note_fft('numpy')
    return np.fft.fft2(x, axes=(-2, -1))


def _ifft2_nd(x):
    """N-D inverse 2-D FFT.  Same priority chain as :func:`_fft2_nd`
    and same double-buffer ownership contract: pyFFTW returns a
    reference into a ping-pong slot; callers caching across
    multiple subsequent calls must ``.copy()``."""
    if _is_cupy_array(x):
        _note_fft('cupy')
        return cp.fft.ifft2(x, axes=(-2, -1))
    shape = tuple(x.shape)
    # Complex-only gate; see _fft2.
    if (USE_PYFFTW and PYFFTW_AVAILABLE and len(shape) >= 2
            and np.iscomplexobj(x)
            and shape[-2] >= FFTW_MIN_SIZE
            and _pyfftw_bad_key(shape, x.dtype, 'inv')
            not in _PYFFTW_BAD_SHAPES):
        threads = FFTW_THREADS if FFTW_THREADS > 0 else 1
        try:
            plan, buf, lock, _nbufs = _get_or_make_plan(
                'inv', shape, x.dtype, threads)
            with lock:
                np.copyto(buf, x, casting='no')
                plan()
                # Single-buffer mode -- set_fft_double_buffer(False), or this
                # key's ping-pong exceeding
                # _PYFFTW_PLAN_MAX_BYTES_PER_BUFFER.  Privatise the result; see
                # _fft2 for why the branch reads the entry, not the global.
                # A second thread has issued an FFT in this process, so the
                # ping-pong slot can be recycled while this caller still holds
                # its reference -- privatise (see _PYFFTW_SHARED_BUFFERS_UNSAFE).
                _note_fft('pyfftw')
                return (buf if (_nbufs > 1
                                and not _PYFFTW_SHARED_BUFFERS_UNSAFE)
                        else buf.copy())
        except (RuntimeError, MemoryError, ValueError, TypeError,
                AttributeError) as e:
            if not PYFFTW_FALLBACK_ON_ERROR:
                raise
            _note_fft('pyfftw_failed')
            _handle_pyfftw_failure(x, 'ifft2_nd', e)
    if USE_SCIPY_FFT and SCIPY_FFT_AVAILABLE:
        _note_fft('scipy')
        return _ensure_scipy_fft_loaded().ifft2(
            x, axes=(-2, -1), workers=SCIPY_FFT_WORKERS)
    _note_fft('numpy')
    return np.fft.ifft2(x, axes=(-2, -1))


# ============================================================================
# Input validation
# ============================================================================

def _validate_propagator_inputs(E_in, z, wavelength, dx, dy=None, *,
                                fn_name='propagator'):
    """Validate the standard ``(E, z, wavelength, dx, dy)`` signature.

    Raises a ``ValueError`` with the offending value and the offending
    parameter quoted, rather than letting downstream FFTs / divisions
    fail with cryptic ``ZeroDivisionError`` / ``ValueError`` / silent
    "all zeros" outputs.

    Checks performed:

    * ``E_in`` is a 2-D array of nonzero size (``Ny >= 4`` and
      ``Nx >= 4`` -- below that the band-limit and Nyquist
      diagnostics are meaningless).
    * ``z`` is a real, finite scalar (any sign; ``z = 0`` is allowed
      and returns the input unchanged via the propagator path -- the
      z=0 transfer function is the exact identity for every grid,
      sub-wavelength grids included; audit S2-11).
    * ``wavelength`` is a real, finite, **positive** scalar with a
      magnitude that *looks* like metres (i.e. < 1 mm).  Values
      above 1 mm raise -- almost always the caller forgot the
      micron-to-metre conversion.
    * ``dx`` (and ``dy`` if given) is a real, finite, **positive**
      scalar with a magnitude that *looks* like a metre-scale
      pixel pitch.  ``dx > 1 mm`` raises for the same reason.

    Parameters
    ----------
    E_in : array_like
    z, wavelength, dx, dy : float
    fn_name : str
        Name of the calling propagator, used in the error message.

    Raises
    ------
    ValueError
        If any of the above invariants fails.

    Notes
    -----
    This helper is intentionally *fast* -- it does
    ``np.asarray(E_in).shape`` and a handful of scalar comparisons,
    so the overhead is negligible compared to even a 256x256 FFT.
    """
    # E_in shape
    try:
        Ny, Nx = E_in.shape
    except AttributeError:
        raise ValueError(
            f'{fn_name}: E_in must be a 2-D array, got {type(E_in).__name__}.'
        )
    except ValueError:
        raise ValueError(
            f'{fn_name}: E_in must be a 2-D array of shape (Ny, Nx); '
            f'got shape {tuple(E_in.shape)!r}.'
        )
    if Ny < 4 or Nx < 4:
        raise ValueError(
            f'{fn_name}: E_in is too small ({Ny}x{Nx}); each axis must '
            f'be >= 4 samples for the propagator to be meaningful.'
        )
    # z
    z_f = float(z)
    if not np.isfinite(z_f):
        raise ValueError(
            f'{fn_name}: z must be a finite real scalar; got {z!r}.'
        )
    # wavelength
    lam_f = float(wavelength)
    if not np.isfinite(lam_f):
        raise ValueError(
            f'{fn_name}: wavelength must be a finite real scalar; '
            f'got {wavelength!r}.'
        )
    if lam_f <= 0.0:
        raise ValueError(
            f'{fn_name}: wavelength must be positive [m]; got '
            f'{lam_f!r}. (Did you pass a negative value, or units of '
            f'microns / nm? LumenAiry uses metres: 1310 nm -> 1.31e-6.)'
        )
    if lam_f > 1e-3:
        raise ValueError(
            f'{fn_name}: wavelength = {lam_f!r} m looks suspicious '
            f'(> 1 mm).  LumenAiry uses SI metres, not microns or '
            f'nanometres.  1310 nm -> 1.31e-6; 1.55 um -> 1.55e-6.'
        )
    # dx
    dx_f = float(dx)
    if not np.isfinite(dx_f):
        raise ValueError(
            f'{fn_name}: dx must be a finite real scalar; got {dx!r}.'
        )
    if dx_f <= 0.0:
        raise ValueError(
            f'{fn_name}: dx must be positive [m]; got {dx_f!r}. '
            f'(LumenAiry uses metres; for a 2 um pixel pitch pass '
            f'dx = 2e-6, not 2.)'
        )
    # > 100 mm raises (a unit error is far more likely than a genuine
    # telescope-class problem); > 1 mm only warns, once, because large-aperture
    # telescope pupils (Hale-class, JWST-scale segment arrays) really are
    # sampled at the mm scale.  (audit 4.3.)
    if dx_f > 1e-1:
        raise ValueError(
            f'{fn_name}: dx = {dx_f!r} m looks suspicious (> 100 mm). '
            f'LumenAiry uses SI metres for the grid pitch; for 2 um '
            f'pass dx = 2e-6, not dx = 2.'
        )
    elif dx_f > 1e-3:
        import warnings
        warnings.warn(
            f"{fn_name}: dx = {dx_f!r} m is unusually large (> 1 mm) "
            f"but allowed.  This is valid for large-aperture telescope "
            f"pupils sampled at the mm scale; if you meant microns, "
            f"pass dx = 2e-6 (not dx = 2e-3).",
            RuntimeWarning, stacklevel=3,
        )
    # dy (optional)
    if dy is not None:
        dy_f = float(dy)
        if not np.isfinite(dy_f):
            raise ValueError(
                f'{fn_name}: dy must be a finite real scalar; got {dy!r}.'
            )
        if dy_f <= 0.0:
            raise ValueError(
                f'{fn_name}: dy must be positive [m]; got {dy_f!r}.'
            )
        if dy_f > 1e-1:
            raise ValueError(
                f'{fn_name}: dy = {dy_f!r} m looks suspicious (> 100 mm); '
                f'expected SI metres.'
            )


__all__ = [
    # Backend flags + loaders
    # The module handles (``cp`` / ``pyfftw``) and the internal config flags
    # (FFTW_MIN_SIZE / FFTW_THREADS / PYFFTW_FALLBACK_ON_ERROR /
    # SCIPY_FFT_AVAILABLE / SCIPY_FFT_WORKERS / USE_PYFFTW / USE_SCIPY_FFT) are
    # deliberately NOT in __all__: module-attribute-accessible for power users,
    # but not public top-level API.  CUPY_AVAILABLE / PYFFTW_AVAILABLE stay
    # public -- the README documents them as capability-probe flags.
    'CUPY_AVAILABLE', 'PYFFTW_AVAILABLE',
    '_ensure_cupy_loaded', '_ensure_pyfftw_loaded', '_ensure_scipy_fft_loaded',
    '_is_cupy_array',
    # FFT backend config (setters only -- the underlying globals stay
    # module-attribute-accessible but out of __all__)
    'set_fft_fallback', 'set_fft_threads', 'get_fft_threads',
    'set_pyfftw_planner', 'get_pyfftw_planner',
    'set_fft_plan_cache_size', 'warmup_fft_plans',
    'snapshot_fft_state', 'restore_fft_state',
    'set_fft_auto_promote', 'get_fft_auto_promote',
    'reset_fft_backend',
    # Default-config knobs
    'DEFAULT_COMPLEX_DTYPE', 'DEFAULT_REAL_DTYPE',
    'DEFAULT_WAVE_PROPAGATOR', 'DEFAULT_WAVE_PROPAGATOR_SHIPPED', 'DEFAULT_DY',
    'set_default_complex_dtype', 'get_default_complex_dtype',
    'set_default_real_dtype', 'get_default_real_dtype',
    'set_default_wave_propagator', 'get_default_wave_propagator',
    'set_default_dy', 'get_default_dy',
    # JAX dtype resolvers
    '_resolve_jax_complex_dtype', '_resolve_jax_real_dtype',
    # ASM caches + helpers
    '_FREQ_GRID_CACHE', '_BANDLIMIT_CACHE', '_H_CACHE',
    '_ASM_CACHE_LOCK',
    'clear_asm_caches', '_clear_local_asm_caches',
    'set_asm_cache_size', 'get_asm_cache_size',
    '_get_or_make_freq_grids', '_get_or_make_bandlimit',
    '_h_cache_lookup', '_h_cache_store', '_entry_bytes',
    # pyFFTW plan-cache internals
    '_PYFFTW_PLAN_CACHE', '_PYFFTW_PLAN_LOCK',
    '_PYFFTW_BAD_SHAPES',
    '_get_or_make_plan', '_build_plan_entry', '_promote_entry_to_measure',
    # FFT dispatchers
    '_fft2', '_ifft2', '_fft2_nd', '_ifft2_nd',
    '_scipy_or_numpy_fft2', '_scipy_or_numpy_ifft2',
    '_handle_pyfftw_failure',
    # Validation
    '_validate_propagator_inputs',
    # Back-compat latches
    '_DEFAULT_WAVE_PROPAGATOR_NO_CONSUMER_WARNED',
    '_DEFAULT_DY_NO_CONSUMER_WARNED',
]
