"""The library's row-thread pool: the thread count and the band map shared by
the propagators and the numerical kernels.

Neutral: it imports nothing of the library at module level, so the numerical
kernels (``lumenairy._math``) use it without importing the propagators.  The
CONFIGURED count stays the propagators' knob
``lumenairy.propagators.carrier.ROW_THREADS`` (``None`` = ``min(8, available
cpus)`` on first use; 1 = no pool): the carrier module registers how it
resolves (:func:`register_count`) when it is imported, which importing
``lumenairy`` always does.  Until then the same default applies.

Worker thread names start with :data:`WORKER_PREFIX`; a caller
that finds itself in such a worker takes its single call and opens no nested
pool (``lumenairy._math.field_resample``).
"""
from __future__ import annotations

from typing import Callable, Optional

#: Start of the name of every row-pool worker thread.
WORKER_PREFIX = 'lum_row'

_count_source: Optional[Callable[[], int]] = None


def register_count(fn: Callable[[], int]) -> None:
    """Register the callable that returns the configured row-thread count
    (the carrier module's ``ROW_THREADS`` resolution)."""
    global _count_source
    _count_source = fn


def _default_count() -> int:
    try:
        from .memory import available_cpus
        return max(1, min(8, int(available_cpus())))
    except (ImportError, OSError, ValueError, TypeError):
        return 1


def _row_threads() -> int:
    """The configured row-thread count (see the module docstring)."""
    if _count_source is not None:
        return int(_count_source())
    return _default_count()


def _rows_map(fn, starts, max_threads=None):
    """Call ``fn(r0)`` for every band start, in threads when allowed.

    For band loops that WRITE disjoint row slices of a preallocated array
    in place and are elementwise within the band (perf/traced-pipeline).
    Each band runs exactly the code the serial loop runs on exactly the same
    slice, so the result is bit-identical; only the wall time moves.
    ``max_threads`` caps the width for loops whose per-band temporaries are
    large.  Exceptions propagate.  With one thread (or one band) this IS the
    serial loop."""
    starts = list(starts)
    nt = _row_threads()
    if max_threads is not None:
        nt = min(nt, int(max_threads))
    if nt <= 1 or len(starts) <= 1:
        for r0 in starts:
            fn(r0)
        return
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=nt,
                            thread_name_prefix=WORKER_PREFIX + 'map') as ex:
        for f in [ex.submit(fn, r0) for r0 in starts]:
            f.result()
