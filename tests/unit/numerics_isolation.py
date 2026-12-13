"""Helper for tests that compare a numerics cache key across a SPAWN.

A spawned child re-derives ``lumenairy.numerics_cache_key()`` from scratch.
Inside a pytest session two things differ between the parent and any child
that have nothing to do with the code under test (G1, refactor 1c):

* several test modules call ``os.environ.setdefault('OPENBLAS_NUM_THREADS',
  '1')`` (and OMP / MKL) at COLLECTION, after this process imported
  lumenairy -- so a child inherits a BLAS configuration the parent does not
  run with, and the key is right to see it;
* tests that ``register_fixed_glass`` without cleaning up leave user glass
  registrations a spawned child never has -- and the key is right to see
  those too (a worker that cannot resolve a user glass must be refused).

``parent_numerics_configuration()`` makes the child's configuration the
parent's for the duration of the block: the BLAS thread-count variables as
this process was configured at import, and no user-fixed glass beyond the
import-time ``'__thin_lens__'`` and the content-derived pseudo-glasses
(which the key leaves out).  Everything is restored afterwards.
"""
from __future__ import annotations

import contextlib
import os


@contextlib.contextmanager
def parent_numerics_configuration():
    from lumenairy import _fingerprint as F
    from lumenairy import glass as G

    saved_env = {v: os.environ.get(v) for v in F._BLAS_THREAD_ENV_VARS}
    conf = F._BLAS_THREADS_CONFIGURED
    set_aside = {}
    with G._GLASS_CACHE_LOCK:
        for name, val in list(G.GLASS_REGISTRY.items()):
            if val != G._USER_FIXED_SENTINEL or name == '__thin_lens__':
                continue
            entry = G._glass_cache.get(name)
            if F._content_derived_glass(name, getattr(entry, '_n', None)):
                continue
            set_aside[name] = (val, entry)
            G.GLASS_REGISTRY.pop(name, None)
            G._glass_cache.pop(name, None)
    try:
        for v in F._BLAS_THREAD_ENV_VARS:
            if isinstance(conf, dict) and v in conf:
                os.environ[v] = conf[v]
            else:
                os.environ.pop(v, None)
        yield set_aside
    finally:
        for v, val in saved_env.items():
            if val is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = val
        with G._GLASS_CACHE_LOCK:
            for name, (val, entry) in set_aside.items():
                G.GLASS_REGISTRY[name] = val
                if entry is not None:
                    G._glass_cache[name] = entry
