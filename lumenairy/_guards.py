"""One guard vocabulary: ``'error'`` / ``'warn'`` / ``'ignore'``.

Census H13 (``PROPAGATION_OPTIONS_CENSUS.md`` section 3): the propagation
guards spoke four dialects -- ``{'error','warn','ignore'}`` (carrier,
pipeline), ``{'warn','error','silent'}`` (traced element, hfpi, analytic
lens), ``{'warn','silent'}`` (no fatal option at all) and
``{'warn','delegate','off'}`` -- so the same intention ("suppress this")
had three spellings and a caller who guessed the sibling's spelling got an
error or, before v5.29.1, the OPPOSITE of what they asked for.

:func:`guard_policy` is the one validator.  The canonical set is
``GUARD_ACTIONS``; ``'silent'`` and ``'off'`` are accepted as ALIASES of
``'ignore'`` (decision D5: no public spelling is removed) and normalised, so
every guard downstream compares against the canonical word only.  A guard
with an extra, guard-specific disposition (``on_noncollimated='delegate'``)
passes it in ``extra``.
"""
from __future__ import annotations

GUARD_ACTIONS = ('error', 'warn', 'ignore')

#: Accepted spellings of ``'ignore'`` (kept for existing callers).
IGNORE_ALIASES = ('silent', 'off')


def guard_policy(name, value, fn, extra=()):
    """Validate one ``on_*`` policy and return its canonical spelling.

    Raises ``ValueError`` naming the knob, the function and the accepted
    vocabulary for anything else."""
    if isinstance(value, str):
        if value in GUARD_ACTIONS or value in extra:
            return value
        if value in IGNORE_ALIASES:
            return 'ignore'
    allowed = list(GUARD_ACTIONS) + list(extra)
    raise ValueError(
        f"{fn}: {name}={value!r} is not a valid guard policy.  Choose from "
        f"{allowed!r} ({' / '.join(repr(a) for a in IGNORE_ALIASES)} are "
        f"accepted aliases of 'ignore').")


def refuse_non_finite(E, fn, what='input field', xp=None):
    """Refuse a field holding any NaN / inf sample, naming the count and the
    first index (refactor 1b review, condition 6).

    Every downstream guard reduces the field to sums, and a NaN sum reads as
    "no power" or compares False: one NaN pixel defeated the beam-position
    (offset applied twice) guard, the input-sampling reading and detector C
    -- each recorded as PASSED -- and the chain returned an all-NaN field.
    There is no policy keyword: no answer can be computed from such a field.
    Recorded in the numerics fingerprint (``non_finite_input``) when it
    refuses.

    The field is checked on its own backend: ``xp`` when the caller knows
    it, else the library's one detector
    (:func:`lumenairy.backend.array.array_namespace`: NumPy, CuPy or
    ``jax.numpy``, importing neither optional package to answer).  A CuPy
    array refuses implicit conversion to NumPy and (CuPy 14) has no
    ``__array_namespace__``, so neither of those can be relied on to find
    it; anything the detector does not recognise is read through
    ``numpy.asarray``."""
    import numpy as np
    if xp is None:
        from .backend.array import array_namespace
        xp = array_namespace(E)
    arr = np.asarray(E) if xp is np else E
    finite = xp.isfinite(arr)
    n_bad = int(finite.size) - int(xp.count_nonzero(finite))
    if n_bad == 0:
        return
    first = tuple(int(i) for i in np.unravel_index(
        int(xp.argmin(finite.reshape(-1))), tuple(finite.shape)))
    from . import _fingerprint as _fpr
    msg = (f"{fn}: the {what} holds {n_bad} non-finite sample(s) (NaN or "
           f"inf) out of {int(finite.size)}, the first at index {first}.  "
           f"Nothing can be computed from it: every guard reduces the field "
           f"to sums, which a NaN turns into 'no power', and the propagation "
           f"would return an all-NaN field.  Find where the NaN / inf was "
           f"produced upstream.")
    _fpr.note_guard('non_finite_input', fired=True, disposition='error',
                    value=n_bad, where=fn, first_index=first, message=msg)
    raise ValueError(msg)


def refuse_non_finite_carrier(carrier, fn, what='carrier'):
    """Refuse a carrier with a NaN radius or a non-finite tilt / offset
    (refactor 1b review, conditions check on 3a35b27d..d197e4e9).

    Measured: ``carrier=nan`` and ``TiltedCarrier(R=nan, ...)`` were accepted
    by the traced element and the multi-emitter element and treated as a
    plane wave (output bitwise equal to ``carrier=inf``); the chain refused
    ``r_in=nan`` but blamed the (finite) input field.  ``R = +inf / -inf`` is
    the legal plane-wave (collimated) value and stays legal; a NaN radius, and
    a NaN or infinite direction cosine or offset of a ``TiltedCarrier``, are
    refused, naming the carrier and the parameter.  An explicit wavefront
    array (``ndarray`` carrier) must be finite everywhere.  ``None``,
    ``'auto'`` and other strings are not numbers and pass through."""
    import math

    import numpy as np
    if carrier is None or isinstance(carrier, str):
        return
    bad = []
    fields = getattr(carrier, '_fields', None)
    if fields is not None and {'R', 'L', 'M'} <= set(fields):
        # a TiltedCarrier (NamedTuple R, L, M, x0, y0)
        for name in fields:
            v = getattr(carrier, name)
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isnan(fv) or (name != 'R' and math.isinf(fv)):
                bad.append(f'{name}={fv!r}')
    elif isinstance(carrier, np.ndarray):
        n_bad = int(carrier.size - np.count_nonzero(np.isfinite(carrier)))
        if n_bad:
            bad.append(f'{n_bad} non-finite sample(s) of the explicit '
                       f'wavefront array')
    else:
        try:
            fv = float(carrier)
        except (TypeError, ValueError):
            return
        if math.isnan(fv):
            bad.append(f'R={fv!r}')
    if not bad:
        return
    from . import _fingerprint as _fpr
    msg = (f"{fn}: the {what} {carrier!r} is not finite where it must be "
           f"({', '.join(bad)}).  R = +inf / -inf is the plane-wave value and "
           f"is accepted; a NaN radius, and a NaN or infinite direction cosine "
           f"or offset, are not a carrier (they were silently treated as a "
           f"plane wave).  Find where the carrier was computed.")
    _fpr.note_guard('non_finite_carrier', fired=True, disposition='error',
                    value=bad, where=fn, message=msg)
    raise ValueError(msg)
