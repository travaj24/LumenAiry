"""Passivity guard: a passive element cannot return more power than it was given.

The scalar phase-space (Maslov) element and the frozen-Gaussian (FGA) element
model lossless, reflection-free optics.  Their unscaled output power can be
LOWER than the input (the evaluator's own loss, light leaving the grid), but an
output power ABOVE the input is wrong whatever its cause.  No physics argument
about the chart, the sampling or the integrator is needed to refuse it.

MARGIN (``PASSIVITY_MARGIN``, relative): 1e-2.  Measured:

* well sampled, on axis, the unscaled evaluators LOSE a little: Maslov
  stationary phase 0.99987 (f/32 singlet, N = 256), 0.999975 / 0.999827 /
  0.999837 (stationary phase / local quadrature / converged uniform quadrature,
  f ~ 100 mm singlet, N = 192); FGA 0.99978 (f/32 singlet) and 0.99975 (plate);
* FGA's frame normalisation over-shoots by up to 0.76 % on the library's own
  fidelity-validated unit fixtures (free-space identity 1.0026, chunking and
  pruning no-loss checks 1.0025-1.0076, anamorphic 1.0017); Maslov
  stationary-phase / local-quadrature fixtures reach 1.0093;
* every result that is wrong by construction gains far more: 1.38x (local
  quadrature on a small chart), 1.46x (FGA 15 mrad off axis, coarse grid),
  2.64x, 3.1x, 4.4x, 22x, up to 1.9e3 on clipped fixtures and 2e277 on an
  identity leg.

1e-2 is above every accepted evaluator over-shoot measured (0.93 % at most)
and 38x below the smallest gross gain.  Results between 1 % and 38 % exist
(an anamorphic Maslov fixture 1.026, an identity leg read 1 mm behind it
1.027 with a 2.6 % profile error) and ARE refused: a passive element that
returns 2.6 % more power than it was given is wrong by at least that much.
A result with a non-finite power is refused too (passivity cannot be
verified).  1e-3 was considered and rejected: it refuses FGA results whose
profile the unit suite validates.

The policy is per call (``on_power_gain``) in the library's one guard
vocabulary: ``'error'`` (default) raises :class:`PowerGainError` (a
``ValueError``), ``'warn'`` returns the result with a ``RuntimeWarning``,
``'ignore'`` records only (``'silent'`` / ``'off'`` are accepted aliases of
``'ignore'``).  The measured ratio, the threshold and the disposition are
recorded in the numerics fingerprint whatever the policy.

ASCII only.
"""
from __future__ import annotations

import math
import warnings

from . import _fingerprint as _fpr

PASSIVITY_MARGIN = 1e-2

_ACTIONS = ('error', 'warn', 'ignore')
_IGNORE_ALIASES = ('silent', 'off')


class PowerGainError(ValueError):
    """An element returned more power than it was given (passivity violated)."""


class PowerLossError(ValueError):
    """The loss side of :func:`check_passive`: an element returned less
    power than its own geometry passes.  Not a :class:`PowerGainError` -- a
    handler for a gain does not catch a loss; both are ``ValueError`` (the
    common base every refusal of this module shares)."""


class UncalibratedScaleError(ValueError):
    """``normalize_output='none'`` was asked for on a path whose unscaled
    absolute power is not a physical quantity (FGA's content-sized and adaptive
    momentum swarms)."""


class ApertureSpillError(ValueError):
    """A significant part of the input lies outside the element's clear
    aperture, and the element cannot apply the aperture (Maslov)."""


def guard_policy(name, value, fn):
    """Validate an ``on_*`` guard policy; return its canonical spelling."""
    if isinstance(value, str):
        if value in _ACTIONS:
            return value
        if value in _IGNORE_ALIASES:
            return 'ignore'
    raise ValueError(
        f"{fn}: {name}={value!r} is not a valid guard policy.  Choose "
        f"from {list(_ACTIONS)!r} ('silent' / 'off' are accepted aliases of "
        f"'ignore').")


def power_gain_policy(value, fn):
    """Validate an ``on_power_gain`` policy; return its canonical spelling."""
    return guard_policy('on_power_gain', value, fn)


def check_passive(p_in, p_out, *, policy, fn, guard, causes,
                  p_expected=None, loss_bar=None, loss_causes=None,
                  loss_skipped=None):
    """Judge ``p_out / p_in`` against ``1 + PASSIVITY_MARGIN``.

    Records the verdict (``note_guard``) whatever ``policy`` is, then raises
    (``'error'``), warns (``'warn'``) or returns (``'ignore'``).  Returns the
    measured ratio (``nan`` when ``p_in`` is not positive -- nothing to judge,
    recorded as not measured).  ``causes`` is the plain-language list of the
    likely causes for this element, quoted in the message.

    LOSS SIDE (optional; only callers that pass ``p_expected`` and
    ``loss_bar`` judge it, every other caller is unchanged): ``p_out /
    p_expected`` below ``1 - loss_bar`` -- ``p_expected`` the power the
    element's own geometry passes (vignetting and power leaving the output
    grid excluded by the caller) -- is judged by the SAME policy and recorded
    under ``guard`` with its suffix ``power_gain`` replaced by ``power_loss``.
    ``loss_skipped`` (a reason) records the loss side as not measured.  Power
    kept is necessary, not sufficient: a field can keep its power and still be
    wrong."""
    threshold = 1.0 + PASSIVITY_MARGIN
    p_in = float(p_in)
    p_out = float(p_out)
    if not (p_in > 0.0) or not math.isfinite(p_in):
        _fpr.note_guard(guard, fired=None, disposition=policy, threshold=threshold,
                        message='not measured: input power is zero or non-finite')
        return float('nan')
    ratio = p_out / p_in if math.isfinite(p_out) else float('inf')
    fired = (not math.isfinite(ratio)) or ratio > threshold
    msg = None
    if fired:
        msg = (f"{fn}: the unscaled output carries {ratio:.6g} of the input power "
               f"(limit {threshold:.6g}).  A passive element cannot return more "
               f"power than it was given, so this result is wrong.  Likely cause: "
               f"{causes}.  on_power_gain='warn' returns it anyway (recorded), "
               f"'ignore' records only.")
    _fpr.note_guard(guard, fired=bool(fired), disposition=policy, value=ratio,
                    threshold=threshold, message=msg)
    if fired:
        if policy == 'error':
            # the record of a refused call says what happened (it used to
            # carry an empty ``resolved``): nothing was applied, and why.
            _fpr.note_resolved(normalize_output_applied='refused',
                               power_ratio_unscaled=ratio, refused_by=guard)
            raise PowerGainError(msg)
        if policy == 'warn':
            from .elements._lens_kernels import caller_stacklevel
            warnings.warn(msg, RuntimeWarning, caller_stacklevel())
    if p_expected is not None or loss_skipped is not None:
        _check_loss(p_out, p_expected, policy=policy, fn=fn,
                    guard=guard.replace('power_gain', 'power_loss'),
                    bar=loss_bar, causes=loss_causes, skipped=loss_skipped)
    return ratio


def _check_loss(p_out, p_expected, *, policy, fn, guard, bar, causes,
                skipped):
    """The loss side of :func:`check_passive` (see there)."""
    if skipped is not None or bar is None:
        _fpr.note_guard(guard, fired=None, disposition=policy,
                        message=f'not measured: {skipped}')
        return float('nan')
    threshold = 1.0 - float(bar)
    p_expected = float(p_expected)
    if not (p_expected > 0.0) or not math.isfinite(p_expected):
        _fpr.note_guard(guard, fired=None, disposition=policy,
                        threshold=threshold,
                        message='not measured: expected power is zero or '
                                'non-finite')
        return float('nan')
    ratio = float(p_out) / p_expected
    fired = ratio < threshold
    msg = None
    if fired:
        msg = (f"{fn}: the unscaled output carries {ratio:.6g} of the power "
               f"the element's own geometry passes (limit {threshold:.6g}; "
               f"vignetting and power leaving the output grid are already "
               f"excluded).  The decomposition lost power, so this result is "
               f"wrong.  Likely cause: {causes}.  on_power_gain='warn' returns "
               f"it anyway (recorded), 'ignore' records only.")
    _fpr.note_guard(guard, fired=bool(fired), disposition=policy, value=ratio,
                    threshold=threshold, message=msg)
    if fired:
        if policy == 'error':
            _fpr.note_resolved(normalize_output_applied='refused',
                               power_ratio_unscaled=ratio, refused_by=guard)
            raise PowerLossError(msg)
        if policy == 'warn':
            from .elements._lens_kernels import caller_stacklevel
            warnings.warn(msg, RuntimeWarning, caller_stacklevel())
    return ratio
