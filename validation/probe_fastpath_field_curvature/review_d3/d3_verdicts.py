"""Re-check at cf468518: the one-congruence VERDICT on every earlier case
(d3_review.py groups miss / single / aberr + the decentred controls), cheaply:
the element call is aborted right after the check (the returned fields of the
C6-on / C6-off arms do not depend on the check and were measured at ac2bde8a).

usage: python d3_verdicts.py <tree> <groups>     groups: comma list of miss,single,aberr,ctrl
"""
import os
import sys

tree, groups = sys.argv[1], sys.argv[2].split(',')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], tree, 'miss']
sys.path.insert(0, HERE)
import d3_review as D  # noqa: E402
import numpy as np  # noqa: E402

LT = D.LT
_orig = D._orig          # the unwrapped check


class _Abort(Exception):
    pass


_last = {}


def _capture(*a, **k):
    out = _orig(*a, **k)
    _last['c'] = out
    raise _Abort()


def verdict_case(name, E0=None, Eg=None):
    if Eg is None:
        Eg = D.lens_exit(E0)
    _last.clear()
    LT._congruence_spectrum_check = _capture
    try:
        D.plate(Eg)
    except _Abort:
        pass
    finally:
        LT._congruence_spectrum_check = D._timed
    c = _last.get('c')
    if c is None:
        print(f'{name:52s} C6 fit declined / check not run', flush=True)
        return Eg
    s2m = c.get('second_to_main')
    v = 'REFUSE' if (s2m is not None and s2m > LT.C6_SECOND_LOBE_FRAC_MAX) else 'pass'
    print(f'{name:52s} second/main {s2m:.4f} sep {c.get("second_lobe_sep_thd", float("nan")):.2f} '
          f'ring_ratio {c.get("ring_ratio", float("nan")):.3f} ring_to_main {c.get("ring_to_main", float("nan")):.4f} '
          f'out_of_core {c.get("residual_power_outside_main_lobe", float("nan")):.3f} pad {c.get("pad")} -> {v}',
          flush=True)
    return Eg


D.run_case = verdict_case


def ctrl():
    w = 0.7e-3
    for a in (0.0, 1.0):
        rd = np.hypot(D.X - 0.6e-3, D.Y) / w
        verdict_case(f'decentred x0 0.6 mm, {a} rad of (r/w)^4', D.G(w, x0=0.6e-3) * np.exp(1j * a * rd ** 4))
    verdict_case('2 beams decentred +-0.6 mm, sep 4 mrad',
                 D.G(0.5e-3, x0=-0.6e-3, L=2e-3) + D.G(0.5e-3, x0=0.6e-3, L=-2e-3))
    for dth in (2.0e-3, 2.5e-3, 3.0e-3):
        verdict_case(f'2 equal beams sep {dth*1e3:.1f} mrad', D.G(w, L=0.5 * dth) + D.G(w, L=-0.5 * dth))


for g in groups:
    {'miss': D.main_miss, 'single': D.main_single, 'aberr': D.main_aberr, 'ctrl': ctrl}[g]()
