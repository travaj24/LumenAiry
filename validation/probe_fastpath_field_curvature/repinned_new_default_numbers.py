"""The NEW default's numbers for every test fixture that was re-pinned to the
historical remap arithmetic (remap_interp='phasor') or run with a fix
switched off -- the refactor's rule: a pin parked on old arithmetic must
state what the new default gives and why the old arithmetic is kept.

usage: python repinned_new_default_numbers.py   (from the worktree root)
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402,F401


def s12():
    import tests.unit.test_niche_s12_remap_sampling as S
    import pytest
    E, kw, _ = S._setup.__wrapped__() if hasattr(S._setup, '__wrapped__') else (None, None, None)
    return E, kw


def main():
    import tests.unit.test_niche_s12_remap_sampling as S
    # the module fixture function body (pytest fixtures are plain functions
    # underneath; call the wrapped function)
    fx = S._setup
    fn = getattr(fx, '__wrapped__', None) or getattr(fx, '__pytest_wrapped__').obj
    E, kw, _ = fn()
    for rs in (2, 4, 8):
        ref = S._run(E, kw, ray_subsample=1, remap_sampling='lattice', launch=False, inverse_map=False)
        lat = S._run(E, kw, ray_subsample=rs, remap_sampling='lattice', launch=False, inverse_map=False)
        ful = S._run(E, kw, ray_subsample=rs, remap_sampling='full', launch=False, inverse_map=False)
        print(f"s12 arm (a) at the NEW default transport (field, lattice carried as full), rs={rs}: "
              f"d_lat0 {S._rms_phase_diff(ref, lat):.4e}  d_ful0 {S._rms_phase_diff(ref, ful):.4e}  "
              f"d(lat, ful) {S._rms_phase_diff(lat, ful):.3e} rad", flush=True)
    a0 = S._run(E, kw, ray_subsample=4, remap_sampling='lattice', launch=False, inverse_map=False)
    b0 = S._run(E, kw, ray_subsample=4, remap_sampling='full', launch=False, inverse_map=False)
    print(f"s12 coarse-lattice arm (a) at the new default: d(lattice, full) {S._rms_phase_diff(a0, b0):.3e} rad",
          flush=True)

    import tests.unit.test_niche_upsample_lattice_fix as U
    fx = U._setup
    fn = getattr(fx, '__wrapped__', None) or getattr(fx, '__pytest_wrapped__').obj
    N, dx, R_in, presc, E_in = fn()
    outs = {}
    for pip in (False, 'remap'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            outs[pip] = np.asarray(la.apply_real_lens_traced(
                E_in, prescription=presc, wavelength=U._WL, dx=dx, carrier=R_in,
                ray_subsample=8, n_workers=1, on_undersample='silent',
                on_noncollimated='silent', amplitude_model='ray_density',
                preserve_input_phase=pip))
    print(f"upsample-lattice no-double-count at the new default: "
          f"{np.linalg.norm(outs['remap'] - outs[False]) / np.linalg.norm(outs[False]):.4e} "
          f"(historical lattice phasor < 1e-3)", flush=True)

    import tests.unit.test_niche_d1_tilted_carrier as D
    rel = D._relay.__wrapped__() if hasattr(D._relay, '__wrapped__') else \
        D._relay.__pytest_wrapped__.obj()
    x = (np.arange(D._N) - D._N // 2) * D._DX
    scalar_in = rel['env'] * np.exp(1j * D._K0 * D._TILT * x[None, :])
    try:
        out = D._run_chain(rel, scalar_in, np.inf, rel['x_exact'], n_out=1024, tkw=D._TKW)
        print(f"d1 scalar arm at the new default: ran; result type {type(out).__name__}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"d1 scalar arm at the new default: REFUSED -- {str(exc)[:400]}", flush=True)


if __name__ == '__main__':
    main()
