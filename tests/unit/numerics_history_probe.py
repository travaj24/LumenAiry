"""Helper for ``test_numerics_fingerprint.py`` (not a test module itself).

Run in a FRESH interpreter: prints one JSON object with the numerics cache
key derived (a) right after ``import lumenairy``, (b) after importing EVERY
lumenairy submodule that imports cleanly, and (c) after calling EVERY
instrumented entry point once on a 256^2 grid (at or above ``FFTW_MIN_SIZE``,
so pyFFTW is loaded when it is importable), plus the set of instrumented
entry points that were called and the set that exist.

Review F1b: the key used to move with process history (``fga._NUMBA`` /
``fga._KERNELS`` after the first FGA call) and with import order (the
``blas_threads`` knob after ``import lumenairy.elements.rcwa``).
"""
from __future__ import annotations

import importlib
import json
import pkgutil
import sys
import time
import types
import warnings


#: The optional dependencies an instrumented entry point may lack on a box.
#: Review F9: ONLY these are skipped; any other ImportError (a broken lazy
#: import inside an entry point) is a failure.
OPTIONAL_DEPENDENCIES = ('numba',)


def missing_optional_dependency(exc: ImportError) -> bool:
    """Whether ``exc`` says one of :data:`OPTIONAL_DEPENDENCIES` is absent:
    the import system's own ``ModuleNotFoundError(name=...)``, or the
    library's "requires the optional '<dep>'" refusal."""
    name = getattr(exc, 'name', None)
    if name in OPTIONAL_DEPENDENCIES:
        return True
    text = str(exc)
    return any(f"requires the optional '{dep}'" in text
               for dep in OPTIONAL_DEPENDENCIES)


def _decorated_entries(la, lookup_errors=None):
    """The instrumented entry points reachable from the loaded lumenairy
    modules: every module global whose ``_lumenairy_records_numerics`` tag is
    a string.

    An instrumented entry point is a callable the library defines, so a
    module object (a submodule, or a third-party module such as ``pyvista``
    held as a global) is never one and is not asked for the tag: a lazy
    module ``__getattr__`` would otherwise import what this walk has no use
    for (``pyvista.plotting`` -> vtk), after the three keys were taken.

    Any other object whose attribute lookup raises something other than
    ``AttributeError`` (which ``getattr``'s default does not absorb) is
    recorded in ``lookup_errors`` as ``'<module>.<global>' -> '<Type>:
    <message>'`` -- the test asserts that dict is empty, so a failing lookup
    is reported with its name and the rest of the walk still runs.  With
    ``lookup_errors=None`` the error propagates.
    """
    found = set()
    for name, mod in list(sys.modules.items()):
        if not name.startswith('lumenairy') or mod is None:
            continue
        for attr, obj in list(vars(mod).items()):
            if isinstance(obj, types.ModuleType):
                continue
            try:
                tag = getattr(obj, '_lumenairy_records_numerics', None)
            except Exception as exc:                 # noqa: BLE001
                if lookup_errors is None:
                    raise
                lookup_errors[f'{name}.{attr}'] = (
                    f'{type(exc).__name__}: {str(exc)[:160]}')
                continue
            if isinstance(tag, str):
                found.add(tag.rsplit('.', 1)[-1])
    return found


def main():
    warnings.simplefilter('ignore')
    import numpy as np

    import lumenairy as la
    k_import = la.numerics_cache_key()

    skipped = []
    t0 = time.perf_counter()
    for info in pkgutil.walk_packages(la.__path__, 'lumenairy.'):
        try:
            importlib.import_module(info.name)
        except Exception as exc:                     # noqa: BLE001
            # optional back-ends (jax, cupy, ...) and modules that refuse to
            # import standalone: listed, not hidden
            skipped.append(f'{info.name}: {type(exc).__name__}')
    k_all_imported = la.numerics_cache_key()
    print(f'imports: {time.perf_counter() - t0:.1f} s', file=sys.stderr,
          flush=True)

    from lumenairy.propagators import carrier as C
    from lumenairy.propagators import carrier_field as CF

    lam, n, dx = 1.31e-6, 256, 6e-6
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = np.exp(-(X ** 2 + Y ** 2) / (0.25e-3) ** 2).astype(complex)
    E2 = np.exp(-((X - 0.2e-3) ** 2 + Y ** 2) / (0.2e-3) ** 2).astype(complex)
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=1.2e-3)
    tk = {'ray_subsample': 4, 'n_workers': 1}
    Ev = np.stack([E, np.zeros_like(E)])
    fr = {'dx_out': 1e-6, 'N_out': 64, 'n_fine_cap': 512}
    # the exact readouts take the FULL field (the envelope readout takes the
    # envelope); refactor 1b refuses the wrong kind
    Efull = C.carrier_referenced_reconstruct(E, -0.1, lam, dx)
    cf = CF.CarrierField(envelope=E, grid=CF.FieldGrid((n, n), dx),
                         carrier=CF.CarrierSpec(R=np.inf), wavelength=lam)
    from lumenairy.propagators import gbd as G, hfpi as HF
    # GBD at 256^2 with one beamlet per 16x16 block (256 beamlets): the
    # beamlet sums are O(beamlets * pixels).  HFPI: a few thousand paths in
    # a narrow cone, so they land on the grid.
    gk = {'sample_step': 16}
    hk = {'n_paths': 3000, 'rng': 5, 'cone_half_angle': 0.05,
          'on_undersampled': 'silent'}
    src = la.Source(E=E, dx=dx, wavelength=lam)
    calls = {
        'apply_real_lens': lambda: la.apply_real_lens(
            E, prescription=presc, wavelength=lam, dx=dx),
        'apply_real_lens_traced': lambda: la.apply_real_lens_traced(
            E, prescription=presc, wavelength=lam, dx=dx, **tk),
        'apply_real_lens_traced_multi': lambda: la.apply_real_lens_traced_multi(
            [E, E2], prescription=presc, wavelength=lam, dx=dx, **tk),
        'apply_real_lens_traced_segmented': lambda:
            la.apply_real_lens_traced_segmented(
                E + E2, prescription=presc, wavelength=lam, dx=dx, **tk),
        'apply_real_lens_traced_multibranch': lambda:
            la.apply_real_lens_traced_multibranch(
                E, prescription=presc, wavelength=lam, dx=dx),
        'apply_real_lens_traced_uniform': lambda:
            la.apply_real_lens_traced_uniform(
                E, prescription=presc, wavelength=lam, dx=dx),
        # 12 beamlets per aperture (default 256 takes minutes at 256^2)
        'apply_real_lens_gbd': lambda: la.apply_real_lens_gbd(
            E, prescription=presc, wavelength=lam, dx=dx,
            beamlets_per_aperture=12),
        # a stated 24 quadrature samples per axis (the automatic count, 113
        # on this input, takes minutes at 256^2); the call still runs the
        # default quadrature and its automatic output sampling
        'apply_real_lens_maslov': lambda: la.apply_real_lens_maslov(
            E, prescription=presc, wavelength=lam, dx=dx, n_v2=24),
        'apply_real_lens_maslov_vector': lambda:
            la.apply_real_lens_maslov_vector(Ev, prescription=presc,
                                             wavelength=lam, dx=dx, n_v2=24),
        'apply_real_lens_fga': lambda: la.apply_real_lens_fga(
            E, prescription=presc, wavelength=lam, dx=dx),
        'apply_real_lens_fga_vector': lambda: la.apply_real_lens_fga_vector(
            Ev, prescription=presc, wavelength=lam, dx=dx),
        'apply_real_lens_auto': lambda: la.apply_real_lens_auto(
            E, prescription=presc, wavelength=lam, dx=dx,
            gbd_kwargs={'beamlets_per_aperture': 12}),
        'apply_real_lens_universal': lambda: la.apply_real_lens_universal(
            E, prescription=presc, wavelength=lam, dx=dx),
        'propagate_traced_carrier_chain': lambda:
            la.propagate_traced_carrier_chain(
                E, [presc], lam, dx, final_distance=36e-3, final_leg='exact',
                focus_readout=dict(fr), **tk),
        'propagate_traced_carrier_chain_multi': lambda:
            la.propagate_traced_carrier_chain_multi(
                [{'field': E, 'carrier': float('inf'), 'name': 'a'},
                 {'field': E2, 'carrier': float('inf'), 'name': 'b'}],
                [presc], lam, dx, output_grid=dict(fr), final_distance=36e-3,
                final_leg='exact', on_multi_congruence='ignore', **tk),
        'propagate_carrier_referenced': lambda: C.propagate_carrier_referenced(
            E, -0.1, 5e-3, lam, dx),
        'carrier_referenced_focus_readout': lambda:
            C.carrier_referenced_focus_readout(E, -0.1, 0.1, lam, dx,
                                               dx_out=1e-6, N_out=64),
        'carrier_referenced_exact_focus_readout': lambda:
            C.carrier_referenced_exact_focus_readout(
                Efull, -0.1, 0.1, lam, dx, dx_out=1e-6, N_out=64,
                n_fine_cap=512),
        'carrier_referenced_exact_focus_readout_frames': lambda:
            C.carrier_referenced_exact_focus_readout_frames(
                Efull, -0.1, 0.1, lam, dx, dx_out=1e-6, N_out=64,
                centres_out=[(0.0, 0.0), (5e-6, 0.0)], n_fine_cap=512),
        'propagate_through_system': lambda: la.propagate_through_system(
            E, [{'type': 'propagate', 'z': 5e-3},
                {'type': 'real_lens_traced', 'prescription': presc}],
            lam, dx),
        're_reference': lambda: CF.re_reference(
            cf, CF.CarrierSpec(R=np.inf), CF.FieldGrid((200, 200), dx)),
        'aggregate': lambda: CF.aggregate(
            [cf, cf], CF.CarrierSpec(R=np.inf), CF.FieldGrid((200, 200), dx)),
        # package 1c (review F11): the free-space kernels, the dispatcher,
        # evaluate, and the GBD / HFPI entry points
        'angular_spectrum_propagate': lambda: la.angular_spectrum_propagate(
            E, 5e-3, lam, dx),
        'fresnel_propagate': lambda: la.fresnel_propagate(E, 0.5, lam, dx),
        'propagate': lambda: la.propagate(E, z=5e-3, wavelength=lam, dx=dx),
        'evaluate': lambda: la.evaluate(presc, src),
        'propagate_gbd': lambda: G.propagate_gbd(E, 5e-3, lam, dx, **gk),
        'propagate_gbd_freespace': lambda: G.propagate_gbd_freespace(
            E, dx, z=5e-3, wavelength=lam, **gk),
        'propagate_gbd_freespace_spectral': lambda:
            G.propagate_gbd_freespace_spectral(
                E, dx, z=5e-3, wavelengths=[lam, 1.55e-6], **gk),
        'propagate_gbd_freespace_vector': lambda:
            G.propagate_gbd_freespace_vector(
                Ev, dx, z=5e-3, wavelength=lam, return_longitudinal=True,
                **gk),
        'propagate_gbd_freespace_csp': lambda: G.propagate_gbd_freespace_csp(
            E, dx, z=5e-3, wavelength=lam, window=5.0, **gk),
        'propagate_gbd_thin_lens': lambda: G.propagate_gbd_thin_lens(
            E, dx, z_to_lens=2e-3, focal_length=40e-3, z_lens_to_output=30e-3,
            wavelength=lam, **gk),
        'propagate_gbd_through_prescription': lambda:
            G.propagate_gbd_through_prescription(E, dx, presc, wavelength=lam,
                                                 **gk),
        'propagate_gbd_vector_through_prescription': lambda:
            G.propagate_gbd_vector_through_prescription(
                Ev, dx, presc, wavelength=lam, **gk),
        'propagate_hfpi': lambda: HF.propagate_hfpi(
            E, 2e-3, lam, dx, aperture_radius=0.3e-3,
            z_aperture_to_output=5e-3, **hk),
        'propagate_hfpi_freespace_aperture': lambda:
            HF.propagate_hfpi_freespace_aperture(
                E, dx, z_to_aperture=2e-3, aperture_radius=0.3e-3,
                z_aperture_to_output=5e-3, wavelength=lam, **hk),
        'propagate_hfpi_through_prescription': lambda:
            HF.propagate_hfpi_through_prescription(
                E, dx, presc, wavelength=lam, n_paths=3000, rng=5,
                on_undersampled='silent'),
    }
    called, failed, unavailable, seconds = [], {}, {}, {}
    for name, fn in calls.items():
        t0 = time.perf_counter()
        try:
            fn()
            called.append(name)
        except ImportError as exc:
            msg = f'{type(exc).__name__}: {str(exc)[:160]}'
            if missing_optional_dependency(exc):
                # the ONE optional dependency an entry point may lack on a
                # box (the FGA kernels need numba): skipped and listed (G1)
                unavailable[name] = msg
            else:
                failed[name] = msg               # a broken import (F9)
        except Exception as exc:                     # noqa: BLE001
            failed[name] = f'{type(exc).__name__}: {str(exc)[:160]}'
        seconds[name] = round(time.perf_counter() - t0, 2)
        print(f'{name}: {seconds[name]} s', file=sys.stderr, flush=True)
    k_after_calls = la.numerics_cache_key()
    lookup_errors = {}
    decorated = sorted(_decorated_entries(la, lookup_errors))
    print('JSON:' + json.dumps({
        'k_import': k_import, 'k_all_imported': k_all_imported,
        'k_after_calls': k_after_calls, 'called': called, 'failed': failed,
        'unavailable': unavailable, 'seconds': seconds,
        'decorated': decorated, 'lookup_errors': lookup_errors,
        'skipped': skipped},
        sort_keys=True, default=str))


if __name__ == '__main__':
    main()
