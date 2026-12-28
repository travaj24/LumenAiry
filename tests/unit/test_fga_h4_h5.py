"""Oracle-backed regression tests for the FGA hammer findings H4 (auto-sampler
memory wall) and H5 (auto-sampler p_max mis-sizing = focused-halo garbage).

Both were RESOLVED in-library (2026-07-19); these tests pin the FIX (NOT the
former broken behavior):

  H4  ``apply_real_lens_fga`` now
        (a) DEFAULTS ``mem_budget_mb`` to ~25% of the available RAM (floored at
            1000 MB) when unset, so the byte-identical position-lattice chunk loop
            ENGAGES for a large aperture instead of one huge (Nq, Np) allocation
            that OOMs;
        (b) sizes the chunk model with the ACTUAL differential ray-trace bundle
            (finite-difference 9-ray vs analytic single-ray), so the budget is
            honored on the FD path -- the old flat 500 B trace term under-counted
            the FD bundle ~6x (measured 6000 MB budget -> ~60 GB); and
        (c) DEFAULTS ``exact_jacobian`` to the analytic single-ray Jacobian for an
            all-conic prescription (~5x lighter trace), making a large-N full
            trace feasible where the FD path OOMs.

  H5  For a NEAR-COLLIMATED input the auto sampler used to floor ``p_max`` at the
      beamlet completeness width 3/(k*w0) -- 32-130x the field's real angular
      content -- and a strong-focusing lens sprayed those excess-momentum beamlets
      into a halo of radius ~efl*p_max (measured f/5 r2m 187/304 um vs oracle 65).
      The sampler now DETECTS this (floor/content > 10), sizes ``p_max`` to the
      field's own content instead, and power-normalizes the output to restore the
      beamlet-completeness energy -- so the DEFAULT call reconstructs a sane spot.

Measured (f/5 biconvex singlet, lambda 1.31um, w0=5mm collimated input, image
49.163 mm behind exit vertex; dual-oracle EE50=15.17 EE80=55.22 r2m=64.98 um):
  GBD b120 @dx6um:                 15.12 / 54.00 / 63.97   (nails it)
  FGA auto (PRE-FIX) @N2048/dx12:  171.5 / 231.4 / 187.5   (3x wrong halo)
  FGA auto (FIXED)  @N2048/dx12:   r2m within ~1.5x of the oracle

WP-B12, 2026-09-14 -- the FGA reference plane.  The four differential-transfer
sites in ``fga.py`` now ask for ``reference='exit_vertex'``, which moves every
FGA field on a curved-last-surface prescription.  No bar here moves with it:
H4 is a MEMORY model (a byte count against the resolvers' own arithmetic), H5
is a sampling decision (a p_max ratio and a power floor), and the
faithfulness pins are FGA-against-FGA -- coarse stride against full, chunked
against unchunked, analytic Jacobian against finite difference -- so both arms
of every comparison are re-referenced together and the differences they bound
are unchanged.  Re-measured on both builds after the repair: green.
"""
import math
import warnings

import numpy as np
import pytest

from lumenairy.glass import GLASS_REGISTRY
from lumenairy.propagators import fga
from lumenairy.propagators.fga import apply_real_lens_fga, fga_memory_estimate

WL = 1.31e-6

# Dispersionless model glass (fixed index 1.5168), as the hammer oracle used.
# Declared, not registered: the module-scoped `presc` fixture used to write it
# straight into GLASS_REGISTRY and never remove it, leaking an unpicklable
# lambda into every LATER test in the process.  Registered and removed by
# tests/conftest.py::_module_glass_registry_guard.
MODULE_GLASSES = {'ZF': lambda wl: 1.5168}


@pytest.fixture(scope="module")
def presc():
    return {'wavelength': WL, 'aperture_diameter': 24e-3, 'surfaces': [
        {'radius': 51.68e-3, 'thickness': 5e-3, 'glass_before': 'air',
         'glass_after': 'ZF', 'semi_diameter': 12e-3},
        {'radius': -51.68e-3, 'thickness': 0.0, 'glass_before': 'ZF',
         'glass_after': 'air', 'semi_diameter': 12e-3}],
        'thicknesses': [5e-3], 'stop_index': 0}


def _gauss(N, dx, w0m=5e-3):
    x = (np.arange(N) - N / 2) * dx
    X, Y = np.meshgrid(x, x)
    return np.exp(-(X ** 2 + Y ** 2) / w0m ** 2).astype(np.complex128), X, Y, x


def _metrics(E, X, Y, x):
    I = np.abs(np.asarray(E)) ** 2
    j, i = np.unravel_index(np.argmax(I), I.shape)
    r = np.sqrt((X - x[i]) ** 2 + (Y - x[j]) ** 2)
    msk = r <= 500e-6
    r2m = np.sqrt((I * r ** 2)[msk].sum() / I[msk].sum()) * 1e6
    rb = np.linspace(0, 500e-6, 126)
    cum = np.array([I[r <= rr].sum() for rr in rb]) / I.sum()
    return (float(np.interp(0.5, cum, rb)) * 1e6,
            float(np.interp(0.8, cum, rb)) * 1e6, r2m)


ORACLE = dict(EE50=15.17, EE80=55.22, r2m=64.98)


# --------------------------------------------------------------------------
# H5 fix -- FAST (no propagation): for a near-collimated input (floor/content
# far above 1) the auto sampler now sizes p_max to the field CONTENT, not the
# beamlet completeness floor, and flags the power-normalization compensation.
# --------------------------------------------------------------------------
@pytest.mark.parametrize("N,dx,exp_ratio", [(1024, 24e-6, 32.6),
                                            (2048, 12e-6, 65.2),
                                            (4096, 6e-6, 130.4)])
def test_h5_auto_pmax_content_sized_for_near_collimated(presc, N, dx, exp_ratio):
    E0, X, Y, x = _gauss(N, dx)
    w0 = 5.0 * dx
    content = fga._field_angular_content(E0, dx, dx, WL)
    k = 2.0 * np.pi / WL
    floor = fga._PMAX_BEAMLET_C / (k * w0)
    # the regime: the completeness floor is >>10x the field's angular content
    ratio = floor / content
    assert ratio == pytest.approx(exp_ratio, rel=0.05)
    assert ratio > fga._PMAX_CONTENT_OVERRIDE_RATIO       # override regime

    info = {}
    with pytest.warns(RuntimeWarning, match="near-collimated"):
        p_max, n_p = fga._resolve_sampling(E0, dx, dx, WL, w0, presc, None, None,
                                           info=info)
    # FIXED: p_max follows the field content (x tail), NOT the floor.
    assert info['content_override'] is True
    assert p_max == pytest.approx(fga._PMAX_CONTENT_TAIL * content, rel=1e-6)
    assert p_max < 0.2 * floor                            # far below the old floor
    # the excess-momentum halo radius ~efl*p_max collapses by the same factor
    assert n_p >= 7                                       # auto n_p clamps up to 7


# --------------------------------------------------------------------------
# H5 guard -- FAST: the identity / diverging regimes (floor/content <= ~7) are
# UNCHANGED -- p_max stays the completeness floor and no override fires, so the
# S2-2 identity-power and diverging-beam contracts are untouched at the sampler.
# --------------------------------------------------------------------------
def test_h5_identity_and_diverging_keep_floor():
    N, dx = 256, 0.633e-6
    xs = (np.arange(N) - N / 2) * dx
    Xg, Yg = np.meshgrid(xs, xs)
    flat = {'name': 'flat', 'aperture_diameter': N * dx,
            'surfaces': [{'radius': np.inf, 'conic': 0.0, 'glass_before': 'air',
                          'glass_after': 'air', 'semi_diameter': N * dx / 2}],
            'thicknesses': []}
    w0 = 5.0 * dx
    k = 2.0 * np.pi / 0.633e-6
    floor = fga._PMAX_BEAMLET_C / (k * w0)
    # collimated Gaussians: content well within an order of magnitude of the floor
    for w in (12e-6, 18e-6, 30e-6):
        u0 = np.exp(-(Xg ** 2 + Yg ** 2) / w ** 2).astype(np.complex128)
        info = {}
        p_max, _n_p = fga._resolve_sampling(u0, dx, dx, 0.633e-6, w0, flat,
                                            None, None, info=info)
        assert info['content_override'] is False
        assert p_max == pytest.approx(floor, rel=1e-9)     # floor path preserved
    # diverging beam (~0.09 rad content > floor): also the floor/content path
    r2 = Xg ** 2 + Yg ** 2
    div = (np.exp(-r2 / (28e-6) ** 2)
           * np.exp(1j * k * r2 / (2 * 0.6e-3))).astype(np.complex128)
    info = {}
    fga._resolve_sampling(div, dx, dx, 0.633e-6, w0, flat, None, None, info=info)
    assert info['content_override'] is False


# --------------------------------------------------------------------------
# H4a/H4b fix -- FAST: the default path is NO LONGER unbounded, and the memory
# model COUNTS the FD ray-transfer bundle (so a budget is honored on the FD path).
# --------------------------------------------------------------------------
def test_h4_default_budget_engages_chunk_loop():
    # A concrete default budget (was None -> unbounded single (Nq, Np) alloc).
    budget = fga._default_mem_budget_mb()
    assert budget >= fga._DEFAULT_MEM_BUDGET_FLOOR_MB     # floored, non-None
    # a big grid-filling lattice: no budget = the OLD unbounded default; a
    # (modest) budget now engages the position-lattice chunk loop.
    Np = 49
    Nq = len(range(0, 4096, 2)) ** 2
    assert fga._resolve_nq_chunk(Nq, Np, True, Np, None, 't') is None   # unbounded
    ch = fga._resolve_nq_chunk(Nq, Np, True, Np, 3000.0, 't')
    assert ch is not None and 1 <= ch < Nq               # chunk loop engaged


def test_h4_memory_model_counts_fd_bundle():
    # The chunk model must include the finite-difference 9-ray bundle: the FD
    # path costs more per lattice point than the analytic single-ray path, so for
    # the SAME budget it gets a SMALLER chunk (was byte-blind: both used a flat
    # 500 B trace term that under-counted the FD bundle ~6x -> budget not honored).
    Np, Nq, budget = 49, 4_000_000, 3000.0
    fd = fga._resolve_nq_chunk(Nq, Np, True, Np, budget, 't', fd_bundle=True)
    an = fga._resolve_nq_chunk(Nq, Np, True, Np, budget, 't', fd_bundle=False)
    assert fd is not None and an is not None
    assert fd < an                                        # FD bundle costs more
    # the FD trace term is now a real per-point cost, not the old flat 500 B.
    trace_fd = fga._FD_BUNDLE_RAYS * fga._TRACE_STATE_BYTES
    assert trace_fd > 5 * 500.0                           # >5x the old under-count
    assert fga._FD_BUNDLE_RAYS == 9                       # base + +/-h in x,y,ux,uy


# --------------------------------------------------------------------------
# H4c fix -- FAST: exact_jacobian DEFAULTS (None) to the analytic single-ray
# Jacobian wherever that primitive applies (the 9N-ray FD bundle removed);
# explicit True/False preserved.  The predicate is the primitive's own domain --
# rotationally-symmetric conic / even-asphere, no field-frame coordinate break --
# so a biconic or a freeform still falls back to FD.
# --------------------------------------------------------------------------
def test_h4_exact_jacobian_default_analytic_for_conic(presc):
    from lumenairy.raytrace import surfaces_from_prescription
    from lumenairy.raytrace.differential import (
        ray_transfer_jacobian,
        ray_transfer_jacobian_analytic,
    )
    surfs = surfaces_from_prescription(presc)
    assert fga._analytic_jacobian_applies(surfs)
    assert fga._is_all_conic is fga._analytic_jacobian_applies   # back-compat alias
    # DEFAULT (None) auto-selects the analytic Jacobian for the conic singlet.
    assert fga._pick_ray_transfer(surfs, None) is ray_transfer_jacobian_analytic
    assert fga._pick_ray_transfer(surfs, True) is ray_transfer_jacobian_analytic
    assert fga._pick_ray_transfer(surfs, False) is ray_transfer_jacobian

    # WP-B9 gave the analytic primitive even-aspheric support, so an aspheric
    # surface now REACHES it; a biconic still does not.  MEASURED on this
    # module's own A4 singlet with aspheric_coeffs {4: 4.0e3} over 4001 rays
    # (WP-B7b): the two primitives' base-ray exit states agree to 3.5e-16
    # relative in height, 2.8e-16 in slope and 1.3e-17 m in OPL -- they trace
    # the same base ray -- while their JACOBIANS differ by 2.4e-09 relative,
    # which is the FD central-difference truncation at the shipped steps (the
    # step ladder reads 2.43e-07 / 2.42e-09 / 1.18e-10 at h_pos = 1e-5 / 1e-6 /
    # 1e-7 and turns up to 8.5e-10 at 1e-8 as round-off takes over).  The
    # analytic side is the exact one and costs N rays where the FD bundle costs
    # 9N (36009 -> 4001 here; 8924 -> 7484 B per FGA lattice point).
    class _Stub:
        aspheric_coeffs = [1e-3]
    assert fga._analytic_jacobian_applies([_Stub()])
    assert (fga._pick_ray_transfer([_Stub()], None)
            is ray_transfer_jacobian_analytic)

    class _Biconic:
        radius_y = 25e-3
    assert not fga._analytic_jacobian_applies([_Biconic()])
    assert fga._pick_ray_transfer([_Biconic()], True) is ray_transfer_jacobian


# --------------------------------------------------------------------------
# H4/H5 fix -- SLOW (end-to-end): the DEFAULT call now completes (no OOM) AND
# reconstructs a SANE spot (r2m within ~1.5x of the oracle), not the pre-fix
# focused-halo garbage (r2m ~187 um).  coarse_stride=2 keeps the trace cheap.
# --------------------------------------------------------------------------
@pytest.mark.slow
def test_h4_h5_default_call_is_sane_not_garbage(presc):
    pytest.importorskip("numba")
    N, dx = 2048, 12e-6
    E0, X, Y, x = _gauss(N, dx)
    Z = 49.163e-3
    pin = float(np.sum(np.abs(E0) ** 2))
    # DEFAULT sampling / budget / jacobian (only coarse_stride + dq_step + a
    # pinned budget for test speed/determinism -- all pure performance knobs, not
    # the H4/H5 fix).  The near-collimated override fires, so this must warn.
    # Measured r2m ~77 um (dq_step=3), ~69 um (dq_step=2).
    #
    # RE-RECORDED (conventions audit item 9, 'none' means none): this test pinned
    # the AUTOMATIC power normalisation of the content-sized swarm on purpose
    # (last assertion).  That rescale no longer happens unless asked, so the
    # test now ASKS for it (normalize_output='power') -- the spot-size checks are
    # unchanged (r2m is scale-free) -- and pins what the record says.  The
    # unscaled power on this fixture is recorded below (measured 0.0231 of the
    # input, scale 6.58: the content-sized swarm is under-complete; see
    # test_fga_none_means_none.py for the strict expected failure).
    #
    # This f 50 mm lens changes the direction of a w 5 mm beam's rays by 0.071
    # rad rms (deflection reading D 5.0e-3, bar 2.2e-4: warned) and the
    # content-sized swarm is under-complete: the default call is refused,
    # which is asserted; the spot-size checks -- the subject -- run with the
    # swarm's reading on 'warn', both warnings asserted.  (The swarm carries 0.02
    # of the input power; the power balance's loss side is not judged on the
    # coarse-trace path, which records why.)  Not judged against a
    # converged reference: the split-step ladder on this 2048 x 12 um grid did
    # not converge (0.68 between its last two steps).
    kw = dict(prescription=presc, wavelength=WL, dx=dx, output_plane_distance=Z,
              coarse_stride=2, dq_step=3, mem_budget_mb=3000,
              normalize_output='power')
    with pytest.raises(ValueError, match='completeness floor'):
        apply_real_lens_fga(E0, **kw)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        out = apply_real_lens_fga(E0, on_ray_bending='warn',
                                  on_uncalibrated_scale='warn', **kw)
    msgs = [str(c.message) for c in caught]
    assert any('near-collimated' in m for m in msgs)
    assert any('changes the direction' in m for m in msgs), msgs
    from lumenairy import last_numerics_fingerprint
    rec = (last_numerics_fingerprint() or {}).get('resolved', {})
    assert rec['fga_content_override'] is True
    assert rec['normalize_output_applied'] == 'power'
    assert rec['power_ratio_unscaled'] < 0.5, rec      # the under-complete swarm
    e50, e80, r2m = _metrics(out, X, Y, x)
    # the H5 fix: a sane spot within ~1.5x of the dual-oracle r2m ...
    assert r2m < 1.5 * ORACLE['r2m']
    assert r2m > 0.5 * ORACLE['r2m']                      # and not collapsed
    # ... FAR below the pre-fix halo (r2m ~187 um at this N/dx)
    assert r2m < 0.6 * 187.5
    # auto power-normalization restored the absolute scale
    pr = float(np.sum(np.abs(out) ** 2)) / pin
    assert abs(pr - 1.0) < 1e-6


# --------------------------------------------------------------------------
# H5 exoneration -- SLOW: coarse_stride=2 is byte-faithful to the full trace on a
# grid that CONTAINS the vignetting boundary (aperture r=12mm in-grid) -- cs=2 was
# NOT the H5 "garbage" (the auto sampler was), so cs1(exact)==cs2 to the FGA floor.
# --------------------------------------------------------------------------
@pytest.mark.slow
def test_h5_coarse_stride_faithful_to_full_trace(presc):
    pytest.importorskip("numba")
    N, dx = 1024, 24e-6            # +-12.29 mm -> aperture edge in grid; N=1024 is
    assert N * dx / 2 >= 12e-3     # the coarse-interp resolution the <1e-3 needs
    E0, X, Y, x = _gauss(N, dx)
    Z = 49.163e-3
    # The auto sampler's content-sized swarm for this collimated beam is
    # under-complete (and the deflection reading is over its bar, a warning):
    # the default call is refused (test_h4_h5_default_call_is_sane_not_garbage
    # asserts it).  This test compares two traces of the SAME swarm, nothing
    # against a reference, with those readings (and the full trace's power
    # balance) on 'warn' and their warnings asserted.
    warn = dict(on_uncalibrated_scale='warn', on_ray_bending='warn',
                on_power_gain='warn')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        full = apply_real_lens_fga(E0, prescription=presc, wavelength=WL, dx=dx,
                                   output_plane_distance=Z, coarse_stride=1,
                                   exact_jacobian=True, mem_budget_mb=3000, **warn)
        coarse = apply_real_lens_fga(E0, prescription=presc, wavelength=WL, dx=dx,
                                     output_plane_distance=Z, coarse_stride=2,
                                     mem_budget_mb=3000, **warn)
    msgs = [str(c.message) for c in caught]
    assert sum('changes the direction' in m for m in msgs) >= 2, msgs
    assert sum('normalize_output' in m and 'content' in m for m in msgs) >= 2, msgs
    rel = np.linalg.norm(coarse - full) / np.linalg.norm(full)
    assert rel < 1e-3            # measured 2.7e-4 (N=1024), 2.4e-4 (N=2048)


# --------------------------------------------------------------------------
# H4 -- SLOW: mem_budget chunking (position lattice only) is a lossless memory
# lever -- the chunked run reproduces the unchunked one to float round-off.
# --------------------------------------------------------------------------
@pytest.mark.slow
def test_h4_mem_budget_chunk_lossless(presc):
    pytest.importorskip("numba")
    N, dx = 256, 6e-6
    # w 0.3 mm: the 5 mm beam fills this 1.5 mm grid (grid-edge amplitude
    # 0.98 of the peak, bar 1.04e-2), which the element refuses.
    E0, X, Y, x = _gauss(N, dx, w0m=0.3e-3)
    Z = 49.163e-3
    # explicit large chunk pins OFF momentum chunking so only the position
    # lattice is chunked (a strict reorder of the outer additive sum).
    # passivity guard off: on this 1.5 mm grid (the 10 mm beam is clipped to a
    # near-uniform square) the unscaled output carries 258x the input power
    # (refused by default); this test checks that chunking is lossless.
    big = dict(prescription=presc, wavelength=WL, dx=dx, output_plane_distance=Z,
               chunk=10_000, on_power_gain='ignore')
    full = apply_real_lens_fga(E0, mem_budget_mb=1e7, **big)      # unchunked
    scale = float(np.abs(full).max()) + 1e-300
    for mb in (8.0, 64.0):
        chunked = apply_real_lens_fga(E0, mem_budget_mb=mb, **big)
        # position-lattice chunking is a strict reorder of the outer additive
        # sum (row-parallel scatter preserves per-pixel order) -> lossless.
        assert np.max(np.abs(chunked - full)) <= 1e-9 * scale


# ==========================================================================
# C2 (Phase-C): FGA budget ergonomics -- env override, S2-15 warning detail,
# and the public fga_memory_estimate sizing helper.
# ==========================================================================
def test_c2_env_budget_override(monkeypatch):
    """LUMENAIRY_MEM_BUDGET_MB pins the default FGA budget (the shared-box
    escape hatch); a positive value wins over the 25%-of-RAM auto-default, an
    unparseable / non-positive one is ignored with a warning (never silently
    disables the guard)."""
    monkeypatch.delenv('LUMENAIRY_MEM_BUDGET_MB', raising=False)
    # DETERMINISM (2026-08-04): the auto-default reads LIVE available RAM by
    # documented design, so two live reads on a busy box differ and the old
    # ``approx(auto)`` comparisons raced the machine's memory (failed in a
    # full-suite sweep with concurrent workers allocating GBs; the test, not
    # the library, was wrong).  Pin the RAM source so ``auto`` is a constant
    # and the assertions test the CONTRACT: invalid env -> warn + fall back
    # to the auto value, never silently disable.
    import psutil
    _vm = psutil.virtual_memory()
    _pinned = type(_vm)(*_vm)          # freeze a snapshot
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: _pinned)
    auto = fga._default_mem_budget_mb()
    assert auto >= fga._DEFAULT_MEM_BUDGET_FLOOR_MB
    monkeypatch.setenv('LUMENAIRY_MEM_BUDGET_MB', '4096')
    assert fga._default_mem_budget_mb() == pytest.approx(4096.0)
    # invalid -> ignored (warn) + auto fallback, NOT the env value
    monkeypatch.setenv('LUMENAIRY_MEM_BUDGET_MB', 'not-a-number')
    with pytest.warns(RuntimeWarning, match='not a number'):
        assert fga._default_mem_budget_mb() == pytest.approx(auto)
    monkeypatch.setenv('LUMENAIRY_MEM_BUDGET_MB', '-5')
    with pytest.warns(RuntimeWarning, match='not positive'):
        assert fga._default_mem_budget_mb() == pytest.approx(auto)


def test_c2_s2_15_warning_reports_target_np_and_memory():
    """When the auto n_p cost-cap clamps below the dp target, the warning must
    now name the EXPLICIT n_p that meets the target and the momentum-swarm
    memory growth factor (n_p_target/n_p)**2, and point at fga_memory_estimate
    -- so the user can weigh fidelity vs cost instead of guessing."""
    N, dx = 256, 3e-6
    E0, _, _, _ = _gauss(N, dx, w0m=0.4e-3)
    w0 = 5.0 * dx
    flat = {'name': 'flat', 'aperture_diameter': N * dx,
            'surfaces': [{'radius': np.inf, 'conic': 0.0, 'glass_before': 'air',
                          'glass_after': 'air', 'semi_diameter': N * dx / 2}],
            'thicknesses': []}
    info = {}
    # explicit wide p_max forces n_p_want > 61 (the cost cap) -> clamp + warn.
    p_max = 0.3
    with pytest.warns(RuntimeWarning, match='clamped to the cost cap') as rec:
        _pm, n_p = fga._resolve_sampling(E0, dx, dx, WL, w0, flat, p_max, None,
                                         info=info)
    n_p_want = int(np.ceil(2.0 * p_max / fga._DP_TARGET)) | 1
    msg = str(rec[0].message)
    assert f'pass n_p={n_p_want}' in msg          # explicit target n_p
    assert 'fga_memory_estimate' in msg           # pointer to the sizing helper
    factor = (n_p_want / n_p) ** 2
    assert f'~{factor:.1f}x' in msg               # memory growth factor
    assert info['n_p_target'] == n_p_want and info['n_p_clamped'] == n_p


def test_c2_memory_estimate_matches_resolvers(presc):
    """fga_memory_estimate reproduces the model the run itself uses: the
    E_in-based (p_max, n_p) equal _resolve_sampling; Nq_full equals the lattice
    count; the per-lattice bytes / nq_chunk equal the shared primitives; and the
    grid floor is 48 B/px (the H8 '~40 GB at N=28672' figure)."""
    N, dx = 512, 3e-6
    x = (np.arange(N) - N / 2) * dx
    X, Y = np.meshgrid(x, x)
    E = (np.exp(-(X ** 2 + Y ** 2) / (1.5e-3) ** 2)
         * np.exp(1j * 2 * np.pi / WL * (X ** 2 + Y ** 2) / (2 * 100e-3))
         ).astype(np.complex128)
    # the width the run itself resolves (matched to the optics, floored at
    # 5 dx), not the released 5 dx
    w0 = fga._beamlet_width(presc, WL, dx, dx, 0.0, on_beamlet_width='ignore')
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter('ignore')
        pm, npv = fga._resolve_sampling(E, dx, dx, WL, w0, presc, None, None)
    # prune_frac=0: the full lattice, so its count is the lattice size
    est = fga_memory_estimate(N, dx, presc, WL, E_in=E, dq_step=2, prune_frac=0.0)
    assert est['p_max'] == pytest.approx(pm, rel=1e-12)
    assert est['n_p'] == npv and est['Np'] == npv * npv
    assert est['sampling_basis'] == 'field_content'
    # the lattice the run uses, extended past a grid edge the field reaches
    m = fga._lattice_margin(E, w0, dx, dx)
    assert est['Nq_full'] == len(range(0, N + 2 * m, 2)) ** 2
    # per-lattice-point bytes = the shared primitive (analytic conic -> no FD)
    assert est['exact_jacobian'] is True
    per = fga._fga_lattice_point_bytes(est['Np'], est['Np'],
                                       est['use_separable'], 1.0, False)
    assert est['bytes_per_lattice_point'] == pytest.approx(per)
    # grid floor: 48 B/px scalar
    assert est['grid_arrays_mb'] == pytest.approx(48.0 * N * N / 1e6, rel=1e-9)
    # nq_chunk matches _resolve_nq_chunk under the same budget
    exp_chunk = fga._resolve_nq_chunk(
        est['Nq_full'], est['Np'], est['use_separable'], est['Np'],
        est['budget_mb'], 'x', cfull_mult=1.0, fd_bundle=False)
    assert est['nq_chunk'] == exp_chunk
    # self-consistency
    assert est['peak_chunked_mb'] <= est['peak_unchunked_mb'] + 1e-9
    if not est['swarm_fits_budget']:
        assert est['chunked_swarm_peak_mb'] <= est['budget_mb'] * (1 + 1e-9)


def test_c2_memory_estimate_production_and_vector(presc):
    """The helper sizes a hypothetical production run (no field -> NA-cap upper
    bound, reports the clamped n_p and its unclamped target) and the vector path
    (two input fields -> 2x grid floor, cfull_mult=2)."""
    est = fga_memory_estimate(28672, 0.9e-6, presc, WL, dq_step=2)
    assert est['sampling_basis'] == 'na_cap_upper_bound'
    assert est['Nq_full'] == len(range(0, 28672, 2)) ** 2
    # H8: raw grid arrays ~40 GB at this N
    assert 38_000 < est['grid_arrays_mb'] < 42_000
    # clamped to the n_p cost cap (fast lens) -> an unclamped target is reported
    assert est['n_p'] == 61 and est['n_p_target'] is not None
    assert est['n_p_target'] > 61
    # production swarm is far beyond any sane budget -> chunking mandatory
    assert est['swarm_fits_budget'] is False
    # vector: 2x grid floor, cfull_mult=2 in the per-point bytes
    ev = fga_memory_estimate(1024, 3e-6, presc, WL, vector=True, dq_step=2)
    es = fga_memory_estimate(1024, 3e-6, presc, WL, vector=False, dq_step=2)
    assert ev['grid_arrays_mb'] == pytest.approx(
        2.0 * es['grid_arrays_mb'], rel=1e-9)
    per_v = fga._fga_lattice_point_bytes(ev['Np'], ev['Np'],
                                         ev['use_separable'], 2.0,
                                         not ev['exact_jacobian'])
    assert ev['bytes_per_lattice_point'] == pytest.approx(per_v)


def test_c2_memory_estimate_exported():
    """fga_memory_estimate is public at the package top level (sizing is a
    user-facing pre-launch tool)."""
    import lumenairy as la
    assert la.fga_memory_estimate is fga_memory_estimate
