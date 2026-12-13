# validation/pipeline/driver.py -- the five stages, the resume logic, and the
# admissibility banner.
#
# THE STAGES, AND WHY THE BOUNDARIES ARE WHERE THEY ARE
# ----------------------------------------------------
#   decompose  a system -> a BEAM LIST (initial carriers + complex weights).
#   chains     each beam -> the ONE summable plane, independently.  This is
#              the expensive stage (76 % of an order is the fine re-trace,
#              PROBE_SUM_AT_APERTURE S7.1) and it is the one that parallelises
#              trivially, so it is also the one that must be per-beam
#              resumable: a 32-beam run that dies on beam 29 must not re-run
#              28 chains.
#   aggregate  K fields -> ONE field on ONE common carrier, with the Nyquist
#              guard LIVE and an energy ledger per beam.
#   leg        the summed field -> a resolved plan for the exact final leg.
#   readout    that plan -> one Bluestein zoom per frame, plus metrics.
#
# A CHECKPOINT IS A STAGE BOUNDARY, and each artifact carries the full key of
# everything it depends on (see ``artifacts``).  So resume is not "the file
# exists": it is "the file exists AND was produced by this configuration, this
# library and this driver".
#
# COHERENT-SUM ADMISSIBILITY -- READ THIS BEFORE TRUSTING A PISTON COLUMN
# ----------------------------------------------------------------------
# Summing FIELDS across chains needs the per-chain absolute optical path to be
# right.  On a library without ``FIX_TILT_QUADRATIC_OPL_2026_08_11`` it is
# not: PROBE_CHAIN_LADDER_PISTON S3.6 scored the inter-order piston against an
# exact skew ray trace of the same chief ray and found it wrong by 0.050 to
# 0.416 WAVES -- 5x to 42x outside lambda/100 -- reproducibly, and invariant
# under grid, ray lattice and every element-fit lever.  The mechanism (S3.7)
# is a tilt-quadratic obliquity piston the traced element hand-off drops per
# group.
#
# What that does and does not invalidate:
#
#   * ENERGY and ENVELOPE SHAPE per beam are sound, and the beams land on
#     separate frames, so every INTENSITY column of this pipeline (EE, FWHM,
#     window power, crosstalk) is unaffected -- which is exactly why the
#     defect survived every shipped acceptance metric;
#   * the PISTON columns are a measurement of the aggregation only when the
#     chains feeding it carry an absolute path.  Without the fix they measure
#     the aggregation's own contribution ON TOP OF a wrong per-chain constant,
#     so they are recorded and FLAGGED rather than scored.
#
# This driver detects the fix and says so, loudly, once per run.
#
# cp1252-safe ASCII only.
from __future__ import annotations

import os
import time
import warnings
from dataclasses import dataclass, field as _dcfield
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import artifacts as A
from .metrics import (column_doc, compare, ee_column, records_for_disk, spot,
                      wrap_spot_records)
from .sources import (Beam, get_chain_runner, get_decomposer,
                      _readout_grid_from_meta, _resolve_ram_budget)
from .spec import STAGES, PipelineSpec, SpecError, resolve_selection


#: perf/traced-pipeline: share the frame-independent part of the exact final
#: leg between readout frames when their leg calls differ only in the output
#: window (leg.mode='full').  Bit-identical to the per-frame loop; False
#: restores that loop.
READOUT_SHARE_PREFIX = True


class PipelineError(RuntimeError):
    """A run that cannot proceed (as opposed to a config that cannot describe
    one -- that is :class:`~.spec.SpecError`)."""


class ChainWorkerError(PipelineError):
    """A concurrent chain worker PROCESS failed (``chain_workers > 1``): it
    died before it started, did not start within
    ``lumenairy._pool_start.WORKER_START_TIMEOUT_S`` (and was terminated), or
    died while running its chain.  ``record`` is the one record of it (the
    pool, the reason, the child's pid and exit code), also written to the
    run's manifest as ``chain_worker_failure``.  Chains that had already been
    collected keep their checkpoints, so a re-run resumes them; the stage
    itself did not complete.  ``chain_workers=1`` runs the chains in this
    process instead."""

    def __init__(self, message, record):
        super().__init__(message)
        self.record = record


def run_plugin(what: str, fn, *args, **kwargs):
    """Call a registered plug-in (decomposer, chain runner) and REFUSE its
    stage if any instrumented lumenairy call inside it ran without a numerics
    record (``lumenairy.numerics_unrecorded()``), or if what it returns
    carries the "numerics not recorded" mark (refactor 1c, review F4).

    A plug-in may return bare arrays, which carry no mark; the refusal is
    therefore decided from the calls themselves: every top-level
    instrumented call in this thread is collected (``recording_numerics``),
    and an unrecorded one leaves its marker there, also when it was nested in
    a recorded call.  The check runs BEFORE the stage writes anything.  Not
    seen: calls in child PROCESSES the plug-in starts, arrays computed
    unrecorded before the run, and marked data taken through numpy (see
    ``lumenairy.numerics_unrecorded``).  Calls in helper THREADS are seen
    through the process-wide count of unrecorded calls, compared before and
    after the plug-in (re-check R3); an unrecorded call made meanwhile by an
    unrelated thread of the same process refuses the stage too, on the
    safe side."""
    import lumenairy
    from lumenairy import _fingerprint as _fpr
    n_before = _fpr.unrecorded_call_count()
    with lumenairy.recording_numerics() as recs:
        out = fn(*args, **kwargs)
    n_unrec = _fpr.unrecorded_call_count() - n_before
    parts = [out]
    if isinstance(out, tuple) and hasattr(out, '_fields'):   # NamedTuple
        parts += [getattr(out, f) for f in out._fields]
    if (n_unrec or _fpr.contains_unrecorded(recs)
            or _fpr.contains_unrecorded(parts)):
        raise PipelineError(
            f"{what}: an instrumented lumenairy call inside the plug-in ran "
            f"inside lumenairy.numerics_unrecorded() ("
            f"\"{_fpr.NOT_RECORDED}\"), so how this stage's result was "
            f"computed is not recorded.  The staged pipeline does not key or "
            f"cache such a result; refusing the stage before anything is "
            f"written.  Run the plug-in outside the block.")
    err = _fpr.failed_environment(recs)
    if err is None:
        err = _fpr.failed_environment(parts)
    if err is not None:
        raise PipelineError(
            f"{what}: a numerics record made inside the plug-in has an "
            f"environment that failed to build ({err}), so how this stage's "
            f"result was computed is not fully recorded.  The staged pipeline "
            f"does not key or cache such a result; refusing the stage before "
            f"anything is written (re-check R1).")
    return out


# ---------------------------------------------------------------------------
# coherent-sum admissibility
# ---------------------------------------------------------------------------
_PISTON_FIX_MARK = 'FIX_TILT_QUADRATIC_OPL'


def piston_fix_status():
    """``('present'|'absent'|'unknown', detail)`` for the absolute-OPL fix.

    Detected by scanning the SOURCE of the ``_lens_traced`` module that is
    actually imported for the fix's own marker.  A source probe is a blunt
    instrument and is named as such: the fix adds no public symbol, and a
    BEHAVIOURAL probe would cost a ray trace through a tilted group on every
    run.  The real protection is not this function -- it is that every
    artifact this pipeline writes is keyed on a content hash of
    ``lumenairy/**`` (``artifacts.lumenairy_source_sha``), so a library that
    gains the fix mid-campaign orphans every field produced without it instead
    of mixing the two."""
    try:
        from lumenairy.elements import _lens_traced
        path = os.path.abspath(_lens_traced.__file__)
        with open(path, 'r', encoding='utf-8', errors='replace') as fh:
            src = fh.read()
    except Exception as exc:                                  # pragma: no cover
        return 'unknown', f"could not read _lens_traced source: {exc}"
    if _PISTON_FIX_MARK in src:
        return 'present', path
    return 'absent', path


def admissibility_banner(spec: PipelineSpec, log=print) -> Dict[str, Any]:
    """Print, warn, and return the coherent-sum admissibility record."""
    status, detail = piston_fix_status()
    rec = {'piston_fix': status, 'detail': detail,
           'coherent_sum_declared': bool(spec.coherent_sum),
           'piston_columns_valid': status == 'present'}
    bar = '=' * 74
    log(bar)
    log(f"COHERENT-SUM ADMISSIBILITY -- {spec.name}")
    log(bar)
    if status == 'present':
        log("  FIX_TILT_QUADRATIC_OPL is PRESENT in this library: the traced")
        log("  element returns an ABSOLUTE optical path, so the inter-chain")
        log("  piston is a real quantity and a coherent sum is admissible.")
    else:
        msg = (
            "COHERENT-SUM NOT ADMISSIBLE ON THIS LIBRARY.  "
            "FIX_TILT_QUADRATIC_OPL_2026_08_11 (branch fix/tilt-quadratic-opl) "
            "is %s in %s.  Without it the traced element hand-off drops a "
            "tilt-quadratic obliquity piston per group, and the inter-chain "
            "piston at the summable plane is REPRODUCIBLE AND WRONG by "
            "0.050-0.416 waves (5x-42x outside lambda/100), measured against "
            "an exact skew-ray oracle in PROBE_CHAIN_LADDER_PISTON S3.6.  "
            "Every INTENSITY column of this run (EE, FWHM, window power, "
            "crosstalk) is unaffected -- the beams land on separate frames and "
            "the defect is a per-beam constant -- but every PISTON column is "
            "recorded PRE-FIX and must not be scored.  Merge that branch "
            "before using this pipeline for anything phase-sensitive."
            % ('ABSENT' if status == 'absent' else 'UNDETERMINED', detail))
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        for line in ('  !! FIX_TILT_QUADRATIC_OPL IS %s.' % status.upper(),
                     '  !! Inter-chain piston is reproducible and WRONG by',
                     '  !!   0.050-0.416 waves (PROBE_CHAIN_LADDER_PISTON '
                     'S3.6).',
                     '  !! INTENSITY columns are unaffected and are scored.',
                     '  !! PISTON columns are recorded PRE-FIX and FLAGGED.'):
            log(line)
        if spec.coherent_sum:
            log('  !! spec.coherent_sum=True was DECLARED on a library that')
            log('  !!   cannot support it.  The run proceeds -- the sum is')
            log('  !!   still exactly linear and the intensity answer is')
            log('  !!   still right -- but the relative phases between beams')
            log('  !!   are not usable as they stand.')
    log(bar)
    return rec


# ---------------------------------------------------------------------------
# run state
# ---------------------------------------------------------------------------
@dataclass
class RunState:
    spec: PipelineSpec
    workdir: str
    manifest: A.Manifest
    log: Any = print
    beams: List[Beam] = _dcfield(default_factory=list)
    context: Dict[str, Any] = _dcfield(default_factory=dict)
    keys: Dict[str, Any] = _dcfield(default_factory=dict)
    digests: Dict[str, str] = _dcfield(default_factory=dict)
    cache: Dict[str, Any] = _dcfield(default_factory=dict)
    report: Dict[str, Any] = _dcfield(default_factory=dict)

    def path(self, *parts):
        return os.path.join(self.workdir, *parts)

    @property
    def beam_keys(self):
        return [b.key for b in self.beams]

    def beam(self, key):
        for b in self.beams:
            if b.key == key:
                return b
        raise KeyError(key)


def _tag_for(state: RunState) -> str:
    inc = resolve_selection(state.spec.aggregate.include, state.beam_keys,
                            'aggregate.include')
    return A.selection_tag(inc)


# ---------------------------------------------------------------------------
# STAGE 1 -- decompose
# ---------------------------------------------------------------------------
def stage_decompose(state: RunState, force=False):
    spec = state.spec
    key, digest = A.stage_key(spec, 'decompose')
    state.keys['decompose'], state.digests['decompose'] = key, digest
    path = state.path('decompose', 'beams.json')
    hit = None if force else A.read_json(path, key, log=state.log)
    fn = get_decomposer(spec.decompose.kind)
    if hit is not None:
        state.beams = [Beam.from_dict(b) for b in hit['beams']]
        state.log(f"  [decompose] RESUMED {len(state.beams)} beam(s) from "
                  f"{os.path.relpath(path, state.workdir)}")
        state.report['decompose'] = {'resumed': True, **hit['summary']}
        state.cache['context_digest'] = hit['summary'].get('context_digest')
        # The CONTEXT is not checkpointed (it holds arrays); it is rebuilt
        # only when a later stage actually needs it.  See ``ensure_context``.
        return
    t0 = time.perf_counter()
    res = run_plugin(f"decompose {spec.decompose.kind!r}", fn,
                     dict(spec.decompose.params), spec)
    wall = time.perf_counter() - t0
    if not res.beams:
        raise PipelineError(f"decompose {spec.decompose.kind!r} produced no "
                            f"beams.")
    keys = [b.key for b in res.beams]
    if len(set(keys)) != len(keys):
        raise PipelineError(f"decompose {spec.decompose.kind!r} produced "
                            f"duplicate beam keys: {keys}.")
    state.beams = list(res.beams)
    state.context = dict(res.context)
    p_tot = float(sum(abs(b.weight) ** 2 for b in state.beams))
    cdig = context_digest(state.context)
    state.cache['context_digest'] = cdig
    summary = {'n_beams': len(state.beams), 'kind': spec.decompose.kind,
               'sum_abs_weight_sq': p_tot, 'wall': wall,
               'context_digest': cdig, 'producer': A.producer_info()}
    A.write_json(path, {'beams': [b.to_dict() for b in state.beams],
                        'summary': summary}, key)
    state.manifest.record('decompose', digest, wall=wall,
                          n_beams=len(state.beams))
    state.log(f"  [decompose] {len(state.beams)} beam(s) via "
              f"{spec.decompose.kind!r} in {wall:.1f}s; "
              f"sum|a|^2 = {p_tot:.6f}")
    state.report['decompose'] = {'resumed': False, **summary}


def ensure_context(state: RunState):
    """Rebuild the decomposer's context on demand (resume path).

    Cheap by construction: every expensive input a decomposer builds is
    itself cached (``_d_willow_common.chain_a``), and the beam LIST is read from
    the checkpoint rather than recomputed, so the two can never drift."""
    if state.context:
        return state.context
    fn = get_decomposer(state.spec.decompose.kind)
    t0 = time.perf_counter()
    res = run_plugin(f"decompose {state.spec.decompose.kind!r} (context)",
                     fn, dict(state.spec.decompose.params), state.spec)
    have = {b.key for b in state.beams}
    got = {b.key for b in res.beams}
    if have and have != got:
        raise PipelineError(
            f"ensure_context: the decomposer now yields beams {sorted(got)} "
            f"but the checkpoint holds {sorted(have)}.  The key check passed, "
            f"so the spec and the code are unchanged and the DESIGN INPUTS "
            f"moved under the run (a .zmx, a Dammann cache, an order table).  "
            f"Refusing to mix them.")
    check_context_digest(res.context, state.cache.get('context_digest'))
    state.context = dict(res.context)
    state.log(f"  [context] rebuilt in {time.perf_counter() - t0:.1f}s")
    return state.context


def context_digest(ctx) -> str:
    """SHA-256 over the ARRAYS and SCALARS of a decomposer context.

    WHY (perf/traced-pipeline, mesh runner).  The context -- above all the
    launch field at the DOE plane -- is not checkpointed: it is rebuilt from
    its own cache on resume, and the beam KEYS are the only thing
    :func:`ensure_context` used to compare.  A process on another box whose
    launch-field cache misses (a different library hash, a box without numba,
    a different CDGM route) silently REBUILDS the launch field with different
    bits and then carries every chain under the coordinator's keys.  Hashing
    what the chains actually consume closes that: a rebuilt context that is
    not the one the beam table was made with is refused.

    Covered: every top-level ndarray (dtype, shape, bytes) and every
    int/float/str/bool/None (repr).  Objects of other types (the lens group
    list) are NOT covered; they are fixed by the design inputs the launch
    field's own cache key already hashes."""
    import hashlib
    h = hashlib.sha256()
    for k in sorted(ctx):
        v = ctx[k]
        if isinstance(v, np.ndarray):
            a = np.ascontiguousarray(v)
            h.update(f"{k}|nd|{a.dtype.str}|{a.shape}|".encode())
            h.update(a.view(np.uint8).tobytes())
        elif isinstance(v, (bool, int, float, str, type(None),
                            np.floating, np.integer)):
            h.update(f"{k}|s|{v!r}|".encode())
    return h.hexdigest()


def check_context_digest(ctx, expected):
    if expected is None:
        return
    got = context_digest(ctx)
    if got != expected:
        raise PipelineError(
            f"ensure_context: the rebuilt decomposer context (digest "
            f"{got[:16]}) is NOT the one the beam table was produced with "
            f"(digest {expected[:16]}).  The spec, the library and the "
            f"pipeline all hash equal, so an input outside them moved: on a "
            f"mesh worker this is almost always a launch-field cache that "
            f"missed and was rebuilt under a different environment (no numba, "
            f"a different glass route, a different library tree).  Chains "
            f"computed on it would wear the coordinator's keys while "
            f"propagating a different field, so this refuses.  Make the "
            f"launch-field cache file available to this process, or run the "
            f"chains where it was built.")


# ---------------------------------------------------------------------------
# STAGE 2 -- chains
# ---------------------------------------------------------------------------
def _chain_paths(state: RunState, key: str):
    return (state.path('chains', f'{key}.zarr'),
            state.path('chains', f'{key}.json'),
            state.path('chains', f'{key}_ref.npy'))


def _chain_key(spec, beam, up):
    return A.stage_key(spec, 'chains', upstream=up,
                       extra={'beam': beam.key,
                              'weight': [beam.weight.real, beam.weight.imag],
                              'frame_centre': list(beam.frame_centre),
                              'payload': beam.payload})


def compute_one_chain(spec, workdir, beam, key, context, log=print):
    """Run ONE beam's chain and write its artifacts (field, meta, tile).

    The body of the serial chains loop, factored out unchanged so the serial
    path and the concurrent worker execute literally the same code."""
    runner = get_chain_runner(spec.chain.kind)
    fz = os.path.join(workdir, 'chains', f'{beam.key}.zarr')
    fj = os.path.join(workdir, 'chains', f'{beam.key}.json')
    fr = os.path.join(workdir, 'chains', f'{beam.key}_ref.npy')
    t0 = time.perf_counter()
    out = run_plugin(f"chain {spec.chain.kind!r} beam {beam.key!r}", runner,
                     beam, context, spec)
    # every artifact of this chain is checked BEFORE the first is written
    # (review F4: the zarr used to land before write_json refused the meta)
    A.refuse_unrecorded([out.field, out.meta],
                        f"chain {beam.key!r} artifacts")
    A.save_field(fz, out.field, key,
                 extra_provenance={'beam': beam.key,
                                   'stage': 'chains',
                                   'pipeline': spec.name})
    m = dict(out.meta)
    m['stage_wall'] = time.perf_counter() - t0
    m['peak_wset_gb'], m['peak_commit_gb'] = A.peak_rss_gb()
    m['has_reference_tile'] = out.reference_tile is not None
    if out.reference_tile is not None:
        A.save_npy_atomic(fr, out.reference_tile)
        m['reference_tile_power'] = float(
            (np.abs(out.reference_tile) ** 2).sum()) * \
            float(spec.readout.dx_out) ** 2
    # ENERGY LEDGER, per beam and at the plane the sum is taken on: the
    # power the chain reports at its own exit stage against the power
    # actually integrated on the returned grid.  The probe measured this
    # ratio at 1.000000000 for every order; a run whose beams do not is a
    # run whose seam moved.
    if m.get('power_exit'):
        m['power_ratio_field_over_exit'] = (m['power_field']
                                            / m['power_exit'])
    m['producer'] = A.producer_info()
    A.write_json(fj, m, key)
    log(f"  [chains] {beam.label} done in "
        f"{m['stage_wall']:.1f}s  dx_ap "
        f"{m['dx_ap'] * 1e6:.4f} um  N {m['n_ap']}  R_out "
        f"{m['R_out'] * 1e3:.6f} mm  origin "
        f"({m['grid_origin'][0] * 1e3:+.4f},"
        f"{m['grid_origin'][1] * 1e3:+.4f}) mm"
        + (f"  P/P_exit "
           f"{m['power_ratio_field_over_exit']:.9f}"
           if 'power_ratio_field_over_exit' in m else '')
        + f"  peak {m['peak_wset_gb']:.1f} GB")
    return m


# ---- concurrent chain workers ------------------------------------------------
_WORKER_CTX: Dict[str, Any] = {}


def _chain_worker_init(lib_file, pipe_file, modules, ctx_digest):
    """Spawn-worker initializer.

    FIRST binds ``lumenairy`` and ``pipeline`` to the very files the parent
    imported (asserted), THEN imports every module that registered the
    decomposer / chain runner this spec names (a registration made inside a
    caller's ``main()`` is invisible to a fresh interpreter otherwise).  The
    order matters: design scaffolding modules insert OTHER library trees at
    the front of ``sys.path`` when imported, and a worker that let them
    choose its ``lumenairy`` would compute under a different library while
    writing the parent's key (the worker re-derives and compares the key as
    a second line of defence)."""
    import importlib
    import sys as _sys
    lib_root = os.path.dirname(os.path.dirname(lib_file))
    pipe_root = os.path.dirname(os.path.dirname(pipe_file))
    for p in (pipe_root, lib_root):
        if p in _sys.path:
            _sys.path.remove(p)
        _sys.path.insert(0, p)
    import lumenairy as _la
    import pipeline as _pp
    for mod, want in ((_la, lib_file), (_pp, pipe_file)):
        got = os.path.abspath(mod.__file__)
        if os.path.normcase(got) != os.path.normcase(want):
            raise PipelineError(
                f"chain worker imported {mod.__name__} from {got}, not from "
                f"the parent's {want}; refusing to compute under a different "
                f"tree.")
    for name, path in modules:
        if name in _sys.modules:
            continue
        if name != '_pipeline_main_registrant':
            try:
                importlib.import_module(name)
                continue
            except ImportError:
                if not path:
                    raise
        import importlib.util as _ilu
        spec_ = _ilu.spec_from_file_location(name, path)
        mod = _ilu.module_from_spec(spec_)
        _sys.modules[name] = mod
        spec_.loader.exec_module(mod)
    _WORKER_CTX.clear()
    _WORKER_CTX['digest'] = ctx_digest


def _chain_worker(spec_dict, workdir, beam_dict, key):
    from .spec import PipelineSpec as _PS
    spec = _PS.from_dict(spec_dict)
    beam = Beam.from_dict(beam_dict)
    mine, _d = _chain_key(spec, beam, A.decompose_lineage_digest(spec))
    if A.key_blob(mine) != A.key_blob(key):
        raise PipelineError(
            f"chain worker: the key re-derived in this process for beam "
            f"{beam.key!r} differs from the parent's; parent -> worker: "
            + '; '.join(A.key_differences(key, mine))
            + ".  Refusing.")
    if 'context' not in _WORKER_CTX:
        res = run_plugin(f"decompose {spec.decompose.kind!r} (worker)",
                         get_decomposer(spec.decompose.kind),
                         dict(spec.decompose.params), spec)
        check_context_digest(res.context, _WORKER_CTX.get('digest'))
        if beam.key not in {b.key for b in res.beams}:
            raise PipelineError(f"chain worker: beam {beam.key!r} is not in "
                                f"the rebuilt decomposition.")
        _WORKER_CTX['context'] = dict(res.context)
    return compute_one_chain(spec, workdir, beam, key, _WORKER_CTX['context'],
                             log=lambda s: print(s, flush=True))


def _registration_modules(spec):
    """``(module name, file path)`` for the code that registered this spec's
    decomposer and chain runner.  A module run as ``__main__`` is re-loaded
    under a private name from its file."""
    import sys as _sys
    out = []
    for fn in (get_decomposer(spec.decompose.kind),
               get_chain_runner(spec.chain.kind)):
        mname = getattr(fn, '__module__', None)
        if not mname or mname.startswith('pipeline'):
            continue
        mod = _sys.modules.get(mname)
        path = getattr(mod, '__file__', None)
        if mname == '__main__':
            out.append(('_pipeline_main_registrant', path))
        else:
            out.append((mname, path))
    return out


def _run_chains_concurrently(state, todo, nw, ctx_digest):
    import multiprocessing as _mp
    import sys as _sys
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import lumenairy as _la
    import pipeline as _pp
    spec = state.spec
    mods = _registration_modules(spec)
    lib_file = os.path.abspath(_la.__file__)
    pipe_file = os.path.abspath(_pp.__file__)
    state.log(f"  [chains] {len(todo)} chain(s) on {nw} concurrent worker "
              f"process(es)")
    results = {}
    from concurrent.futures.process import BrokenProcessPool

    from lumenairy import _pool_start as _ps
    # BOUNDED START (s1-pool-start): every worker start is supervised -- a
    # worker that dies before reading its spawn payload is detected within
    # 0.05 s, one alive that has not read it is terminated after
    # ``lumenairy._pool_start.WORKER_START_TIMEOUT_S`` -- and the payload here
    # (~3.0 KB) sits only ~1 KB under Windows' spawn-pipe buffer, past which an
    # unguarded start to a dead child blocks forever.  The payload being under
    # the child's 8 KB first read, the child has read all of it BEFORE spawn
    # imports its ``__main__``: the limit covers interpreter start-up and that
    # read only.  A death during the ``__main__`` import or the unpickling is
    # still caught by the executor (BrokenProcessPool); a worker that hangs
    # ALIVE there is not bounded by the limit.  A broken pool is raised as
    # ChainWorkerError (a PipelineError), not as a bare BrokenProcessPool.
    ctx = _ps.guarded_context(_mp.get_context('spawn'))
    # A spawned child inherits the parent's sys.path and unpickles this
    # module's worker functions by NAME before any initializer runs, so the
    # trees the parent actually imported go first for the pool's lifetime.
    saved = list(_sys.path)
    roots = [os.path.dirname(os.path.dirname(lib_file)),
             os.path.dirname(os.path.dirname(pipe_file))]
    _sys.path[:] = roots + [p for p in saved if p not in roots]
    # Likewise the BLAS thread-count variables: a worker sizes its BLAS pool
    # from the environment it is spawned with and keys that configuration,
    # so for the pool's lifetime the variables are put back to what THIS
    # process read at import (a script or a test module may have changed
    # them since), and the worker re-derives the parent's key because it
    # runs the parent's configuration.  (The library itself no longer writes
    # its capture into the environment at import -- refactor 1b review,
    # condition 5i.)
    from lumenairy import _fingerprint as _F
    saved_env = {v: os.environ.get(v) for v in _F._BLAS_THREAD_ENV_VARS}
    _conf = _F._BLAS_THREADS_CONFIGURED
    for v in _F._BLAS_THREAD_ENV_VARS:
        if isinstance(_conf, dict) and v in _conf:
            os.environ[v] = _conf[v]
        else:
            os.environ.pop(v, None)
    # ONE CHAIN PER WORKER PROCESS where the interpreter can do it: each chain
    # then starts from a fresh process, so the memory one chain leaves behind
    # (allocator caches, plan / kernel caches) is returned to the OS before
    # the next chain starts, and the peak working set a chain records is its
    # own rather than the worker's high-water mark over every chain it ran.
    # ``max_tasks_per_child`` is Python 3.11+ (concurrent.futures; 3.10
    # raises TypeError on the keyword).  On 3.10 the workers are REUSED
    # across chains: the results are the same (each chain is computed by
    # ``compute_one_chain`` from its own inputs, exactly as the serial path
    # computes every chain in ONE process, and a worker keeps only the
    # decomposition context, which every chain of a run shares), but a
    # chain's recorded peak may include an earlier chain's, and the memory an
    # earlier chain left resident is not released until the pool closes.
    pool_kw = ({'max_tasks_per_child': 1}
               if _sys.version_info >= (3, 11) else {})
    try:
        with ProcessPoolExecutor(max_workers=nw, mp_context=ctx,
                                 initializer=_chain_worker_init,
                                 initargs=(lib_file, pipe_file, mods,
                                           ctx_digest),
                                 **pool_kw) as ex:
            futs = {}
            for beam, key, _digest in todo:
                state.log(f"  [chains] {beam.label} ({beam.key}) -> worker")
                futs[ex.submit(_chain_worker, spec.to_dict(), state.workdir,
                               beam.to_dict(), key)] = beam
            for f in as_completed(futs):
                b = futs[f]
                results[b.key] = f.result()
                state.log(f"  [chains] {b.label} collected "
                          f"({results[b.key]['stage_wall']:.1f}s, peak "
                          f"{results[b.key]['peak_wset_gb']:.1f} GB)")
    except BrokenProcessPool as exc:
        # A worker PROCESS failed (its own exceptions arrive through
        # ``f.result()`` unchanged).  ONE record: the manifest, the log line
        # and the error carry the same dict.
        rec = _ps.failure_record(ctx, exc, pool='chain_workers',
                                 path='raised', workers=nw)
        rec['chains_collected'] = sorted(results)
        rec['at'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        what = _ps.describe(rec)
        state.log(f"  [chains] WORKER FAILURE: {what}")
        state.manifest.doc['chain_worker_failure'] = rec
        state.manifest.save()
        raise ChainWorkerError(
            f"chains: {what} (chain_workers={nw}); {len(results)} of "
            f"{len(todo)} chain(s) had been collected and keep their "
            f"checkpoints.  Re-run to resume the rest, or pass "
            f"chain_workers=1 to run them in this process.", rec) from exc
    finally:
        _sys.path[:] = saved
        for v, val in saved_env.items():
            if val is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = val
    return results


def stage_chains(state: RunState, force=False):
    spec = state.spec
    # PER-BEAM artifacts hang off the decompose LINEAGE, not off the decompose
    # stage digest, so adding or dropping a sibling beam does not orphan the
    # ones that did not change.  See artifacts.decompose_lineage_digest.
    up = A.decompose_lineage_digest(spec)
    done, ran = 0, 0
    t_stage = time.perf_counter()
    per_beam: Dict[str, Any] = {}
    subset = state.cache.get('chain_subset')
    todo = []
    for beam in state.beams:
        key, digest = _chain_key(spec, beam, up)
        fz, fj, fr = _chain_paths(state, beam.key)
        meta = None if force else A.read_json(fj, key, log=state.log)
        if meta is not None:
            # CONTENT, not presence.  The stored power is compared against
            # the power re-integrated off the checkpoint; a partial store
            # reads as zeros in the missing block and would otherwise resume
            # as if it were whole (VERIFY_ARCHITECTURE P0-3).
            ok, why = A.field_is_complete(fz, meta.get('power_field'))
            if ok:
                per_beam[beam.key] = {**meta, 'resumed': True,
                                      'key': digest,
                                      'resume_check': why}
                done += 1
                continue
            if A.field_exists(fz):
                state.log(f"  [chains] {beam.label} ({beam.key}) checkpoint "
                          f"REJECTED and will be recomputed: {why}")
        if subset is not None and beam.key not in subset:
            continue
        todo.append((beam, key, digest))

    nw = int(state.cache.get('chain_workers') or 1)
    if nw > 1 and len(todo) > 1:
        # CONCURRENT CHAINS (perf/traced-pipeline).  Each chain is
        # independent, so running several at once is pure scheduling: every
        # chain runs the SAME code on the SAME inputs in its own fresh
        # process (``_chain_worker``) and writes the SAME artifacts under the
        # SAME key.  Measured on the benchmark: bit-identical aperture fields
        # and frames against the serial loop.  Memory is the limit -- each
        # process holds a whole chain's working set -- so the caller chooses
        # the width (see the performance report for measured per-chain peaks).
        ctx_digest = state.cache.get('context_digest')
        if ctx_digest is None:
            ctx_digest = context_digest(ensure_context(state))
        results = _run_chains_concurrently(state, todo, nw, ctx_digest)
        for beam, key, digest in todo:
            m = results[beam.key]
            per_beam[beam.key] = {**m, 'resumed': False, 'key': digest}
            ran += 1
    else:
        for beam, key, digest in todo:
            state.log(f"  [chains] {beam.label} ({beam.key}) ...")
            m = compute_one_chain(spec, state.workdir, beam, key,
                                  ensure_context(state), log=state.log)
            per_beam[beam.key] = {**m, 'resumed': False, 'key': digest}
            ran += 1
    # Every chain this process was asked for is now present, on whichever
    # path (concurrent, serial, or all resumed): a chain-worker failure
    # record left by an earlier attempt is not this run's.
    if state.manifest.doc.pop('chain_worker_failure', None) is not None:
        state.manifest.save()
    missing = [b.key for b in state.beams if b.key not in per_beam]
    if missing:
        # Only reachable with a chain subset (a mesh worker).  The stage is
        # then deliberately INCOMPLETE and must not feed an aggregate.
        state.cache['chain_meta'] = per_beam
        state.report['chains'] = {'ran': ran, 'resumed': done,
                                  'wall': time.perf_counter() - t_stage,
                                  'incomplete': missing, 'beams': per_beam}
        state.log(f"  [chains] SUBSET run: {ran} run, {done} present, "
                  f"{len(missing)} left to other workers")
        return
    wall = time.perf_counter() - t_stage
    # The stage's own digest is the digest of the SET, so a downstream stage
    # is orphaned when any beam changes -- including a beam being added.
    _skey, sdig = A.stage_key(spec, 'chains', upstream=up,
                              extra={'beams': sorted(
                                  (k, v['key']) for k, v in per_beam.items())})
    state.digests['chains'] = sdig
    state.cache['chain_meta'] = per_beam
    state.manifest.record('chains', sdig, wall=wall, ran=ran, resumed=done,
                          n_beams=len(state.beams))
    state.log(f"  [chains] {ran} run, {done} resumed, {wall:.1f}s")
    state.report['chains'] = {'ran': ran, 'resumed': done, 'wall': wall,
                              'beams': per_beam}


def chain_meta(state: RunState, key: str) -> Dict[str, Any]:
    cm = state.cache.get('chain_meta')
    if cm and key in cm:
        return cm[key]
    _k, _d = None, None
    fj = _chain_paths(state, key)[1]
    if not os.path.exists(fj):
        raise PipelineError(f"chain artifact for beam {key!r} is missing "
                            f"({fj}); run the 'chains' stage.")
    import json as _json
    with open(fj, 'r', encoding='cp1252') as fh:
        return _json.load(fh)['payload']


# ---------------------------------------------------------------------------
# STAGE 3 -- aggregate
# ---------------------------------------------------------------------------
def stage_aggregate(state: RunState, force=False):
    from lumenairy.propagators.carrier_field import (CarrierSpec, FieldGrid,
                                                     aggregate)
    spec = state.spec
    ags = spec.aggregate
    inc = resolve_selection(ags.include, state.beam_keys, 'aggregate.include')
    tag = A.selection_tag(inc)
    up = state.digests['chains']
    key, digest = A.stage_key(spec, 'aggregate', upstream=up,
                              extra={'include': inc, 'tag': tag})
    state.keys['aggregate'], state.digests['aggregate'] = key, digest
    fz = state.path('aggregate', tag, 'summed.zarr')
    fj = state.path('aggregate', tag, 'ledger.json')
    state.cache['agg_tag'] = tag
    state.cache['agg_include'] = inc
    hit = None if force else A.read_json(fj, key, log=state.log)
    if hit is not None:
        # Content, not presence -- see stage_chains (P0-3).  The ledger
        # already records the summed field's own power.
        ok, why = A.field_is_complete(fz, hit.get('summed_power'))
        if ok:
            state.log(f"  [aggregate] RESUMED {tag} ({len(inc)} beam(s))")
            state.report['aggregate'] = {'resumed': True, **hit}
            return
        if A.field_exists(fz):
            state.log(f"  [aggregate] checkpoint REJECTED and will be "
                      f"recomputed: {why}")

    # THE COMMON CARRIER.  One sphere for the whole fan, taken from a NAMED
    # beam rather than averaged, because at a shared back aperture the
    # paraxial closure is order-independent (design willow measures R_out =
    # -7.712425 mm for every order) and a mean would hide a design where it is
    # not.  The pipeline CHECKS that rather than assuming it.
    ref_key = ags.reference_beam or inc[0]
    if ref_key not in state.beam_keys:
        raise SpecError(f"aggregate.reference_beam={ref_key!r} is not a beam "
                        f"key ({state.beam_keys}).")
    R_c = float(chain_meta(state, ref_key)['R_out'])
    spread = [(k, float(chain_meta(state, k)['R_out'])) for k in inc]
    worst = max(abs(r / R_c - 1.0) for _k, r in spread)
    if worst > 1e-6:
        warnings.warn(
            f"aggregate: the beams do NOT share one exit sphere -- R_out "
            f"spreads by {worst:.3e} relative across {len(inc)} beam(s) "
            f"(reference {ref_key!r} at {R_c * 1e3:.6f} mm; extremes "
            f"{min(r for _k, r in spread) * 1e3:.6f} .. "
            f"{max(r for _k, r in spread) * 1e3:.6f} mm).  A single common "
            f"carrier is then an APPROXIMATION: the residual quadratic each "
            f"beam carries against it is real curvature, not a re-reference, "
            f"and PROBE_SUM_AT_APERTURE's S9 names that case as untested "
            f"(the mean sphere plus a per-beam residual quadratic is what it "
            f"needs).  The Nyquist guard will bind harder; the answer is not "
            f"guaranteed.", RuntimeWarning, stacklevel=2)
    car_c = CarrierSpec(R=R_c, centre=(0.0, 0.0), tilt=(0.0, 0.0), piston=0.0)
    grid_c = FieldGrid((ags.n_common, ags.n_common), ags.dx_common,
                       origin=ags.origin)

    bs = max(1, int(ags.batch_size))
    nbatch = (len(inc) + bs - 1) // bs
    state.log(f"  [aggregate] {tag}: {len(inc)} beam(s) onto "
              f"{ags.n_common}^2 at dx {ags.dx_common * 1e6:.4f} um "
              f"(window {ags.n_common * ags.dx_common * 1e3:.4f} mm), "
              f"R_c {R_c * 1e3:.6f} mm, {nbatch} batch(es) of <= {bs}"
              + ("  [ONE aggregate() call -- bit-identical to the "
                 "un-batched primitive]" if nbatch == 1 else ""))
    t0 = time.perf_counter()
    acc = None
    rows: List[Dict[str, Any]] = []
    for b0 in range(0, len(inc), bs):
        chunk = inc[b0:b0 + bs]
        fields, ws = [], []
        for k in chunk:
            bkey, _bd = A.stage_key(
                spec, 'chains', upstream=A.decompose_lineage_digest(spec),
                extra={'beam': k,
                       'weight': [state.beam(k).weight.real,
                                  state.beam(k).weight.imag],
                       'frame_centre': list(state.beam(k).frame_centre),
                       'payload': state.beam(k).payload})
            f = A.load_field(_chain_paths(state, k)[0], bkey)
            if f is None:
                raise PipelineError(
                    f"aggregate: the chain checkpoint for beam {k!r} is "
                    f"missing or was produced by a different configuration.  "
                    f"Re-run the 'chains' stage.")
            fields.append(f)
            ws.append(state.beam(k).weight if ags.weights == 'decompose'
                      else 1.0 + 0.0j)
        res = aggregate(fields, car_c, grid_c, weights=ws,
                        support_frac=ags.support_frac,
                        nyquist_margin=ags.nyquist_margin,
                        on_nyquist=ags.on_nyquist, on_window=ags.on_window,
                        bandlimit=ags.bandlimit,
                        on_source_window=ags.on_source_window,
                        pad_source=ags.pad_source)
        del fields
        for k, r in zip(chunk, res.ledger.rows):
            rows.append({'beam': k, **{f: getattr(r, f) for f in r._fields}})
        if acc is None:
            acc = res.field                     # ONE batch: take it whole, so
        else:                                   # the single-batch case is
            # In-place add (frozen-safe: CarrierField mutation is deprecated by
            # WP-A6 / C5 and the class freezes in 5.48); bit-identical to the
            # rebinding form and to aggregate().
            np.add(acc.envelope, res.field.envelope, out=acc.envelope)
        del res
    wall = time.perf_counter() - t0
    p_src = float(sum(r['power_source'] for r in rows))
    p_com = float(sum(r['power_on_common'] for r in rows))
    ledger = {
        'tag': tag, 'include': inc, 'reference_beam': ref_key, 'R_c': R_c,
        'dx_common': ags.dx_common, 'n_common': ags.n_common,
        'origin': list(ags.origin), 'n_batches': nbatch, 'batch_size': bs,
        'rows': rows, 'power_source_total': p_src,
        'power_on_common_total': p_com,
        'power_out_of_window_total': p_src - p_com,
        'frac_out_of_window_total': ((p_src - p_com) / p_src if p_src else 0.0),
        'worst_containment_margin': float(min(r['containment_margin']
                                              for r in rows)),
        'worst_nyquist_margin': float(min(r['nyquist_margin'] for r in rows)),
        'R_out_spread_rel': worst, 'wall': wall,
        'peak_wset_gb': A.peak_rss_gb()[0],
        'summed_power': acc.power()}
    A.refuse_unrecorded([acc, ledger], 'aggregate artifacts')
    A.save_field(fz, acc, key, extra_provenance={
        'stage': 'aggregate', 'tag': tag, 'include': inc,
        'pipeline': spec.name})
    A.write_json(fj, ledger, key)
    state.manifest.record('aggregate', digest, wall=wall, tag=tag,
                          n_included=len(inc))
    state.cache['summed'] = acc
    for r in rows:
        state.log(f"    {r['beam']:>8s}  P_src {r['power_source']:.6e}  "
                  f"P_common {r['power_on_common']:.6e}  out-of-window "
                  f"{r['frac_out_of_window']:.3e}  support "
                  f"{r['support_radius'] * 1e3:.4f} mm  nyquist "
                  f"{r['nyquist_margin']:.3f}x ({r['binding_term']})  "
                  f"containment {r['containment_margin'] * 1e3:+.4f} mm")
    state.log(f"  [aggregate] {wall:.1f}s; worst Nyquist margin "
              f"{ledger['worst_nyquist_margin']:.3f}x, worst containment "
              f"{ledger['worst_containment_margin'] * 1e3:+.4f} mm")
    state.report['aggregate'] = {'resumed': False, **ledger}


def load_summed(state: RunState):
    if 'summed' in state.cache:
        return state.cache['summed']
    tag = state.cache.get('agg_tag') or _tag_for(state)
    f = A.load_field(state.path('aggregate', tag, 'summed.zarr'),
                     state.keys['aggregate'])
    if f is None:
        raise PipelineError(f"the aggregate checkpoint for {tag!r} is missing "
                            f"or stale; run the 'aggregate' stage.")
    state.cache['summed'] = f
    return f


# ---------------------------------------------------------------------------
# STAGE 4 -- the single leg (plan)
# ---------------------------------------------------------------------------
#: How far (metres) a beam's recorded target plane may sit from the leg's
#: distance before the run is refused.  Both are written by the same code
#: from the same float in the shipped specs (JSON round-trips a float
#: exactly), so this only has to absorb a hand-typed decimal.
TARGET_PLANE_TOL = 1e-12


def _check_target_plane(state: RunState):
    """Refuse a run whose beams were PLACED for a different plane than the
    one the leg propagates to.

    THE ONE PLACE this is checked.  A decomposer that places a frame does it
    at a plane: ``beam.frame_centre`` (the chief-ray prediction, snapped) and
    ``beam.payload['chief_exact']`` (the exact skew-ray landing) are both
    computed at a distance past the last group, which the decomposer records
    as ``payload['target_plane_distance']`` (metres, measured like
    ``leg.distance``, from the summable plane).  If the leg propagates to
    another plane, every frame window and every chief-centred disc is in the
    wrong place, so the run is refused here, before the leg plan, rather
    than read out.  A beam without the key is not checked (its frame centre
    rests on the spec, as before) and its chief-centred columns are NaN
    (``_chief_ray_offset``)."""
    d_leg = float(state.spec.leg.distance)
    bad = []
    for b in state.beams:
        t = (b.payload or {}).get('target_plane_distance')
        if t is None:
            continue
        if not abs(float(t) - d_leg) <= TARGET_PLANE_TOL:
            bad.append((b.key, float(t)))
    if bad:
        raise PipelineError(
            f"leg.distance = {d_leg!r} m, but {len(bad)} beam(s) were placed "
            f"(frame centre and exact chief-ray landing) for another plane: "
            + ', '.join(f"{k} at {t!r} m" for k, t in bad[:8])
            + (' ...' if len(bad) > 8 else '')
            + f".  The readout windows and the chief-centred enclosed energy "
            f"would sit at the wrong place.  Re-run the decomposer for the "
            f"leg's plane, or set leg.distance to the plane the beams were "
            f"traced to (tolerance {TARGET_PLANE_TOL:g} m).")


def stage_leg(state: RunState, force=False):
    from lumenairy.propagators.carrier import _envelope_amp_radius
    spec = state.spec
    lg = spec.leg
    _check_target_plane(state)
    tag = state.cache.get('agg_tag') or _tag_for(state)
    frames = resolve_selection(spec.readout.frames, state.beam_keys,
                               'readout.frames')
    key, digest = A.stage_key(spec, 'leg', upstream=state.digests['aggregate'],
                              extra={'tag': tag, 'frames': frames})
    state.keys['leg'], state.digests['leg'] = key, digest
    fj = state.path('aggregate', tag, f'leg_{lg.mode}.json')
    hit = None if force else A.read_json(fj, key, log=state.log)
    if hit is not None:
        state.cache['leg_plan'] = hit
        state.log(f"  [leg] RESUMED plan ({lg.mode}) for {len(frames)} "
                  f"frame(s)")
        state.report['leg'] = {'resumed': True, **hit}
        return
    t0 = time.perf_counter()
    fsum = load_summed(state)
    ox, oy = fsum.grid.origin
    dx_c = fsum.grid.dx
    # The full field is what the exact leg takes (it references the sphere
    # itself); build it ONCE here and hand it to the readout in-process.
    full = fsum.full_field()
    state.cache['summed_full'] = full
    plan = {'mode': lg.mode, 'tag': tag, 'R_c': float(fsum.carrier.R),
            'dx_c': float(dx_c), 'n_c': int(fsum.grid.shape[-1]),
            'origin': [float(ox), float(oy)],
            'distance': float(lg.distance), 'frames': {}}
    if (lg.mode == 'crop'
            and (float(lg.window_factor) != float(spec.chain.window_factor)
                 or int(lg.n_fine_cap) != int(spec.chain.n_fine_cap))):
        warnings.warn(
            f"leg.mode='crop' is the LIKE-FOR-LIKE variant: its window and "
            f"internal fine grid are meant to be the ones the shipped "
            f"per-order readout used, which are sized from the CHAIN's "
            f"window_factor ({spec.chain.window_factor}) and n_fine_cap "
            f"({spec.chain.n_fine_cap}).  This spec sizes the leg from "
            f"{lg.window_factor} / {lg.n_fine_cap} instead, so the per-frame "
            f"comparison against the shipped path is no longer like for like "
            f"-- a different window carries a different halo, which moves the "
            f"field relative L2 by more than the aggregation does "
            f"(PROBE_SUM_AT_APERTURE S5: 2.8e-05 crop vs 7.3e-04 full).",
            RuntimeWarning, stacklevel=2)
    for k in frames:
        m = chain_meta(state, k)
        ch = (float(m['chief_exit'][0]), float(m['chief_exit'][1]))
        cen = (ch[0] - ox, ch[1] - oy)
        beam = state.beam(k)
        co = (float(beam.frame_centre[0]) - ox,
              float(beam.frame_centre[1]) - oy)
        if lg.mode == 'crop':
            g = _readout_grid_from_meta(m, spec.wavelength, lg.window_factor,
                                        lg.n_fine_cap)
            w_sum = float(_envelope_amp_radius(full, dx_c, dx_c, centre=cen))
            plan['frames'][k] = {
                'centre': list(cen), 'centre_out': list(co),
                'N_fine': int(g['n_fine']),
                'window_factor': float(g['win'] / w_sum),
                'win': float(g['win']), 'dx_fine': float(g['dx_fine']),
                'n_crop': int(g['n_crop']), 'w_armA': float(g['w_amp']),
                'w_sum': w_sum}
        else:
            # 'full': one leg on the WHOLE summed aperture at the common
            # pitch.  window_factor = 1e6 is the probe's own spelling of "the
            # crop is the entire grid" (the readout clamps n_crop to N), and
            # it is kept literally so this mode reproduces the probe's `full`
            # tables rather than merely matching their intent.
            plan['frames'][k] = {
                'centre': [0.0, 0.0], 'centre_out': list(co),
                'N_fine': int(fsum.grid.shape[-1]), 'window_factor': 1e6,
                'win': float(fsum.grid.shape[-1] * dx_c),
                'dx_fine': float(dx_c),
                'n_crop': int(fsum.grid.shape[-1]),
                'w_armA': float(m['w_amp']),
                'w_sum': float(_envelope_amp_radius(full, dx_c, dx_c,
                                                    centre=cen))}
    plan['wall'] = time.perf_counter() - t0
    A.write_json(fj, plan, key)
    state.cache['leg_plan'] = plan
    state.manifest.record('leg', digest, wall=plan['wall'], mode=lg.mode,
                          n_frames=len(frames))
    for k, p in plan['frames'].items():
        state.log(f"    {k:>8s}  win {p['win'] * 1e3:.6f} mm  n_fine "
                  f"{p['N_fine']}  dx_fine {p['dx_fine'] * 1e6:.10f} um  "
                  f"centre ({p['centre'][0] * 1e3:+.4f},"
                  f"{p['centre'][1] * 1e3:+.4f}) mm")
    state.log(f"  [leg] plan ({lg.mode}) for {len(frames)} frame(s) in "
              f"{plan['wall']:.1f}s")
    state.report['leg'] = {'resumed': False, **plan}


# ---------------------------------------------------------------------------
# STAGE 5 -- the per-frame readout plan
# ---------------------------------------------------------------------------
def _launched_power(state: RunState, key: str):
    """``(P_frame, P_reference, source)``: the power LAUNCHED into beam
    ``key``, the denominator of the ``ee_frac_of_launched_*`` columns.

    It is the chain artifact's ``power_launched`` (the runner's own integral
    sum |E|^2 dx^2 of the launch field it handed the chain, unweighted)
    times the beam's |weight|^2 -- the weight the SUMMED field gave the beam
    (``aggregate.weights``: the decomposer's weight, or 1) for the frame, and
    the decomposer's weight for the shipped per-order reference tile (which
    the runner always weights).  ``None`` when the chain artifact records no
    launched power; the columns are then NaN, with this reason."""
    m = chain_meta(state, key)
    p = m.get('power_launched')
    src = m.get('power_launched_source') or (
        f"chain {m.get('runner', '?')!r} records no power_launched")
    if p is None:
        return None, None, src
    beam = state.beam(key)
    w_ref = beam.weight
    w_sum = (beam.weight if state.spec.aggregate.weights == 'decompose'
             else 1.0 + 0.0j)
    src = (f"{src}; times |weight|^2 = {abs(w_sum) ** 2:.9g} "
           f"(aggregate.weights={state.spec.aggregate.weights!r})")
    return (float(p) * abs(w_sum) ** 2, float(p) * abs(w_ref) ** 2, src)


def _chief_ray_offset(beam: Beam):
    """``((dx, dy) | None, source)``: the EXACT chief-ray landing relative to
    the frame's centre pixel, in metres.

    The landing is ``beam.payload['chief_exact']`` -- the decomposer's exact
    skew-ray trace of the beam's chief ray to the target plane (lab metres;
    the shipped decomposers trace it through the post-DOE prescription to the
    trailing distance the leg propagates).  The frame's centre pixel sits at
    ``beam.frame_centre`` (lab), so the offset is their difference.  A beam
    without that key gets ``None`` and its ``*_about_chief_*`` columns are
    NaN: the frame centre and the peak are NOT substituted (the frame centre
    is the snapped PARAXIAL prediction, and the peak is what the column
    exists to be independent of).

    The landing must also say WHICH plane it is at
    (``payload['target_plane_distance']``); ``_check_target_plane`` has
    already refused the run if that is not the leg's plane, and a landing
    without it is not used."""
    ce = (beam.payload or {}).get('chief_exact')
    if ce is None:
        return None, ("beam payload has no 'chief_exact' (the decomposer "
                      "recorded no exact chief-ray landing)")
    if (beam.payload or {}).get('target_plane_distance') is None:
        return None, ("beam payload has 'chief_exact' but no "
                      "'target_plane_distance', so the plane of the landing "
                      "cannot be checked against leg.distance")
    try:
        x, y = float(ce[0]), float(ce[1])
    except (TypeError, ValueError, IndexError):
        return None, (f"beam payload 'chief_exact'={ce!r} is not an (x, y) "
                      f"pair")
    return ((x - beam.frame_centre[0], y - beam.frame_centre[1]),
            "beam.payload['chief_exact'] (exact skew-ray landing at the "
            "target plane, from the decomposer; plane checked against "
            "leg.distance) minus beam.frame_centre")

def stage_readout(state: RunState, force=False):
    from lumenairy.propagators.carrier import (
        carrier_referenced_exact_focus_readout)
    spec = state.spec
    ro, lg = spec.readout, spec.leg
    tag = state.cache.get('agg_tag') or _tag_for(state)
    frames = resolve_selection(ro.frames, state.beam_keys, 'readout.frames')
    key, digest = A.stage_key(spec, 'readout', upstream=state.digests['leg'],
                              extra={'tag': tag, 'frames': frames})
    state.keys['readout'], state.digests['readout'] = key, digest
    out_dir = state.path('readout', f'{tag}__{lg.mode}')
    fj = os.path.join(out_dir, 'metrics.json')
    fn = os.path.join(out_dir, 'frames.npz')
    hit = None if force else A.read_json(fj, key, log=state.log)
    if hit is not None and (os.path.exists(fn) or not ro.save_frames):
        state.log(f"  [readout] RESUMED {len(frames)} frame(s) ({lg.mode})")
        # The spot records come back as SpotMetrics, so a deprecated column
        # read off a resumed run is recorded exactly as off a fresh one.
        hit = {**hit, 'rows': wrap_spot_records(hit.get('rows', {}))}
        state.report['readout'] = {'resumed': True, **hit}
        return
    plan = state.cache.get('leg_plan')
    if plan is None:
        raise PipelineError("readout: no leg plan in this process and none "
                            "cached; run the 'leg' stage.")
    full = state.cache.get('summed_full')
    if full is None:
        full = load_summed(state).full_field()
        state.cache['summed_full'] = full
    ramb = _resolve_ram_budget(lg.ram_budget)
    t_stage = time.perf_counter()
    out: Dict[str, np.ndarray] = {}
    rows: Dict[str, Any] = {}

    def _frame_kw(p):
        kw = dict(dx_out=float(ro.dx_out), N_out=int(ro.n_out),
                  tilt=(0.0, 0.0), centre=tuple(p['centre']),
                  centre_out=tuple(p['centre_out']),
                  N_fine=int(p['N_fine']),
                  window_factor=float(p['window_factor']),
                  on_ram_cap=lg.on_ram_cap, on_replica=lg.on_replica,
                  on_readout_window=lg.on_readout_window,
                  on_n_fine_cap=lg.on_n_fine_cap)
        if ramb is not None:
            kw['ram_budget'] = ramb
        return kw

    # SHARED PREFIX (perf/traced-pipeline).  When every frame's leg call
    # differs ONLY in its output window -- always true of leg.mode='full',
    # where each frame propagates the whole summed aperture -- the sphere
    # reference, the reconstruction, the forward FFT and the transfer
    # function are identical work repeated once per frame.  They are done
    # once by carrier_referenced_exact_focus_readout_frames, which runs the
    # very same operations and is pinned BIT-IDENTICAL to the per-frame call
    # (tests/unit/test_perf_traced_readout_frames.py).  Set
    # READOUT_SHARE_PREFIX = False for the per-frame loop.
    shared: Dict[str, np.ndarray] = {}
    t_shared = 0.0
    if READOUT_SHARE_PREFIX and len(frames) > 1:
        kws = {k: _frame_kw(plan['frames'][k]) for k in frames}
        base = {kk: vv for kk, vv in kws[frames[0]].items()
                if kk != 'centre_out'}
        if all({kk: vv for kk, vv in kws[k].items() if kk != 'centre_out'}
               == base for k in frames):
            from lumenairy.propagators.carrier import (
                carrier_referenced_exact_focus_readout_frames)
            t0 = time.perf_counter()
            Fs = carrier_referenced_exact_focus_readout_frames(
                full, float(plan['R_c']), float(lg.distance),
                float(spec.wavelength), float(plan['dx_c']),
                centres_out=[kws[k]['centre_out'] for k in frames], **base)
            t_shared = time.perf_counter() - t0
            # A frame whose window holds no measured sample comes back None
            # from the shared call; it is left to the per-frame call below,
            # which refuses it as it always did.
            shared = {k: F for k, F in zip(frames, Fs) if F is not None}
            del Fs
            state.log(f"  [readout] shared-prefix leg: {len(frames)} "
                      f"window(s) in {t_shared:.1f}s")
    for k in frames:
        p = plan['frames'][k]
        t0 = time.perf_counter()
        if k in shared:
            F = shared.pop(k)
            t_leg = t_shared / len(frames)
        else:
            F = carrier_referenced_exact_focus_readout(
                full, float(plan['R_c']), float(lg.distance),
                float(spec.wavelength), float(plan['dx_c']), **_frame_kw(p))
            t_leg = time.perf_counter() - t0
        row: Dict[str, Any] = {'t_leg': t_leg,
                               'leg_shared_prefix': bool(t_shared)}
        if ro.metrics:
            lp, lp_ref, lp_src = _launched_power(state, k)
            off, off_src = _chief_ray_offset(state.beam(k))
            row['spot'] = spot(F, ro.dx_out, ro.ee_radii,
                               launched_power=lp, launched_power_source=lp_src,
                               chief_ray_offset=off, chief_ray_source=off_src)
            fr = _chain_paths(state, k)[2]
            if os.path.exists(fr):
                ref = np.load(fr)
                row['vs_reference'] = compare(ref, F)
                pr = spot(ref, ro.dx_out, ro.ee_radii,
                          launched_power=lp_ref, launched_power_source=lp_src,
                          chief_ray_offset=off, chief_ray_source=off_src)
                row['reference_spot'] = pr
                row['power_ratio'] = (row['spot']['power'] / pr['power']
                                      if pr['power'] else float('nan'))
                del ref
        rows[k] = row
        if ro.save_frames:
            out[f'f_{k}'] = F
        s = row.get('spot', {})
        r0 = ro.ee_radii[0]
        e_tp = s.get(ee_column(r0, 'tile', 'peak'), float('nan'))
        e_lc = s.get(ee_column(r0, 'launched', 'chief'), float('nan'))
        state.log(f"    {k:>8s}  {t_leg:6.1f}s  FWHM "
                  f"{s.get('fwhm', float('nan')) * 1e6:6.3f} um  EE(r "
                  f"{r0 * 1e6:g} um) of tile about peak {e_tp * 100:8.4f} %, "
                  f"of launched about chief ray {e_lc * 100:8.4f} %  power "
                  f"{s.get('power', float('nan')):.7e}"
                  + (f"  P/P_ref {row['power_ratio']:.7f}  relL2 "
                     f"{row['vs_reference']['rel_l2']:.4e}  piston "
                     f"{row['vs_reference']['piston']:+.3e}"
                     if 'vs_reference' in row else ''))
        del F
    wall = time.perf_counter() - t_stage
    os.makedirs(out_dir, exist_ok=True)
    if ro.save_frames:
        np.savez_compressed(fn, **out)
    payload = {'tag': tag, 'mode': lg.mode, 'frames': frames,
               'included': state.cache.get('agg_include', []),
               'rows': rows, 'wall': wall,
               'peak_wset_gb': A.peak_rss_gb()[0],
               'peak_commit_gb': A.peak_rss_gb()[1],
               'admissibility': state.report.get('admissibility', {}),
               'columns': column_doc(ro.ee_radii)}
    # On disk every spot record also carries its deprecated aliases as plain
    # copies (a raw-JSON reader of 'ee3' keeps working) plus the alias map;
    # in memory the rows stay SpotMetrics, which record an alias read.
    A.write_json(fj, {**payload, 'rows': records_for_disk(rows)}, key)
    state.manifest.record('readout', digest, wall=wall, mode=lg.mode,
                          n_frames=len(frames))
    state.log(f"  [readout] {len(frames)} frame(s) in {wall:.1f}s")
    state.report['readout'] = {'resumed': False, **payload}


_STAGE_FNS = {'decompose': stage_decompose, 'chains': stage_chains,
              'aggregate': stage_aggregate, 'leg': stage_leg,
              'readout': stage_readout}


# ---------------------------------------------------------------------------
# the engine
# ---------------------------------------------------------------------------
def run(spec: PipelineSpec, *, from_stage: Optional[str] = None,
        through: Optional[str] = None, only: Optional[Sequence[str]] = None,
        log=print, chain_workers: int = 1,
        chain_subset: Optional[Sequence[str]] = None) -> RunState:
    """Run the pipeline, resuming every stage whose checkpoint still matches.

    ``from_stage`` forces a RECOMPUTE of that stage and everything after it
    (upstream stages are still resumed -- that is the point of a stage
    boundary).  ``through`` stops after a stage.  ``only`` runs exactly the
    named stages, which is how a long chains stage is farmed out separately
    from the aggregation that consumes it.

    Stages before the first one to be RUN are still visited, because a
    downstream stage's key depends on the upstream digest: skipping a stage
    entirely would mean not knowing what its output was keyed on, and a
    resume that cannot verify its inputs is a resume that can serve someone
    else's field.

    ``chain_workers`` and ``chain_subset`` are SCHEDULING, not configuration
    (perf/traced-pipeline), so they are run arguments rather than spec fields
    and enter no key: ``chain_workers > 1`` runs the missing chains in that
    many concurrent processes (bit-identical artifacts; memory is the limit);
    ``chain_subset`` restricts which missing chains THIS process computes --
    the mesh runner's hook -- and then refuses to go past the chains stage,
    because the set is incomplete by design.
    """
    if chain_subset is not None:
        chain_subset = [str(k) for k in chain_subset]
        if through != 'chains':
            raise SpecError("chain_subset computes PART of the chains stage; "
                            "pass through='chains' (an aggregate of a partial "
                            "chain set is not a result).")
    if int(chain_workers) < 1:
        raise SpecError(f"chain_workers must be >= 1, got {chain_workers!r}.")
    if from_stage is not None and from_stage not in STAGES:
        raise SpecError(f"from_stage={from_stage!r} is not one of {STAGES}.")
    if through is not None and through not in STAGES:
        raise SpecError(f"through={through!r} is not one of {STAGES}.")
    if only is not None:
        bad = [s for s in only if s not in STAGES]
        if bad:
            raise SpecError(f"only={bad!r} are not stages; known {STAGES}.")
    workdir = os.path.abspath(spec.workdir)
    os.makedirs(workdir, exist_ok=True)
    state = RunState(spec=spec, workdir=workdir,
                     manifest=A.Manifest(os.path.join(workdir,
                                                      '_manifest.json')),
                     log=log)
    state.cache['chain_workers'] = int(chain_workers)
    if chain_subset is not None:
        state.cache['chain_subset'] = set(chain_subset)
    log('')
    log('=' * 74)
    log(f"PIPELINE {spec.name}")
    log('=' * 74)
    import lumenairy
    log(f"  library   {lumenairy.__version__} @ "
        f"{os.path.dirname(os.path.abspath(lumenairy.__file__))}")
    log(f"  lib sha   {A.lumenairy_source_sha()[:16]}   pipeline sha "
        f"{A.pipeline_source_sha()[:16]}")
    log(f"  workdir   {workdir}")
    log(f"  decompose {spec.decompose.kind!r}   chain {spec.chain.kind!r} "
        f"-> {spec.chain.plane!r}   leg {spec.leg.mode!r}")
    state.report['admissibility'] = admissibility_banner(spec, log=log)
    # census H6/H7: the run record names every switch, knob and backend the
    # run was computed under (the stage keys carry the result-changing part).
    state.report['numerics_environment'] = lumenairy.numerics_environment()
    log(f"  numerics  key digest "
        f"{A.key_digest(lumenairy.numerics_cache_key())[:16]}   fft "
        f"{state.report['numerics_environment']['fft'].get('configured_2d_backend')}"
        f"   numba {state.report['numerics_environment']['numba_available']}")
    A.write_json(os.path.join(workdir, 'spec.json'), spec.to_dict(),
                 {'kind': 'spec-of-record'})

    i_from = STAGES.index(from_stage) if from_stage else len(STAGES)
    i_through = STAGES.index(through) if through else len(STAGES) - 1
    t_run = time.perf_counter()
    for i, stage in enumerate(STAGES):
        if i > i_through:
            break
        if only is not None and stage not in only:
            # Still VISIT it (resume-only) so downstream keys are known.
            _STAGE_FNS[stage](state, force=False)
            continue
        _STAGE_FNS[stage](state, force=(i >= i_from))
    state.report['wall'] = time.perf_counter() - t_run
    pk, pc = A.peak_rss_gb()
    state.report['peak_wset_gb'], state.report['peak_commit_gb'] = pk, pc
    state.manifest.doc['run'] = {'wall': state.report['wall'],
                                 'peak_wset_gb': pk, 'peak_commit_gb': pc,
                                 'name': spec.name}
    state.manifest.save()
    log(f"  TOTAL {state.report['wall']:.1f}s   peak working set {pk:.2f} GB "
        f"(peak commit {pc:.2f} GB)")
    return state
