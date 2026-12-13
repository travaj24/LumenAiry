"""Refactor 1c, fixes to the G6 review (``REVIEW_S1C_RECORDING.md``).

Each test here FAILS on 043432a6 (the reviewed head) and passes with its fix.
"""
from __future__ import annotations

import copy
import json
import pickle
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy import _fingerprint as F

_WL = 1.31e-6


def _gauss(n=32, dx=8e-6, w=0.05e-3):
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    return np.exp(-(X ** 2 + Y ** 2) / w ** 2).astype(complex)


def _record(fn=None, *a, **k):
    if fn is None:
        fn, a = la.angular_spectrum_propagate, (_gauss(), 1e-3, _WL, 8e-6)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with la.recording_numerics() as recs:
            out = fn(*a, **k)
    return out, recs[-1]


# ---------------------------------------------------------------------------
# F1: a record's environment is frozen -- an edit RAISES; nothing is shared
# mutable state between records
# ---------------------------------------------------------------------------
_FLAG = 'lumenairy.propagators.fft_infra.USE_PYFFTW'


def test_f1_a_record_environment_cannot_be_edited():
    _o, r1 = _record()
    _o, r2 = _record()
    env = r1['environment']
    before = (r2['environment']['flags'][_FLAG],
              r2['environment']['materials']['digest'])
    edits = [
        lambda: env['flags'].__setitem__(_FLAG, 'TAMPERED'),
        lambda: env['materials'].__setitem__('digest', 'TAMPERED'),
        lambda: env['knobs'].update({'fft_threads': -1}),
        lambda: env['flags'].pop(_FLAG),
        lambda: env['arithmetic']['numpy_simd']['baseline'].append('X'),
        lambda: env.__setitem__('host', 'redacted'),
        lambda: env.pop('host'),
        lambda: env['library'].clear(),
    ]
    for edit in edits:
        with pytest.raises(TypeError, match='read-only'):
            edit()
    # nothing moved, in this record, the other record, a later record or a
    # fresh environment
    _o, r3 = _record()
    for env_ in (r1['environment'], r2['environment'], r3['environment'],
                 F.numerics_environment()):
        assert (env_['flags'][_FLAG], env_['materials']['digest']) == before
    # a COPY is the caller's own, mutable; serialisation is unchanged
    mine = copy.deepcopy(r1['environment'])
    mine['flags'][_FLAG] = 'mine'
    assert r1['environment']['flags'][_FLAG] == before[0]
    back = pickle.loads(pickle.dumps(r1))
    back['environment']['host'] = 'x'
    assert json.loads(json.dumps(r1))['environment']['flags'][_FLAG] == \
        before[0]
    assert r1['environment'] == F.numerics_environment()


# ---------------------------------------------------------------------------
# F2: the material digest follows CONTENT, also for a user table value that
# is mutable and edited in place
# ---------------------------------------------------------------------------
def _lens(glass):
    E = _gauss(64, 8e-6, 0.1e-3)
    pr = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass=glass,
                         aperture=1.0e-3)
    return _record(la.apply_real_lens, E, prescription=pr, wavelength=_WL,
                   dx=8e-6)


def test_f2_in_place_edit_of_a_user_table_value_moves_the_record():
    G = la.glass
    name = 'FP-REVIEW-LIST-GLASS'
    coef = [[1.03961212, 0.231792344, 1.01046945],
            [0.00600069867, 0.0200179144, 103.560653]]
    G.SELLMEIER_COEFFICIENTS[name] = coef
    G.GLASS_REGISTRY[name] = '__sellmeier__'
    try:
        k0 = F.numerics_cache_key()['materials']['digest']
        f0, r0 = _lens(name)
        assert r0['environment']['materials']['digest'] == k0  # read now
        _f, r0_late = _lens(name)                 # recorded, read LATE
        coef[0][0] = 1.20                         # edit IN PLACE
        G._invalidate_glass_name(name)
        k1 = F.numerics_cache_key()['materials']['digest']
        f1, r1 = _lens(name)
        assert np.linalg.norm(f1 - f0) > 0.1 * np.linalg.norm(f0)
        assert k1 != k0
        # the record after the edit states the tables that produced it ...
        assert r1['environment']['materials']['digest'] == k1
        # ... and the record taken BEFORE the edit, read after it, still
        # states the call-time tables
        assert r0_late['environment']['materials']['digest'] == k0
    finally:
        G.SELLMEIER_COEFFICIENTS.pop(name, None)
        G.GLASS_REGISTRY.pop(name, None)
        G._invalidate_glass_name(name)


def test_f2_user_registered_values_are_frozen_in_the_snapshot():
    """The immutability pin extended to USER registrations: a mutable value
    a caller puts in a table is held by the record as a frozen copy."""
    G = la.glass
    name = 'FP-REVIEW-LIST-GLASS-2'
    G.SELLMEIER_COEFFICIENTS[name] = [[1.0, 0.2, 1.0], [0.006, 0.02, 100.0]]
    G.GLASS_REGISTRY[name] = '__sellmeier__'
    try:
        snap = F._take_snapshot()
        tabs = dict((t, dict(zip(k, v))) for t, k, v in snap[4][0])
        held = tabs['SELLMEIER_COEFFICIENTS'][name]
        assert held is not G.SELLMEIER_COEFFICIENTS[name]
        assert held == ((1.0, 0.2, 1.0), (0.006, 0.02, 100.0))
        assert all(type(r) is tuple for r in held)
        # the bundled, already-immutable values are held by reference
        bk7 = G.SELLMEIER_COEFFICIENTS['N-BK7']
        assert tabs['SELLMEIER_COEFFICIENTS']['N-BK7'] is bk7
    finally:
        G.SELLMEIER_COEFFICIENTS.pop(name, None)
        G.GLASS_REGISTRY.pop(name, None)
        G._invalidate_glass_name(name)


def test_r1_an_ndarray_table_value_keeps_every_record_environment():
    """Re-check R1: coefficients given as a numpy ARRAY.  The snapshot held a
    fresh read-only copy per call, and comparing two snapshots with ``==``
    compared the arrays elementwise: every later record's environment became
    ``{'error': 'ValueError: The truth value of an array ...'}``.  Arrays are
    now frozen to nested tuples (content, comparable with ``==``), and the
    cache key hashes the same frozen content, so record and key agree."""
    G = la.glass
    name = 'FP-REVIEW-ARRAY-GLASS'
    coef = np.array([[1.03961212, 0.231792344, 1.01046945],
                     [0.00600069867, 0.0200179144, 103.560653]])
    G.SELLMEIER_COEFFICIENTS[name] = coef
    G.GLASS_REGISTRY[name] = '__sellmeier__'
    try:
        k0 = F.numerics_cache_key()['materials']['digest']
        f0, r0 = _lens(name)
        _f, r0b = _lens(name)                     # equal snapshot, read later
        _f, r0_late = _lens(name)                 # recorded, read LATE
        for r in (r0, r0b):
            env = r['environment']
            assert 'error' not in env, env.get('error')
            assert env['materials']['digest'] == k0
        snap = F._take_snapshot()
        tabs = dict((t, dict(zip(k, v))) for t, k, v in snap[4][0])
        held = tabs['SELLMEIER_COEFFICIENTS'][name]
        assert held == tuple(tuple(row) for row in coef.tolist())
        coef[0, 0] = 1.20                         # edit IN PLACE
        G._invalidate_glass_name(name)
        k1 = F.numerics_cache_key()['materials']['digest']
        f1, r1 = _lens(name)
        assert np.linalg.norm(f1 - f0) > 0.1 * np.linalg.norm(f0)
        assert k1 != k0
        assert 'error' not in r1['environment']
        assert r1['environment']['materials']['digest'] == k1
        assert r0_late['environment']['materials']['digest'] == k0
    finally:
        G.SELLMEIER_COEFFICIENTS.pop(name, None)
        G.GLASS_REGISTRY.pop(name, None)
        G._invalidate_glass_name(name)


def test_r1_a_snapshot_comparison_that_raises_counts_as_different():
    """Defence in depth for R1: a value whose ``==`` raises must never turn
    an environment into an error; two such snapshots count as different."""
    class Bad:
        def __eq__(self, other):
            raise ValueError('ambiguous')
        __hash__ = None
    a = (Bad(),)
    assert F._same_snapshot(a, (Bad(),)) is False


# ---------------------------------------------------------------------------
# F3: a NamedTuple result carrying the marker as an ATTRIBUTE is seen
# ---------------------------------------------------------------------------
def _pipeline_artifacts():
    import os
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(la.__file__)))
    pipe = os.path.join(root, 'validation')
    if not os.path.isdir(os.path.join(pipe, 'pipeline')):
        pytest.skip('validation/pipeline not present')
    if pipe not in sys.path:
        sys.path.insert(0, pipe)
    from pipeline import artifacts as A
    return A


def test_f3_namedtuple_results_carrying_the_marker_are_refused(tmp_path):
    from lumenairy.propagators import carrier as C
    E = _gauss(64, 8e-6, 0.1e-3)
    with la.numerics_unrecorded():
        cr = C.propagate_carrier_referenced(E, -0.1, 5e-3, _WL, 8e-6)
    assert isinstance(cr, tuple)                    # a NamedTuple result
    assert F.is_unrecorded(la.numerics_fingerprint(cr))
    assert F.contains_unrecorded(cr)
    assert F.contains_unrecorded({'res': cr})
    assert F.contains_unrecorded([1, (cr,)])
    A = _pipeline_artifacts()
    with pytest.raises(ValueError, match='not recorded'):
        A.write_json(str(tmp_path / 'a.json'), {'result': cr}, {'k': 1})
    assert not (tmp_path / 'a.json').exists()
    # a recorded NamedTuple is not flagged
    rec = C.propagate_carrier_referenced(E, -0.1, 5e-3, _WL, 8e-6)
    assert not F.contains_unrecorded(rec)


# ---------------------------------------------------------------------------
# F4: a refusal that one call can walk around is not a refusal
# ---------------------------------------------------------------------------
def _synthetic_pipeline():
    _pipeline_artifacts()
    # by its PACKAGE name, as pytest imports it: a second copy under the bare
    # name would re-register the synthetic plug-ins against its own counters
    from tests.unit import test_pipeline as T
    from pipeline import driver as PD, sources as PS
    import pipeline as P
    return T, P, PD, PS


def _unrecorded_side_propagation():
    """What a plug-in might do: propagate inside numerics_unrecorded() and
    keep only a bare number from it (bare arrays carry no mark)."""
    E = _gauss(64, 8e-6, 0.1e-3)
    with la.numerics_unrecorded():
        E1 = la.angular_spectrum_propagate(E, 5e-3, _WL, 8e-6)
    return float(np.abs(E1[32, 32]))


def _beams(T):
    return [T._beam_cfg('a', (0.0, 0.0), (0.0, 0.0)),
            T._beam_cfg('b', (3e-5, 0.0))]


def test_f4_a_stage_whose_plugin_ran_unrecorded_is_refused(tmp_path):
    import os
    T, P, PD, PS = _synthetic_pipeline()

    def decomp(params, spec):
        w = _unrecorded_side_propagation()
        p = dict(params)
        p['beams'] = [dict(b, weight=[b['weight'][0] * (1 + 0 * w),
                                      b['weight'][1]])
                      for b in params['beams']]
        return T._synth_decompose(p, spec)

    PS.register_decomposer('f4_unrec_decomp', decomp)
    d = T._spec_dict(str(tmp_path / 'wd'), _beams(T))
    d['decompose']['kind'] = 'f4_unrec_decomp'
    with pytest.raises(PD.PipelineError, match='numerics_unrecorded'):
        PD.run(P.PipelineSpec.from_dict(d), log=lambda *a, **k: None)
    # nothing of the refused stage was written
    assert not os.path.exists(tmp_path / 'wd' / 'decompose' / 'beams.json')


def test_f4_chain_artifacts_are_checked_before_any_write(tmp_path):
    import glob
    T, P, PD, PS = _synthetic_pipeline()

    def chain(beam, context, spec):
        _unrecorded_side_propagation()
        return T._synth_chain(beam, context, spec)

    PS.register_chain_runner('f4_unrec_chain', chain)
    d = T._spec_dict(str(tmp_path / 'wd'), _beams(T))
    d['chain']['kind'] = 'f4_unrec_chain'
    with pytest.raises(PD.PipelineError, match='numerics_unrecorded'):
        PD.run(P.PipelineSpec.from_dict(d), log=lambda *a, **k: None)
    chains = str(tmp_path / 'wd' / 'chains')
    assert not glob.glob(chains + '/*.zarr*'), 'a chain field was written'
    assert not glob.glob(chains + '/*.json')


def test_r3_an_unrecorded_call_in_a_plugin_helper_thread_is_refused(
        tmp_path):
    """Re-check R3 (thread route): the count of unrecorded calls is
    process-wide, so a helper thread the plug-in starts is seen too."""
    import os
    import threading
    T, P, PD, PS = _synthetic_pipeline()

    def decomp(params, spec):
        t = threading.Thread(target=_unrecorded_side_propagation)
        t.start()
        t.join()
        return T._synth_decompose(params, spec)

    PS.register_decomposer('r3_thread_decomp', decomp)
    d = T._spec_dict(str(tmp_path / 'wd'), _beams(T))
    d['decompose']['kind'] = 'r3_thread_decomp'
    before = F.unrecorded_call_count()
    with pytest.raises(PD.PipelineError, match='numerics_unrecorded'):
        PD.run(P.PipelineSpec.from_dict(d), log=lambda *a, **k: None)
    assert F.unrecorded_call_count() == before + 1
    assert not os.path.exists(tmp_path / 'wd' / 'decompose' / 'beams.json')


def _broken_environment(monkeypatch):
    """Make every environment fail to materialise (what R1 did by accident)."""
    def boom(_snap):
        raise RuntimeError('r1-env-boom')
    monkeypatch.setattr(F, '_build_environment', boom)
    monkeypatch.setattr(F, '_MAT_CACHE', None)


def test_r1_a_record_whose_environment_failed_is_not_stored(tmp_path,
                                                            monkeypatch):
    """Re-check R1, the hole it exposed: a record whose environment is an
    error must not be keyed or cached quietly; the refusal names the
    underlying error."""
    _broken_environment(monkeypatch)
    _o, rec = _record()
    assert 'r1-env-boom' in rec['environment']['error']
    assert F.failed_environment(rec) is not None
    assert F.failed_environment({'nested': [rec]}) is not None
    A = _pipeline_artifacts()
    with pytest.raises(ValueError, match='r1-env-boom'):
        A.write_json(str(tmp_path / 'a.json'), {'fp': rec}, {'k': 1})
    assert not (tmp_path / 'a.json').exists()
    monkeypatch.undo()
    _o, ok = _record()
    assert F.failed_environment(ok) is None
    A.write_json(str(tmp_path / 'b.json'), {'fp': ok}, {'k': 1})


def test_r1_a_stage_whose_record_environment_failed_is_refused(tmp_path,
                                                               monkeypatch):
    import os
    T, P, PD, PS = _synthetic_pipeline()

    def decomp(params, spec):
        # a recorded call inside the plug-in whose environment fails to
        # build (read while broken, so the record keeps the error)
        with monkeypatch.context() as m:
            _broken_environment(m)
            _o, rec = _record()
            assert 'error' in rec['environment']
        return T._synth_decompose(params, spec)

    PS.register_decomposer('r1_env_decomp', decomp)
    d = T._spec_dict(str(tmp_path / 'wd'), _beams(T))
    d['decompose']['kind'] = 'r1_env_decomp'
    with pytest.raises(PD.PipelineError, match='r1-env-boom'):
        PD.run(P.PipelineSpec.from_dict(d), log=lambda *a, **k: None)
    assert not os.path.exists(tmp_path / 'wd' / 'decompose' / 'beams.json')


def test_f4_the_mark_propagates_through_consuming_operations(tmp_path):
    import dataclasses
    from lumenairy.propagators import carrier_field as CF
    E = _gauss(64, 8e-6, 0.1e-3)
    g = CF.FieldGrid((64, 64), 8e-6)
    f = CF.CarrierField(envelope=E, grid=g, carrier=CF.CarrierSpec(R=np.inf),
                        wavelength=_WL)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with la.numerics_unrecorded():
            a = CF.re_reference(f, CF.CarrierSpec(R=np.inf), g)
        b = CF.re_reference(a, CF.CarrierSpec(R=np.inf), g)   # recorded
        c = CF.aggregate([f, b], CF.CarrierSpec(R=np.inf), g)
        clean = CF.re_reference(f, CF.CarrierSpec(R=np.inf), g)
    fp_b = la.numerics_fingerprint(b)
    assert 'environment' in fp_b                   # b HAS a full record ...
    assert fp_b['unrecorded_inputs'] == ['field']  # ... saying what it ate
    assert F.contains_unrecorded(b)
    assert b.provenance['numerics'] == F.NOT_RECORDED
    # an operation that is not instrumented keeps the provenance mark
    d = dataclasses.replace(b, envelope=b.envelope * 2)
    assert F.contains_unrecorded(d)
    assert F.contains_unrecorded(c)                 # aggregate ate b
    assert not F.contains_unrecorded(clean)
    A = _pipeline_artifacts()
    for name, obj in (('b', b), ('c', c), ('d', d)):
        with pytest.raises(ValueError, match='not recorded'):
            A.save_field(str(tmp_path / name), obj, {'k': 1})
    A.save_field(str(tmp_path / 'clean'), clean, {'k': 1})   # still stored


# ---------------------------------------------------------------------------
# F5: two different callable glasses must not share a key
# ---------------------------------------------------------------------------
def test_f5_an_anonymous_callable_glass_is_refused_by_the_key():
    G = la.glass
    gname = 'FP-REVIEW-CALLABLE'
    k0 = la.numerics_cache_key()
    try:
        G.GLASS_REGISTRY[gname] = lambda wl: 1.50
        G._invalidate_glass_name(gname)
        with pytest.raises(ValueError, match=gname):
            la.numerics_cache_key()
        # the record never raises; it says the glass is anonymous
        _f, r = _lens(gname)
        cg = r['environment']['materials']['callable_glasses']
        assert cg == {gname: 'anonymous'}
        # with an identity (name + version token) the key is derived, and
        # two versions give two keys
        keys = {}
        for n, ver in ((1.50, 'n1.50'), (1.52, 'n1.52')):
            G.GLASS_REGISTRY[gname] = G.identified_glass(
                (lambda nn: (lambda wl: nn))(n), name='const', version=ver)
            G._invalidate_glass_name(gname)
            keys[ver] = la.numerics_cache_key()
            _f, r = _lens(gname)
            assert r['environment']['materials']['callable_glasses'] == {
                gname: ['const', ver]}
            assert keys[ver]['materials']['callable_glasses'] == {
                gname: ['const', ver]}
        assert keys['n1.50'] != keys['n1.52']
        assert keys['n1.50']['materials']['digest'] != \
            keys['n1.52']['materials']['digest']
    finally:
        G.GLASS_REGISTRY.pop(gname, None)
        G._invalidate_glass_name(gname)
    assert la.numerics_cache_key() == k0
    assert 'callable_glasses' not in k0['materials']   # no callable: no field


# ---------------------------------------------------------------------------
# F7: the history lint finds nothing in _fingerprint.py (its baseline is 0)
# ---------------------------------------------------------------------------
def test_f7_fingerprint_module_has_no_history_lint_hit():
    from tests.unit import test_audit2609_a17_history_lint as HL
    path = __import__('pathlib').Path(F.__file__)
    hits = HL.history_lines(HL._read(path))
    assert hits == [], hits


# ---------------------------------------------------------------------------
# F9: the history probe skips ONLY the one named optional dependency
# ---------------------------------------------------------------------------
def test_f9_probe_skips_only_a_missing_numba():
    from tests.unit import numerics_history_probe as P
    ok = P.missing_optional_dependency
    assert ok(ModuleNotFoundError("No module named 'numba'", name='numba'))
    assert ok(ImportError("apply_real_lens_fga requires the optional 'numba' "
                          "accelerator ..."))
    # a broken lazy import inside an entry point is a FAILURE, not a skip
    assert not ok(ImportError("cannot import name '_x' from "
                              "'lumenairy.propagators.carrier'"))
    assert not ok(ModuleNotFoundError("No module named 'lumenairy.nope'",
                                      name='lumenairy.nope'))
    assert not ok(ModuleNotFoundError("No module named 'jax'", name='jax'))


# ---------------------------------------------------------------------------
# F10: the snapshot holds only scalars, strings and tuples of them; the rest
# is skipped explicitly and listed in the record
# ---------------------------------------------------------------------------
def _snap_flag_values(snap):
    for mn, names, vals in snap[1] + snap[2]:
        yield from ((f'{mn}.{n}', v) for n, v in zip(names, vals))


def _plain(v, depth=0):
    if v is None or isinstance(v, (bool, int, float, complex, str, bytes,
                                   np.generic, np.dtype)):
        return True
    if isinstance(v, type) and issubclass(v, np.generic):
        return True
    return depth == 0 and type(v) is tuple and all(_plain(x, 1) for x in v)


def test_f10_snapshot_holds_only_plain_values_and_lists_the_rest():
    import lumenairy.propagators.asm as ASM
    snap = F._take_snapshot()
    bad = [(q, type(v).__name__) for q, v in _snap_flag_values(snap)
           if not _plain(v)]
    assert not bad, bad[:10]
    name = 'FP_REVIEW_ARRAY_FLAG'
    setattr(ASM, name, np.zeros(3))
    try:
        _o, r1 = _record()
        setattr(ASM, name, np.ones(3))           # rebound between two calls
        _o, r2 = _record()
        for r in (r1, r2):
            env = r['environment']
            assert 'error' not in env, env.get('error')
            skipped = env['snapshot_skipped']
            assert skipped[f'lumenairy.propagators.asm.{name}'] == 'ndarray'
        # what the record says it skipped is exactly what the snapshot
        # left out (the locks, caches and modules of the flag modules)
        assert any(t in ('lock', 'RLock') for t in skipped.values())
    finally:
        delattr(ASM, name)
