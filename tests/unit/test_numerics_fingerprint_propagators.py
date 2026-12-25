"""Refactor stage 1, package 1c: the propagators that had no numerics record.

Review F11 (``REVIEW_S1A_FINGERPRINT.md``): ``angular_spectrum_propagate``,
``fresnel_propagate``, ``propagate``, ``evaluate`` and the GBD / HFPI entry
points ran without a record, and census H4 names two of their internal
defaults as hazards -- ``evaluate`` hands ``method='asm'`` to a walker whose
own default follows the process-wide knob, and the GBD prescription path
resolves ``direction_sampling='auto'`` / ``per_surface`` internally.  Each test
asserts a record exists, that it states what the call RESOLVED (not only what
it was passed), that the resolution follows the input, and that the returned
value is the undecorated function's value bit for bit.

Would these have caught the gap on the integration base?  There,
``recording_numerics()`` collects nothing for any of these calls, so every
``recs[0]`` below raises IndexError.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy import _fingerprint as F
from lumenairy.propagators import gbd as G, hfpi as HF, system as SYS

_WL = 1.31e-6


def _gauss(n, dx, w, tilt=(0.0, 0.0), curv=None):
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    k = 2 * np.pi / _WL
    E = np.exp(-(X ** 2 + Y ** 2) / w ** 2) * np.exp(
        1j * k * (tilt[0] * X + tilt[1] * Y))
    if curv is not None:
        E = E * np.exp(1j * k * (X ** 2 + Y ** 2) / (2 * curv))
    return E.astype(complex)


@pytest.fixture(scope='module')
def singlet():
    return la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                           aperture=1.6e-3)


def _one(fn, *a, _seen=None, **k):
    """``(result, record)`` of exactly one top-level instrumented call."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        with la.recording_numerics() as recs:
            out = fn(*a, **k)
    if _seen is not None:
        _seen.extend(rec)
    assert len(recs) == 1, [r['entry'] for r in recs]
    return out, recs[0]


# ---------------------------------------------------------------------------
# every new entry point is instrumented and transparent
# ---------------------------------------------------------------------------
_NEW_ENTRIES = (
    (la.angular_spectrum_propagate, 'propagators.asm.angular_spectrum_propagate'),
    (la.fresnel_propagate, 'propagators.fresnel.fresnel_propagate'),
    (la.propagate, 'propagators.dispatch.propagate'),
    (la.evaluate, 'propagators.system.evaluate'),
    (G.propagate_gbd, 'propagators.gbd.propagate_gbd'),
    (G.propagate_gbd_freespace, 'propagators.gbd.propagate_gbd_freespace'),
    (G.propagate_gbd_freespace_spectral,
     'propagators.gbd.propagate_gbd_freespace_spectral'),
    (G.propagate_gbd_freespace_vector,
     'propagators.gbd.propagate_gbd_freespace_vector'),
    (G.propagate_gbd_freespace_csp,
     'propagators.gbd.propagate_gbd_freespace_csp'),
    (G.propagate_gbd_thin_lens, 'propagators.gbd.propagate_gbd_thin_lens'),
    (G.propagate_gbd_through_prescription,
     'propagators.gbd.propagate_gbd_through_prescription'),
    (G.propagate_gbd_vector_through_prescription,
     'propagators.gbd.propagate_gbd_vector_through_prescription'),
    (HF.propagate_hfpi, 'propagators.hfpi.propagate_hfpi'),
    (HF.propagate_hfpi_freespace_aperture,
     'propagators.hfpi.propagate_hfpi_freespace_aperture'),
    (HF.propagate_hfpi_through_prescription,
     'propagators.hfpi.propagate_hfpi_through_prescription'),
)


@pytest.mark.parametrize('fn,entry', _NEW_ENTRIES,
                         ids=[e.rsplit('.', 1)[-1] for _f, e in _NEW_ENTRIES])
def test_entry_point_is_instrumented(fn, entry):
    assert fn._lumenairy_records_numerics == 'lumenairy.' + entry
    assert fn.__wrapped__.__name__ == entry.rsplit('.', 1)[-1]


def _same(a, b):
    if isinstance(a, tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and np.array_equal(a, b)
    return a == b


@pytest.mark.parametrize('case', ['asm', 'asm_rtf', 'fresnel', 'gbd_presc',
                                  'hfpi_presc'])
def test_value_is_the_undecorated_value_bit_for_bit(case, singlet):
    E = _gauss(64, 16e-6, 0.2e-3, tilt=(1e-3, 0.0))
    fn, a, k = {
        'asm': (la.angular_spectrum_propagate, (E, 4e-3, _WL, 16e-6), {}),
        'asm_rtf': (la.angular_spectrum_propagate, (E, 4e-3, _WL, 16e-6),
                    {'return_transfer_function': True}),
        'fresnel': (la.fresnel_propagate, (E, 0.2, _WL, 16e-6), {}),
        'gbd_presc': (G.propagate_gbd_through_prescription,
                      (E, 16e-6, singlet), {'wavelength': _WL,
                                            'sample_step': 4}),
        'hfpi_presc': (HF.propagate_hfpi_through_prescription,
                       (E, 16e-6, singlet),
                       {'wavelength': _WL, 'n_paths': 2000, 'rng': 3,
                        'on_undersampled': 'silent'}),
    }[case]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        got = fn(*a, **k)
        ref = fn.__wrapped__(*a, **k)
    assert type(got) is type(ref)
    assert _same(got, ref)


# ---------------------------------------------------------------------------
# the two record-cost reductions keep the record's content
# ---------------------------------------------------------------------------
def test_array_hash_is_the_digest_of_the_bytes():
    """With hashing opted in, the record hashes through the buffer protocol
    (no copy); the digest must stay the digest of ``tobytes()``, also for a
    strided view."""
    import hashlib
    a = (np.arange(64 * 64) * (1 + 0.5j)).reshape(64, 64)
    with F._hash_arrays_scope(True):
        for x in (a, a[:, ::2], a.T, a.real):
            want = hashlib.sha256(
                np.ascontiguousarray(x).tobytes()).hexdigest()
            assert F.jsonable(x)['sha256_16'] == want[:16]


# ---------------------------------------------------------------------------
# coordinator decision (1c): array CONTENT is not hashed unless asked for
# ---------------------------------------------------------------------------
def test_array_content_not_hashed_by_default():
    """The record describes HOW a result was computed: an array argument is
    recorded by shape and dtype; an array of at most _SMALL_ARRAY elements
    is a parameter and stays inline."""
    assert F.HASH_ARRAYS is False
    E = _gauss(64, 8e-6, 0.1e-3)
    _o, r = _one(la.angular_spectrum_propagate, E, 2e-3, _WL, 8e-6)
    assert r['params']['E_in'] == {'ndarray': [64, 64], 'dtype': 'complex128'}
    assert r['params']['dx'] == 8e-6                 # the pitch is recorded
    small = np.arange(8.0)
    assert F.jsonable(small) == {'ndarray': [8], 'dtype': 'float64',
                                 'values': list(range(8))}


def test_array_hashing_opt_in_scoped_and_process_wide(monkeypatch):
    E = _gauss(64, 8e-6, 0.1e-3)
    want = F.jsonable(E)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with la.recording_numerics(hash_arrays=True) as recs:
            la.angular_spectrum_propagate(E, 2e-3, _WL, 8e-6)
        with la.recording_numerics() as plain:
            la.angular_spectrum_propagate(E, 2e-3, _WL, 8e-6)
    import hashlib
    digest = hashlib.sha256(E.tobytes()).hexdigest()[:16]
    assert recs[0]['params']['E_in']['sha256_16'] == digest
    assert plain[0]['params']['E_in'] == want        # scope restored
    assert 'sha256_16' not in want
    # the process-wide switch, and a block that forces it back off
    monkeypatch.setattr(F, 'HASH_ARRAYS', True)
    _o, r = _one(la.angular_spectrum_propagate, E, 2e-3, _WL, 8e-6)
    assert r['params']['E_in']['sha256_16'] == digest
    with la.recording_numerics(hash_arrays=False) as off:
        la.angular_spectrum_propagate(E, 2e-3, _WL, 8e-6)
    assert 'sha256_16' not in off[0]['params']['E_in']
    # not keyed: it cannot change a result
    monkeypatch.setattr(F, 'HASH_ARRAYS', False)
    k0 = la.numerics_cache_key()
    monkeypatch.setattr(F, 'HASH_ARRAYS', True)
    assert la.numerics_cache_key() == k0
    assert F.flag_tier('HASH_ARRAYS') == 'resources'


def test_material_digest_still_hashes_with_hashing_off(monkeypatch):
    """The material-table digest must see table CONTENT whatever the
    array-hashing setting."""
    import hashlib
    import json
    monkeypatch.setattr(F, 'HASH_ARRAYS', False)
    tabs = {'T': {'g': np.linspace(0.0, 1.0, 100)}}
    monkeypatch.setattr(la.glass, 'material_tables', lambda: tabs)
    F._MATERIAL_CACHE.clear()
    d0 = F._materials(fresh=True)['digest']
    tabs['T']['g'] = np.linspace(0.0, 1.0, 100) * 1.01
    d1 = F._materials(fresh=True)['digest']
    assert d0 != d1
    # Re-check R1: the key hashes the tables as a record's snapshot holds
    # them, an array frozen to the nested tuple of its elements (its full
    # content, not a summary), so a record and the key carry one digest.
    with F._hash_arrays_scope(True):
        frozen = tuple(np.linspace(0, 1, 100).tolist())
        blob = json.dumps(F.jsonable({'T': {'g': frozen}}),
                          sort_keys=True, separators=(',', ':'), default=str)
    assert d0 == hashlib.sha256(blob.encode('utf-8')).hexdigest()
    F._MATERIAL_CACHE.clear()


# ---------------------------------------------------------------------------
# record-cost reductions (1c) keep what the record says
# ---------------------------------------------------------------------------
def _bound(fn, *a, **k):
    sig = F._signature(fn)
    return F._summarise_params_bound(sig, a, k)


def _fast(fn, *a, **k):
    sig = F._signature(fn)
    return F._summarise_params(sig, a, k)


def test_fast_parameter_summary_equals_bind():
    def f(a, b, /, c, d=2, *args, e, g=None, _out=None, **kw):
        pass

    def h(x, y=1, *, z=3):
        pass

    def k(p, q=0, **extra):
        pass

    arr = np.zeros((4, 4))
    cases = [
        (h, (1,), {}), (h, (1, 2), {'z': 5}), (h, (), {'x': 1}),
        (h, (), {}),                                   # partial: x unbound
        (k, (1,), {'zz': 2, 'q': 3, 'aa': arr}), (k, (), {'p': 1}),
        (f, (1, 2, 3), {'e': 4}), (f, (1, 2, 3, 4, 5, 6), {'e': 1}),
        (f, (1, 2), {'c': 3, 'e': 4, '_out': [1], 'x': 9}),
        (la.angular_spectrum_propagate.__wrapped__,
         (arr, 1e-3, 1e-6, 8e-6), {'bandlimit': False}),
    ]
    for fn, a, kw in cases:
        assert _fast(fn, *a, **kw) == _bound(fn, *a, **kw), (fn, a, kw)
        assert list(_fast(fn, *a, **kw)) == list(_bound(fn, *a, **kw))
    # shapes the fast path refuses still bind (or fail) exactly as before
    with pytest.raises(TypeError):
        _bound(h, 1, x=2)
    with pytest.raises(TypeError):
        _fast(h, 1, x=2)
    with pytest.raises(TypeError):
        _fast(h, 1, w=2)


def test_environment_is_reused_until_its_state_moves():
    """The top-level environment is rebuilt only when a flag, knob, material
    table, live BLAS thread count or the pyFFTW probe moves -- and is then
    equal to a fresh build."""
    from lumenairy.elements import _lens_traced as LT
    E = _gauss(32, 8e-6, 0.05e-3)
    call = (la.angular_spectrum_propagate, E, 1e-3, _WL, 8e-6)
    _o, a = _one(*call)
    _o, b = _one(*call)
    assert a['environment'] is not b['environment']        # own dict ...
    assert a['environment']['flags'] is b['environment']['flags']  # reused
    assert b['environment'] == F.numerics_environment()
    key = 'lumenairy.elements._lens_traced.REMAP_STATIONARY_PHASE_LAUNCH'
    old = LT.REMAP_STATIONARY_PHASE_LAUNCH
    try:
        LT.REMAP_STATIONARY_PHASE_LAUNCH = int(old)      # equal, other type
        _o, c = _one(*call)
    finally:
        LT.REMAP_STATIONARY_PHASE_LAUNCH = old
    assert c['environment']['flags'][key] == int(old)
    assert type(c['environment']['flags'][key]) is int
    with la.override(default_wave_propagator='fresnel'):
        _o, d = _one(*call)
    assert d['environment']['knobs']['default_wave_propagator'] == 'fresnel'
    _o, e = _one(*call)
    assert e['environment'] == F.numerics_environment()
    assert e['environment']['knobs']['default_wave_propagator'] == \
        a['environment']['knobs']['default_wave_propagator']


def test_dtype_name_matches_str():
    for dt in (np.complex128, np.complex64, np.float32, '>f8', 'i2',
               [('a', 'f4'), ('b', 'i8')]):
        d = np.dtype(dt)
        assert F.dtype_name(d) == str(d)
        assert F.dtype_name(d) == str(d)                 # cached


def test_era_flags_are_covered_by_the_flag_signature():
    """``era_flags`` are read from the call-time snapshot of the flag
    modules, which is sound only while every era flag is an upper-case
    global of a module in FLAG_MODULES.  The records are read AFTER the flag
    was restored, so this also checks that a late read gives the call-time
    value."""
    from lumenairy.elements import _lens_traced as LT
    from lumenairy.elements import _traced_flags as TF
    for f in TF._TRACED_ERA_FLAGS:
        assert f.module in F.FLAG_MODULES, f.module
        assert f.name.lstrip('_') and f.name.lstrip('_').isupper(), f.name
    E = _gauss(32, 8e-6, 0.05e-3)
    key = 'lumenairy.elements._lens_traced.REMAP_STATIONARY_PHASE_LAUNCH'
    old = LT.REMAP_STATIONARY_PHASE_LAUNCH
    try:
        _o, a = _one(la.angular_spectrum_propagate, E, 1e-3, _WL, 8e-6)
        LT.REMAP_STATIONARY_PHASE_LAUNCH = not old
        _o, b = _one(la.angular_spectrum_propagate, E, 1e-3, _WL, 8e-6)
    finally:
        LT.REMAP_STATIONARY_PHASE_LAUNCH = old
    _o, c = _one(la.angular_spectrum_propagate, E, 1e-3, _WL, 8e-6)
    assert a['environment']['era_flags'][key] is old
    assert b['environment']['era_flags'][key] is (not old)
    assert c['environment']['era_flags'][key] is old
    assert c['environment']['era_flags'] == TF.traced_flag_state()


# ---------------------------------------------------------------------------
# review F6 remainder: the documented limits of the warning capture, pinned
# ---------------------------------------------------------------------------
def _lumenairy_frame(src, **ns):
    """Compile ``def probe(): ...`` with module globals named like a
    lumenairy module, so the hook's caller-module rule admits its frame."""
    g = {'__name__': 'lumenairy._fp_limits_probe', 'np': np,
         'warnings': warnings, **ns}
    exec(compile(src, '<lumenairy._fp_limits_probe>', 'exec'), g)
    return F.records_numerics(entry='lumenairy._fp_limits_probe.probe')(
        g['probe'])


def test_c_level_warnings_are_delivered_but_not_recorded():
    """numpy reports floating-point errors and discarded imaginary parts
    through the C warnings API, which never calls the ``warnings.warn`` the
    hook wraps: delivered to the caller exactly as before, absent from the
    record -- even from a lumenairy frame.  A Python-level warning from the
    same frame is recorded."""
    probe = _lumenairy_frame(
        'def probe():\n'
        '    warnings.warn("python-level probe", RuntimeWarning)\n'
        '    with np.errstate(divide="warn", invalid="warn"):\n'
        '        np.divide(np.ones(2), np.zeros(2))\n'
        '        np.sqrt(-np.ones(2))\n'
        '    a = np.zeros(2)\n'
        '    a[:] = np.ones(2) * (1 + 1j)\n')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        with la.recording_numerics() as recs:
            probe()
    shown = [str(x.message) for x in w]
    assert any('divide by zero' in m for m in shown), shown
    assert any('invalid value' in m for m in shown), shown
    assert any('imaginary part' in m.lower() or 'complex' in m.lower()
               for m in shown), shown
    got = [x['message'] for x in recs[0]['warnings']]
    assert got == ['python-level probe'], got


def test_other_packages_python_level_warnings_are_not_recorded():
    """scipy issues ``LinAlgWarning`` from Python (``warnings.warn`` in
    scipy.linalg); the hook sees it but records only warnings whose issuing
    frame is a lumenairy module."""
    sla = pytest.importorskip('scipy.linalg')
    A = sla.hilbert(14)                    # rcond ~ 1e-19: ill-conditioned
    probe = _lumenairy_frame(
        'def probe():\n'
        '    return sla.solve(A, np.ones(14))\n', sla=sla, A=A)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        with la.recording_numerics() as recs:
            try:
                probe()
            except sla.LinAlgError:
                pass                       # exactly singular on this build
    if not any(issubclass(x.category, sla.LinAlgWarning) for x in w):
        pytest.skip('scipy did not warn on this build')
    assert recs[0]['warnings'] == []


def test_worker_thread_warnings_are_not_recorded():
    """Records are per thread: a lumenairy warning issued in a worker thread
    that an instrumented call started lands in no record."""
    import threading
    issued = threading.Event()

    def worker():
        g = {'__name__': 'lumenairy._fp_limits_probe', 'warnings': warnings}
        exec('warnings.warn("worker-thread probe", RuntimeWarning)', g)
        issued.set()

    probe = _lumenairy_frame(
        'def probe():\n'
        '    t = threading.Thread(target=worker)\n'
        '    t.start()\n'
        '    t.join()\n', threading=threading, worker=worker)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with la.recording_numerics() as recs:
            probe()
    assert issued.is_set()
    assert recs[0]['warnings'] == []


# ---------------------------------------------------------------------------
# free-space kernels
# ---------------------------------------------------------------------------
def test_asm_records_its_resolutions():
    E = _gauss(64, 8e-6, 0.1e-3)
    _o, r = _one(la.angular_spectrum_propagate, E, 2e-3, _WL, 8e-6)
    assert r['entry'].endswith('angular_spectrum_propagate')
    assert r['params']['bandlimit'] is True and r['params']['dy'] is None
    assert r['resolved'] == {'dy': 8e-6, 'backend': 'numpy',
                             'complex_dtype': 'complex128',
                             'transfer_function': 'cached'}
    assert 'environment' in r and r['fft']          # a top-level record
    # the resolution follows the input
    _o, r = _one(la.angular_spectrum_propagate, E.astype(np.complex64), 2e-3,
                 _WL, 8e-6, dy=9e-6, stream_transfer_function=True)
    assert r['resolved']['dy'] == 9e-6
    assert r['resolved']['complex_dtype'] == 'complex64'
    assert r['resolved']['transfer_function'] == 'streamed'
    # a real-valued field is promoted to the library's default complex dtype
    _o, r = _one(la.angular_spectrum_propagate, E.real.copy(), 2e-3, _WL,
                 8e-6)
    assert r['resolved']['complex_dtype'] == str(
        np.dtype(la.get_default_complex_dtype()))


def test_fresnel_records_its_resolutions():
    E = _gauss(64, 8e-6, 0.1e-3)
    _o, r = _one(la.fresnel_propagate, E, 0.2, _WL, 8e-6)
    assert r['resolved'] == {'dy': 8e-6, 'complex_dtype': 'complex128',
                             'backend': 'numpy'}


def test_asm_inside_an_instrumented_element_is_a_child(singlet):
    """A free-space leg run BY an instrumented call is recorded as that
    call's child (no environment), not as a top-level record."""
    E = _gauss(64, 16e-6, 0.3e-3)
    _o, r = _one(la.propagate, E, z=3e-3, wavelength=_WL, dx=16e-6,
                 method='asm')
    kids = [c for c in r['children']
            if c['entry'].endswith('angular_spectrum_propagate')]
    assert len(kids) == 1 and 'environment' not in kids[0]
    assert kids[0]['params']['z'] == 3e-3


# ---------------------------------------------------------------------------
# the dispatcher and evaluate (census H4 / H8)
# ---------------------------------------------------------------------------
def test_propagate_records_the_method_it_resolved():
    E = _gauss(64, 8e-6, 0.1e-3)
    res, r = _one(la.propagate, E, z=1e-4, wavelength=_WL, dx=8e-6)
    assert r['resolved']['method'] == 'asm'
    assert r['resolved']['auto_selected'] is True
    assert r['resolved']['return_contract'] == 'wrapper'
    assert la.numerics_fingerprint(res) is r        # carried by the result
    _o, r = _one(la.propagate, E, z=1e-4, wavelength=_WL, dx=8e-6,
                 method='asm', return_result=False)
    assert r['resolved']['auto_selected'] is False
    assert r['resolved']['return_contract'] == 'native'
    # unset method + a moved library default -> that default (audit W9-8)
    with la.override(default_wave_propagator='fresnel'):
        _o, r = _one(la.propagate, E, z=0.2, wavelength=_WL, dx=8e-6)
    assert r['resolved']['method'] == 'fresnel'
    assert r['resolved']['auto_selected'] is False


def test_evaluate_records_that_it_ignores_the_wave_propagator_knob(singlet):
    """Census H4: ``evaluate`` passes its own ``method='asm'`` where the
    walker's default ``None`` follows ``default_wave_propagator``."""
    src = la.Source(E=_gauss(64, 32e-6, 0.4e-3), dx=32e-6, wavelength=_WL)
    from lumenairy._math.field_resample import policy_scope
    seen = []
    # the 64-sample source is read outside its grid; this test checks the record
    with la.override(default_wave_propagator='fresnel'), policy_scope('warn'):
        _o, r = _one(la.evaluate, singlet, src, _seen=seen)
    assert any(issubclass(m.category, RuntimeWarning)
               and 'OUTSIDE THE SAMPLED FIELD' in str(m.message) for m in seen)
    assert r['resolved']['method'] == 'asm'
    assert r['resolved']['prescription_shape'] == 'factory'
    assert r['resolved']['aperture_elements'] == 0
    assert r['environment']['knobs']['default_wave_propagator'] == 'fresnel'
    sub = [s for s in r['substitutions'] if s['param'] == 'method']
    assert sub and sub[0]['callee'].endswith('propagate_through_system')
    assert sub[0]['callee_default'] is None and sub[0]['used'] == 'asm'
    walker = [c for c in r['children']
              if c['entry'].endswith('propagate_through_system')]
    assert walker and walker[0]['params']['method'] == 'asm'


@pytest.mark.parametrize('edge', [None, 'hard'])
def test_evaluate_records_the_stop_rim_it_resolved(edge, singlet,
                                                   monkeypatch):
    """A Zemax-shape prescription with a STOP emits an aperture element;
    with ``aperture_edge`` unset the rim is ``apply_aperture``'s default."""
    ap = {'type': 'aperture', 'shape': 'circular',
          'params': {'diameter': 1.0e-3}}
    if edge is not None:
        ap['edge'] = edge
    monkeypatch.setattr(SYS, '_prescription_to_elements',
                        lambda p, **k: [dict(ap)])
    src = la.Source(E=_gauss(64, 32e-6, 0.4e-3), dx=32e-6, wavelength=_WL)
    _o, r = _one(la.evaluate, {'elements': [], 'all_thicknesses': []}, src,
                 aperture_edge=edge)
    assert r['resolved']['prescription_shape'] == 'zemax'
    assert r['resolved']['aperture_elements'] == 1
    dft = F.callee_defaults(la.apply_aperture)
    assert r['resolved']['aperture_edge'] == (edge or dft['edge'])
    assert r['resolved']['aperture_edge_samples'] == dft['edge_samples']


# ---------------------------------------------------------------------------
# GBD (census H4: direction_sampling 'auto', per_surface)
# ---------------------------------------------------------------------------
def test_gbd_prescription_records_the_auto_launch_policy(singlet):
    flat = _gauss(48, 20e-6, 0.25e-3)
    diverging = _gauss(48, 20e-6, 0.25e-3, curv=0.05)
    kw = {'wavelength': _WL, 'sample_step': 4}
    _o, r = _one(G.propagate_gbd_through_prescription, flat, 20e-6, singlet,
                 **kw)
    res = r['resolved']
    assert res['direction_sampling_requested'] == 'auto'
    assert res['direction_sampling'] is False
    assert res['angular_spread_rad'] <= res['angular_spread_threshold_rad']
    assert res['per_surface'] is False and res['output_plane'] == 'exit vertex'
    assert res['output_shape'] == [48, 48] and res['output_dx'] == 20e-6
    assert isinstance(res['axial_opl'], float) and res['axial_opl'] > 0
    _o, r = _one(G.propagate_gbd_through_prescription, diverging, 20e-6,
                 singlet, **kw)
    assert r['resolved']['direction_sampling'] is True
    assert r['resolved']['angular_spread_rad'] > \
        r['resolved']['angular_spread_threshold_rad']
    # an explicit choice is recorded as such, with no measurement
    _o, r = _one(G.propagate_gbd_through_prescription, diverging, 20e-6,
                 singlet, direction_sampling=False, per_surface=True, **kw)
    assert r['resolved']['direction_sampling'] is False
    assert 'angular_spread_rad' not in r['resolved']
    assert r['resolved']['per_surface'] is True
    assert r['resolved']['output_plane'] == 'system BFL'
    assert 'axial_opl' not in r['resolved']


def test_gbd_vector_prescription_records_the_shared_launch_policy(singlet):
    E = _gauss(48, 20e-6, 0.25e-3, curv=0.05)
    _o, r = _one(G.propagate_gbd_vector_through_prescription,
                 np.stack([E, 0.2 * E]), 20e-6, singlet, wavelength=_WL,
                 sample_step=4)
    assert r['resolved'] == {'direction_sampling': True, 'sample_step': 4}
    kids = [c for c in r['children']
            if c['entry'].endswith('propagate_gbd_through_prescription')]
    assert len(kids) == 2
    assert all(k['resolved']['direction_sampling'] is True for k in kids)


def test_gbd_freespace_family_records_resolved_defaults():
    E = _gauss(48, 20e-6, 0.2e-3)
    _o, r = _one(G.propagate_gbd_freespace, E, 20e-6, z=4e-3, wavelength=_WL,
                 sample_step=4, dy=22e-6)
    assert r['resolved'] == {'output_shape': [48, 48], 'output_dx': 20e-6,
                             'output_dy': 22e-6}
    # the canonical wrapper nests the kernel
    _o, r = _one(G.propagate_gbd, E, 4e-3, _WL, 20e-6, sample_step=4)
    assert [c['entry'].rsplit('.', 1)[-1] for c in r['children']] == [
        'propagate_gbd_freespace']
    # the longitudinal vector branch reads its settings from **kwargs with
    # its OWN defaults -- recorded, since no signature shows them
    _o, r = _one(G.propagate_gbd_freespace_vector, np.stack([E, 0 * E]),
                 20e-6, z=4e-3, wavelength=_WL, return_longitudinal=True,
                 sample_step=4)
    assert r['resolved'] == {'dy': None, 'waist_factor': 1.0,
                             'sample_step': 4, 'direction_sampling': False,
                             'window': 5.0}
    _o, r = _one(G.propagate_gbd_freespace_csp, E[8:40, 8:40], 20e-6,
                 z=4e-3, wavelength=_WL, sample_step=4)
    assert r['resolved'] == {'dy': 20e-6, 'field_sum': 'dense'}
    _o, r = _one(G.propagate_gbd_thin_lens, E, 20e-6, z_to_lens=1e-3,
                 focal_length=30e-3, z_lens_to_output=20e-3, wavelength=_WL,
                 sample_step=4, output_dx=10e-6)
    assert r['resolved'] == {'output_shape': [48, 48], 'output_dx': 10e-6}
    _o, r = _one(G.propagate_gbd_freespace_spectral, E, 20e-6, z=4e-3,
                 wavelengths=[_WL, 1.55e-6], sample_step=4)
    assert len(r['children']) == 2


# ---------------------------------------------------------------------------
# HFPI
# ---------------------------------------------------------------------------
def test_hfpi_records_estimator_and_diffractors(singlet):
    E = _gauss(48, 20e-6, 0.25e-3)
    _o, r = _one(HF.propagate_hfpi_through_prescription, E, 20e-6, singlet,
                 wavelength=_WL, n_paths=2000, rng=4,
                 on_undersampled='silent')
    res = r['resolved']
    assert res['normalisation'] == 'legacy'        # 'auto', no z_output
    assert res['rng_seeded'] is True
    assert res['output_shape'] == [48, 48]
    assert isinstance(res['diffracting_surfaces'], list)
    assert res['diffracting_surfaces']             # the singlet's apertures
    _o, r = _one(HF.propagate_hfpi_through_prescription, E, 20e-6, singlet,
                 wavelength=_WL, n_paths=2000, diffracting_surfaces=[],
                 on_undersampled='silent')
    assert r['resolved']['diffracting_surfaces'] == []
    assert r['resolved']['rng_seeded'] is False
    _o, r = _one(HF.propagate_hfpi, E, 2e-3, _WL, 20e-6,
                 aperture_radius=0.3e-3, z_aperture_to_output=4e-3,
                 n_paths=2000, rng=1, cone_half_angle=0.05,
                 on_undersampled='silent')
    kid = r['children'][0]
    assert kid['entry'].endswith('propagate_hfpi_freespace_aperture')
    assert kid['resolved'] == {'output_shape': [48, 48], 'output_dx': 20e-6,
                               'rng_seeded': True}


# ---------------------------------------------------------------------------
# coordinator decision (1c): (A) the lazy environment
# ---------------------------------------------------------------------------
def _immutable(v, _d=0) -> bool:
    """A value that cannot change after it was taken: a scalar, a numpy
    scalar or dtype, a numpy scalar TYPE, or a tuple / frozenset of such.
    Functions count (a model glass is recorded by its qualified name)."""
    import types as _types
    if _d > 8:
        return False
    if v is None or isinstance(v, (bool, int, float, complex, str, bytes,
                                   np.generic, np.dtype)):
        return True
    if isinstance(v, type) and issubclass(v, np.generic):
        return True
    if isinstance(v, (_types.FunctionType, _types.BuiltinFunctionType)):
        return True
    if isinstance(v, (tuple, frozenset)):
        return all(_immutable(x, _d + 1) for x in v)
    return False


def _frozen_dict(v) -> bool:
    """A dict the snapshot copied for itself (a frozen snapshot), holding
    only immutable values."""
    return type(v) is dict and all(_immutable(x) for x in v.values())


def _keyed_and_recorded_values():
    """Every value a record's environment is built from, AS A RECORD HOLDS
    IT (the call-time snapshot), cross-checked against the LIVE registries
    so nothing is left out: ``[(label, value), ...]``."""
    from lumenairy import _knobs
    snap = F._take_snapshot()
    _fm, flags, extra, knobs, tables, blas, probe, _sha, _skipped = snap
    out = []
    types = F._flag_types()
    for mn, names, vals in flags + extra:
        for n, v in zip(names, vals):
            if F._scalar_flag(v, types, np):       # what flags/era keep
                out.append((f'flag {mn}.{n}', v))
    assert [n for n, _v in knobs] == list(_knobs._REGISTRY)
    out += [(f'knob {n}', v) for n, v in knobs]
    live = la.glass.material_tables()
    tabs, cached = tables
    assert {t for t, _k, _v in tabs} | {'FIXED_INDEX'} == set(live)
    for tname, keys, vals in tabs:
        assert len(keys) == len(live[tname])
        out += [(f'table {tname}[{k!r}]', v) for k, v in zip(keys, vals)]
    fixed = F._fixed_index_from(
        {t: dict(zip(k, v)) for t, k, v in tabs}, cached)
    assert fixed == live['FIXED_INDEX']
    out += [(f'fixed {k}', v) for k, v in fixed.items()]
    out += [(f'probe {k}', v) for k, v in (probe or {}).items()]
    out += [('blas threads', blas)]
    return out


def test_every_recorded_value_is_immutable():
    """What makes "read late" equal "read at call time": a record holds RAW
    references to these values and serialises them only when read.  Each
    must be immutable (a scalar, a tuple of such) or a frozen snapshot (a
    dict the snapshot copied, of immutable values).  This FAILS if a mutable
    keyed or recorded value is added to any registry."""
    vals = _keyed_and_recorded_values()
    assert len(vals) > 300
    bad = [lab for lab, v in vals if not (_immutable(v) or _frozen_dict(v))]
    assert not bad, ('mutable values a lazy record would read LATE: '
                     + ', '.join(bad[:20]))
    # the flag filter itself admits only immutable types
    assert set(F._flag_types()) <= {bool, int, float, str, type(None), type,
                                    np.dtype}


def test_immutability_check_sees_a_mutable_knob():
    """The enumeration is live: a knob whose value is mutable is caught,
    unless the snapshot freezes it (a flat list becomes a tuple)."""
    from lumenairy import _knobs
    name = 'fp_test_mutable_knob'
    box = {'v': [[1], 2]}                    # a list INSIDE the list
    _knobs.register_knob(name, getter=lambda: box['v'],
                         setter=lambda v: box.update(v=v), doc='test only')
    try:
        bad = [lab for lab, v in _keyed_and_recorded_values()
               if not (_immutable(v) or _frozen_dict(v))]
        assert bad == [f'knob {name}']
        box['v'] = [1, 2]                    # frozen by the snapshot
        assert dict(_keyed_and_recorded_values())[f'knob {name}'] == (1, 2)
    finally:
        _knobs._REGISTRY.pop(name, None)
    assert not _immutable([1]) and not _immutable({'a': 1})
    assert not _immutable(np.zeros(3)) and _immutable((1, 'a', (2.0,)))


def test_record_environment_is_lazy_and_reads_call_time_values():
    from lumenairy.elements import _lens_traced as LT
    E = _gauss(32, 8e-6, 0.05e-3)
    key = 'lumenairy.elements._lens_traced.REMAP_STATIONARY_PHASE_LAUNCH'
    old = LT.REMAP_STATIONARY_PHASE_LAUNCH
    _o, r = _one(la.angular_spectrum_propagate, E, 1e-3, _WL, 8e-6)
    # the eager build, right after the call (built before it, a latch the
    # call fills would make the comparison depend on test order)
    want = F.numerics_environment()
    env = r['environment']
    assert isinstance(env, F._LazyEnvironment) and not env.materialised()
    try:
        LT.REMAP_STATIONARY_PHASE_LAUNCH = not old          # after the call
        with la.override(default_wave_propagator='fresnel'):
            assert env[('flags')][key] is old               # read late
            assert env['knobs']['default_wave_propagator'] == \
                want['knobs']['default_wave_propagator']
    finally:
        LT.REMAP_STATIONARY_PHASE_LAUNCH = old
    assert env.materialised() and env == want


def test_material_table_mutated_after_the_call_does_not_change_the_record():
    from lumenairy import user_library as UL
    from lumenairy.glass import GLASS_REGISTRY, _glass_cache
    name = 'FP-LAZY-FIXED'
    E = _gauss(32, 8e-6, 0.05e-3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        UL.register_fixed_glass(name, 1.50)
    try:
        at_call = F.numerics_environment()['materials']
        _o, r = _one(la.angular_spectrum_propagate, E, 1e-3, _WL, 8e-6)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            UL.register_fixed_glass(name, 1.52)          # mutate the tables
        la.glass.SELLMEIER_COEFFICIENTS['FP-LAZY-EXTRA'] = (1.0, 0.0, 0.0,
                                                            0.0, 0.0, 0.0)
        after = F.numerics_environment()['materials']
        assert after['digest'] != at_call['digest']
        assert r['environment']['materials'] == at_call       # read late
    finally:
        GLASS_REGISTRY.pop(name, None)
        _glass_cache.pop(name, None)
        la.glass.SELLMEIER_COEFFICIENTS.pop('FP-LAZY-EXTRA', None)


def test_lazy_environment_serialises_like_a_dict():
    import copy
    import json
    import pickle
    E = _gauss(32, 8e-6, 0.05e-3)
    want = F.numerics_environment()
    for how in ('json', 'pickle', 'deepcopy', 'dict', 'unpack', 'eq', 'len',
                'iter', 'repr'):
        _o, r = _one(la.angular_spectrum_propagate, E, 1e-3, _WL, 8e-6)
        env = r['environment']
        if how == 'json':
            got = json.loads(json.dumps(r, allow_nan=False))['environment']
            assert got == json.loads(json.dumps(want))
            continue
        if how == 'pickle':
            got = pickle.loads(pickle.dumps(r))['environment']
            assert type(got) is dict and got == want
            continue
        if how == 'deepcopy':
            got = copy.deepcopy(env)
            assert type(got) is dict and got == want
            continue
        if how == 'dict':
            assert dict(env) == want
        elif how == 'unpack':
            assert {**env} == want
        elif how == 'eq':
            assert want == env                    # plain dict on the left
        elif how == 'len':
            assert len(env) == len(want)
        elif how == 'iter':
            assert list(env) == list(want)
        elif how == 'repr':
            assert F._PENDING not in repr(env)
        assert F._PENDING not in env


# ---------------------------------------------------------------------------
# coordinator decision (1c): (C) the explicit opt-out
# ---------------------------------------------------------------------------
def test_unrecorded_results_say_so_and_values_are_unchanged():
    E = _gauss(64, 8e-6, 0.1e-3)
    ref = la.angular_spectrum_propagate.__wrapped__(E, 2e-3, _WL, 8e-6)
    with la.recording_numerics() as recs:
        with la.numerics_unrecorded():
            out = la.angular_spectrum_propagate(E, 2e-3, _WL, 8e-6)
            res = la.propagate(E, z=2e-3, wavelength=_WL, dx=8e-6,
                               method='asm')
    assert np.array_equal(out, ref)
    marker = {'schema': F.SCHEMA,
              'entry': 'lumenairy.propagators.dispatch.propagate',
              'numerics': F.NOT_RECORDED}
    # one marker per TOP-LEVEL call; the ASM nested in propagate adds none
    assert [m['entry'].rsplit('.', 1)[-1] for m in recs] == [
        'angular_spectrum_propagate', 'propagate']
    assert recs[1] == marker
    assert la.numerics_fingerprint(res) == marker     # on the result itself
    assert la.last_numerics_fingerprint() == marker
    assert F.is_unrecorded(marker) and F.contains_unrecorded({'x': [marker]})
    assert np.array_equal(res.field, ref)
    # outside the block, recording resumes
    _o, r = _one(la.angular_spectrum_propagate, E, 2e-3, _WL, 8e-6)
    assert 'environment' in r and not F.is_unrecorded(r)


def test_unrecorded_is_per_thread_and_refuses_a_key():
    import threading
    E = _gauss(32, 8e-6, 0.05e-3)
    seen = {}

    def other():
        la.angular_spectrum_propagate(E, 1e-3, _WL, 8e-6)
        seen['fp'] = la.last_numerics_fingerprint()

    with la.numerics_unrecorded():
        with pytest.raises(RuntimeError, match='numerics_unrecorded'):
            la.numerics_cache_key()
        t = threading.Thread(target=other)
        t.start()
        t.join()
    assert 'environment' in seen['fp']               # the other thread records
    la.numerics_cache_key()                          # fine again outside


def test_unrecorded_call_inside_a_recorded_parent_leaves_a_marked_hole():
    E = _gauss(32, 8e-6, 0.05e-3)

    @F.records_numerics(entry='lumenairy.test.parent')
    def parent():
        la.angular_spectrum_propagate(E, 1e-3, _WL, 8e-6)       # recorded
        with la.numerics_unrecorded():
            la.angular_spectrum_propagate(E, 1e-3, _WL, 8e-6)   # not
        return 0

    _o, r = _one(parent)
    kids = r['children']
    assert len(kids) == 2 and 'params' in kids[0]
    assert F.is_unrecorded(kids[1])
    assert F.contains_unrecorded(r)


def test_unrecorded_exception_carries_the_marker():
    with la.numerics_unrecorded():
        with pytest.raises(ValueError) as ei:
            la.fresnel_propagate(_gauss(32, 8e-6, 0.05e-3), -1.0, _WL, 8e-6)
    assert F.is_unrecorded(ei.value.numerics_fingerprint)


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


def test_pipeline_refuses_to_key_or_store_an_unrecorded_result(tmp_path):
    A = _pipeline_artifacts()
    from lumenairy.propagators import carrier_field as CF
    E = _gauss(64, 8e-6, 0.1e-3)
    g = CF.FieldGrid((64, 64), 8e-6)
    f = CF.CarrierField(envelope=E, grid=g, carrier=CF.CarrierSpec(R=np.inf),
                        wavelength=_WL)
    with la.numerics_unrecorded():
        moved = CF.re_reference(f, CF.CarrierSpec(R=np.inf),
                                CF.FieldGrid((64, 64), 8e-6))
        with pytest.raises(RuntimeError, match='numerics_unrecorded'):
            la.numerics_cache_key()          # what A.stage_key calls
    assert F.is_unrecorded(la.numerics_fingerprint(moved))
    key = {'k': 1}
    with pytest.raises(ValueError, match='not recorded'):
        A.write_json(str(tmp_path / 'a.json'),
                     {'fp': la.numerics_fingerprint(moved)}, key)
    with pytest.raises(ValueError, match='not recorded'):
        A.save_field(str(tmp_path / 'f'), moved, key)
    assert not (tmp_path / 'a.json').exists()
    # a recorded result is stored as before
    rec = CF.re_reference(f, CF.CarrierSpec(R=np.inf),
                          CF.FieldGrid((64, 64), 8e-6))
    A.write_json(str(tmp_path / 'b.json'),
                 {'fp': la.numerics_fingerprint(rec)}, key)
    assert A.read_json(str(tmp_path / 'b.json'), key) is not None


# ---------------------------------------------------------------------------
# G1 findings on _fingerprint (1a defects, fixed in 1c)
# ---------------------------------------------------------------------------
def _deliveries(warn, warn_explicit):
    """Every warning a fixed set of warn / warn_explicit calls DELIVERS,
    as ``(category, message, filename, lineno)``."""
    import sys

    def via_helper(level, **kw):            # one frame between test and warn
        warn('helper-level', UserWarning, stacklevel=level, **kw)

    cases = []
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        # warn_explicit: module omitted / None / given; registry and
        # module_globals given; keyword spelling
        warn_explicit(UserWarning('x-omitted'), UserWarning, 'f.py', 1)
        warn_explicit(UserWarning('x-none'), UserWarning, 'f.py', 2, None)
        warn_explicit(UserWarning('x-none-kw'), UserWarning, 'f.py', 3,
                      module=None)
        warn_explicit(UserWarning('x-given'), UserWarning, 'f.py', 4,
                      'some.module')
        warn_explicit(UserWarning('x-reg'), UserWarning, 'f.py', 5,
                      registry={}, module_globals={'__name__': 'm'})
        warn_explicit(message='x-allkw', category=RuntimeWarning,
                      filename='g.py', lineno=6)
        # warn: each stacklevel form
        warn('w-default')
        warn('w-cat', DeprecationWarning)
        warn('w-pos-level', UserWarning, 1)
        warn('w-kw-level', UserWarning, stacklevel=1)
        via_helper(1)
        via_helper(2)
        warn(message='w-allkw', category=UserWarning, stacklevel=1)
        if sys.version_info >= (3, 12):
            # (levels stay inside this function: a deeper frame is the
            # caller's own line, which differs between the two runs)
            via_helper(1, skip_file_prefixes=('<nonexistent>',))
            via_helper(2, skip_file_prefixes=('<nonexistent>',))
        cases = [(w.category.__name__, str(w.message),
                  os.path.normcase(w.filename), w.lineno) for w in wl]
    return cases


def test_warning_hook_delivers_exactly_what_plain_python_delivers():
    """G1 #1: with the hook installed, warn_explicit called with module
    omitted delivered NOTHING on Python 3.14 (the wrapper forwarded an
    explicit module=None, which the C builtin treats differently from an
    omitted one).  Delivery must be identical with and without the hook,
    for every argument spelling of warn_explicit and every stacklevel /
    skip_file_prefixes form of warn."""
    F._install_warning_hook()
    hooked_warn, hooked_explicit = warnings.warn, warnings.warn_explicit
    assert getattr(hooked_explicit, '_lumenairy_fingerprint_hook', False)
    plain = _deliveries(hooked_warn.__wrapped__, hooked_explicit.__wrapped__)
    hooked = _deliveries(hooked_warn, hooked_explicit)
    msgs = [c[1] for c in plain]
    # the case G1 found dropped behind the hook is delivered by plain
    # Python (an EXPLICIT module=None is the C builtin's own business: on
    # 3.14 it delivers nothing either way -- parity is what is asserted)
    assert 'x-omitted' in msgs and 'w-default' in msgs and len(plain) >= 11
    assert hooked == plain, '\n'.join(
        f'{a} | {b}' for a, b in zip(plain, hooked) if a != b)
    # ... and inside an active record the copy is still taken
    probe = _lumenairy_frame(
        'def probe():\n'
        '    warnings.warn_explicit(UserWarning("in-record"), UserWarning,\n'
        '                           "lumenairy/x.py", 7)\n')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        with la.recording_numerics() as recs:
            probe()
    assert [str(x.message) for x in w] == ['in-record']
    assert [x['message'] for x in recs[0]['warnings']] == ['in-record']


def test_key_does_not_move_with_content_derived_pseudo_glasses():
    """G1 #3: GLASS_REGISTRY / FIXED_INDEX grow by one content-derived
    pseudo-glass ('__spherical_<n>') per distinct lens index built, so the
    key moved with process history (284 -> 78 between a suite parent and
    its spawned worker).  Such an entry cannot change a result; a user
    registration still moves the key."""
    import sys
    import lumenairy.raytrace.trace  # noqa: F401
    T = sys.modules['lumenairy.raytrace.trace']
    from lumenairy import user_library as UL
    from lumenairy.glass import GLASS_REGISTRY, _glass_cache
    k0 = la.numerics_cache_key()
    names = []
    for n in (1.61803, 1.7320508, 1.41421356):
        name = f'__spherical_{float(n)!r}'
        names.append(name)
        T._register_fixed_index(name, n, 550e-9)
    try:
        assert all(nm in la.glass.material_tables()['FIXED_INDEX']
                   for nm in names)
        k1 = la.numerics_cache_key()
        assert k1 == k0, _key_paths(k0, k1)
        # a record carries the same filtered digest
        _o, r = _one(la.angular_spectrum_propagate,
                     _gauss(32, 8e-6, 0.05e-3), 1e-3, _WL, 8e-6)
        assert r['environment']['materials'] == k1['materials']
        # a pseudo-glass name whose index differs from its name stays in
        T._register_fixed_index(names[0], 1.5, 550e-9)
        assert la.numerics_cache_key()['materials'] != k0['materials']
        T._register_fixed_index(names[0], 1.61803, 550e-9)
        # a user registration moves the key, and re-registering builds a
        # NEW entry (what lets a record hold the entry by reference)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            UL.register_fixed_glass('FP-G1-USER', 1.50)
            e1 = _glass_cache['FP-G1-USER']
            UL.register_fixed_glass('FP-G1-USER', 1.52)
        assert _glass_cache['FP-G1-USER'] is not e1 and e1._n == 1.50
        assert la.numerics_cache_key()['materials'] != k0['materials']
    finally:
        for nm in names + ['FP-G1-USER']:
            GLASS_REGISTRY.pop(nm, None)
            _glass_cache.pop(nm, None)
    assert la.numerics_cache_key() == k0


def _key_paths(a, b):
    out = []

    def walk(x, y, p):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y), key=str):
                walk(x.get(k), y.get(k), f'{p}/{k}')
        elif x != y:
            out.append(f'{p}: {x!r} -> {y!r}')

    walk(a, b, '')
    return out


def test_fingerprint_memo_tables_are_enrolled_and_drainable():
    """G1 #2: the module's memo tables are drained by
    clear_all_registered_caches, and a record afterwards is still exact.
    (Compared with a fresh build, not with the record before the drain: the
    OTHER clearers reset upper-case latches of the flag modules, which the
    flags section rightly reports.)"""
    from lumenairy import _cache_registry as CR
    assert 'numerics_fingerprint' in CR.list_registered_cache_clearers()
    E = _gauss(32, 8e-6, 0.05e-3)
    _o, a = _one(la.angular_spectrum_propagate, E, 1e-3, _WL, 8e-6)
    CR.clear_all_registered_caches()
    assert not F._NAME_CACHE and not F._SIG_CACHE and F._MAT_CACHE is None
    assert F._LIB_SHA is not None                         # kept on purpose
    _o, b = _one(la.angular_spectrum_propagate, E, 1e-3, _WL, 8e-6)
    assert dict(b['environment']) == F.numerics_environment()
    assert b['params'] == a['params'] and b['resolved'] == a['resolved']
