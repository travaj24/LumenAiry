"""The numerics fingerprint records what a call ACTUALLY ran with.

Census H1 / H6 / H7 / H8 (``PROPAGATION_OPTIONS_CENSUS.md``), refactor stage 1
package 1a.  Each test changes ONE thing that changes the arithmetic -- a module
switch, a wrapper-substituted keyword, the FFT backend, a process-global knob --
and asserts the fingerprint changes accordingly AND agrees with an independent
observation of what ran (a spy on the element, the FFT dispatcher's own
counters).  The cache-key tests assert that two runs differing in any
result-changing setting never share a key, and that resource-only settings
(caches, pools) do not orphan one.

Would these have caught the defects on main?  On main there is no fingerprint
at all: every test here fails there with AttributeError / ImportError, and the
pipeline stage key is identical for the C6-on and C6-off runs (the defect the
coordinator hit: two-beam retrace power +5.4 % with C6 on, conserved with it
off, both under one cache key).
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import threading
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy import _fingerprint as F
from lumenairy.elements import _lens_traced as LT
from lumenairy.elements._traced_flags import traced_flags
from lumenairy.propagators import fft_infra as FI

_WL = 1.31e-6


def _grid(n, dx):
    x = (np.arange(n) - n / 2) * dx
    return np.meshgrid(x, x)


def _gauss(n, dx, w, tilt=(0.0, 0.0)):
    X, Y = _grid(n, dx)
    k = 2 * np.pi / _WL
    return (np.exp(-(X ** 2 + Y ** 2) / w ** 2)
            * np.exp(1j * k * (tilt[0] * X + tilt[1] * Y))).astype(complex)


@pytest.fixture(scope='module')
def singlet():
    return la.make_singlet(R1=60e-3, R2=-60e-3, d=3e-3, glass='N-BK7',
                           aperture=1.6e-3)


def _quiet(fn, *a, _seen=None, **k):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        out = fn(*a, **k)
    if _seen is not None:
        _seen.extend(rec)
    return out


def _chain(singlet, **kw):
    E = _gauss(128, 12e-6, 0.25e-3)
    kw.setdefault('ray_subsample', 2)
    kw.setdefault('n_workers', 1)
    return _quiet(la.propagate_traced_carrier_chain, E, [singlet], _WL,
                  12e-6, **kw)


# ---------------------------------------------------------------------------
# schema and transparency
# ---------------------------------------------------------------------------
def test_schema_json_safe_and_result_type_unchanged(singlet):
    res = _chain(singlet)
    fp = la.numerics_fingerprint(res)
    assert fp is not None and fp['schema'] == F.SCHEMA
    assert fp['entry'].endswith('propagate_traced_carrier_chain')
    for k in ('params', 'resolved', 'substitutions', 'guards', 'warnings',
              'fft', 'children', 'environment'):
        assert k in fp, k
    json.dumps(fp, allow_nan=False)                 # JSON-safe, finite
    env = fp['environment']
    assert env['library']['version'] == la.__version__
    assert len(env['library']['source_sha256']) == 64
    assert 'lumenairy.elements._lens_traced.REMAP_STATIONARY_PHASE_LAUNCH' \
        in env['flags']
    assert 'default_wave_propagator' in env['knobs']
    # The result is still the 4-tuple it always was.
    assert len(res) == 4
    field, R, dx, stages = res
    assert isinstance(stages, list)
    res2 = pickle.loads(pickle.dumps(res))
    assert res2.dx == res.dx and np.array_equal(res2.field, res.field)
    assert res2.numerics_fingerprint == fp


def test_library_hash_matches_the_pipeline_algorithm():
    here = os.path.dirname(os.path.abspath(__file__))
    pipe = os.path.abspath(os.path.join(here, '..', '..', 'validation'))
    if not os.path.isdir(os.path.join(pipe, 'pipeline')):
        pytest.skip('validation/pipeline not present')
    sys.path.insert(0, pipe)
    try:
        from pipeline import artifacts as A
        assert A.lumenairy_source_sha() == F.library_source_sha256()
    finally:
        sys.path.remove(pipe)


# ---------------------------------------------------------------------------
# 1. wrapper substitution is visible, and equals what the element received
# ---------------------------------------------------------------------------
def test_chain_substitutions_equal_what_the_element_received(singlet,
                                                             monkeypatch):
    import lumenairy.elements as LE
    real = LE.apply_real_lens_traced
    seen = []

    def spy(E, **kw):
        seen.append(dict(kw))
        return real(E, **kw)

    monkeypatch.setattr(LE, 'apply_real_lens_traced', spy)
    res = _chain(singlet, traced_kwargs={'newton_poly_order': 8})
    fp = la.numerics_fingerprint(res)
    subs = {(s['param'], s['source'].split(' (')[0]): s
            for s in fp['substitutions']}
    # the four silent chain defaults (carrier.py base_kw) ...
    for p, used in (('amplitude_model', 'ray_density'),
                    ('preserve_input_phase', 'remap'),
                    ('remap_sampling', 'full'),
                    ('fit_radius_beam_factor', 2.0)):
        s = subs[(p, 'propagate_traced_carrier_chain default')]
        assert s['used'] == used, s
        assert s['callee'].endswith('apply_real_lens_traced')
    # ... the chain's ray_subsample (element default 8) ...
    assert subs[('ray_subsample', 'propagate_traced_carrier_chain')][
        'used'] == 2
    assert subs[('ray_subsample', 'propagate_traced_carrier_chain')][
        'callee_default'] == 8
    # ... the coarse leg's forced inverse_map=False ...
    assert subs[('inverse_map', 'propagate_traced_carrier_chain')][
        'used'] is False
    # ... and the caller's own override is attributed to the caller.
    assert subs[('newton_poly_order', 'traced_kwargs')]['used'] == 8
    # The CHILD record is the element call, and its params are exactly what
    # the spy saw (no caller-side reconstruction involved).
    kids = [c for c in fp['children']
            if c['entry'].endswith('apply_real_lens_traced')]
    assert len(kids) == len(seen) == 1
    for k, v in seen[0].items():
        if k in ('prescription', 'carrier'):
            continue
        if k.startswith('_'):
            # A leading-underscore keyword is private plumbing (out-parameter
            # sinks such as _exit_na_out, the chain's _c6_congruence_policy /
            # _c6_call_label).  The record keeps it only as given / not given
            # by design (_fingerprint._summarise_params): a sink's content is
            # an output, a label is free text, and neither belongs in a
            # record that is compared and keyed.  Where such a keyword changes
            # the arithmetic, the element records what it resolved to through
            # note_resolved (the C6 policy lands in resolved['c6_congruence']
            # whenever the check runs), so the plain value is not compared.
            assert kids[0]['params'][k] == {'given': v is not None}, k
            continue
        assert kids[0]['params'][k] == F.jsonable(v), k


def test_the_policy_is_recorded_when_the_congruence_check_does_not_run(
        singlet):
    """The chain call of the substitution test above: no r_in, so the
    element gets carrier=inf, no carrier engages, and the stationary-phase
    launch's gate (remap + flag + engaged carrier) is closed -- neither the
    launch nor the one-congruence check in front of it runs.  The policy then
    cannot change the arithmetic, but "every result records its numerical
    settings" still asks the record to state the resolved policy and that
    the check was not run.

    History: written on option-c as a strict xfail (the element recorded
    only c6_launch={'engaged': False, ...} and _c6_congruence_policy=
    {'given': True}).  Fixed in refactor 1b by one note_resolved outside the
    check's branch.  The expected policy is 1b's: the chain default is
    on_multi_congruence='error', which the chain hands to its element as
    'error' (option-c's default 'warn' handed 'c6_off')."""
    res = _chain(singlet, traced_kwargs={'newton_poly_order': 8})
    fp = la.numerics_fingerprint(res)
    kids = [c for c in fp['children']
            if c['entry'].endswith('apply_real_lens_traced')]
    # the premise: one element call, on which the check really did not run
    if len(kids) != 1:
        pytest.fail(f'premise: expected one element call, got {len(kids)}')
    rec = kids[0]
    if not (rec['params']['carrier'] == F.jsonable(float('inf'))
            and rec['resolved']['c6_launch']['engaged'] is False):
        pytest.fail(f"premise: the check was expected not to run here "
                    f"(carrier {rec['params']['carrier']!r}, c6_launch "
                    f"{rec['resolved']['c6_launch']!r})")
    cc = rec['resolved'].get('c6_congruence')
    assert cc is not None, sorted(rec['resolved'])
    assert cc.get('policy') == 'error', cc
    assert cc.get('action') == (
        'not checked (stationary-phase launch not engaged: no engaged '
        'carrier)'), cc
    assert cc.get('call', '').startswith(
        'propagate_traced_carrier_chain groups[0]'), cc


def test_element_resolutions_recorded(singlet):
    E = _gauss(128, 12e-6, 0.25e-3)
    with la.recording_numerics() as recs:
        _quiet(la.apply_real_lens_traced, E, prescription=singlet,
               wavelength=_WL, dx=12e-6, ray_subsample=2, n_workers=1)
    assert len(recs) == 1
    r = recs[0]['resolved']
    assert r['newton_fit'] == 'polynomial'          # 'auto' resolved
    assert r['newton_fit_requested'] == 'auto'
    assert r['wave_propagator'] == la.get_default_wave_propagator()
    assert r['inverse_map'] is bool(la.elements._lens_imap.TRACED_INVERSE_MAP)
    assert r['stationary_phase_launch'] is bool(
        LT.REMAP_STATIONARY_PHASE_LAUNCH)


# ---------------------------------------------------------------------------
# 2. a module switch flipped by a runner is visible
# ---------------------------------------------------------------------------
def test_module_switch_flip_is_recorded_and_keyed(singlet):
    E = _gauss(128, 12e-6, 0.25e-3)
    key = 'lumenairy.elements._lens_traced.REMAP_STATIONARY_PHASE_LAUNCH'
    k_on = la.numerics_cache_key()
    with la.recording_numerics() as recs:
        _quiet(la.apply_real_lens_traced, E, prescription=singlet,
               wavelength=_WL, dx=12e-6, ray_subsample=2, n_workers=1)
        with traced_flags(REMAP_STATIONARY_PHASE_LAUNCH=False):
            _quiet(la.apply_real_lens_traced, E, prescription=singlet,
                   wavelength=_WL, dx=12e-6, ray_subsample=2, n_workers=1)
            k_off = la.numerics_cache_key()
    a, b = recs
    assert a['environment']['flags'][key] is True
    assert b['environment']['flags'][key] is False
    assert a['resolved']['stationary_phase_launch'] is True
    assert b['resolved']['stationary_phase_launch'] is False
    assert a['environment']['era_flags'][key] is True
    assert b['environment']['era_flags'][key] is False
    assert k_on != k_off
    assert la.numerics_cache_key() == k_on           # restored


# ---------------------------------------------------------------------------
# 3. the FFT backend that ran
# ---------------------------------------------------------------------------
def _analytic(singlet, n=256, _seen=None, **kw):
    E = _gauss(n, 8e-6, 0.3e-3)
    with la.recording_numerics() as recs:
        _quiet(la.apply_real_lens, E, prescription=singlet, wavelength=_WL,
               dx=8e-6, _seen=_seen, **kw)
    return recs[0]


def test_fft_backend_forced_fallback_is_recorded(singlet, monkeypatch):
    monkeypatch.setattr(FI, 'USE_PYFFTW', False)
    fp = _analytic(singlet)
    assert fp['environment']['fft']['configured_2d_backend'] in (
        'scipy', 'numpy')
    assert fp['fft'].get('pyfftw', 0) == 0
    assert fp['fft'].get('scipy', 0) + fp['fft'].get('numpy', 0) > 0


@pytest.mark.skipif(not FI.PYFFTW_AVAILABLE, reason='pyFFTW not installed')
def test_fft_backend_pyfftw_failure_is_recorded(singlet, monkeypatch):
    if not FI.pyfftw_import_state(attempt=True).get('importable'):
        pytest.skip('pyFFTW present but not importable on this box')
    monkeypatch.setattr(FI, 'USE_PYFFTW', True)
    fp_ok = _analytic(singlet)
    assert fp_ok['fft'].get('pyfftw', 0) > 0

    def boom(*a, **k):
        raise RuntimeError('simulated planner failure')

    monkeypatch.setattr(FI, '_get_or_make_plan', boom)
    FI.reset_fft_backend()
    try:
        fp = _analytic(singlet)
    finally:
        FI.reset_fft_backend()
    assert fp['fft'].get('pyfftw', 0) == 0
    assert fp['fft'].get('pyfftw_failed', 0) > 0
    assert fp['fft'].get('scipy', 0) + fp['fft'].get('numpy', 0) > 0


# ---------------------------------------------------------------------------
# 4. process-global knobs
# ---------------------------------------------------------------------------
def test_knob_override_recorded_and_keyed(singlet):
    k0 = la.numerics_cache_key()
    seen = []
    with la.override(default_wave_propagator='fresnel'):
        # the Fresnel leg reads outside the 128 grid; this test checks the knob record
        fp = _analytic(singlet, n=128, on_resample='warn', _seen=seen)
        k1 = la.numerics_cache_key()
    assert any(issubclass(m.category, RuntimeWarning)
               and 'OUTSIDE THE SAMPLED FIELD' in str(m.message) for m in seen)
    assert fp['environment']['knobs']['default_wave_propagator'] == 'fresnel'
    assert fp['resolved']['wave_propagator'] == 'fresnel'
    assert k1 != k0
    # FFT thread counts are measured bitwise neutral (review F7): recorded,
    # NOT keyed, so boxes with different core counts share a key ...
    with la.override(fft_threads=1):
        assert la.numerics_cache_key() == k0
        assert F.numerics_environment()['knobs']['fft_threads'] == 1
    # ... while the planner, which changes the rounding, is keyed.
    other = ('FFTW_MEASURE' if FI.get_pyfftw_planner() == 'FFTW_ESTIMATE'
             else 'FFTW_ESTIMATE')
    with la.override(pyfftw_planner=other):
        assert la.numerics_cache_key() != k0
    # a knob no module flag shadows (review mutation M12: knobs dropped from
    # the key went unnoticed because the knobs tested were mirrored by flags)
    with la.override(max_ram=12_345_678_901):
        k_ram = la.numerics_cache_key()
    assert k_ram != k0 and k_ram['knobs']['max_ram'] == 12_345_678_901
    # resources tier: caches cannot change a result, so they do not orphan
    old = FI.get_fft_plan_cache_size()
    try:
        FI.set_fft_plan_cache_size(old + 3)
        assert la.numerics_cache_key() == k0
    finally:
        FI.set_fft_plan_cache_size(old)


def _key_diff(a, b):
    """Readable paths at which two keys differ (for assertion messages)."""
    out = []

    def walk(x, y, p):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y), key=str):
                if k not in x or k not in y:
                    out.append(f'{p}/{k}: {x.get(k, "<absent>")!r} -> '
                               f'{y.get(k, "<absent>")!r}')
                else:
                    walk(x[k], y[k], f'{p}/{k}')
        elif x != y:
            out.append(f'{p}: {x!r} -> {y!r}')

    walk(a, b, '')
    return out


def test_cache_key_does_not_move_by_running(singlet):
    """Lazily-resolved runtime state (row-band thread counts, warned-once
    latches, counters, whether pyFFTW is loaded yet) must not enter the key,
    or a key would depend on what the process happened to run first (found:
    ``carrier.ROW_THREADS`` None -> 8 on first use; pyFFTW's ``loaded``).
    256^2 is at FFTW_MIN_SIZE, so the pyFFTW route really runs."""
    k0 = la.numerics_cache_key()
    _analytic(singlet, n=256)
    _chain(singlet)
    k1 = la.numerics_cache_key()
    assert k1 == k0, _key_diff(k0, k1)


def _child_key(path):
    if path not in sys.path:
        sys.path.insert(0, path)
    import lumenairy as _la
    return _la.numerics_cache_key()


#: Bounded wait for a spawned worker (s): a multiprocessing.Pool whose worker
#: dies silently replaces it and loses the task, so an unbounded
#: ``pool.apply`` can hang the session (seen on a box whose child processes
#: failed to start with 0xC0000142).
_SPAWN_TIMEOUT_S = 300.0


def _spawned_child_key(pool, root, timeout=_SPAWN_TIMEOUT_S):
    import multiprocessing as mp
    try:
        return pool.apply_async(_child_key, (root,)).get(timeout=timeout)
    except mp.TimeoutError:
        pytest.fail(f'the spawned worker returned no key within {timeout:g} '
                    f's (it died or could not start)')


def test_cache_key_equal_in_a_fresh_spawned_process(singlet):
    """A concurrent chain worker re-derives the key in a FRESH spawned
    process; process history (whether pyFFTW has been loaded yet, lazily
    resolved thread counts) must not enter it, or every concurrent chain is
    refused.  Found by test_concurrent_chains_are_byte_identical_to_serial:
    the pyFFTW probe's 'loaded' flag read True in the parent, False in the
    worker."""
    import multiprocessing as mp
    # Prime at 256^2 (= FFTW_MIN_SIZE): a 128^2 call never loads pyFFTW, so a
    # test primed below the threshold passes against the unfixed library when
    # run alone (review, addendum).  Verified: this test ALONE fails on
    # 2ddbb2e2 (pre-fix) and passes on the fix.
    _analytic(singlet, n=256)
    _chain(singlet)
    # G1: building a lens of a new index registers a content-derived
    # pseudo-glass the child never has (GLASS_REGISTRY 284 -> 78 in the
    # suite); it must not enter the key
    import lumenairy.raytrace.trace  # noqa: F401
    T = sys.modules['lumenairy.raytrace.trace']
    from lumenairy.glass import GLASS_REGISTRY, _glass_cache
    pseudo = f'__spherical_{1.6180339:.7f}'
    T._register_fixed_index(pseudo, float(pseudo.split('_')[-1]), 550e-9)
    root = os.path.dirname(os.path.dirname(os.path.abspath(la.__file__)))
    # The child must run under the parent's CONFIGURATION (BLAS variables as
    # configured at import; no user glass leaked by earlier tests): both are
    # real differences the key is right to see, not process history -- see
    # tests/unit/numerics_isolation.py.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from numerics_isolation import parent_numerics_configuration
    try:
        with parent_numerics_configuration():
            k_parent = la.numerics_cache_key()
            with mp.get_context('spawn').Pool(1) as pool:
                k_child = _spawned_child_key(pool, root)
    finally:
        GLASS_REGISTRY.pop(pseudo, None)
        _glass_cache.pop(pseudo, None)
    assert k_child == k_parent, _key_diff(k_parent, k_child)


def test_cache_key_independent_of_imports_and_of_every_entry_point():
    """Review F1b, the general form: in a FRESH interpreter the key right
    after ``import lumenairy`` equals the key after importing EVERY lumenairy
    submodule and after calling EVERY instrumented entry point once at 256^2
    -- and the helper must actually reach every instrumented entry point, so
    a new one cannot dodge the check."""
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(os.path.abspath(la.__file__)))
    env = {**os.environ, 'PYTHONPATH': root + os.pathsep
           + os.environ.get('PYTHONPATH', ''), 'MPLBACKEND': 'Agg'}
    p = subprocess.run([sys.executable, os.path.join(
        here, 'numerics_history_probe.py')], capture_output=True, text=True,
        stdin=subprocess.DEVNULL, env=env, timeout=1800)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith('JSON:')]
    assert line, (p.returncode, p.stdout[-2000:], p.stderr[-4000:])
    d = json.loads(line[-1][5:])
    assert not d['failed'], d['failed']
    # a module global whose tag lookup raised (not AttributeError): named, so
    # the walk below cannot have missed an entry point silently
    assert not d['lookup_errors'], d['lookup_errors']
    # an entry point whose ONE named optional dependency (numba, for the FGA
    # kernels) is absent on this box is skipped, not failed (G1:
    # box-e has no numba); any other ImportError lands in 'failed'
    # (review F9 -- numerics_history_probe.missing_optional_dependency)
    unavailable = set(d.get('unavailable', {}))
    assert set(d['decorated']) <= set(d['called']) | unavailable, (
        sorted(set(d['decorated']) - set(d['called']) - unavailable))
    # 22 entry points from package 1a, 15 more from 1c (review F11)
    assert len(d['decorated']) >= 37
    assert d['k_all_imported'] == d['k_import'], _key_diff(
        d['k_import'], d['k_all_imported'])
    assert d['k_after_calls'] == d['k_import'], _key_diff(
        d['k_import'], d['k_after_calls'])


def test_entry_walk_skips_module_globals_and_names_failing_lookups():
    """The history probe's entry-point walk asks module globals for the
    ``_lumenairy_records_numerics`` tag.  A MODULE global is never an entry
    point and must not be asked: a third-party module's lazy ``__getattr__``
    (``pyvista`` -> ``pyvista.plotting`` -> vtk) imports what the walk never
    needs, and an ``ImportError`` there ended the probe before it printed its
    result.  A non-module global whose lookup raises is recorded by name (or
    raised when no record is asked for), never skipped silently.  Planted
    objects only: needs neither pyvista nor vtk."""
    import importlib.util
    import types
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'numerics_history_probe.py')
    spec = importlib.util.spec_from_file_location(
        '_numerics_history_probe_walk', path)
    P = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P)

    def _refuse(name):
        raise ImportError(f'planted lazy import of {name!r} refused')

    lazy = types.ModuleType('_planted_lazy_third_party')
    lazy.__getattr__ = _refuse        # PEP 562: runs for every missing name

    class _Refuses:
        def __getattr__(self, name):
            raise ImportError(f'planted lookup of {name!r} refused')

    host_name = 'lumenairy._planted_walk_host'
    host = types.ModuleType(host_name)
    host.lazy = lazy
    sys.modules[host_name] = host
    try:
        # the planted module does refuse the lookup the old walk made
        with pytest.raises(ImportError):
            getattr(lazy, '_lumenairy_records_numerics', None)
        # a module global is skipped: the walk returns and still finds a real
        # instrumented entry point
        assert 'apply_real_lens' in P._decorated_entries(la)
        # a non-module global whose lookup raises: named in the record, the
        # walk goes on ...
        host.refuses = _Refuses()
        errors = {}
        assert 'apply_real_lens' in P._decorated_entries(la, errors)
        mine = {k: v for k, v in errors.items()
                if k.startswith(host_name + '.')}
        assert set(mine) == {host_name + '.refuses'}, errors
        assert mine[host_name + '.refuses'].startswith('ImportError: '), mine
        # ... and with no record asked for, it raises
        with pytest.raises(ImportError):
            P._decorated_entries(la)
    finally:
        sys.modules.pop(host_name, None)


def test_key_reads_flag_modules_it_has_not_imported(tmp_path, monkeypatch):
    """Review mutation M16: the KEY imports every flag module before reading
    it (a record reads only modules already imported).  A probe module that
    nobody has imported must appear in the key."""
    name = 'fp_probe_flags_module_xyz'
    (tmp_path / f'{name}.py').write_text('PROBE_SWITCH = 7\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(name, None)
    monkeypatch.setattr(F, 'FLAG_MODULES', F.FLAG_MODULES + (name,))
    try:
        assert f'{name}.PROBE_SWITCH' not in F.numerics_environment()['flags']
        assert la.numerics_cache_key()['flags'][f'{name}.PROBE_SWITCH'] == 7
    finally:
        sys.modules.pop(name, None)


def _globals_assigned_in_functions(mod):
    import ast
    with open(mod.__file__, encoding='utf-8') as fh:
        tree = ast.parse(fh.read())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Global):
                    names.update(sub.names)
    return {n for n in names if n.lstrip('_') and n.lstrip('_').isupper()}


#: Upper-case globals that a flag module assigns from inside a function and
#: that ARE settings (keyed): each is written by a public setter / knob, never
#: resolved lazily on first use.  Anything else a function assigns must be in
#: the 'resources' tier (latches, pools, counters) -- review F1b.
_SETTER_ASSIGNED_SETTINGS = {
    'DEFAULT_COMPLEX_DTYPE', 'DEFAULT_REAL_DTYPE', 'DEFAULT_WAVE_PROPAGATOR',
    'DEFAULT_DY', 'USE_PYFFTW', '_PYFFTW_AUTO_PROMOTE', '_PYFFTW_PLAN_FLAGS',
    '_LENS_SAG_DTYPE',
    # written by set_traced_plane_wave_reference; every traced call that
    # builds the reference records its window (traced_plane_wave_reference)
    '_PLANE_WAVE_REFERENCE',
}


def test_every_function_assigned_global_is_a_setting_or_a_resource():
    import importlib
    bad = []
    for mn in F.FLAG_MODULES:
        mod = importlib.import_module(mn)
        for n in sorted(_globals_assigned_in_functions(mod)):
            if n in _SETTER_ASSIGNED_SETTINGS:
                continue
            if F.flag_tier(n) != 'resources':
                bad.append(f'{mn}.{n} ({F.flag_tier(n)})')
    assert not bad, (
        'these upper-case globals are assigned inside a function (a lazily '
        'resolved latch or runtime state) but are KEYED; classify them as '
        'resources in _fingerprint._RESOURCE_FLAGS, or add them to '
        '_SETTER_ASSIGNED_SETTINGS if a public setter writes them: '
        + ', '.join(bad))


def test_every_knob_owner_is_registered_for_the_key():
    """Every module that calls ``register_knob`` is in _KEY_KNOB_OWNERS, so
    the key imports it first and never depends on import order (review F1b:
    ``blas_threads``)."""
    import re
    pkg = os.path.dirname(os.path.abspath(la.__file__))
    root = os.path.dirname(pkg)
    owners = set()
    for dp, dns, fns in os.walk(pkg):
        dns[:] = [d for d in dns if d != '__pycache__']
        for fn in fns:
            if not fn.endswith('.py') or fn == '_knobs.py':
                continue
            path = os.path.join(dp, fn)
            with open(path, encoding='utf-8') as fh:
                txt = fh.read()
            if re.search(r'^\s*_?register_knob\(', txt, re.M):
                rel = os.path.relpath(path, root)[:-3].replace(os.sep, '.')
                owners.add(rel[:-9] if rel.endswith('.__init__') else rel)
    assert owners and owners <= set(F._KEY_KNOB_OWNERS), (
        sorted(owners - set(F._KEY_KNOB_OWNERS)))


def test_tier_classification_examples():
    assert F.flag_tier('REMAP_STATIONARY_PHASE_LAUNCH') == 'model'
    assert F.flag_tier('_MULTI_CONGRUENCE_MV_THRESH') == 'model'
    assert F.flag_tier('USE_PYFFTW') == 'arithmetic'
    # thread counts and lazily resolved latches (review F7 / F1b)
    for n in ('FFTW_THREADS', 'SCIPY_FFT_WORKERS', '_FFTW_DEFAULT_THREAD_CAP',
              'CUPY_AVAILABLE', 'PYFFTW_AVAILABLE', '_NUMBA', '_KERNELS',
              '_GUARD_NAME_RE'):
        assert F.flag_tier(n) == 'resources', n
    assert F.knob_tier('fft_threads') == 'resources'
    assert F.knob_tier('blas_threads') == 'resources'
    assert F.flag_tier('_PYFFTW_PLAN_CACHE_SIZE') == 'resources'
    assert F.flag_tier('_POOL_MIN_PIXELS') == 'resources'
    assert F.flag_tier('_DEFAULT_WAVE_PROPAGATOR_NO_CONSUMER_WARNED') == \
        'resources'
    assert F.knob_tier('default_complex_dtype') == 'model'
    assert F.knob_tier('cache_budget') == 'resources'
    assert F.knob_tier('some_future_knob') == 'model'   # conservative


# ---------------------------------------------------------------------------
# 5. guard verdicts: untruncated, and present even on a refusal
# ---------------------------------------------------------------------------
def test_guard_verdict_untruncated_and_attached_to_refusal(singlet):
    # two equal beams at +-46 mrad: detector B fires at chain entry
    E = _gauss(256, 2e-6, 60e-6, (0.046, 0)) + _gauss(256, 2e-6, 60e-6,
                                                      (-0.046, 0))
    with pytest.raises(RuntimeError) as ei:
        la.propagate_traced_carrier_chain(
            E, [singlet], _WL, 2e-6, ray_subsample=2,
            on_multi_congruence='error')
    fp = ei.value.numerics_fingerprint
    meas = [g for g in fp['guards']
            if g['guard'] == 'on_multi_congruence:measurement']
    assert meas and meas[0]['fired'] and meas[0]['disposition'] == 'error'
    assert meas[0]['value']['mv_score'] > meas[0]['threshold']['mv_score']
    fired = [g for g in fp['guards'] if g['guard'] == 'on_multi_congruence']
    assert fired and len(fired[0]['message']) > 400  # untruncated
    assert fired[0]['message'] == str(ei.value)


def test_warnings_captured_untruncated_even_when_filtered(singlet):
    E = _gauss(256, 2e-6, 60e-6, (0.046, 0)) + _gauss(256, 2e-6, 60e-6,
                                                      (-0.046, 0))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')               # caller silenced it
        with pytest.raises(Exception):
            # a no-surface prescription fails after the entry gate
            la.propagate_traced_carrier_chain(
                E, [{'surfaces': []}], _WL, 2e-6, ray_subsample=2,
                on_multi_congruence='warn')
    fp = la.last_numerics_fingerprint()
    msgs = [w['message'] for w in fp['warnings']]
    assert any('MULTI-CONGRUENCE ROUTE' in m for m in msgs), msgs
    assert max(len(m) for m in msgs) > 400


def test_warning_attribution_unchanged(singlet):
    # the aperture-exceeds-grid warning names the CALLER's frame, not the
    # instrumentation wrapper
    E = _gauss(64, 8e-6, 0.1e-3)
    big = la.make_singlet(R1=60e-3, R2=-60e-3, d=3e-3, glass='N-BK7',
                          aperture=4e-3)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        la.apply_real_lens(E, prescription=big, wavelength=_WL, dx=8e-6)
    hits = [r for r in rec if 'exceed the simulation grid' in str(r.message)]
    assert hits, [str(r.message)[:80] for r in rec]
    assert os.path.normcase(hits[0].filename) == os.path.normcase(__file__)


# ---------------------------------------------------------------------------
# 6. thread isolation
# ---------------------------------------------------------------------------
def test_recording_is_per_thread(singlet):
    E = _gauss(64, 8e-6, 0.1e-3)
    out = {}

    def other():
        _quiet(la.apply_real_lens, E, prescription=singlet, wavelength=_WL,
               dx=8e-6)
        out['last'] = la.last_numerics_fingerprint()

    with la.recording_numerics() as recs:
        t = threading.Thread(target=other)
        t.start()
        t.join()
    assert recs == []
    assert out['last']['entry'].endswith('apply_real_lens')


# ---------------------------------------------------------------------------
# 7. the pipeline key
# ---------------------------------------------------------------------------
def _pipeline():
    here = os.path.dirname(os.path.abspath(__file__))
    pipe = os.path.abspath(os.path.join(here, '..', '..', 'validation'))
    if not os.path.isdir(os.path.join(pipe, 'pipeline')):
        pytest.skip('validation/pipeline not present')
    if pipe not in sys.path:
        sys.path.insert(0, pipe)
    from pipeline import artifacts as A
    from pipeline.spec import PipelineSpec
    return A, PipelineSpec


def _spec(PipelineSpec):
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.join(here, '..', '..', 'validation', 'pipeline', 'specs',
                     'd_willow_32order.json')
    if not os.path.exists(p):
        pytest.skip('d_willow spec not present')
    with open(p) as fh:
        return PipelineSpec.from_dict(json.load(fh))


def test_pipeline_stage_key_carries_the_numerics():
    A, PS = _pipeline()
    spec = _spec(PS)
    k0, d0 = A.stage_key(spec, 'chains')
    assert k0['numerics'] == la.numerics_cache_key()
    assert A.stage_key(spec, 'chains')[1] == d0        # deterministic
    with traced_flags(REMAP_STATIONARY_PHASE_LAUNCH=False):
        d_c6 = A.stage_key(spec, 'chains')[1]
    with traced_flags(LSTSQ_CONDITIONING_STEPDOWN=False):
        d_ls = A.stage_key(spec, 'chains')[1]
    old = FI.USE_PYFFTW
    try:
        FI.USE_PYFFTW = not old
        d_fft = A.stage_key(spec, 'chains')[1]
    finally:
        FI.USE_PYFFTW = old
    with la.override(default_complex_dtype=np.complex64):
        d_dt = A.stage_key(spec, 'chains')[1]
    digests = [d0, d_c6, d_ls, d_fft, d_dt]
    assert len(set(digests)) == len(digests), digests
    # a resources-tier change does not orphan the cache
    oldc = FI.get_fft_plan_cache_size()
    try:
        FI.set_fft_plan_cache_size(oldc + 5)
        assert A.stage_key(spec, 'chains')[1] == d0
    finally:
        FI.set_fft_plan_cache_size(oldc)


# ---------------------------------------------------------------------------
# 8. review fixes (G6 review of 1a): F2, F3, F5, F6, F7, F8, M1, M6, M13, N2
# ---------------------------------------------------------------------------
def test_key_tiers_filter_every_section():
    """Mutation M1 (``KEY_TIERS = ('model',)``) changed no test outcome while
    the FFT section entered the key whole.  Now every section is filtered:
    thread counts are absent, and the arithmetic items are present only
    because 'arithmetic' is in KEY_TIERS."""
    k = la.numerics_cache_key()
    assert 'fftw_threads' not in k['fft'] and 'scipy_fft_workers' not in k['fft']
    assert 'pyfftw_import' not in k['fft']           # 'loaded' is history
    assert 'configured_2d_backend' in k['fft']
    assert not any(n.endswith(('.FFTW_THREADS', '.SCIPY_FFT_WORKERS'))
                   for n in k['flags'])
    assert 'lumenairy.propagators.fft_infra.USE_PYFFTW' in k['flags']
    old = FI.USE_PYFFTW
    try:
        FI.USE_PYFFTW = not old
        assert la.numerics_cache_key() != k
    finally:
        FI.USE_PYFFTW = old


def test_material_tables_are_keyed_and_recorded(singlet):
    """Review F2a: re-registering a fixed glass 1.50 -> 1.52 moved a field by
    relative L2 1.23 under the same fingerprint and key."""
    from lumenairy import user_library as UL
    from lumenairy.glass import GLASS_REGISTRY, _glass_cache
    name = 'FP-TEST-FIXED'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        UL.register_fixed_glass(name, 1.50)
    try:
        k0 = la.numerics_cache_key()
        r0 = _analytic(singlet, n=128)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            UL.register_fixed_glass(name, 1.52)
        k1 = la.numerics_cache_key()
        r1 = _analytic(singlet, n=128)
        assert k1 != k0 and k1['materials'] != k0['materials']
        assert (r1['environment']['materials']['digest']
                != r0['environment']['materials']['digest'])
        assert r1['environment']['materials']['digest'] == \
            k1['materials']['digest']
    finally:
        GLASS_REGISTRY.pop(name, None)
        _glass_cache.pop(name, None)


def _subprocess_arith(extra_env):
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(la.__file__)))
    env = {**os.environ, 'PYTHONPATH': root, 'MPLBACKEND': 'Agg'}
    for k in F._BLAS_THREAD_ENV_VARS:
        env.pop(k, None)
    env.update(extra_env)
    out = subprocess.run(
        [sys.executable, '-c', 'import json, lumenairy as la; '
         'print("JSON:" + json.dumps(la.numerics_cache_key()["arithmetic"]))'],
        capture_output=True, text=True, stdin=subprocess.DEVNULL, env=env,
        timeout=600)
    line = [ln for ln in out.stdout.splitlines() if ln.startswith('JSON:')]
    assert line, out.stderr[-2000:]
    return json.loads(line[-1][5:])


def test_blas_build_configured_threads_and_simd_dispatch_are_keyed():
    """Review F2b / F2c: the Maslov element moves by 2.85e-13 between 1 and
    24 BLAS threads, and a thin lens by 2.05e-16 with numpy's X86_V3 dispatch
    disabled; both were outside the key.  Review N5: the key carries the BLAS
    thread count as CONFIGURED (environment at import), not the live count."""
    pytest.importorskip('threadpoolctl')
    k0 = la.numerics_cache_key()
    assert k0['arithmetic']['numpy_simd'] is not None
    blas = k0['arithmetic']['blas']
    assert blas, 'no BLAS pool enumerated'
    assert all('num_threads' not in b for b in blas)      # build only
    a_def = _subprocess_arith({})
    a_one = _subprocess_arith({'OPENBLAS_NUM_THREADS': '1',
                               'OMP_NUM_THREADS': '1'})
    assert a_def['blas_threads_configured'] == 'default'
    assert a_one['blas_threads_configured'] == {
        'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    assert a_one != a_def
    enabled = k0['arithmetic']['numpy_simd']['dispatch_enabled']
    if enabled:
        a_simd = _subprocess_arith({'NPY_DISABLE_CPU_FEATURES': enabled[-1]})
        assert a_simd['numpy_simd'] != a_def['numpy_simd']


def test_key_ignores_a_blas_cap_held_by_another_thread():
    """Review N5 (p18_blaskey.py): on OpenBLAS a thread cap is process-wide
    and the library applies its own caps around RCWA / PMM sweeps; a key
    derived while ANOTHER thread held a 1-thread cap read 24 -> 1.  The key
    must not move; the RECORD reports the live count."""
    threadpoolctl = pytest.importorskip('threadpoolctl')
    from lumenairy.elements.rcwa import _blas as RB
    k0 = la.numerics_cache_key()
    live = [b['num_threads'] for b in
            F.numerics_environment()['arithmetic']['blas']]
    hold, go = threading.Event(), threading.Event()

    def capped():
        with RB._blas_threads_quiet(1), RB._blas_limit():
            go.set()
            hold.wait(30)

    t = threading.Thread(target=capped)
    t.start()
    try:
        assert go.wait(30)
        k1 = la.numerics_cache_key()
        rec = F.numerics_environment()['arithmetic']['blas']
    finally:
        hold.set()
        t.join()
    assert k1 == k0, _key_diff(k0, k1)
    if max(live) > 1 and RB._threadpoolctl_available():
        assert {b['num_threads'] for b in rec} == {1}     # live, in record
    with threadpoolctl.threadpool_limits(1, user_api='blas'):
        assert la.numerics_cache_key() == k0
    assert la.numerics_cache_key() == k0


def test_configured_backend_follows_importability(monkeypatch):
    """Review F8: a box whose pyFFTW DLL is blocked reported 'pyfftw' while
    scipy ran.  The probe's verdict (cached once) now decides."""
    monkeypatch.setattr(FI, 'PYFFTW_AVAILABLE', True)
    monkeypatch.setattr(FI, 'USE_PYFFTW', True)
    monkeypatch.setattr(FI, 'pyfftw', None)
    monkeypatch.setattr(FI, '_PYFFTW_PROBE', (False, 'ImportError: blocked'))
    env = F.numerics_environment()
    assert env['fft']['pyfftw_importable'] is False
    assert env['fft']['configured_2d_backend'] in ('scipy', 'numpy')
    assert la.numerics_cache_key()['fft']['pyfftw_importable'] is False


def _guard_case():
    n, dx = 96, 40e-6
    X, Y = _grid(n, dx)
    E = np.exp(-(X ** 2 + Y ** 2) / (1.2e-3) ** 2).astype(complex)
    presc = la.make_singlet(R1=10e-3, R2=-10e-3, d=3e-3, glass='N-BK7',
                            aperture=3.6e-3)
    return E, presc, dx


@pytest.mark.parametrize('policy', ['warn', 'silent'])
def test_silenced_element_guards_are_still_recorded(policy):
    """Review F3: with on_undersample / on_aperture_beam 'silent' the record
    held 0 warnings and 0 guards for an aperture 1.51x the beam, an
    undersampled exit NA and Newton failing on 11 % of pixels."""
    E, presc, dx = _guard_case()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        with la.recording_numerics() as recs:
            la.apply_real_lens_traced(
                E, prescription=presc, wavelength=_WL, dx=dx,
                ray_subsample=2, n_workers=1, on_undersample=policy,
                on_aperture_beam=policy)
    # a guard can be evaluated more than once per call (Newton runs per
    # pass); take the verdict that fired
    g = {}
    for x in F.all_guards(recs[0]):
        if x['fired'] or x['guard'] not in g:
            g[x['guard']] = x
    ab = g['traced:aperture_beam']
    # 1b's guard vocabulary spells a silenced guard 'ignore' ('silent' is an
    # accepted alias)
    assert ab['fired'] and ab['disposition'] in (
        (policy,) if policy == 'warn' else ('silent', 'ignore'))
    assert ab['value'] == pytest.approx(1.5116, abs=2e-3)
    na = g['traced:exit_na_undersampled']
    assert na['fired'] and na['value'] == pytest.approx(0.1997, abs=2e-3)
    # The 11 % the review quoted is the inverse-map build's G8 probe (its own
    # 289 probe points, under an internal warnings filter), not the returned
    # field's inversion -- recorded under its own name.
    nw = g['traced:newton_unconverged:imap_probe']
    # EXACT: 32 of the 289 probe points (re-measured on 1b after the fit
    # guard judges the consumed map: the call keeps the polynomial route,
    # newton_fit 'polynomial', and the count is unchanged from option-c;
    # identical at 1 / default / 8 BLAS threads).  1b had loosened this to
    # "> 0.05" while the guard swapped in the spline here; that no longer
    # happens, so the pin and the warning count are restored.
    assert nw["fired"] and nw["value"] == 32 / 289
    # the polynomial-fit residual guard has its own policy and is not one of
    # the guards silenced here
    n_warn = len([x for x in w if 'apply_real_lens_traced' in str(x.message)
                  and 'polynomial ray-map fit' not in str(x.message)])
    assert ((n_warn >= 2) if policy == 'warn' else (n_warn == 0)), [
        str(x.message)[:90] for x in w]


def test_parallel_multi_chain_keeps_the_worker_records():
    """Review F5: congruence_workers=2 kept 2 chain children against 4 for
    the serial call; the workers' records (and the divided RAM budget they
    ran under) were dropped."""
    n, dx = 128, 12e-6
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=1.2e-3)
    E0 = _gauss(n, dx, 0.2e-3)
    X, Y = _grid(n, dx)
    E1 = np.exp(-((X - 2e-3) ** 2 + Y ** 2) / (0.2e-3) ** 2).astype(complex)
    congr = [{'field': E0, 'carrier': float('inf'), 'name': 'c0'},
             {'field': E1, 'carrier': float('inf'), 'name': 'c1'}]

    seen = []

    def run(cw):
        return _quiet(la.propagate_traced_carrier_chain_multi, congr,
                      [presc], _WL, dx,
                      output_grid=dict(dx_out=1e-6, N_out=64, n_fine_cap=512),
                      final_distance=36e-3, ray_subsample=2, n_workers=1,
                      final_leg='exact', on_multi_congruence='ignore',
                      congruence_workers=cw,
                      # beams read outside the grid; this test checks worker records
                      traced_kwargs=dict(on_resample='warn'), _seen=seen)

    serial = la.numerics_fingerprint(run(None))
    assert any(issubclass(m.category, RuntimeWarning)
               and 'OUTSIDE THE SAMPLED FIELD' in str(m.message) for m in seen)
    par = la.numerics_fingerprint(run(2))
    chains = lambda fp: [c for c in fp['children']                # noqa: E731
                         if c['entry'].endswith('propagate_traced_carrier_chain')]
    assert len(chains(par)) == len(chains(serial)) == 4
    workers = [c for c in chains(par) if 'worker' in c]
    if not workers:
        pytest.skip('the RAM clamp ran this call serially on this box')
    assert sorted(c['worker']['congruence'] for c in workers) == [0, 1]
    for c in workers:
        assert 'environment' in c                     # the worker's own env
        assert c['worker']['ram_budget_bytes'] == \
            c['environment']['knobs']['max_ram']


def test_literal_stacklevel_through_the_wrapper_names_the_caller():
    """Review mutation M6: a warning with a LITERAL stacklevel=2 written to
    point at the caller of an instrumented function must still name the
    caller, not the instrumentation wrapper."""
    @F.records_numerics(entry='test.literal_stacklevel')
    def instrumented():
        warnings.warn('literal-level probe', UserWarning, stacklevel=2)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        instrumented(); line = sys._getframe().f_lineno   # noqa: E702
    hit = [x for x in w if 'literal-level probe' in str(x.message)]
    assert hit and os.path.normcase(hit[0].filename) == \
        os.path.normcase(__file__)
    assert hit[0].lineno == line


def test_skip_file_prefixes_attribution_unchanged():
    """Review F6: with ``skip_file_prefixes`` and the default stacklevel the
    wrapper used to land one frame shallower than plain Python."""
    if sys.version_info < (3, 12):
        pytest.skip('skip_file_prefixes needs Python 3.12')
    la.apply_real_lens                               # hook installed by now
    F._install_warning_hook()

    def inner():
        warnings.warn('sfp probe', UserWarning,
                      skip_file_prefixes=('<nonexistent>',))

    def outer():
        inner(); return sys._getframe().f_lineno    # noqa: E702

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        line = outer()
    hit = [x for x in w if 'sfp probe' in str(x.message)]
    # plain Python: the floor of 2 names inner()'s caller, i.e. outer()
    assert hit and hit[0].lineno == line


def test_resolved_inverse_map_follows_the_keyword(singlet):
    """Review mutation M13: the resolution must follow the argument, not
    just equal the default."""
    E = _gauss(128, 12e-6, 0.25e-3)
    got = []
    for im in (False, True):
        with la.recording_numerics() as recs:
            _quiet(la.apply_real_lens_traced, E, prescription=singlet,
                   wavelength=_WL, dx=12e-6, ray_subsample=2, n_workers=1,
                   inverse_map=im)
        got.append(recs[0]['resolved']['inverse_map'])
    assert got == [False, True]


def test_key_mismatch_is_logged_with_the_differing_part(tmp_path):
    """Review N2 / F1: a key mismatch on resume names the part that moved;
    the worker refusal does the same."""
    A, _PS = _pipeline()
    key0 = {'a': 1, 'numerics': {'flags': {'m.X': True}, 'knobs': {}}}
    key1 = {'a': 1, 'numerics': {'flags': {'m.X': False}, 'knobs': {}}}
    p = str(tmp_path / 'art.json')
    A.write_json(p, {'v': 1}, key0)
    logs = []
    assert A.read_json(p, key1, log=logs.append) is None
    assert logs and '/numerics/flags/m.X: true -> false' in logs[0]
    assert A.read_json(p, key0, log=logs.append) == {'v': 1}
    assert len(logs) == 1
    assert A.key_differences(key0, key1) == [
        '/numerics/flags/m.X: true -> false']


def test_all_warnings_flattens_children(singlet):
    E, presc, dx = _guard_case()
    from lumenairy._math.field_resample import policy_scope
    seen = []
    # the guard case's read leaves its grid; this test checks warning flattening
    with policy_scope('warn'):
        res = _chain_with(E, presc, dx, _seen=seen)
    assert any(issubclass(m.category, RuntimeWarning)
               and 'OUTSIDE THE SAMPLED FIELD' in str(m.message) for m in seen)
    fp = la.numerics_fingerprint(res)
    flat = F.all_warnings(fp)
    nested = sum(len(c.get('warnings', [])) for c in fp['children'])
    assert len(flat) >= len(fp['warnings']) + nested
    assert all('entry' in w for w in flat)


def _chain_with(E, presc, dx, _seen=None):
    return _quiet(la.propagate_traced_carrier_chain, E, [presc], _WL, dx,
                  _seen=_seen,
                  ray_subsample=2, n_workers=1)


def test_knob_from_an_unlisted_owner_is_recorded_not_keyed():
    """Review F1b-2: a knob registered by a module the key does not import
    first would make the key depend on import order.  Only knobs registered
    by a module in _KEY_KNOB_OWNERS are keyed; any other is recorded."""
    from lumenairy import _knobs
    state = {'v': 3}
    name = 'fp_test_unlisted_owner_knob'
    _knobs.register_knob(name, getter=lambda: state['v'],
                         setter=lambda v: state.update(v=v),
                         doc='test-only knob')
    try:
        assert F.knob_tier(name) == 'model'          # unknown -> model
        assert name not in la.numerics_cache_key()['knobs']
        assert F.numerics_environment()['knobs'][name] == 3
    finally:
        _knobs._REGISTRY.pop(name, None)


def test_blas_configuration_set_after_import_is_each_process_own(monkeypatch):
    """Found by the invariants package: two test modules set OPENBLAS / OMP /
    MKL_NUM_THREADS at their own import, AFTER lumenairy was imported, so the
    parent read 'default' while a spawned worker (inheriting the modified
    environment) read the values.  An interim fix wrote the parent's capture
    to the environment at import so that every child stated the parent's
    configuration; refactor 1b review condition 5i removed that import-time
    write (it leaked into unrelated subprocesses, and made a child whose BLAS
    initialised under the later variables claim its parent's key).

    The contract now: the parent's key does not move when the variables are
    changed after its import (its BLAS pool did not change); a child spawned
    under the changed variables states ITS OWN configuration -- the one its
    BLAS pool was sized from -- and nothing else in the key differs.  Under
    the parent's own configuration parent and child agree
    (test_cache_key_equal_in_a_fresh_spawned_process).  The comparison runs
    under ``parent_numerics_configuration`` (tests/unit/numerics_isolation.py:
    BLAS variables back to this process's configured values, no user glass
    leaked by earlier tests), and the variables are set INSIDE it."""
    import multiprocessing as mp
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from numerics_isolation import parent_numerics_configuration
    root = os.path.dirname(os.path.dirname(os.path.abspath(la.__file__)))
    names = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')
    with parent_numerics_configuration():
        k_parent = la.numerics_cache_key()
        with monkeypatch.context() as m:
            for v in names:
                m.setenv(v, '1')
            want_child = {v: os.environ[v] for v in F._BLAS_THREAD_ENV_VARS
                          if os.environ.get(v)}
            assert la.numerics_cache_key() == k_parent  # unchanged in-process
            with mp.get_context('spawn').Pool(1) as pool:
                k_child = _spawned_child_key(pool, root)
    assert k_child['arithmetic']['blas_threads_configured'] == want_child
    k_child['arithmetic']['blas_threads_configured'] = \
        k_parent['arithmetic']['blas_threads_configured']
    assert k_child == k_parent, _key_diff(k_parent, k_child)


def test_importing_lumenairy_does_not_write_the_blas_configuration():
    """Review condition 5i: no import-time write of the BLAS configuration
    into ``os.environ`` (an interim version set
    LUMENAIRY_BLAS_THREADS_CONFIGURED, which every later subprocess of the
    user's inherited).  The only variables an import may add are the numba
    cache folder's two (package s1-numba-cache: numba reads its cache folder
    from the environment only); nothing may be changed."""
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(la.__file__)))
    env = {**os.environ, 'PYTHONPATH': root, 'MPLBACKEND': 'Agg'}
    for k in ('LUMENAIRY_BLAS_THREADS_CONFIGURED', 'NUMBA_CACHE_DIR',
              'LUMENAIRY_NUMBA_CACHE_DIR_DEFAULTED'):
        env.pop(k, None)
    out = subprocess.run(
        [sys.executable, '-c',
         'import json, os; b = dict(os.environ); import lumenairy; '
         'a = dict(os.environ); print("JSON:" + json.dumps('
         '[sorted(set(a) - set(b)), sorted(k for k in b if a.get(k) != b[k])]'
         '))'],
        capture_output=True, text=True, stdin=subprocess.DEVNULL, env=env,
        timeout=600, cwd=root)
    line = [ln for ln in out.stdout.splitlines() if ln.startswith('JSON:')]
    assert line, out.stderr[-2000:]
    added, changed = json.loads(line[-1][5:])
    assert changed == [], changed
    assert set(added) <= {'NUMBA_CACHE_DIR',
                          'LUMENAIRY_NUMBA_CACHE_DIR_DEFAULTED'}, added
