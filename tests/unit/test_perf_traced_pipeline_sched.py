"""perf/traced-pipeline: chain SCHEDULING must not change a single artifact.

Covers the three run-time hooks the performance branch adds to
``validation/pipeline/driver.py``:

* ``chain_workers``  -- missing chains run in concurrent spawn processes;
  every chain field, the summed field and every frame must be BYTE-equal to
  the serial run's.
* ``chain_subset``   -- a mesh worker computes only its share; checkpoints
  gathered from several work directories (each seeded with the
  coordinator's beam table) must be ACCEPTED by the coordinator, which then
  recomputes nothing and reproduces the single-host frames byte for byte.
* the CONTEXT DIGEST -- a rebuilt decomposer context that is not the one the
  beam table was produced with is refused instead of silently carried under
  the coordinator's keys.

Synthetic plug-ins from ``test_pipeline.py`` (192-256 square), seconds.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import test_pipeline as T  # noqa: E402  (registers the synthetic plug-ins)
from numerics_isolation import parent_numerics_configuration  # noqa: E402

P, PA, PD, PS = T.P, T.PA, T.PD, T.PS


def _beams():
    return [T._beam_cfg('a', (0.0, 0.0), (0.0, 0.0)),
            T._beam_cfg('b', (3e-5, 0.0)),
            T._beam_cfg('c', (-2e-5, 1.5e-5), weight=(0.6, -0.3))]


def _spec(wd):
    return P.PipelineSpec.from_dict(T._spec_dict(wd, _beams()))


def _quiet(*a, **k):
    return None


def _bytes_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (a.shape == b.shape and a.dtype == b.dtype
            and np.array_equal(np.ascontiguousarray(a).view(np.uint8),
                               np.ascontiguousarray(b).view(np.uint8)))


def _frames(st):
    tag = st.cache['agg_tag']
    z = np.load(os.path.join(st.workdir, 'readout', f'{tag}__full',
                             'frames.npz'))
    return {k: z[k] for k in z.files}


def _chain_env(wd, key):
    from lumenairy.propagators.carrier_field import load_carrier_field_zarr
    p = os.path.join(wd, 'chains', f'{key}.zarr')
    if os.path.exists(p) and PA.have_zarr():
        return load_carrier_field_zarr(p).envelope
    return PA._load_field_npz(p).envelope


def test_concurrent_chains_are_byte_identical_to_serial(tmp_path):
    # The chain workers are SPAWNED and re-derive the key; run them under
    # this process's configuration (G1: test modules set BLAS thread
    # variables at collection, earlier tests leave user glasses registered --
    # real differences the worker check is right to refuse, but not what
    # this test is about).  See tests/unit/numerics_isolation.py.
    with parent_numerics_configuration():
        s1 = PD.run(_spec(tmp_path / 'serial'), log=_quiet)
        s2 = PD.run(_spec(tmp_path / 'conc'), log=_quiet, chain_workers=2)
    assert s2.report['chains']['ran'] == 3
    for k in ('a', 'b', 'c'):
        assert _bytes_equal(_chain_env(s1.workdir, k), _chain_env(s2.workdir, k))
    f1, f2 = _frames(s1), _frames(s2)
    assert set(f1) == set(f2)
    for k in f1:
        assert _bytes_equal(f1[k], f2[k])
    # the producer is recorded per chain artifact
    m = PD.chain_meta(s2, 'b')
    assert m['producer']['host'] and 'numpy' in m['producer']


def test_subset_runs_gather_into_an_accepted_single_result(tmp_path):
    ref = PD.run(_spec(tmp_path / 'ref'), log=_quiet)
    coord = tmp_path / 'coord'
    # the coordinator decomposes ONCE; workers are seeded with ITS beam table
    PD.run(_spec(coord), log=_quiet, through='decompose')
    shares = {'w1': ['a'], 'w2': ['b', 'c']}
    for w, keys in shares.items():
        wd = tmp_path / w
        os.makedirs(wd / 'decompose', exist_ok=True)
        shutil.copy2(coord / 'decompose' / 'beams.json',
                     wd / 'decompose' / 'beams.json')
        st = PD.run(_spec(wd), log=_quiet, through='chains',
                    chain_subset=keys)
        assert st.report['decompose']['resumed'] is True
        assert sorted(st.report['chains']['incomplete']) == sorted(
            set('abc') - set(keys))
        os.makedirs(coord / 'chains', exist_ok=True)
        for k in keys:
            for suf in ('.zarr', '.zarr.npz', '.json', '_ref.npy'):
                src = wd / 'chains' / f'{k}{suf}'
                if src.is_dir():
                    shutil.copytree(src, coord / 'chains' / f'{k}{suf}')
                elif src.exists():
                    shutil.copy2(src, coord / 'chains' / f'{k}{suf}')
    T._CHAIN_CALLS.clear()
    st = PD.run(_spec(coord), log=_quiet)
    assert st.report['chains']['ran'] == 0, 'gathered checkpoints rejected'
    assert st.report['chains']['resumed'] == 3
    assert not T._CHAIN_CALLS
    fr, fc = _frames(ref), _frames(st)
    for k in fr:
        assert _bytes_equal(fr[k], fc[k])


def test_subset_refuses_to_run_past_the_chains_stage(tmp_path):
    with pytest.raises(P.SpecError):
        PD.run(_spec(tmp_path / 'x'), log=_quiet, chain_subset=['a'])


def test_a_rebuilt_context_that_differs_is_refused(tmp_path, monkeypatch):
    wd = tmp_path / 'ctx'

    def deco(params, spec):
        r = T._synth_decompose(params, spec)
        return PS.DecomposeResult(beams=r.beams,
                                  context={'launch': np.arange(8.0)})
    PS.register_decomposer('test_synth_ctx', deco)
    d = T._spec_dict(wd, _beams())
    d['decompose']['kind'] = 'test_synth_ctx'
    spec = P.PipelineSpec.from_dict(d)
    PD.run(spec, log=_quiet, through='decompose')

    def deco_drift(params, spec):
        r = T._synth_decompose(params, spec)
        return PS.DecomposeResult(beams=r.beams,
                                  context={'launch': np.arange(8.0) + 1e-15})
    PS.register_decomposer('test_synth_ctx', deco_drift)
    try:
        with pytest.raises(PD.PipelineError, match='context'):
            PD.run(spec, log=_quiet, through='chains')
    finally:
        PS.register_decomposer('test_synth_ctx', deco)
