# validation/perf_traced/perf_emitter.py -- a single-emitter launch for the
# design-birch benchmark, so a multi-emitter launch can be compared against the
# LINEAR reference: every emitter carried as its own chain, frames summed.
#
# Registers decomposer 'design_birch_doe_1em'.  It is design birch's own
# decomposer (run_8x8_birch.decompose_d_birch_8x8) with the launch field replaced by
# ONE emitter's: decompose.params.chain_a.emitter = [ix, iy] picks the emitter
# of the NTX x NTX array (x index, y index).  The single-emitter launch repeats
# _d_birch_common.chain_a's per-emitter body operation for operation (same
# Gaussian, same TiltedCarrier, same chain call, same re-envelope), so the
# multi-emitter launch field is exactly the sum of these, and a difference
# between "one chain carrying the sum" and "the sum of the chains" is the order
# chain's own non-linearity, nothing else.
#
# Cached per (library hash, chain-A parameters, emitter) in
# D:/perf_runs/_chainA1_cache.  Importable in spawn workers (it lives next to
# bench_pipeline.py, which is on the worker's sys.path), so concurrent chains
# rebuild the same context and pass the launch-field digest check.
# cp1252-safe ASCII only.
import hashlib
import json
import os

import numpy as np

_CACHE = os.environ.get('PERF_CHAINA1_CACHE', r'D:\perf_runs\_chainA1_cache')


def single_emitter_chain_a(C, n, dx0, rs, nw, final_leg, ntx, tx_pitch, ix, iy):
    from pipeline import artifacts as A

    import lumenairy as la
    from lumenairy.propagators.carrier import carrier_referenced_envelope
    dx0 = float(dx0 if dx0 is not None else 1.0e-6 * 2048 / n)
    key = {'lib': A.lumenairy_source_sha(), 'n': int(n), 'dx0': repr(dx0),
           'rs': int(rs), 'nw': int(nw), 'leg': str(final_leg),
           'ntx': int(ntx), 'pitch': repr(float(tx_pitch)),
           'emitter': [int(ix), int(iy)], 'd_birch': C._sha256_file(C.__file__),
           'zmx': C._sha256_file(C.ZMX),
           'c6': bool(__import__('lumenairy.elements._lens_traced', fromlist=[
               '_']).REMAP_STATIONARY_PHASE_LAUNCH)}
    dig = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    os.makedirs(_CACHE, exist_ok=True)
    fn = os.path.join(_CACHE, f'chainA1_{dig[:16]}.npz')
    if os.path.exists(fn):
        d = np.load(fn)
        if str(d['key']) == json.dumps(key, sort_keys=True):
            return d['env'], float(d['R']), float(d['dx']), float(d['P_in'])
    pre, _post, gap_to_doe, _per = C.geometry()
    zR = np.pi * C.W0 * C.W0 / C.LAM
    w_z1 = C.W0 * np.sqrt(1 + (C.Z1 / zR) ** 2)
    R1 = C.Z1 * (1 + (zR / C.Z1) ** 2)
    x = (np.arange(n) - n // 2) * dx0
    X, Y = x[None, :], x[:, None]
    off = (np.arange(ntx) - (ntx - 1) / 2.0) * tx_pitch
    xi, yj = float(off[int(ix)]), float(off[int(iy)])
    env0 = np.exp(-((X - xi) ** 2 + (Y - yj) ** 2)
                  / w_z1 ** 2).astype(np.complex128)
    P_in = float(np.sum(np.abs(env0) ** 2)) * dx0 * dx0
    car = la.TiltedCarrier(R1, 0.0, 0.0, xi, yj)
    res = la.propagate_traced_carrier_chain(
        env0, pre, C.LAM, dx0, r_in=car, ray_subsample=rs, n_workers=nw,
        final_distance=gap_to_doe, final_leg=final_leg)
    e = carrier_referenced_envelope(res.field, res.R, C.LAM, res.dx)
    np.savez(fn, env=e, R=float(res.R), dx=float(res.dx), P_in=P_in,
             key=np.array(json.dumps(key, sort_keys=True)))
    return e, float(res.R), float(res.dx), P_in


def decompose_d_birch_1em(params, spec):
    import _d_birch_common as C
    import run_8x8_birch as R
    ix, iy = (int(v) for v in params['chain_a']['emitter'])
    orig = C.chain_a

    def one(n=1024, dx0=None, rs=1, nw=1, cache=True, final_leg='exact',
            ntx=None, tx_pitch=None, progress=True):
        ntx_ = int(C.NTX if ntx is None else ntx)
        tp = float(C.TX_PITCH if tx_pitch is None else tx_pitch)
        return single_emitter_chain_a(C, n, dx0, rs, nw, final_leg, ntx_, tp,
                                      ix, iy)
    C.chain_a = one
    try:
        return R.decompose_d_birch_8x8(params, spec)
    finally:
        C.chain_a = orig


def register():
    from pipeline import register_decomposer
    register_decomposer('design_birch_doe_1em', decompose_d_birch_1em)


register()
