"""Forward ring under use_gpu=True with a NumPy-backed CuPy stand-in (NO real
GPU): amplitude_model='screen', preserve_input_phase=True (remap needs ray_density, which is CPU-only), rs 4.  CPU
ring on vs GPU ring on vs GPU ring off (the old backend gate), against the
exact slab and against each other.  Plate fixture N 1536."""
import sys, types, warnings
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'tests/unit')
import lumenairy as la  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402
import test_traced_forward_ring_fill as T  # noqa: E402
pc = T.plate_case._get_wrapped_function()()
plate, dx, Eg, Es, rr, w = pc
fake = types.SimpleNamespace(**{k: getattr(np, k) for k in dir(np) if not k.startswith('__')})
fake.asnumpy = np.asarray


def run(gpu, fill):
    LT.REMAP_FORWARD_RING_FILL = fill
    if gpu:
        LT.CUPY_AVAILABLE, LT.cp = True, fake
    d = {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            Eo = np.asarray(la.apply_real_lens_traced(
                Eg, prescription=plate, wavelength=T.LAM, dx=dx, carrier=T.CARRIER,
                ray_subsample=4, n_workers=1, amplitude_model='screen',
                preserve_input_phase=True, fit_radius_beam_factor=2.0,
                use_gpu=gpu, _remap_launch_out=d))
    finally:
        LT.REMAP_FORWARD_RING_FILL = True
        LT.CUPY_AVAILABLE, LT.cp = False, None
    return Eo, d


def rel(a, b):
    c = np.vdot(a, b) / np.vdot(a, a)
    return float(np.linalg.norm(c * a - b) / np.linalg.norm(b))


cpu, dc = run(False, True)
gon, dg = run(True, True)
goff, dg0 = run(True, False)
print('ring engaged: cpu', dc.get('forward_ring'), '| gpu', dg.get('forward_ring'))
for nm, E in (('CPU ring on', cpu), ('GPU ring on', gon), ('GPU ring off (old gate)', goff)):
    print(f"{nm:24s}: vs exact slab {rel(E, Es):.3e}; off-beam {T._scores(E, pc)[1]:.2e}")
print(f"GPU ring on vs CPU: {rel(gon, cpu):.3e};  GPU ring off vs CPU: {rel(goff, cpu):.3e}")
