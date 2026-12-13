"""D3 case (c): the gap-frame test's 15-wave-class r^4 beam (Gaussian w0 1.5 mm,
phase k 2e7 r^4, r_in = inf, 1024 x 4 um), through the two-singlet relay.
Measured: which element call the one-congruence check flags, and at that call
C6 on vs C6 off vs a wave reference (apply_real_lens tangent_facet on the same
grid, the field carrying its own phase): x-cut in dB, enclosed energy, field
and intensity rel L2.  Also: the input's sampling (radius beyond which the
phase step per pixel exceeds pi -- aliased content), and the ray landing map
of the r^4 wavefront through g1 + 40 mm (Jacobian sign: does it fold).

usage: python d3_case_c.py
"""
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, TREE)
sys.path.insert(0, os.path.join(TREE, 'tests', 'unit'))
import numpy as np  # noqa: E402, I001
import lumenairy as la  # noqa: E402
import lumenairy.elements as ELM  # noqa: E402
import lumenairy.elements._lens_traced as LT  # noqa: E402
import test_niche_gap_frame_observable as G  # noqa: E402

LT.C6_CONGRUENCE_CHECK = 'record'
WL, K = G._WL, G._K
n, dx, w0 = G._N, G._DX, G._W0


def main():
    env0, X, Y = G._gauss(n, dx, w0)
    r2 = X ** 2 + Y ** 2
    env = (np.abs(env0) * np.exp(1j * K * 2e7 * r2 ** 2)).astype(np.complex128)
    r_alias = (np.pi / (K * 8e7 * dx)) ** (1 / 3)
    p_out = float(np.sum(np.abs(env0[np.sqrt(r2) > r_alias]) ** 2) / np.sum(np.abs(env0) ** 2))
    print(f"input: phase step per pixel exceeds pi beyond r = {r_alias*1e3:.3f} mm "
          f"({r_alias/w0:.2f} w0); input power beyond it {p_out:.3f}; grid half-width "
          f"{n*dx/2*1e3:.3f} mm", flush=True)
    # ray map: x_out = x + z (8e7 x^3 - x / f) after g1 (f ~ 196 mm) + 40 mm
    f1 = 1.0 / ((float(la.get_glass_index('N-BK7', WL)) - 1) * (2 / 200e-3))
    x = np.linspace(0, n * dx / 2, 2001)
    jac = 1 + 40e-3 * (24e7 * x ** 2 - 1 / f1)
    print(f"ray map through g1 (f {f1*1e3:.1f} mm) + 40 mm: Jacobian min {jac.min():.3f} "
          f"(folds if < 0)", flush=True)
    calls = []
    orig = ELM.apply_real_lens_traced

    def hook(E, **kw):
        d = kw.pop('_remap_launch_out', None) or {}
        out = orig(E, _remap_launch_out=d, **kw)
        calls.append((np.asarray(E).copy(), dict(kw), np.asarray(out).copy(), dict(d)))
        return out
    ELM.apply_real_lens_traced = hook
    try:
        G._chain(env, dx)
    finally:
        ELM.apply_real_lens_traced = orig
    for i, (E, kw, out, d) in enumerate(calls):
        c = d.get('c6_congruence')
        print(f"call {i} ({kw['prescription'].get('name')}): C6 engaged {d.get('engaged')}; check "
              f"{None if c is None else {k: c[k] for k in ('second_to_main', 'beat_frac', 'action')}}",
              flush=True)
        if not c or c.get('action') == 'passed':
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            Eoff = None
            LT.REMAP_STATIONARY_PHASE_LAUNCH = False
            try:
                Eoff = np.asarray(orig(E, **kw))
            finally:
                LT.REMAP_STATIONARY_PHASE_LAUNCH = True
            Eref = np.asarray(la.apply_real_lens(E, prescription=kw['prescription'], wavelength=WL,
                                                 dx=kw['dx'], surface_model='tangent_facet',
                                                 on_screen_obliquity='silent'))
        ax = (np.arange(n) - n // 2) * kw['dx']
        Rr = np.hypot(*np.meshgrid(ax, ax))
        for nm, Eo in (('C6 on ', out), ('C6 off', Eoff)):
            cc = np.vdot(Eo, Eref) / np.vdot(Eo, Eo)
            Ef = cc * Eo
            fe = float(np.linalg.norm(Ef - Eref) / np.linalg.norm(Eref))
            ie = float(np.linalg.norm(np.abs(Ef) ** 2 - np.abs(Eref) ** 2) / np.linalg.norm(np.abs(Eref) ** 2))
            ee = [float((np.abs(Ef) ** 2)[Rr <= r].sum() / (np.abs(Ef) ** 2).sum()) for r in (0.5e-3, 1e-3, 1.5e-3)]
            print(f"   {nm}: field rel L2 {fe:.3e} intensity {ie:.3e} | EE 0.5/1/1.5 mm "
                  + ' '.join('%.4f' % v for v in ee), flush=True)
        eer = [float((np.abs(Eref) ** 2)[Rr <= r].sum() / (np.abs(Eref) ** 2).sum()) for r in (0.5e-3, 1e-3, 1.5e-3)]
        print("   wave ref EE 0.5/1/1.5 mm " + ' '.join('%.4f' % v for v in eer), flush=True)
        pk = float(np.max(np.abs(Eref[n // 2]) ** 2))
        print("   x cut dB re ref peak (ref / on / off) at x = 0, 0.5, 1.0, 1.5, 1.9 mm:", flush=True)
        for xm in (0.0, 0.5e-3, 1.0e-3, 1.5e-3, 1.9e-3):
            q = int(np.argmin(np.abs(ax - xm)))
            db = [10 * np.log10(max(abs(v[n // 2, q]) ** 2 / pk, 1e-30)) for v in (Eref, out * (np.vdot(out, Eref) / np.vdot(out, out)), Eoff * (np.vdot(Eoff, Eref) / np.vdot(Eoff, Eoff)))]
            print(f"     {xm*1e3:.1f} mm: " + ' / '.join('%.2f' % v for v in db), flush=True)


if __name__ == '__main__':
    main()
