"""Does the 2-D displaced remap still smooth fine input structure?

The fixture of tests/unit/test_audit2609_a2_displaced_models.py (class
TestL9RemapLatticeSmoothingIsAnnounced): a decentred N-BK7 singlet, 2 mm
aperture, N = 2048 at a 2 um field pitch, where the 181 x 181 launch lattice
is 11.1 um.  The input carries a ripple of 2.2 launch samples per period
(the audit's fixture) on a Gaussian.  For each route ('inverse', the
default; 'bilinear', the legacy lattice route) and for the pointwise traced
element sampled at every pixel (``apply_real_lens_traced(ray_subsample=1)``,
the reference) and the field-grid screen path, the ripple TRANSFER is
measured: the exit field with the ripple divided by the exit field without
it, its ripple sideband relative to its zero order as a complex spectrum
(:func:`_transfer`), over the input's own.  Also the field relative L2 of
each route against the traced reference.

Run for the audit's ripple and for ripple periods whose in-glass
propagation phase ``pi lambda_glass t / P^2`` is 1, 0.3 and 0.06 rad: the
remap is geometric and carries no in-glass diffraction, so it can follow
the traced element only where that phase is small.

usage: python measure_remap2d_ripple.py [OUT_JSON]   (cwd = the tree)
"""
import json
import os
import sys
import warnings

import numpy as np

LAM = 0.55e-6
N, DX = 2048, 2e-6
M_RIPPLE = 0.2


def _rx(dec):
    return dict(surfaces=[dict(radius=19.6e-3, glass_before='AIR',
                               glass_after='N-BK7', decenter=dec),
                          dict(radius=-27.4e-3, glass_before='N-BK7',
                               glass_after='AIR', decenter=dec)],
                thicknesses=[2.5e-3], aperture_diameter=2.0e-3)


def _transfer(out_r, out_0, period):
    """Complex ripple transfer: the exit field with the ripple divided by the
    exit field without it, over the lit pupil (|out_0| > 0.3 of its peak);
    the ripple's sideband (+-25 % about the input ripple frequency along x,
    within 25 % of it along y) relative to the zero-order lobe, as a
    COMPLEX spectrum, so diffraction in the glass (which turns amplitude
    ripple into phase ripple) does not change it."""
    a0 = np.abs(out_0)
    m = a0 > 0.3 * a0.max()
    R = np.where(m, out_r / np.where(m, out_0, 1.0), 0.0)
    S = np.abs(np.fft.fft2(R)) ** 2
    fx = np.fft.fftfreq(R.shape[1], DX)[None, :]
    fy = np.fft.fftfreq(R.shape[0], DX)[:, None]
    f0 = 1.0 / period
    side = ((np.abs(fx) > 0.75 * f0) & (np.abs(fx) < 1.25 * f0)
            & (np.abs(fy) < 0.25 * f0))
    dc = (np.abs(fx) < 0.25 * f0) & (np.abs(fy) < 0.25 * f0)
    return float(np.sqrt(S[side].sum() / S[dc].sum()))


def one_period(la, LR, X, Y, period):
    E0 = np.exp(-(X ** 2 + Y ** 2) / (0.67e-3) ** 2).astype(np.complex128)
    E = (E0 * (1.0 + M_RIPPLE * np.cos(2 * np.pi * X / period))
         ).astype(np.complex128)
    rx = _rx((0.3e-3, 0.0))
    lam_glass = LAM / float(la.get_glass_index('N-BK7', LAM))
    res = {'N': N, 'dx': DX, 'ripple_period_m': period,
           'ripple_launch_samples_per_period': period / (2.0e-3 / 180.0),
           'in_glass_phase_rad': float(np.pi * lam_glass * 2.5e-3
                                       / period ** 2),
           'input_transfer': _transfer(E, E0, period)}

    def runs(fn):
        return np.asarray(fn(E)), np.asarray(fn(E0))
    # references: the traced element sampled at every field pixel
    # (ray_subsample=1) and the field-grid screen path (the default surface
    # model), which the audit measured resolving the ripple
    for name, fn in (
            ('traced', lambda F: la.apply_real_lens_traced(
                F, prescription=rx, wavelength=LAM, dx=DX, ray_subsample=1,
                on_resample='ignore')),
            ('screen', lambda F: la.apply_real_lens(
                F, prescription=rx, wavelength=LAM, dx=DX))):
        r, r0 = runs(fn)
        res[name] = {'transfer': _transfer(r, r0, period)}
        if name == 'traced':
            ref, ref0 = r, r0
    for mode in ('inverse', 'bilinear'):
        LR.DISPLACED_REMAP_2D_INTERP = mode
        out, out0 = runs(lambda F: la.apply_real_lens(
            F, prescription=rx, wavelength=LAM, dx=DX,
            surface_model='displaced', on_resample='ignore'))
        z = np.vdot(ref, out)
        ph = np.conj(z / abs(z)) if z != 0 else 1.0
        o, o0 = out * ph, out0 * ph
        res[mode] = {'transfer': _transfer(out, out0, period),
                     'rel_l2_vs_traced': float(np.linalg.norm(o - ref)
                                               / np.linalg.norm(ref)),
                     # (a) the field without the ripple; (b) the ripple
                     # component alone (with minus without), one common
                     # piston for all three
                     'rel_l2_vs_traced_no_ripple': float(
                         np.linalg.norm(o0 - ref0) / np.linalg.norm(ref0)),
                     'rel_l2_vs_traced_ripple_component': float(
                         np.linalg.norm((o - o0) - (ref - ref0))
                         / np.linalg.norm(ref - ref0))}
    for k in ('traced', 'screen', 'inverse', 'bilinear'):
        res[k]['transfer_over_input'] = (res[k]['transfer']
                                         / res['input_transfer'])
    print('period %.1f um, in-glass phase %.3f rad: ' % (
        period * 1e6, res['in_glass_phase_rad'])
        + '; '.join('%s transfer %.3f ripple relL2 %.3g' % (
            k, res[k]['transfer_over_input'],
            res[k].get('rel_l2_vs_traced_ripple_component', float('nan')))
            for k in ('traced', 'inverse', 'bilinear')), flush=True)
    return res


def main(out_json):
    sys.path.insert(0, os.getcwd())
    import lumenairy as la
    import lumenairy.elements._lens_real as LR
    warnings.simplefilter('ignore')
    ax = (np.arange(N) - N / 2) * DX
    X, Y = np.meshgrid(ax, ax)
    lam_glass = LAM / float(la.get_glass_index('N-BK7', LAM))
    # the audit's ripple (2.2 launch samples per period), then periods
    # whose in-glass propagation phase pi lambda_glass t / P^2 is 1, 0.3 and
    # 0.06 rad at the vertex thickness
    periods = [2.2 * 2.0e-3 / 180.0] + [
        float(np.sqrt(np.pi * lam_glass * 2.5e-3 / ph))
        for ph in (1.0, 0.3, 0.06)]
    res = [one_period(la, LR, X, Y, p) for p in periods]
    with open(out_json, 'w', encoding='ascii') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'results_remap2d_ripple.json'))
