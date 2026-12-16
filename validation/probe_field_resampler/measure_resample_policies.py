"""Measure every complex-field interpolation policy the library used, and the one
kernel that replaces them, against an EXACT reference.

Field: a Gaussian beam (1/e amplitude radius ``w``) with a known tilt and / or
curvature (and a steep super-Gaussian variant), evaluated in closed form both on
the source grid and at the target positions.  Targets: the source grid shifted
by a fraction of a pixel, and the source grid magnified about its centre.
Pitch: square and non-square (``dy = 1.6 dx``).  Swept: the phase step per
pixel of the field (tilt family: ``k L dx``; curvature family: the step at the
beam radius, ``k w dx / |R|``).

Policies (what each site did at the stage-2 base):

* ``bilinear``        -- order-1 interpolation of the real and imaginary parts
                         (both displaced remaps' default, the 2-D remap's
                         launch-lattice step, the GBD Jones-node upsample).
* ``phasor``          -- ``|E|`` bilinear times the bilinear unit phasor, not
                         renormalised (the traced element's legacy route).
* ``cubic``           -- ``map_coordinates(order=3, prefilter=True,
                         mode='constant')`` of the complex field, no de-chirp
                         (``mft.resample_field``'s spline leg).
* ``cubic_dechirp``   -- the same after dividing out the exact quadratic
                         reference, put back at the targets (the tangent-facet
                         remap's arithmetic with a perfect fit).
* ``amp_phase_cubic`` -- cubic ``|E|`` times cubic ``cos`` / ``sin`` of the
                         phase, mode 'nearest' (the Maslov output upsample).
* ``quintic_old``     -- the base tree's shared quintic resampler (spline
                         coefficients with the prefilter's mirror boundary,
                         sampled as if zero outside).
* ``kernel``          -- the new kernel, order 5, no reference.
* ``kernel_dechirp``  -- the new kernel, order 5, exact reference.
* ``kernel3_dechirp`` -- the new kernel, order 3, exact reference.

Metrics per case: relative L2 of the complex field, power ratio (target sum of
``|E|^2`` over the exact one), wing error (peak ``|E - E_exact|^2`` in the annulus
``1.5 w <= r <= 3 w`` over the peak intensity, dB), wing excess (peak intensity
in that annulus over the exact peak there, dB), and the kernel's PREDICTED kept
power for the policy's order (``field_resample.residual_step_report``) next to
the measured power ratio.  Cuts through the centre row are stored for the
listed cases and plotted (linear and dB, one plot per figure, PNGs are not
tracked).

usage: python measure_resample_policies.py [outdir]   (default: this folder)
       python measure_resample_policies.py --perf [outdir]   (4096^2 timing / memory)
"""
import json
import os
import sys
import time

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.join(HERE, '..', '..') not in sys.path:
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))

from lumenairy._math import field_resample as FR  # noqa: E402

LAM = 1.0e-6
K0 = 2.0 * np.pi / LAM
N = 256
DX = 1.0e-6
STEPS = (0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.4, 2.0, 2.5, 3.0)
SHIFTS = (0.1, 0.25, 0.5)
MAGS = (0.8, 1.25)
PITCH_RATIOS = (1.0, 1.6)
POLICIES = ('bilinear', 'phasor', 'cubic', 'cubic_dechirp', 'amp_phase_cubic',
            'quintic_old', 'kernel', 'kernel_dechirp', 'kernel3_dechirp')
POLICY_ORDER = {'bilinear': 1, 'phasor': 1, 'cubic': 3, 'cubic_dechirp': 3,
                'amp_phase_cubic': 3, 'quintic_old': 5, 'kernel': 5,
                'kernel_dechirp': 5, 'kernel3_dechirp': 3}
CUT_CASES = {('tilt', 1.0, 'shift', 0.5, 0.4), ('tilt', 1.0, 'shift', 0.5, 1.4),
             ('tilt', 1.0, 'shift', 0.5, 2.5), ('curv', 1.0, 'shift', 0.5, 1.4),
             ('steep', 1.0, 'shift', 0.5, 1.4), ('tilt', 1.6, 'mag', 1.25, 1.4)}


def field(family, step, dx, dy, w):
    """(callable E(x, y), callable reference phase(x, y))."""
    L = M = 0.0
    R = np.inf
    pw = 2.0
    if family in ('tilt', 'steep'):
        L = step / (K0 * dx)
        M = step / (K0 * dy)
        if family == 'steep':
            pw = 16.0
    elif family == 'curv':
        R = -K0 * w * dx / step
    else:
        raise ValueError(family)
    iR = 0.0 if not np.isfinite(R) else 1.0 / R

    def E(x, y):
        r2 = x * x + y * y
        amp = np.exp(-(r2 / (w * w)) ** (pw / 2.0))
        return amp * np.exp(1j * K0 * (L * x + M * y + 0.5 * iR * r2))

    ref = FR.quadratic_reference(L, M, iR, 0.0, iR, k0=K0)
    return E, ref


def targets(kind, par, x, y, dx, dy):
    X, Y = np.meshgrid(x, y)
    if kind == 'shift':
        return X + par * dx, Y + par * dy
    return X * par + 0.3 * dx, Y * par + 0.3 * dy


def apply_policy(pol, Es, ref, x, y, xt, yt, dx, dy):
    """Sample the source samples ``Es`` (grid ``x``, ``y``) at ``(xt, yt)``."""
    rows = (yt - y[0]) / dy
    cols = (xt - x[0]) / dx
    crd = np.vstack([rows.ravel(), cols.ravel()])
    sh = xt.shape
    if pol == 'bilinear':
        z = (map_coordinates(Es.real, crd, order=1, mode='constant', cval=0.0)
             + 1j * map_coordinates(Es.imag, crd, order=1, mode='constant',
                                    cval=0.0))
        return z.reshape(sh)
    if pol == 'phasor':
        a = np.abs(Es)
        ph = np.where(a > 0, Es / np.maximum(a, 1e-300), 1.0 + 0j)
        am = map_coordinates(a, crd, order=1, mode='constant', cval=0.0)
        pr = map_coordinates(ph.real, crd, order=1, mode='constant', cval=1.0)
        pi = map_coordinates(ph.imag, crd, order=1, mode='constant', cval=0.0)
        return (am * (pr + 1j * pi)).reshape(sh)
    if pol in ('cubic', 'cubic_dechirp'):
        F = Es
        if pol == 'cubic_dechirp':
            F = Es * np.exp(-1j * ref(x[None, :], y[:, None]))
        z = map_coordinates(F, crd, order=3, mode='constant', cval=0.0
                            ).reshape(sh)
        if pol == 'cubic_dechirp':
            z = z * np.exp(1j * ref(xt, yt))
        return z
    if pol == 'amp_phase_cubic':
        a = np.abs(Es)
        p = np.angle(Es)
        am = map_coordinates(a, crd, order=3, mode='nearest')
        c = map_coordinates(np.cos(p), crd, order=3, mode='nearest')
        s = map_coordinates(np.sin(p), crd, order=3, mode='nearest')
        return (am * c + 1j * (am * s)).reshape(sh)
    if pol == 'quintic_old':
        cr = spline_filter(Es.real, order=5, mode='grid-constant')
        ci = spline_filter(Es.imag, order=5, mode='grid-constant')
        z = (map_coordinates(cr, crd, order=5, mode='grid-constant', cval=0.0,
                             prefilter=False)
             + 1j * map_coordinates(ci, crd, order=5, mode='grid-constant',
                                    cval=0.0, prefilter=False))
        return z.reshape(sh)
    order = 3 if pol == 'kernel3_dechirp' else 5
    use_ref = ref if pol.endswith('dechirp') else None
    fs = FR.prepare_field_spline(Es, dx=dx, dy=dy, x0=x[0], y0=y[0],
                                 reference=use_ref, order=order,
                                 on_undersampled='ignore', record=False)
    return FR.sample_field_spline(fs, xt, yt)


def metrics(Ei, Ee, xt, yt, w):
    d = Ei - Ee
    nE = np.linalg.norm(Ee)
    Ie = np.abs(Ee) ** 2
    r = np.sqrt(xt * xt + yt * yt)
    ann = (r >= 1.5 * w) & (r <= 3.0 * w)
    pk = Ie.max()
    werr = np.abs(d[ann]) ** 2
    wexc = (np.abs(Ei[ann]) ** 2).max() / max(Ie[ann].max(), 1e-300)
    return {'relL2': float(np.linalg.norm(d) / nE),
            'power': float((np.abs(Ei) ** 2).sum() / Ie.sum()),
            'wing_err_dB': float(10 * np.log10(max(werr.max(), 1e-300) / pk)),
            'wing_excess_dB': float(10 * np.log10(max(wexc, 1e-300)))}


def run(outdir):
    rows = []
    cuts = {}
    for pr in PITCH_RATIOS:
        dx, dy = DX, DX * pr
        x = (np.arange(N) - N / 2) * dx
        y = (np.arange(N) - N / 2) * dy
        w = 0.12 * N * dx
        for family in ('tilt', 'curv', 'steep'):
            for step in STEPS:
                Ef, ref = field(family, step, dx, dy, w)
                Es = Ef(x[None, :], y[:, None])
                pred = {}
                for o in (1, 3, 5):
                    rep = FR.residual_step_report(Es, o)
                    pred[o] = rep['kept_power']
                    if o == 5:
                        stepinfo = {k: rep[k] for k in rep
                                    if k.startswith('step_')}
                ref_res = Es * np.exp(-1j * ref(x[None, :], y[:, None]))
                pred_dc = {o: FR.residual_step_report(ref_res, o)['kept_power']
                           for o in (3, 5)}
                for kind, pars in (('shift', SHIFTS), ('mag', MAGS)):
                    for par in pars:
                        xt, yt = targets(kind, par, x, y, dx, dy)
                        Ee = Ef(xt, yt)
                        for pol in POLICIES:
                            Ei = apply_policy(pol, Es, ref, x, y, xt, yt, dx, dy)
                            m = metrics(Ei, Ee, xt, yt, w)
                            o = POLICY_ORDER[pol]
                            m['predicted_power'] = (pred_dc[o]
                                                    if pol.endswith('dechirp')
                                                    else pred[o])
                            m.update(dict(pitch_ratio=pr, family=family,
                                          step=step, target=kind, par=par,
                                          policy=pol))
                            m.update(stepinfo)
                            rows.append(m)
                            key = (family, pr, kind, par, step)
                            if key in CUT_CASES:
                                j = N // 2
                                c = cuts.setdefault(
                                    '%s_p%.1f_%s%.2f_s%.2f' % key,
                                    {'x_um': (xt[j] * 1e6).tolist(),
                                     'exact': (np.abs(Ee[j]) ** 2).tolist()})
                                c[pol] = (np.abs(Ei[j]) ** 2).tolist()
    with open(os.path.join(outdir, 'results_policies.json'), 'w') as f:
        json.dump(rows, f, indent=0)
    with open(os.path.join(outdir, 'results_cuts.json'), 'w') as f:
        json.dump(cuts, f)
    summary(rows, outdir)
    plot_cuts(cuts, outdir)


def summary(rows, outdir):
    """Worst case over targets and pitches, per policy x family x step."""
    lines = ['family step | ' + ' | '.join(POLICIES)]
    out = {}
    for family in ('tilt', 'curv', 'steep'):
        for step in STEPS:
            cells = []
            for pol in POLICIES:
                sel = [r for r in rows if r['family'] == family
                       and r['step'] == step and r['policy'] == pol]
                worst = max(sel, key=lambda r: r['relL2'])
                pmin = min(r['power'] for r in sel)
                pmax = max(r['power'] for r in sel)
                wing = max(r['wing_err_dB'] for r in sel)
                predw = max(abs(r['predicted_power'] - r['power'])
                            for r in sel if r['target'] == 'shift'
                            and r['par'] == 0.5 and r['pitch_ratio'] == 1.0)
                out.setdefault(pol, {}).setdefault(family, {})[str(step)] = {
                    'relL2_max': worst['relL2'], 'power_min': pmin,
                    'power_max': pmax, 'wing_err_dB_max': wing,
                    'pred_minus_meas_halfpx': predw}
                cells.append('%.2e/%.4f/%.0f' % (worst['relL2'], pmin, wing))
            lines.append('%s %.2f | ' % (family, step) + ' | '.join(cells))
    with open(os.path.join(outdir, 'summary_policies.json'), 'w') as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(outdir, 'summary_policies.txt'), 'w') as f:
        f.write('cells: worst relL2 / min power ratio / worst wing error dB '
                '(over shift 0.1,0.25,0.5 px, mag 0.8,1.25, pitch ratio 1, '
                '1.6)\n')
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def plot_cuts(cuts, outdir):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    for name, c in cuts.items():
        xs = np.asarray(c['x_um'])
        for scale in ('lin', 'dB'):
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for lab in ('exact',) + POLICIES:
                v = np.asarray(c[lab])
                v = v / max(np.asarray(c['exact']).max(), 1e-300)
                if scale == 'dB':
                    v = 10 * np.log10(np.maximum(v, 1e-16))
                ax.plot(xs, v, lw=2.5 if lab == 'exact' else 1.0,
                        ls='-' if lab in ('exact', 'kernel_dechirp') else '--',
                        label=lab)
            ax.set_xlabel('x (um)')
            ax.set_ylabel('intensity / exact peak' + (' (dB)' if scale == 'dB'
                                                      else ''))
            ax.set_title(name)
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(os.path.join(outdir, 'cut_%s_%s.png' % (name, scale)),
                        dpi=110)
            plt.close(fig)


def perf(outdir):
    """Time and peak traced memory (tracemalloc sees NumPy buffers) of each
    policy on a 4096^2 complex128 field sampled at a 0.37 px shift."""
    import tracemalloc
    n = 4096
    x = (np.arange(n) - n / 2) * DX
    w = 0.15 * n * DX
    Ef, ref = field('tilt', 0.3, DX, DX, w)
    Es = Ef(x[None, :], x[:, None])
    rows_t = (np.arange(n, dtype=np.float64) + 0.37)
    R, C = np.meshgrid(rows_t, rows_t, indexing='ij')
    res = {}
    for pol in ('bilinear', 'cubic', 'quintic_old', 'kernel', 'kernel_dechirp',
                'kernel_noreport', 'kernel3', 'kernel1'):
        tracemalloc.start()
        t0 = time.perf_counter()
        crd = np.vstack([R.ravel(), C.ravel()])
        if pol == 'bilinear':
            z = (map_coordinates(Es.real, crd, order=1, mode='constant')
                 + 1j * map_coordinates(Es.imag, crd, order=1, mode='constant'))
        elif pol == 'cubic':
            z = map_coordinates(Es, crd, order=3, mode='constant')
        elif pol == 'quintic_old':
            cr = spline_filter(Es.real, order=5, mode='grid-constant')
            ci = spline_filter(Es.imag, order=5, mode='grid-constant')
            z = (map_coordinates(cr, crd, order=5, mode='grid-constant',
                                 prefilter=False)
                 + 1j * map_coordinates(ci, crd, order=5, mode='grid-constant',
                                        prefilter=False))
            del cr, ci
        else:
            del crd
            crd = None
            t1 = time.perf_counter()
            fs = FR.prepare_field_spline(
                Es, dx=DX, dy=DX, x0=x[0], y0=x[0],
                reference=ref if pol == 'kernel_dechirp' else None,
                order={'kernel3': 3, 'kernel1': 1}.get(pol, 5),
                on_undersampled='ignore', record=(pol != 'kernel_noreport'))
            t2 = time.perf_counter()
            z = FR.sample_field_spline_index(fs, R, C)
            res.setdefault(pol, {})['prepare_s'] = t2 - t1
            del fs
        dt = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        del z, crd
        res.setdefault(pol, {}).update({'seconds': dt, 'peak_GB': peak / 1e9})
        print(pol, res[pol], flush=True)
    t0 = time.perf_counter()
    FR.residual_step_report(Es, 5)
    res['step_report_only'] = {'seconds': time.perf_counter() - t0}
    with open(os.path.join(outdir, 'results_perf_4096.json'), 'w') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    od = os.path.abspath(args[0]) if args else HERE
    os.makedirs(od, exist_ok=True)
    if '--perf' in sys.argv:
        perf(od)
    else:
        run(od)
