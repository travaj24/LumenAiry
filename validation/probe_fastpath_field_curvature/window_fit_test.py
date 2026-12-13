"""Minimal reproducer: the traced element's POLYNOMIAL ray-map fit on the
design-larch WINDOW (flat 3.2 mm N-BK7 plate), order (-2,-4), with the
PRODUCTION chain's own carrier for that group (chain_carriers_m2m4_onaxis.json,
call 5), exact incoming field.  Compares newton_fit='polynomial' (measured
fit residual published) / 'spline' / the branch default (polynomial with the
residual guard), C6 on; reports exit residual modes against the continued
rays and the design-plane profile against the exact-eikonal reference.

usage: python window_fit_test.py [N] [dx_um] [rs]
"""
import json
import os
import sys
import warnings

import numpy as np

import groups_larch_support as GS
from groups_larch_support import R, la, pc, LAM, PERIOD, TRAIL, trace, groups
import groups_larch_traced as G
import lumenairy.elements._lens_traced as LT

BASE = r'<repo>\validation\repro_traced_carrier_larch\validation_out'


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 6144
    dx = float(sys.argv[2]) * 1e-6 if len(sys.argv) > 2 else 2.5e-6
    rs = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    js = json.load(open(os.path.join(BASE, 'chain_carriers_m2m4_onaxis.json')))
    c5 = [c for c in js['calls'] if c['call'] == 5][0]
    car = la.TiltedCarrier(c5['R_in_m'], c5['L'], c5['M'], c5['x0_m'], c5['y0_m'])
    frb = c5.get('fit_radius_beam_factor')
    frb = None if frb in (None, 'None') else float(frb)
    mx, my = -2, -4
    j = 5
    k = 2 * np.pi / LAM
    x = pc.grid(N, dx)
    X, Y = np.meshgrid(x, x)
    xe, ye, Le, Me, w = R.emitter_at_doe(3, 3)
    L = Le + mx * LAM / PERIOD
    M = Me + my * LAM / PERIOD
    E_in, orc, Rfit = GS.exact_input(j, xe, ye, L, M, w, X, Y, N, dx, k)
    ref = np.load(os.path.join(BASE, 'exact_eikonal_ref_debug',
                               'exact_eikonal_ref_d_larch_em33_m-2-4.npz'), allow_pickle=True)
    xl, yl = ref['chief_landing_xy']
    print(f"window, order (-2,-4), emitter (3,3): chain carrier R={c5['R_in_m']*1e3:+.5f} mm "
          f"L={c5['L']:+.4e} M={c5['M']:+.4e} x0={c5['x0_m']*1e3:+.5f} y0={c5['y0_m']*1e3:+.5f} mm, "
          f"fit_radius_beam_factor={frb}; (my eikonal-fit R would be {Rfit*1e3:+.4f} mm); N={N} "
          f"dx={dx*1e6} um rs={rs}", flush=True)
    for lab, nf, action in (('polynomial, guard off', 'polynomial', 'off'),
                            ('spline', 'spline', 'off'),
                            ('polynomial + guard (branch default)', 'polynomial', 'spline')):
        diag = {}
        old = LT.POLY_FIT_RESIDUAL_ACTION
        LT.POLY_FIT_RESIDUAL_ACTION = action
        try:
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter('always')
                E1 = np.asarray(la.apply_real_lens_traced(
                    E_in, prescription=groups[j]['prescription'], wavelength=LAM, dx=dx,
                    ray_subsample=rs, carrier=car, remap_interp='field', newton_fit=nf,
                    fit_radius_beam_factor=frb, _remap_launch_out=diag,
                    **{k_: v for k_, v in G.CHAIN_KW.items()}))
        finally:
            LT.POLY_FIT_RESIDUAL_ACTION = old
        md = pc.residual_modes(E1, dx, LAM, orc)
        r0 = md['r0']
        Ed = GS.to_design(E1, j, dx)
        mt, mr, relf, reli = GS.score(Ed, dx, ref, xl, yl)
        pf = diag.get('poly_fit_residual')
        fell = any('Falling back' in str(q.message) for q in wl)
        print(f"  {lab:36s}: fit residual {('%.4f waves OPL, %.3f px position (n=%d)' % (pf['opl_rms_waves'], pf['pos_rms_px'], pf['n_samples'])) if pf else 'n/a'}"
              f"{' -> FELL BACK TO SPLINE' if fell else ''}", flush=True)
        print(f"      exit residual vs rays: pointing {md['tilt_x']*LAM/r0*1e3:+.4f}/{md['tilt_y']*LAM/r0*1e3:+.4f} mrad "
              f"defocus {md['defocus']:+.4f} coma {md['coma_x']:+.4f}/{md['coma_y']:+.4f} ast "
              f"{md['astig0']:+.4f}/{md['astig45']:+.4f} rms_ptf {md['rms_ptf_waves']:.4f} waves", flush=True)
        print(f"      design plane vs exact ref: annulus 6-10 um {mt['ann']:+.1f} dB (ref {mr['ann']:+.1f}), "
              f"EE3/5/8 {mt['ee3']:.4f}/{mt['ee5']:.4f}/{mt['ee8']:.4f} (ref {mr['ee3']:.4f}/{mr['ee5']:.4f}/"
              f"{mr['ee8']:.4f}), relL2 field {relf:.4f} intensity {reli:.4f}, centroid "
              f"({mt['cx']*1e6:+.2f},{mt['cy']*1e6:+.2f}) um", flush=True)


if __name__ == '__main__':
    main()
