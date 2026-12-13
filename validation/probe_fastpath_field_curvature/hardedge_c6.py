"""Reconcile two hard-edge readings on the review fixture (f 10 mm singlet,
3 mm gap, 5 mm traced plate, N 1536): the reviewer's annulus / hard aperture
(C6-on 0.97 / 0.70 vs off 0.23 / 0.28, at rs 4, inverse_map=False, frb 2.0)
against my super-Gaussian-20 flat-top (on 0.137 vs off 0.126, rs 1, the
element defaults).  Same plate, same read-out plane (the plate exit); varied:
the edge (pixel-hard aperture vs SG20 vs SG6), ray_subsample 1 vs 4, and
inverse_map False vs the default.  Field rel L2 vs the exact slab.

usage: python hardedge_c6.py
"""
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402, I001
import d3_twobeam_onoff as T  # noqa: E402

T.LT.C6_CONGRUENCE_CHECK = 'record'


def plate(E, launch, rs, imap):
    T.LT.REMAP_STATIONARY_PHASE_LAUNCH = launch
    kw = dict(prescription=T.PLATE, wavelength=T.LAM, dx=T.DX, carrier=T.CAR, ray_subsample=rs,
              n_workers=1, amplitude_model='ray_density', preserve_input_phase='remap',
              remap_sampling='full', fit_radius_beam_factor=2.0)
    if imap is not None:
        kw['inverse_map'] = imap
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return np.asarray(T.la.apply_real_lens_traced(E, **kw))
    finally:
        T.LT.REMAP_STATIONARY_PHASE_LAUNCH = True


def main():
    R = T.R
    beams = {
        'hard aperture r 0.9 mm (w 0.9)': np.exp(-(R / 0.9e-3) ** 2) * (R <= 0.9e-3),
        'annulus 40 % obscuration (w 0.9)': np.exp(-(R / 0.9e-3) ** 2) * (R <= 0.9e-3) * (R >= 0.36e-3),
        'flat-top SG20 0.8 mm': np.exp(-(R / 0.8e-3) ** 20),
        'flat-top SG6 0.8 mm': np.exp(-(R / 0.8e-3) ** 6),
    }
    for name, E0 in beams.items():
        E = T.lens_exit(E0)
        ref = np.asarray(T.la.angular_spectrum_propagate(E, 5e-3, T.LAM / T.NB, T.DX))
        row = []
        for rs, imap in ((1, None), (4, False), (4, None)):
            fon = T.scores(plate(E, True, rs, imap), ref)[0]
            foff = T.scores(plate(E, False, rs, imap), ref)[0]
            row.append(f"rs {rs} imap {imap}: on {fon:.3e} off {foff:.3e} ({fon/foff:.2f})")
        print(f"{name:34s} | " + ' | '.join(row), flush=True)


if __name__ == '__main__':
    main()
