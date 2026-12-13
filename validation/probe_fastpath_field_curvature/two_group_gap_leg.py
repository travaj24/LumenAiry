"""Two-group f/5 chain (lens, 2 mm gap, 3.2 mm plate): where does the exit
error come from?  All compared on the chain's own lattice against the exact
composition (tangent_facet lens on the fine grid, exact ASM gap, exact slab).

  A  chain [lens, plate], final_distance 0           (the audit's (a))
  B  chain [lens], final_distance 2 mm (the FINAL-leg path), then the exact
     slab applied to its field on its own grid
  C  the exact gap field handed to the traced plate (chain settings)

usage: python two_group_gap_leg.py [N]
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, '.')
import lumenairy as la  # noqa: E402

LAM = 1.31e-6


def ferr(F, ref):
    c = np.vdot(ref, F) / np.vdot(ref, ref)
    return float(np.linalg.norm(F - c * ref) / np.linalg.norm(F))


def gauss(N, dx, w):
    x = (np.arange(N) - N // 2) * dx
    return (np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w ** 2)).astype(complex)


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    dx = 4e-3 / N
    nb = float(la.get_glass_index('N-BK7', LAM))
    R = 2 * (nb - 1) * 8e-3
    lens = la.make_singlet(R, -R, 2e-3, 'N-BK7', aperture=4e-3)
    plate = la.make_singlet(np.inf, np.inf, 3.2e-3, 'N-BK7', aperture=4e-3)
    Nr, dr = 2048, 4e-3 / 2048
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        El = np.asarray(la.apply_real_lens(gauss(Nr, dr, 0.8e-3), prescription=lens,
                                           wavelength=LAM, dx=dr, surface_model='tangent_facet',
                                           on_screen_obliquity='silent'))
        Eg = np.asarray(la.angular_spectrum_propagate(El, 2e-3, LAM, dr))
        Es = np.asarray(la.angular_spectrum_propagate(Eg, 3.2e-3, LAM / nb, dr))
        rA = la.propagate_traced_carrier_chain(
            gauss(N, dx, 0.8e-3), [{'prescription': lens, 'gap_before': 0.0},
                                   {'prescription': plate, 'gap_before': 2e-3}],
            LAM, dx, final_distance=0.0, n_workers=1)
        FA = np.asarray(rA.field)
        refA = np.asarray(la.angular_spectrum_propagate_mft(Es, 0.0, LAM, dr, rA.dx, FA.shape[0],
                                                            bandlimit=False))
        print(f"A chain [lens, plate] exit vs exact composition: {ferr(FA, refA):.3e} "
              f"(dx {rA.dx*1e6:.3f} um, stages R_out "
              f"{[round(s['R_out']*1e3, 4) for s in rA.stages if 'R_out' in s]} mm)", flush=True)
        rB = la.propagate_traced_carrier_chain(
            gauss(N, dx, 0.8e-3), [{'prescription': lens, 'gap_before': 0.0}],
            LAM, dx, final_distance=2e-3, n_workers=1)
        FB = np.asarray(rB.field)
        refB = np.asarray(la.angular_spectrum_propagate_mft(Eg, 0.0, LAM, dr, rB.dx, FB.shape[0],
                                                            bandlimit=False))
        print(f"B chain [lens] + 2 mm final leg vs exact gap field: {ferr(FB, refB):.3e}", flush=True)
        st = [s for s in rA.stages]
        for s in st:
            print("   stage", {k: (round(v, 6) if isinstance(v, float) else v)
                               for k, v in s.items() if k in ('name', 'R_in', 'R_out', 'dx', 'power')})


if __name__ == '__main__':
    main()
