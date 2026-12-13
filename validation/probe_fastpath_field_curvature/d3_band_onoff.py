"""C6 on vs off (vs the exact slab) and the one-congruence verdict in the band
the beat confirmation moved (separations ~1.5-3 theta_d), on the reviewer's
fixture (d3_twobeam_onoff.py's geometry and scoring).

usage: python d3_band_onoff.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402, I001
import d3_twobeam_onoff as T  # noqa: E402

T.LT.C6_CONGRUENCE_CHECK = 'record'


def main():
    g = np.exp(-(T.R / 0.7e-3) ** 2)
    for ratio in (1.0, 0.3):
        for dth in (1.25e-3, 1.5e-3, 1.75e-3, 2.25e-3, 2.5e-3):
            E0 = g * (np.exp(1j * T.K * 0.5 * dth * T.X) + ratio * np.exp(-1j * T.K * 0.5 * dth * T.X))
            E = T.lens_exit(E0)
            ref = np.asarray(T.la.angular_spectrum_propagate(E, 5e-3, T.LAM / T.NB, T.DX))
            Eon, don = T.plate(E, True)
            Eoff, _ = T.plate(E, False)
            son, soff = T.scores(Eon, ref), T.scores(Eoff, ref)
            c = don.get('c6_congruence') or {}
            sc = c.get('strongest_candidate') or {}
            print(f"r{ratio} {dth*1e3:.2f} mrad: field on {son[0]:.3e} off {soff[0]:.3e} "
                  f"({'ON WORSE' if son[0] > soff[0] else 'on better'}) | I on {son[1]:.3e} off "
                  f"{soff[1]:.3e} | verdict second/main {c.get('second_to_main', float('nan')):.4f} "
                  f"(strongest candidate {sc.get('to_main', float('nan')):.3f} at "
                  f"{sc.get('sep_thd', float('nan')):.2f} theta_d, beat {sc.get('beat_frac', float('nan')):.3f}"
                  f" contrast {sc.get('beat_contrast', float('nan')):.1f}) -> {c.get('action')}", flush=True)


if __name__ == '__main__':
    main()
