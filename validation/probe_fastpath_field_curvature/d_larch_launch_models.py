"""Emitter models compared at the system stop (grating plane, 9.722 mm):
the amplitude profile each produces there, mapped through the real
collimator by exact rays from the emitter point (the group walk's oracle).

  C  chain launch: paraxial Gaussian exp(-r^2/w^2) on a plane at Z1
     (w = Z1 theta0): intensity per unit area of a PLANE, Gaussian in
     tan(theta) -- r = Z1 tan(theta).
  R  point-source reference: Gaussian weight exp(-2 theta^2/theta0^2) per
     unit (theta_x, theta_y) cell -- Gaussian in the ANGLE.
  Z  Zemax source as the file defines it: object-space NA 0.16, Gaussian
     apodization G = 2.3, amplitude exp(-G rho^2) with rho LINEAR IN SINE
     (rho = sin(theta) / 0.16 -- established in 11.11: Zemax's Huygens FWHM
     matches that diffraction integral, 3.617 vs 3.632 um), ray aiming off.
     (The file's SURF 2 is a user DLL, us_gskew.dll, PARM1 0.004 mm.)
  Zt the same apodization read with rho linear in tan(theta) (for contrast).
  G  physical Gaussian beam of waist W0, far field: intensity per solid angle
     cos^2(theta) exp(-2 sin^2(theta)/theta0^2) (for reference).

Each profile is normalised to its own on-axis value; the power outside the
stop radius is given for each (as a fraction of the power at the stop plane).

usage: python d_larch_launch_models.py <out_dir>
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d_larch_group_oracle_walk as W  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

np = W.np


def main():
    out = os.path.abspath(sys.argv[1])
    os.makedirs(out, exist_ok=True)
    planes, par = W.oracle_planes()
    TL, TM, h, w_ref, n = par
    last_a = [p for p in planes if p[0] == 'A'][-1]
    x, y, L, M, alive, opd = last_a[3]
    X2, Y2 = x.reshape(n, n), y.reshape(n, n)
    ok = alive.reshape(n, n)
    dxo_y, dxo_x = np.gradient(np.where(ok, X2, np.nan), h, h)
    dyo_y, dyo_x = np.gradient(np.where(ok, Y2, np.nan), h, h)
    det_stop = np.abs(dxo_x * dyo_y - dxo_y * dyo_x)            # stop area per (TL, TM) cell
    Ls, Ms = np.sin(TL), np.sin(TM)
    Ns = np.sqrt(np.clip(1 - Ls ** 2 - Ms ** 2, 1e-12, 1))
    tx, ty = Ls / Ns, Ms / Ns                                   # tan components
    dtx_y, dtx_x = np.gradient(tx, h, h)
    dty_y, dty_x = np.gradient(ty, h, h)
    det_plane = np.abs(dtx_x * dty_y - dtx_y * dty_x)           # unit-plane area per cell
    th0 = W.LAM / (np.pi * W.C.W0)
    t2 = tx ** 2 + ty ** 2
    s2 = Ls ** 2 + Ms ** 2
    tm = np.tan(np.arcsin(0.16))
    models = {
        'C  chain: paraxial Gaussian on a plane at Z1 (Gaussian in tan theta)':
            np.exp(-2 * t2 / th0 ** 2) * det_plane,
        'R  point-source reference (Gaussian in angle)': w_ref.reshape(n, n),
        'Z  Zemax file: OBNA 0.16, apodization G 2.3, rho linear in sine':
            np.exp(-2 * 2.3 * s2 / 0.16 ** 2) * np.cos(TL) * np.cos(TM),
        'Zt same apodization, rho linear in tan (contrast)':
            np.exp(-2 * 2.3 * t2 / tm ** 2) * det_plane,
        'G  physical Gaussian beam far field (Gaussian in sin theta)':
            (1 - s2) * np.exp(-2 * s2 / th0 ** 2) * np.cos(TL) * np.cos(TM),
    }
    xc = float(np.nanmean(np.where(ok, X2, np.nan)[n // 2 - 2:n // 2 + 3, n // 2 - 2:n // 2 + 3]))
    yc = float(np.nanmean(np.where(ok, Y2, np.nan)[n // 2 - 2:n // 2 + 3, n // 2 - 2:n // 2 + 3]))
    rr = np.hypot(X2 - xc, Y2 - yc)
    stop = W.STOP_R
    # where the oracle's outermost rays (its 2.6 theta0 hull; the first group's zero ring sits at
    # 0.985-1.0 of the support radius there) land at the stop plane
    t1 = TL[n // 2, :]
    for frac in (float(np.arcsin(0.16)) / float(t1.max()), 0.95, 0.985, 1.0):
        k = int(np.argmin(np.abs(t1 - frac * t1.max())))
        print(f"ray at theta_x = {t1[k]/th0:.3f} theta0 = {t1[k]:.4f} rad (sin {np.sin(t1[k]):.4f}) lands at r = "
              f"{float(np.hypot(X2[n // 2, k] - xc, Y2[n // 2, k] - yc))*1e3:.3f} mm at the stop plane", flush=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    store = {}
    for i, (name, wgt) in enumerate(models.items()):
        I = wgt / det_stop                                       # intensity at the stop
        g = ok & np.isfinite(I) & (det_stop > 0)
        bins = np.linspace(0, 1.15 * stop, 116)
        idx = np.digitize(rr[g], bins)
        prof = np.array([np.mean(I[g][idx == k]) if np.any(idx == k) else np.nan for k in range(1, len(bins))])
        rc = 0.5 * (bins[1:] + bins[:-1])
        prof = np.sqrt(prof / prof[0])
        pw = wgt[g]
        frac_out = float(pw[rr[g] > stop].sum() / pw.sum())
        store[name] = dict(r_mm=(rc * 1e3).tolist(), amplitude=prof.tolist(), power_outside_stop=frac_out)
        letter = name.split()[0]
        ax.plot(rc * 1e3, prof, label=f'{name}  (outside stop {100*frac_out:.3f} %)')
        k = int(len(rc) * (0.55 + 0.1 * i))
        ax.annotate(letter, (rc[k] * 1e3, prof[k]))
        print(f"{name}: power outside the {stop*1e3:.3f} mm stop {100*frac_out:.4f} %; amplitude at "
              f"r = 5 / 8 / 9.722 mm: " + ' / '.join(f'{np.interp(r, rc, prof):.4f}' for r in (5e-3, 8e-3, stop)),
              flush=True)
    ax.axvline(stop * 1e3, color='k', lw=0.8, ls='--')
    ax.set_xlabel('radius at the stop plane (mm)')
    ax.set_ylabel('amplitude (relative to on-axis)')
    ax.set_title('Design larch, emitter (3,3): emitter models at the 9.722 mm stop')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'launch_models_at_stop.png'), dpi=130)
    json.dump(store, open(os.path.join(out, 'launch_models_at_stop.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
