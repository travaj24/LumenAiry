"""The revised paraxial read-out measurement against the MEASURED error, on
the review's fixtures (r7_profiles.py / r7_zR.py constructions): exact
converging sphere U = A exp(i k S(R)), lambda 1.31 um, N 1536 x 4 um; exact
reference = the exact angular spectrum of U on the read-out tile (MFT, no band
limit); paraxial = carrier_referenced_focus_readout (Collins / Sziklas).

Cases: Gaussians w 0.33 / 0.45 / 0.75 / 1.00 mm and soft-edged stops a 0.97 /
1.50 / 2.10 mm (R -20 mm read at its focus), a Gaussian decentred 0.4 mm, a
far-from-focus beam (R -200 mm read at 20 mm), a diverging one (R +40 mm),
a ghost of 2.5e-5 of the power, a 2 % noise floor, a NaN pixel.  Printed:
predicted field error (rms, piston removed), measured field rel L2, ratio,
support radius, phase at the support radius, time of the measurement.

usage: python readout_measure_check.py [N]
"""
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, TREE)
import numpy as np  # noqa: E402, I001
import lumenairy as la  # noqa: E402
import lumenairy.propagators.carrier as CM  # noqa: E402

LAM = 1.31e-6
K = 2 * np.pi / LAM
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1536
DX = 4e-6 * 1536 / N
x = (np.arange(N) - N / 2) * DX
X, Y = np.meshgrid(x, x)
RR = np.hypot(X, Y)


def stop(a, w):
    e = 2 * DX
    u = np.clip((RR - (a - e / 2)) / e, 0.0, 1.0)
    return np.exp(-(RR / w) ** 2) * 0.5 * (1 + np.cos(np.pi * u))


def run(name, A, R, Z, dxo, no, tr='collins'):
    S = np.sign(R) * (np.sqrt(RR ** 2 + R ** 2) - abs(R))
    U = (A * np.exp(1j * K * S)).astype(complex)
    env = (U * np.exp(-1j * K * RR ** 2 / (2 * R))).astype(complex)
    t0 = time.time()
    m = CM._paraxial_readout_measure(env, R, Z, LAM, DX, DX, window=(0.5 * no * dxo, 0.5 * no * dxo, 0.0, 0.0))
    tm = time.time() - t0
    meas = float('nan')
    if np.all(np.isfinite(U)):
        F0 = np.asarray(la.angular_spectrum_propagate_mft(U, Z, LAM, DX, dxo, no, bandlimit=False))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                t1 = time.time()
                Fp = np.asarray(CM.carrier_referenced_focus_readout(
                    env, R, Z, LAM, DX, dx_out=dxo, N_out=no, transport=tr,
                    on_focus_containment='ignore', on_replica='ignore',
                    on_paraxial_aberration='ignore'))
                tro = time.time() - t1
                c = np.vdot(Fp, F0) / np.vdot(Fp, Fp)
                meas = float(np.linalg.norm(c * Fp - F0) / np.linalg.norm(F0))
            except Exception as e:  # noqa: BLE001
                print(f"{name}: read-out raised {type(e).__name__}", flush=True)
                tro = float('nan')
    else:
        tro = float('nan')
    pred = m['predicted_field_error']
    print(f"{name:30s} pred {pred:.3e} meas {meas:.3e} ratio {meas/max(pred,1e-300):.2f} | support "
          f"{m['support_radius']*1e3:.3f} mm phase@support {m['phase_support_waves']:.4f} wave | "
          f"nonfinite {m['nonfinite']} | measure {tm*1e3:.0f} ms of read-out {tro:.2f} s "
          f"(stride {m['stride']})", flush=True)


def main():
    Rf, Zf = -20e-3, 20e-3
    for w in (0.33e-3, 0.45e-3, 0.75e-3, 1.0e-3):
        run(f'Gaussian w {w*1e3:.2f} mm at focus', np.exp(-(RR / w) ** 2), Rf, Zf, 1e-6, 768)
    for a in (0.97e-3, 1.5e-3, 2.1e-3):
        run(f'stop a {a*1e3:.2f} mm at focus', stop(a, a / 1.57), Rf, Zf, 1e-6, 768)
    run('Gaussian w 0.45 decentred 0.4', np.exp(-(((X - 0.4e-3) ** 2 + Y ** 2) / 0.45e-3 ** 2)), Rf, Zf, 1e-6, 768)
    run('R -200 mm read at 20 mm', np.exp(-(RR / 0.75e-3) ** 2), -200e-3, 20e-3, 4e-6, 512)
    run('R +40 mm read at 20 mm', np.exp(-(RR / 0.4e-3) ** 2), 40e-3, 20e-3, 6e-6, 512)
    g = np.exp(-(RR / 0.4e-3) ** 2)
    run('w 0.4 + ghost 0.02 at 2.4 mm', g + 0.02 * np.exp(-(((X - 2.4e-3) ** 2 + Y ** 2) / 0.05e-3 ** 2)), Rf, Zf, 1e-6, 768)
    rng = np.random.default_rng(1)
    run('w 0.4 + 2 % noise floor', g + 0.02 * np.exp(2j * np.pi * rng.random(g.shape)), Rf, Zf, 1e-6, 768)
    gn = g.astype(complex).copy()
    gn[N // 3, N // 3] = np.nan
    run('w 0.4 + one NaN pixel', gn, Rf, Zf, 1e-6, 768)


if __name__ == '__main__':
    main()
