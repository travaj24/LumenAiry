"""Which absolute phase is right?  A tilted beam through the traced element
with (a) carrier = untilted plane, residual tilt carried by 'remap', and
(b) carrier = the beam's own TiltedCarrier.  Oracle: exact ray trace of the
same input (eikonal S = OPL + L x_in) to the exit vertex plane; compare the
wave phase minus k*S, intensity-weighted mean (piston) and rms, over the
beam."""
import warnings

import numpy as np
from scipy.interpolate import LinearNDInterpolator

import _probe_common as pc
from _probe_common import la

warnings.filterwarnings('ignore')
LAM = 1.31e-6
TH = 2.85e-3
W = 6.0e-3
X0 = -1.5e-3
N, DX = 1024, 51e-6
n = la.get_glass_index('N-BK7', LAM)
R = 2 * (n - 1) * 0.2
presc = la.make_singlet(R, -R, 6e-3, 'N-BK7', aperture=50e-3)
KW = dict(amplitude_model='ray_density', preserve_input_phase='remap',
          remap_sampling='full', ray_subsample=1, on_noncollimated='ignore')
k = 2 * np.pi / LAM
E1 = pc.gauss_beam(N, DX, W, TH, 0.0, LAM, x0=X0)
orc = pc.oracle_rays(presc, LAM, W, TH, 0.0, x0=X0, n_across=201, extent=2.0)
x = pc.grid(N, DX)
X, Y = np.meshgrid(x, x)
S = LinearNDInterpolator(np.column_stack([orc['x'], orc['y']]), orc['S'])(X, Y)
for name, car in (('carrier untilted (residual via remap)', la.TiltedCarrier(np.inf, 0.0, 0.0)),
                  ('own TiltedCarrier', la.TiltedCarrier(np.inf, TH, 0.0, X0, 0.0)),
                  ('carrier=None, preserve_input_phase=True (element default)', None)):
    kw = dict(KW) if car is not None else dict(ray_subsample=1, on_noncollimated='ignore')
    for interp in (('field', 'phasor') if car is not None else ('field',)):
        if car is not None:
            kw['remap_interp'] = interp
        T = np.asarray(la.apply_real_lens_traced(E1, prescription=presc, wavelength=LAM,
                                                 dx=DX, carrier=car, **kw))
        I = np.abs(T) ** 2
        m = np.isfinite(S) & (I > 1e-2 * I.max())
        d = np.angle(T[m] * np.exp(-1j * k * S[m]))
        w = I[m] / I[m].sum()
        z = np.sum(w * np.exp(1j * d))
        pist = np.angle(z)
        rms = np.sqrt(np.sum(w * np.angle(np.exp(1j * (d - pist))) ** 2))
        print(f"{name:58s} [{interp}]: piston vs ray-trace eikonal {pist:+.4f} rad, "
              f"rms after piston {rms:.4f} rad, P/P0 {I.sum()/np.sum(np.abs(E1)**2):.6f}",
              flush=True)
