"""Item 1: the C6 fit's slope SAMPLES on the chain input vs the exact input.
Wrapped nearest-neighbour residual slopes (the fit's own measurement) inside
the beam; their difference, its spatial spectrum, and the fields' own
difference in amplitude and phase."""
import sys
import numpy as np
sys.path.insert(0, '.')
import lumenairy.elements._lens_traced as LT  # noqa: E402
from lumenairy.propagators.carrier import _exact_sphere_eikonal  # noqa: E402

LAM = 1.31e-6
DXC = 1.442706830990462e-06
CAR = -0.0056530386987987576
K0 = 2 * np.pi / LAM
ri = np.load('<scratch>/plate_ref_in.npy')
ci = np.load('<scratch>/chain_plate_in.npy')
n = ri.shape[0]
W = _exact_sphere_eikonal((n, n), DXC, DXC, LAM, CAR)
x = (np.arange(n) - n // 2) * DXC
rr = np.hypot(x[None, :], x[:, None])
w = float(LT._input_beam_amp_radius(ri, DXC, DXC))
c = np.vdot(ci, ri) / np.vdot(ci, ci)
ci = c * ci
zr = ri * np.exp(-1j * K0 * W)
zc = ci * np.exp(-1j * K0 * W)
m = rr < 1.5 * w
dph = np.angle(zc * np.conj(zr))
dA = (np.abs(ci) - np.abs(ri)) / np.abs(ri).max()
print(f"field difference inside 1.5 w: phase rms {np.sqrt(np.mean(dph[m]**2)):.3e} rad, max {np.abs(dph[m]).max():.3e}; "
      f"amplitude rms {np.sqrt(np.mean(dA[m]**2)):.3e} of peak, max {np.abs(dA[m]).max():.3e}")
for nm, z in (('exact', zr), ('chain', zc)):
    sx = np.angle(z[:, 1:] * np.conj(z[:, :-1])) / (K0 * DXC)
    mm = (rr[:, 1:] < 1.5 * w)
    print(f"{nm}: x-slope samples inside 1.5 w: rms {np.sqrt(np.mean(sx[mm]**2))*1e6:.1f} urad")
sxr = np.angle(zr[:, 1:] * np.conj(zr[:, :-1]))
sxc = np.angle(zc[:, 1:] * np.conj(zc[:, :-1]))
dd = (sxc - sxr) / (K0 * DXC)
mm = rr[:, 1:] < 1.5 * w
print(f"slope-sample difference chain - exact inside 1.5 w: rms {np.sqrt(np.mean(dd[mm]**2))*1e6:.1f} urad, "
      f"max {np.abs(dd[mm]).max()*1e6:.1f} urad, mean {np.mean(dd[mm])*1e6:+.2f} urad")
# spectrum of the phase difference inside the beam (windowed)
win = np.where(rr < 1.5 * w, 1.0, 0.0)
F = np.abs(np.fft.fftshift(np.fft.fft2(dph * win))) ** 2
f = np.fft.fftshift(np.fft.fftfreq(n, DXC))
fr = np.hypot(f[None, :], f[:, None])
fn = 0.5 / DXC
for lo, hi in [(0, 0.01), (0.01, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.5)]:
    sel = (fr >= lo * fn) & (fr < hi * fn)
    print(f"  phase-difference power at {lo:.2f}-{hi:.2f} of Nyquist: {F[sel].sum()/F.sum():.3f}")
# where the strongest spectral peak is
k = np.unravel_index(np.argmax(np.where(fr > 0.02 * fn, F, 0)), F.shape)
print(f"  strongest peak beyond 0.02 Nyquist: fx {f[k[1]]/fn:+.3f}, fy {f[k[0]]/fn:+.3f} of Nyquist")
