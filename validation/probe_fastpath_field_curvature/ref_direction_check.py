import glob, numpy as np
for fn in sorted(glob.glob('*stop19p444mm.npz')) + sorted(glob.glob('*_nostop.npz')):
    d = np.load(fn, allow_pickle=True)
    E = d['crop_design']; dx = float(d['dx']); lam = float(d['lam'])
    k = 2*np.pi/lam
    # angular spectrum centroid = mean transverse direction cosine of the field
    F = np.fft.fftshift(np.fft.fft2(E)); P = abs(F)**2
    n = E.shape[0]; f = np.fft.fftshift(np.fft.fftfreq(n, dx))
    FX, FY = np.meshgrid(f, f)
    Lc = float((P*FX).sum()/P.sum()*lam); Mc = float((P*FY).sum()/P.sum()*lam)
    print(f"{fn:60s} field mean direction cosines L={Lc:+.2e} M={Mc:+.2e} (k*L = {k*Lc*1e-6:+.4f} rad/um)")
