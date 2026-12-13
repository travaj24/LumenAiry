import sys, warnings
tree = sys.argv[1]
sys.argv = [sys.argv[0], tree, 'oos']
src = open('r9_oos.py').read().split("if __name__ == '__main__':")[0]
g = {'__name__': 'x'}
exec(src, g)
np, CM, RR, X, DX = g['np'], g['CM'], g['RR'], g['X'], g['DX']
lam = 1.31e-6; k = 2*np.pi/lam
def soft(a, e):
    u = np.clip((RR - (a - e/2))/e, 0, 1); return 0.5*(1+np.cos(np.pi*u))
cases = {'hard flat r1.2': (RR <= 1.2e-3)*1.0,
         'soft 1 px': soft(1.2e-3, 1*DX), 'soft 1.5 px': soft(1.2e-3, 1.5*DX), 'soft 2 px': soft(1.2e-3, 2*DX),
         'soft 3 px': soft(1.2e-3, 3*DX),
         'hard on sloping amp (1 + 0.4 x/a)': (1 + 0.4*X/1.2e-3)*(RR <= 1.2e-3),
         'hard on Gaussian w1.2 r1.0': np.exp(-(RR/1.2e-3)**2)*(RR <= 1.0e-3)}
for name, A in cases.items():
    R = -20e-3
    S = np.sign(R)*(np.sqrt(RR**2+R**2)-abs(R)); U = (A*np.exp(1j*k*S)).astype(complex)
    env = (U*np.exp(-1j*k*RR**2/(2*R))).astype(complex)
    m = CM._paraxial_readout_measure(env, R, 20e-3, lam, DX, DX, window=(384e-6, 384e-6, 0.0, 0.0))
    print(f"{name:36s} hard_edge {m['hard_edge']} ratio {m['hard_edge_ratio']:.3f}", flush=True)
    g['run'](name, lam, A, R, 20e-3, 1e-6, 768)
