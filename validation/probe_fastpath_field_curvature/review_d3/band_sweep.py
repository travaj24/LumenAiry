import sys
tree = sys.argv[1]
sys.argv = [sys.argv[0], tree, 'fold']
src = open('r10_escape.py').read().split("{'fold': fold")[0]
g = {'__name__': 'x'}
exec(src, g)
np, LT, check, LAM = g['np'], g['LT'], g['check'], g['LAM']
N, dx, w, R = 2048, 2.0e-6, 1.2e-3, -30e-3
c, _ = check(N, dx, w, R, [])
print('single: beyond_band_to_main', c['beyond_band_to_main'], 's2m', c['second_to_main'])
thd = LAM / (np.pi * w); band = 128 * thd
for amp in (0.5, 0.2):
    miss = []
    for m in np.arange(0.5, 3.0001, 0.05):
        c, _ = check(N, dx, w, R, [(m * band, amp)])
        s2m = c['second_to_main']
        ok = s2m > LT.C6_SECOND_LOBE_FRAC_MAX
        sep = c['second_lobe_sep_thd']
        if not ok:
            miss.append(round(m, 2))
        print(f'amp {amp} at {m:.2f} band ({m*band*1e3:.1f} mrad): s2m {s2m:.3f} beyond {c["beyond_band_to_main"]:.3f} '
              f'sep {sep:.1f} thd (true {m*128:.1f}) -> {"REFUSE" if ok else "PASS"}', flush=True)
    print('amp', amp, 'passes at', miss)
