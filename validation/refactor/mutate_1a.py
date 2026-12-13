"""Mutation check for the 1a review items M1, M6, M12, M13, M16 (+ F1b, F7).

    python mutate_1a.py <repo>

Each mutation is a (file, old, new) text replacement applied in ``<repo>``
(use a throw-away worktree: the file is restored with ``git checkout``).  The
fingerprint test file is run; a mutation no test notices is a coverage gap.
"""
import os
import re
import subprocess
import sys

REPO = sys.argv[1]
PY = sys.executable
TESTS = ['tests/unit/test_numerics_fingerprint.py']
FP = 'lumenairy/_fingerprint.py'

MUTATIONS = [
    ('M1 drop the arithmetic tier from the key', FP,
     "KEY_TIERS = ('model', 'arithmetic')", "KEY_TIERS = ('model',)"),
    ('M6 warning hook stops stepping over wrapper frames', FP,
     "                    while f is not None and f.f_code in _WRAPPER_CODES:",
     "                    while False:"),
    ('M12 knobs omitted from the cache key', FP,
     "    env['knobs'] = _knob_state(tiers=tiers, for_key=for_key)",
     "    env['knobs'] = ({} if for_key else\n"
     "                    _knob_state(tiers=tiers, for_key=for_key))"),
    ('M13 resolved inverse_map always True',
     'lumenairy/elements/_lens_traced.py',
     "            inverse_map=(bool(_imap_mod.TRACED_INVERSE_MAP)\n"
     "                         if inverse_map is None else bool(inverse_map)),",
     "            inverse_map=True,"),
    ('M16 key flags only for modules already imported', FP,
     "        env['flags'] = module_flag_state(import_missing=True, "
     "tiers=tiers)",
     "        env['flags'] = module_flag_state(import_missing=False, "
     "tiers=tiers)"),
    ('F1b-a latches keyed again (_NUMBA, _KERNELS)', FP,
     "    '_GUARD_NAME_RE', '_KERNELS', '_NUMBA', '_PYFFTW_IMPORT_ERROR',",
     "    '_GUARD_NAME_RE', '_PYFFTW_IMPORT_ERROR',"),
    ('F1b-b knobs keyed regardless of owner', FP,
     "            if getattr(getter, '__module__', None) not in "
     "_KEY_KNOB_OWNERS:\n                continue\n",
     ""),
    ('F7 thread counts keyed again', FP,
     "    'fftw_threads': 'resources',\n",
     "    'fftw_threads': 'arithmetic',\n"),
    ('F2 materials dropped from the key', FP,
     "    env['materials'] = _materials(fresh=for_key)",
     "    env['materials'] = None if for_key else _materials(fresh=False)"),
    ('F3 silenced aperture guard not recorded',
     'lumenairy/elements/_lens_traced.py',
     "        _fpr.note_guard(\n            'traced:aperture_beam',",
     "        (lambda *a, **k: None)(\n            'traced:aperture_beam',"),
    ('F5 worker records not adopted', 'lumenairy/propagators/carrier.py',
     "        _fpr.adopt_child(out[k][3], worker={",
     "        (lambda *a, **k: None)(out[k][3], worker={"),
    ('F8 backend from find_spec again', FP,
     "    if out['use_pyfftw'] and out['pyfftw_available'] and importable:",
     "    if out['use_pyfftw'] and out['pyfftw_available']:"),
]


def run_tests():
    p = subprocess.run([PY, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                        '-rf'] + TESTS, cwd=REPO, capture_output=True,
                       text=True, env={**os.environ, 'MPLBACKEND': 'Agg',
                                       'PYTHONPATH': REPO})
    fails = sorted(set(re.findall(r'FAILED \S+::(\S+)', p.stdout)))
    last = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr
    return fails, last


only = sys.argv[2:]
for name, rel, old, new in MUTATIONS:
    if only and not any(name.startswith(o) for o in only):
        continue
    path = os.path.join(REPO, rel)
    src = open(path, encoding='utf-8').read()
    if src.count(old) != 1:
        print(f'{name}: PATTERN NOT UNIQUE/FOUND ({src.count(old)})',
              flush=True)
        continue
    open(path, 'w', encoding='utf-8', newline='').write(src.replace(old, new))
    try:
        fails, last = run_tests()
    finally:
        subprocess.run(['git', 'checkout', '--', rel], cwd=REPO, check=True)
    verdict = 'CAUGHT' if fails else 'NOT CAUGHT'
    print(f'{name}: {verdict} ({last}) {fails}', flush=True)
