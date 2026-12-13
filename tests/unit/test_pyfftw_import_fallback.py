"""A pyFFTW that is installed but cannot be imported falls back, once, loudly.

Census H9, refactor 1b.  On two of the user's boxes the pyFFTW DLL is blocked
by Application Control: ``find_spec('pyfftw')`` finds the package, the lazy
``import pyfftw`` raises ImportError at the first FFT of size >= FFTW_MIN_SIZE,
and the dispatchers' fallback did not catch ImportError -- so every large FFT
raised (box B, PERF report section 10) and runners set module globals by hand.
Simulated here with ``sys.modules['pyfftw'] = None`` (the import then raises
ImportError).  On main the first call raises ImportError.
"""
import sys
import warnings

import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators import fft_infra as FI


@pytest.fixture
def blocked_pyfftw(monkeypatch):
    monkeypatch.setitem(sys.modules, 'pyfftw', None)
    monkeypatch.setattr(FI, 'pyfftw', None)
    monkeypatch.setattr(FI, 'PYFFTW_AVAILABLE', True)
    monkeypatch.setattr(FI, 'USE_PYFFTW', True)
    monkeypatch.setattr(FI, '_PYFFTW_IMPORT_ERROR', None)
    FI.reset_fft_backend()
    yield
    FI.reset_fft_backend()


def _field(n=256):
    x = (np.arange(n) - n / 2) * 4e-6
    X, Y = np.meshgrid(x, x)
    return np.exp(-(X ** 2 + Y ** 2) / (80e-6) ** 2
                  + 1j * 2e4 * X).astype(complex)


def test_blocked_import_falls_back_once_and_matches_scipy(blocked_pyfftw):
    E = _field()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        a = FI._fft2(E)
        b = FI._fft2(E)
    msgs = [str(r.message) for r in rec if 'pyFFTW' in str(r.message)]
    assert len(msgs) == 1, msgs                  # ONE warning
    assert 'cannot be imported' in msgs[0]
    assert FI.PYFFTW_AVAILABLE is False and FI.USE_PYFFTW is False
    assert FI._PYFFTW_IMPORT_ERROR.split(':')[0] in ('ImportError', 'ModuleNotFoundError')
    ref = np.fft.fft2(E) if not FI.SCIPY_FFT_AVAILABLE else \
        FI._ensure_scipy_fft_loaded().fft2(E, workers=FI.SCIPY_FFT_WORKERS)
    assert np.array_equal(a, ref) and np.array_equal(b, ref)
    st = FI.pyfftw_import_state(attempt=True)
    assert st['importable'] is False and st['available'] is False


def test_blocked_import_inside_an_entry_point_is_recorded(blocked_pyfftw):
    presc = la.make_singlet(R1=40e-3, R2=-40e-3, d=3e-3, glass='N-BK7',
                            aperture=0.9e-3)
    E = _field()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with la.recording_numerics() as recs:
            out = la.apply_real_lens(E, prescription=presc,
                                     wavelength=1.31e-6, dx=4e-6)
    assert np.all(np.isfinite(out))
    fp = recs[0]
    assert fp['fft'].get('pyfftw', 0) == 0
    assert fp['fft'].get('scipy', 0) + fp['fft'].get('numpy', 0) > 0
    env = fp['environment']['fft']
    assert env['configured_2d_backend'] in ('scipy', 'numpy')
    assert env['pyfftw_import']['import_error'].split(':')[0] in ('ImportError', 'ModuleNotFoundError')


def test_cache_key_reports_the_backend_that_will_run(blocked_pyfftw):
    k = la.numerics_cache_key()
    assert k['fft']['configured_2d_backend'] in ('scipy', 'numpy')
    # the key carries importability (the find_spec answer is record-only)
    assert k['fft']['pyfftw_importable'] is False
    assert F_env()['fft']['pyfftw_available'] is False


def F_env():
    from lumenairy import _fingerprint as _F
    return _F.numerics_environment()
