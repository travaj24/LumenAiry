"""``fft_threads`` must round-trip BOTH thread counts it sets.

``set_fft_threads(n)`` pins pyFFTW AND scipy.fft to ``n``; the shipped state
is pyFFTW at the capped CPU count and scipy.fft at ``workers=-1``.  The knob
registry and ``lumenairy_context`` used to snapshot ``get_fft_threads()`` (the
pyFFTW count) only, so restoring after ANY override pinned scipy.fft to that
count: measured -1 -> 8 on a 32-thread box after ``override(fft_threads=1)``.
Found by the numerics-fingerprint cache-key test (refactor stage 1, 1a).
Fails on main 6752ebae (SCIPY_FFT_WORKERS == 8 after each block).
"""
import lumenairy as la
from lumenairy.propagators import fft_infra as FI


def _state():
    return (FI.FFTW_THREADS, FI.SCIPY_FFT_WORKERS)


def test_override_restores_both_counts():
    FI.set_fft_threads(None)                    # shipped state
    before = _state()
    assert before[1] == -1
    with la.override(fft_threads=2):
        assert _state() == (2, 2)
    assert _state() == before


def test_lumenairy_context_restores_both_counts():
    FI.set_fft_threads(None)
    before = _state()
    with la.lumenairy_context(fft_threads=3):
        assert _state() == (3, 3)
    assert _state() == before


def test_knob_snapshot_restore_round_trip():
    from lumenairy import _knobs
    FI.set_fft_threads(None)
    snap = _knobs.snapshot()
    FI.set_fft_threads(5)
    _knobs.restore(snap)
    assert FI.SCIPY_FFT_WORKERS == -1
    assert FI.FFTW_THREADS == FI._default_fftw_threads()


def test_an_explicit_pin_is_still_a_pin():
    FI.set_fft_threads(None)
    try:
        with la.override(fft_threads=FI._default_fftw_threads()):
            # explicitly asking for the default COUNT pins scipy.fft too
            assert FI.SCIPY_FFT_WORKERS == FI._default_fftw_threads()
        assert FI.SCIPY_FFT_WORKERS == -1
    finally:
        FI.set_fft_threads(None)
