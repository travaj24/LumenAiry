"""perf/traced-pipeline: the row-band thread evaluator must not move a bit.

``carrier._rows_eval`` evaluates the whole-grid ELEMENTWISE reference-phase
builders in row bands on a thread pool.  The claim is bit-identity with the
single whole-grid expression (``ROW_THREADS = 1``), because every element is
computed by the same ufunc sequence from the same operands.  These tests ask
for ``np.array_equal`` on the byte view at grid sizes above the threading
threshold, with band counts that do NOT divide the grid (ragged last band),
for each builder that was switched over, and for the in-place band loop of
the residual-eikonal de-chirp (``carrier._rows_map``).

The readout and MFT cases failed on Linux CI only: NumPy's temporary
elision (glibc builds) swapped the operands of ``a * temporary`` for the
whole grid but not for a band under 256 KiB, and NumPy's complex multiply is
not bitwise commutative (``carrier._mul_into_temp`` documents both).  They
are the regression gate for that, and it is only visible on a build that
elides.
"""
from __future__ import annotations

import numpy as np
import pytest

import lumenairy.propagators.carrier as CAR
from lumenairy.propagators.carrier_field import CarrierSpec, FieldGrid

LAM = 1.31e-6


@pytest.fixture
def threads():
    old_t, old_m = CAR.ROW_THREADS, CAR.ROW_THREADS_MIN_ELEMS
    CAR.ROW_THREADS_MIN_ELEMS = 1 << 12

    def _set(n):
        CAR.ROW_THREADS = n
    yield _set
    CAR.ROW_THREADS, CAR.ROW_THREADS_MIN_ELEMS = old_t, old_m


def _same(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape
            and np.array_equal(np.ascontiguousarray(a).view(np.uint8),
                               np.ascontiguousarray(b).view(np.uint8)))


@pytest.mark.parametrize('shape', [(1003, 997), (512, 2048), (2049, 300)])
def test_exact_sphere_eikonal(threads, shape):
    args = (shape, 1.1e-6, 1.1e-6, LAM, -7.3e-3)
    threads(1)
    ref = CAR._exact_sphere_eikonal(*args, centre=(1.2e-4, -3.0e-4))
    threads(7)
    got = CAR._exact_sphere_eikonal(*args, centre=(1.2e-4, -3.0e-4))
    assert _same(ref, got)


@pytest.mark.parametrize('LM', [(0.02, -0.035), (-0.004, 0.0), (0.0, 0.05)])
def test_tilt_exactness_phase(threads, LM):
    args = ((1501, 1203), 0.9e-6, 0.9e-6, LAM, -7.3e-3, LM[0], LM[1], -1)
    threads(1)
    ref = CAR._tilt_exactness_phase(*args, centre=(2e-4, 1e-4))
    threads(5)
    got = CAR._tilt_exactness_phase(*args, centre=(2e-4, 1e-4))
    assert ref is not None and _same(ref, got)


def test_phasor_on(threads):
    g = FieldGrid((1100, 1100), 1.0e-6, origin=(1e-4, -2e-4))
    car = CarrierSpec(R=-7.3e-3, centre=(5e-4, -1e-3), tilt=(0.01, -0.02),
                      piston=0.0)
    threads(1)
    ref = car.phasor_on(g, LAM, sign=-1, with_piston=False)
    threads(6)
    got = car.phasor_on(g, LAM, sign=-1, with_piston=False)
    assert _same(ref, got)


def test_exact_readout_prefix(threads):
    n, dx, R = 640, 2e-6, -1.5e-3
    c = (np.arange(n) - n / 2) * dx
    r2 = c[None, :] ** 2 + c[:, None] ** 2
    E = (np.exp(-r2 / (1.6e-4) ** 2)
         * np.exp(1j * 2 * np.pi / LAM * np.sign(R)
                  * (np.sqrt(r2 + R * R) - abs(R)))).astype(np.complex128)
    kw = dict(dx_out=2e-7, N_out=48, N_fine=n, window_factor=1e6,
              on_replica='warn', on_readout_window='warn')
    threads(1)
    ref = CAR.carrier_referenced_exact_focus_readout(E, R, abs(R), LAM, dx,
                                                     **kw)
    threads(8)
    got = CAR.carrier_referenced_exact_focus_readout(E, R, abs(R), LAM, dx,
                                                     **kw)
    assert _same(ref, got)


def test_rows_map_in_place_band_loop(threads):
    rng = np.random.default_rng(0)
    base = (rng.standard_normal((997, 801))
            + 1j * rng.standard_normal((997, 801)))
    ph = rng.standard_normal((997, 801))
    bd = 37

    def run(n):
        threads(n)
        r = base.copy()

        def band(b0):
            b1 = min(997, b0 + bd)
            r[b0:b1] *= np.exp(-1j * 3.7 * ph[b0:b1])
        CAR._rows_map(band, range(0, 997, bd), max_threads=4)
        return r
    assert _same(run(1), run(4))


@pytest.mark.parametrize('n', [1000, 1 << 16])
def test_mul_into_temp_keeps_the_written_operand_order(n):
    """``a * tmp`` through the helper is ``np.multiply(a, tmp)`` bit for bit
    below (16 kB) and above (1 MiB) NumPy's 256 KiB elision threshold, and
    lands in ``tmp``.  On the NumPy builds measured (2.4 / 2.5, Linux and
    Windows) ``b * a`` differs from ``a * b`` in about one imaginary part in
    three, which is why the order matters."""
    rng = np.random.default_rng(3)
    a = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    b = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    want = np.multiply(a, b)
    tmp = b * 1.0
    got = CAR._mul_into_temp(a, tmp)
    assert got is tmp and _same(want, got)


@pytest.mark.parametrize('sep', [True, False])
def test_asm_mft_bluestein_bands(threads, sep):
    from lumenairy.propagators.mft import angular_spectrum_propagate_mft
    rng = np.random.default_rng(5)
    n = 2100
    E = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    args = (E, 2.0e-4, LAM, 1.0e-6, 0.37e-6, 300)
    kw = dict(centre_out=(4e-6, -7e-6), bandlimit=True,
              _bluestein_separable=sep)
    threads(1)
    ref = angular_spectrum_propagate_mft(*args, **kw)
    threads(6)
    got = angular_spectrum_propagate_mft(*args, **kw)
    assert _same(ref, got)
