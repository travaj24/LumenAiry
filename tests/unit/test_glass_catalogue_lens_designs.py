"""The catalogue glasses of the lens design files are in the registry, with
OpticStudio's own index.

Every glass named in the .zmx files of designs cedar, alder, willow, birch and larch and of the
achromat candidates that GLASS_REGISTRY lacked: six CDGM (H-BAK7, H-FK61B,
H-LAK53B, H-ZF3, H-ZF7LA, H-ZLAF55D) and five SCHOTT (N-LAK8, N-LAK9,
N-PK52A, N-SF1, N-SK2).  Each is a bundled Sellmeier row transcribed from
the manufacturer's Zemax catalogue as installed with OpticStudio 2023 R1
(CDGM.AGF updated June 2022; SCHOTT.AGF status 27 October 2022), all
catalogue dispersion formula 2 (Sellmeier 1).

The reference values below are OpticStudio's index (INDX operand, system
at 20 C and 1 atm, through ZOS-API in a new scratch system) at 1290, 1310
and 1330 nm, as the float it returns.  The library reproduces them to
round-off.  Before these rows existed, every lookup raised ValueError
("not in registry").
"""
import pytest

from lumenairy.glass import (
    GLASS_REGISTRY,
    GLASS_VALIDITY,
    SELLMEIER_COEFFICIENTS,
    get_glass_index,
)

WAVES_M = (1.29e-6, 1.31e-6, 1.33e-6)

_OPTICSTUDIO_INDEX = {
    'H-BAK7': (1.5539074583795798, 1.5536650718439526,
                1.5534238827526348),
    'H-FK61B': (1.4878542663684875, 1.4877047616216175,
                1.4875560252339841),
    'H-LAK53B': (1.7337319527275687, 1.733385852641592,
                1.7330413653070078),
    'H-ZF3': (1.6875841137149505, 1.6872250672641533,
                1.686871789607033),
    'H-ZF7LA': (1.7679116577979728, 1.7674985353253554,
                1.767093620530587),
    'H-ZLAF55D': (1.8084208635062162, 1.8080532998026753,
                1.8076896035348884),
    'N-LAK8': (1.6929707930366065, 1.6926299217603944,
                1.6922901119703797),
    'N-LAK9': (1.6719107923029703, 1.6715868732362358,
                1.6712640104722518),
    'N-PK52A': (1.4878982149080273, 1.4877509818622987,
                1.4876045601923769),
    'N-SF1': (1.6875832757903648, 1.687219932261427,
                1.6868622241921774),
    'N-SK2': (1.591933116367837, 1.591694730002241,
                1.5914579920142453),
}


@pytest.mark.parametrize('glass', sorted(_OPTICSTUDIO_INDEX))
def test_the_index_is_opticstudios(glass):
    for wl, n_os in zip(WAVES_M, _OPTICSTUDIO_INDEX[glass]):
        n = float(get_glass_index(glass, wl))
        assert abs(n - n_os) <= 1e-14, (
            f'{glass} at {wl * 1e9:.0f} nm: {n!r} vs OpticStudio {n_os!r}')


@pytest.mark.parametrize('glass', sorted(_OPTICSTUDIO_INDEX))
def test_each_glass_is_a_bundled_row_with_its_catalogue_range(glass):
    assert GLASS_REGISTRY[glass] == '__sellmeier__'
    assert glass in SELLMEIER_COEFFICIENTS
    lo, hi = GLASS_VALIDITY[glass]
    assert lo < WAVES_M[0] and WAVES_M[-1] < hi
