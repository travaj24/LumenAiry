"""A Zemax surface whose optical effect the loader drops must be refused
(stage-1 rule), not imported as a plain conic with a warning -- reproducer,
was ledgered as a strict xfail (achromat wave agent, measured in tree
c3765572); passes since the step-2 surface-type refusal.

Before that change load_zemax_zmx imported a BINARY_2 (radial diffractive phase) surface
through the unsupported-SURFTYPE branch: the base conic only, its PARM table
dropped, its XDAT phase-coefficient rows not read at all, and one
"imported surface shape is likely WRONG" warning per surface; no ray tracer
or chain has a phase surface for it.  It is now refused unless the caller
names the type in ignore_surface_types.
"""
import os
import warnings

import pytest

from lumenairy.io.prescriptions_zemax import load_zemax_zmx
from tests.support.design_data import design_data_path

RB_ZMX = os.environ.get('LUMENAIRY_STUDY45_RB_ZMX', design_data_path(
    'designs', 'larch', 'candidates',
    'study45_ladder_RB.zmx'))


def _text(path):
    raw = open(path, 'rb').read()
    if raw[:2] in (b'\xff\xfe', b'\xfe\xff'):
        return raw.decode('utf-16')
    return raw.decode('latin-1')


@pytest.mark.skipif(not os.path.isfile(RB_ZMX),
                    reason='achromat candidate .zmx not present (local)')
def test_a_binary2_surface_is_refused():
    txt = _text(RB_ZMX)
    if 'TYPE BINARY_2' not in txt or 'XDAT' not in txt:
        pytest.fail('premise: the file carries BINARY_2 surfaces with XDAT '
                    'coefficient rows')
    refused = None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            load_zemax_zmx(RB_ZMX)
        except NotImplementedError as e:
            refused = str(e)
    assert refused is not None and 'BINARY_2' in refused, (
        'load_zemax_zmx imported the BINARY_2 surfaces as plain conics')
