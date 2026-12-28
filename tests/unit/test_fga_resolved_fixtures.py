"""The shared FGA fixture (tests/unit/fga_resolved_fixtures.py) is accurate
and clear of every refusing reading, so the tests that use it for another
subject keep testing that subject.  Bars: the 3e-3 relative-L2 target and the
guards' own bars; the measured values sit 4x or more under each.

ASCII only.
"""
from __future__ import annotations

import numpy as np
import pytest

import lumenairy as la
from lumenairy.propagators import fga

from .fga_resolved_fixtures import DX, singlet_fixture, split_step_reference

pytest.importorskip('numba')


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@pytest.mark.parametrize('dy,z', [(None, 0.0), (None, 1e-3), (None, 2e-3),
                                  (None, 5e-3), (1.25 * DX, 1e-3),
                                  (1.25 * DX, 2e-3)])
def test_the_fixture_is_accurate_and_clear_of_the_guards(dy, z):
    E, kw = singlet_fixture(dy=dy, output_plane_distance=z)
    out = np.asarray(la.apply_real_lens_fga(E, **kw))
    rec = (la.last_numerics_fingerprint() or {}).get('resolved', {})
    assert _rel(out, split_step_reference(E, kw)) < 3e-3
    assert rec['fga_bend_D'] < fga._FGA_BEND_BAR / 2
    assert max(r['T'] for r in rec['fga_clip_readings']) < fga._FGA_CLIP_BAR / 2
    assert rec['fga_grid_edge_amplitude'] < fga._FGA_GRID_EDGE_BAR / 2
