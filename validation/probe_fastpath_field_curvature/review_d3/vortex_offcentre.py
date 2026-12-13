"""Off-centre vortices on the review fixture (d3_review.py): verdict and the
field error against the exact slab with the launch on and off, charge 1 / 2 /
3, core 0.15 / 0.30 / 0.50 mm off the beam centre (w 0.7 mm).

usage: python vortex_offcentre.py <tree>
"""
import os
import sys

tree = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], tree, 'miss']
sys.path.insert(0, HERE)
import d3_review as D  # noqa: E402

X, Y, G = D.X, D.Y, D.G
w = 0.7e-3
for l in (1, 2, 3):
    for x0 in (0.15e-3, 0.3e-3, 0.5e-3):
        D.run_case(f'off-centre vortex charge {l}, core x {x0*1e3:.2f} mm',
                   G(w) * (((X - x0) + 1j * Y) / w) ** l)
