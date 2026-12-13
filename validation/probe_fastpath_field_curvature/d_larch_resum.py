"""Second summation of study83e (result of record) and its default-off check.

Imports the FROZEN runner (superpose_larch.py of the frozen tree, its tile loader
and frame centres -- run from the frozen setup folder with the production env
file loaded) and the summation COPY of the working tree
(validation/repro_traced_carrier_larch_plate/superpose_sum_larch.py, switches
D_LARCH_SUM_ZERO_EDGE and D_LARCH_SUM_OUT), and calls its assemble() exactly as
`superpose_larch.py sum` does.

usage (cwd = the frozen setup folder, env file called):
    python <this> <summation_copy.py>
"""
import importlib.util
import os
import sys

FROZEN = os.getcwd()
sys.path.insert(0, os.environ['D_LARCH_LIB_TREE'])
import lumenairy  # noqa: E402,F401
sys.path.insert(1, FROZEN)
import superpose_larch as S  # noqa: E402

spec = importlib.util.spec_from_file_location('superpose_sum_copy', sys.argv[1])
SUM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SUM)
print(f'[resum] runner {S.__file__}; summation copy {sys.argv[1]}; ZERO_EDGE {SUM.ZERO_EDGE}; '
      f'out {SUM.SUM_OUT or S.SE}', flush=True)
SUM.assemble(S.SE, os.path.join(S.SE, 'tiles'), S.load_tile, S.AMP, S.frame_centre, S.DXO, S.NO, S.DXC,
             S.NC, S.OFFS, S.C)
