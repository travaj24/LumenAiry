"""pytest plugin: log every paraxial read-out measurement (24ea8f8f form) with the test id."""
import os

_LOG = os.environ.get('PHI_CENSUS_LOG', 'phi_census.log')
_cur = {'id': None}


def pytest_runtest_setup(item):
    _cur['id'] = item.nodeid


def pytest_configure(config):
    import lumenairy.propagators.carrier as C
    orig = C._paraxial_readout_measure

    def spy(env, R, z_par, wavelength, dx, dy=None, tilt=(0.0, 0.0), window=None):
        out = orig(env, R, z_par, wavelength, dx, dy, tilt, window)
        with open(_LOG, 'a') as fh:
            fh.write(f"{_cur['id']}\t{float(R):.6e}\t{abs(float(z_par)):.6e}\t{out['predicted_field_error']:.4e}\t{out['phase_support_waves']:.5f}\n")
        return out
    C._paraxial_readout_measure = spy
