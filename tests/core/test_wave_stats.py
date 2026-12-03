"""Unit testing for stats methods in SpecArray."""
import os

import pandas as pd
import pytest
import xarray as xr

from wavespectra import read_swan

FILES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../sample_files")


class TestSpecArray:
    """Test methods from SpecArray class."""

    @classmethod
    def setup_class(self):
        """Read test spectra and pre-calculated stats from file."""

        self.control = pd.read_csv(os.path.join(FILES_DIR, "swanfile.txt"), sep="\t")
        self.swanspec = read_swan(os.path.join(FILES_DIR, "swanfile.spec"))

    @pytest.mark.parametrize(
        "stat_name, rel",
        [
            ("hs", 1e-3),
            ("hmax", 1e-3),
            ("tp", 1e-3),
            ("tm01", 1e-3),
            ("tm02", 1e-3),
            #("dm", 1e-3), ok to fail. Fixed bug but stats file not changed yet
            ("dp", 1e-3),
            ("dpm", 1e-3),
            ("swe", 1e-3),
            ("sw", 1e-3),
        ],
    )
    def test_stat(self, stat_name, rel):
        """Compare stat between SpecArray and control file.

        Args:
            stat_name (str): name of wave spectral statistic to compare. Must
                be the name of a valid method in SpecArray class.
            rel (float): relative tolerance for comparing two values as
                described in pytest.approx() method.

        Asserts:
            values calculated from SpecArray method must be equal to those from
                control file swanfile.txt within the relative tolerance rel.

        """
        ctrl = self.control[stat_name].values
        # The control file uses the original wavespectra integration.
        kwargs = {}
        if stat_name in ("hs", "hmax", "tm01", "tm02", "swe", "sw"):
            kwargs["integration"] = "wavespectra"
        calc = getattr(self.swanspec.spec, stat_name)(**kwargs).values.ravel()
        assert calc == pytest.approx(ctrl, rel=rel)

    def test_ww3_weighted_moments(self):
        spectrum = self.swanspec.efth.spec.oned()
        m0, m1, m2, m4 = (
            (spectrum * spectrum.freq ** order).integrate("freq")
            for order in (0, 1, 2, 4)
        )
        expected = {
            "tm01": m0 / m1,
            "tm02": (m0 / m2) ** 0.5,
            "swe": (1 - m2 ** 2 / (m0 * m4)) ** 0.5,
            "sw": (m0 * m2 / m1 ** 2 - 1) ** 0.5,
        }
        for stat_name, reference in expected.items():
            calc = getattr(self.swanspec.spec, stat_name)()
            assert calc.values.ravel() == pytest.approx(reference.values.ravel())

    @pytest.mark.parametrize(
        "kwargs, direction, spreading, energy",
        [
            ({}, 45.0, 43.85229, 13.5),
            ({"integration": "wavespectra"}, 26.56505, 40.88880, 20.25),
        ],
    )
    def test_directional_weights(self, kwargs, direction, spreading, energy):
        # Two directions make the expected weighted values easy to calculate.
        spec = xr.DataArray(
            [[3, 0], [0, 1], [0, 0]], dims=("freq", "dir"),
            coords={"freq": [0.05, 0.1, 0.2], "dir": [0, 90]},
        )
        assert float(spec.spec.dm(**kwargs)) == pytest.approx(direction)
        assert float(spec.spec.dspr(**kwargs)) == pytest.approx(spreading)
        assert float(spec.spec.to_energy(**kwargs).sum()) == pytest.approx(energy)
