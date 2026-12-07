from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from wavespectra import read_ncswan, read_swan, read_ww3
from wavespectra.core.misc import trapezoidal_widths
from wavespectra.input.swan import read_swans


def test_trapezoidal_widths_single_frequency():
    np.testing.assert_array_equal(trapezoidal_widths([0.1]), [1.0])


@pytest.mark.parametrize("cutoff", [0.125, 0.12])
@pytest.mark.parametrize("stored", [False, True])
def test_split(cutoff, stored):
    spec = xr.DataArray(
        [1.0, 2.0, 3.0, 4.0], dims="freq",
        coords={"freq": [0.05, 0.1, 0.125, 0.2]}, name="efth",
    )
    if stored:
        spec = spec.assign_coords(dfarr=("freq", [0.025, 0.0375, 0.05, 0.0375]))
    expected = spec.assign_coords(dfarr=spec.spec.dfarr)
    swell = spec.spec.split(fmax=cutoff)
    sea = spec.spec.split(fmin=cutoff)
    assert not set(swell.freq.values) & set(sea.freq.values)
    assert float(sea.sel(freq=0.125)) == 3.0
    xr.testing.assert_equal(xr.merge([swell, sea]), expected.to_dataset())
    assert float(swell.spec.hs(tail=False) ** 2 + sea.spec.hs(tail=False) ** 2) == pytest.approx(
        float(spec.spec.hs(tail=False) ** 2)
    )


@pytest.mark.parametrize("reader, filename", [
    (read_ww3, "ww3file.nc"),
    (read_ncswan, "swanfile.nc"),
    (read_swan, "swanfile.spec"),
    (read_swans, "swanfile.spec"),
])
def test_reader_widths(reader, filename):
    path = str(Path(__file__).parent / "../sample_files" / filename)
    ds = reader(path)
    df = np.diff(ds.freq.values)
    np.testing.assert_allclose(ds.dfarr, np.r_[df[0], df[:-1] + df[1:], df[-1]] / 2)
    legacy = ds.drop_vars("dfarr").efth.spec.dfarr
    assert float(legacy[0]) == pytest.approx(df[0])
    assert float(legacy[-1]) == pytest.approx(df[-1])


@pytest.mark.parametrize("last", [0.2, 0.333, 0.4])
def test_hs_tail(last):
    spec = xr.DataArray([1.0, 2.0], dims="freq", coords={"freq": [0.1, last]})
    spec = spec.assign_coords(dfarr=("freq", [0.05, 0.05]))
    m0 = float(spec.spec.hs(tail=False) ** 2 / 16)
    tail = 0.25 * last * 2.0
    assert float(spec.spec.hs(tail=True) ** 2 / 16) == pytest.approx(m0 + tail)
    assert float(spec.spec.hs() ** 2 / 16) == pytest.approx(
        m0 + (tail if last > 0.333 else 0)
    )
    assert "dfarr" not in spec.spec.hs(tail=True).coords


def test_directional_spread_uses_stored_widths():
    spec = xr.DataArray(
        [[3, 0], [0, 1], [0, 0]], dims=("freq", "dir"),
        coords={"freq": [0.05, 0.1, 0.2], "dir": [0, 90],
                "dfarr": ("freq", [0.025, 0.075, 0.05])},
    )
    assert float(spec.spec.dspr()) == pytest.approx(43.85229)
    assert "dfarr" not in spec.spec.tp().coords


def test_split_keeps_frequency_selection_with_direction_selection():
    spec = xr.DataArray(np.ones((3, 4)), dims=("freq", "dir"),
                        coords={"freq": [0.1, 0.2, 0.4], "dir": [0, 90, 180, 270]})
    part = spec.spec.split(fmax=0.2, dmin=270, dmax=90)
    np.testing.assert_array_equal(part.freq, [0.1])
