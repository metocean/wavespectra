from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from wavespectra import read_ww3


@pytest.mark.parametrize("cutoff", [0.125, 0.12])
def test_split_hs(cutoff):
    freq = np.array([0.05, 0.1, 0.125, 0.2])
    values = np.array([1.0, 2.0, 3.0, 4.0])
    weights = np.array([0.025, 0.0375, 0.05, 0.0375])
    spec = xr.DataArray(values, dims="freq", coords={"freq": freq})
    swell = spec.spec.split(fmax=cutoff)
    sea = spec.spec.split(fmin=cutoff)

    xr.testing.assert_equal(swell + sea, spec)
    assert float(sea.sel(freq=0.125)) == 3.0
    for band, mask in ((swell, freq < cutoff), (sea, freq >= cutoff)):
        energy = np.sum(values[mask] * weights[mask])
        assert float(band.spec.hs(tail=False) ** 2 / 16) == pytest.approx(energy)

    total = float(spec.spec.hs(tail=False) ** 2)
    assert float(swell.spec.hs(tail=False) ** 2 + sea.spec.hs(tail=False) ** 2) == pytest.approx(total)
    assert float(spec.spec.hs() ** 2 / 16) == pytest.approx(
        total / 16 + 0.25 * freq[-1] * values[-1]
    )


def test_split_options():
    spec = xr.DataArray(
        [1.0, 2.0, 3.0, 4.0], dims="freq", coords={"freq": [0.05, 0.1, 0.125, 0.2]}
    )
    assert float(spec.spec.split(fmax=0.125, boundary="lower").sel(freq=0.125)) == 3.0
    assert float(spec.spec.split(fmin=0.125, boundary="lower").sel(freq=0.125)) == 0.0
    np.testing.assert_allclose(
        spec.spec.split(fmax=0.11, preserve_freq=False).freq, [0.05, 0.1, 0.11]
    )
    with pytest.raises(ValueError, match="boundary"):
        spec.spec.split(fmax=0.1, boundary="invalid")


def test_integration_options():
    spec = xr.DataArray(
        [1.0, 2.0, 3.0], dims="freq", coords={"freq": [0.05, 0.1, 0.2]}
    )
    assert float(spec.spec.hs(tail=False, integration="wavespectra") ** 2 / 16) == pytest.approx(0.5)
    assert float(spec.spec.hs(integration="wavespectra")) == pytest.approx(
        float(spec.spec.hs(tail=False, integration="wavespectra"))
    )
    with pytest.raises(ValueError, match="integration"):
        spec.spec.hs(integration="unknown")
    with pytest.raises(ValueError, match="frequencies"):
        spec.isel(freq=[0]).spec.hs()


def test_ww3_netcdf_split_hs():
    path = Path(__file__).parent / "../sample_files/ww3file.nc"
    spec = read_ww3(path).efth
    freq = spec.freq.values
    density = spec.spec.oned().values
    widths = np.empty_like(freq)
    widths[0] = (freq[1] - freq[0]) / 2
    widths[-1] = (freq[-1] - freq[-2]) / 2
    widths[1:-1] = (freq[2:] - freq[:-2]) / 2

    total_energy = (density * widths).sum(axis=-1) + 0.25 * freq[-1] * density[..., -1]
    np.testing.assert_allclose(spec.spec.hs(), 4 * np.sqrt(total_energy), rtol=1e-6)
    for band, mask in (
        (spec.spec.split(fmax=0.125), freq < 0.125),
        (spec.spec.split(fmin=0.125), freq >= 0.125),
    ):
        expected = 4 * np.sqrt((density[..., mask] * widths[mask]).sum(axis=-1))
        np.testing.assert_allclose(band.spec.hs(tail=False), expected, rtol=1e-6)
