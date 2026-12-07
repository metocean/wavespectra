from pathlib import Path

import pytest

from wavespectra import read_ww3


def test_frequency_energy_matches_directional_energy(tmp_path):
    ds = read_ww3(Path(__file__).parent / "../sample_files/ww3file.nc").isel(
        time=slice(0, 1), site=slice(0, 1)
    )
    outfile = tmp_path / "out.oct"
    ds.spec.to_octopus(str(outfile))
    line = next(line for line in outfile.read_text().splitlines() if line.startswith("fSpec,"))
    actual = [float(value) for value in line.split(",")[1:] if value]
    expected = ds.spec.to_energy().sum(dim="dir").values.ravel()
    assert actual == pytest.approx(expected, abs=0.0000051)
