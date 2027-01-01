import os

import pandas as pd
import pytest

from wavespectra.core.attributes import attrs
from wavespectra.core.swan import read_tab

FILES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../sample_files")


class TestReadTab:
    """Test the SWAN tab file reader."""

    @classmethod
    def setup_class(self):
        """Setup class."""
        self.filename = os.path.join(FILES_DIR, "swanfile.tab")

    def test_read_tab(self):
        """Read the sample tab file."""
        df = read_tab(self.filename)
        assert isinstance(df, pd.DataFrame)
        assert df.index.name == attrs.TIMENAME
        assert len(df) == 5

    def test_read_tab_timezone_offset(self):
        """Timezone offset shifts the index by the given number of hours."""
        df = read_tab(self.filename)
        df_offset = read_tab(self.filename, toff=5)
        expected = df.index + pd.Timedelta(hours=5)
        assert df_offset.index.equals(expected)
        assert df_offset.index[0].hour == 5


def test_datetime_index_shift_lowercase_hour_alias():
    """The lowercase "h" offset alias is the only one accepted.

    read_tab offsets the index with ``df.index.shift(toff, freq="h")``.
    The uppercase "H" alias was deprecated in pandas 2.2 and removed in
    3.0, so this pins the "h" alias and asserts "H" is rejected. The
    test is self-contained: no sample file is required.
    """
    index = pd.to_datetime(["2016-10-11", "2016-10-12"])
    assert index.shift(5, freq="h").equals(index + pd.Timedelta(hours=5))
    major, minor = (int(part) for part in pd.__version__.split(".")[:2])
    if (major, minor) >= (3, 0):
        with pytest.raises(ValueError):
            index.shift(0, freq="1H")
