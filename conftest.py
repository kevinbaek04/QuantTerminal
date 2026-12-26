import pandas as pd
import pytest


@pytest.fixture
def candles():
    return pd.DataFrame(
        {
            "open": [100, 105, 100, 100, 103],
            "high": [104, 120, 103, 106, 105],
            "low": [98, 85, 97, 96, 100],
            "close": [101, 100, 102, 104, 104],
            "volume": [20, 30, 40, 50, 60],
            "session": "Regular",
        },
        index=pd.date_range("2025-03-03", periods=5, freq="B", tz="America/New_York"),
    )
