"""The vendored value model must run without milleans or Django, and say so when asked to learn rail access."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from app.model import rail_access_kr


def test_model_imports_without_django_or_milleans():
    code = (
        "import sys\n"
        "from app.model import builders_model, pooled_price_features, subtype_taxonomy, us_minimum_wage\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('django', 'investor_tools', 'matplotlib', 'sklearn')]\n"
        "assert not bad, bad\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).parents[1])
    assert done.returncode == 0, done.stderr


def test_rail_access_cannot_be_learned_here():
    assert rail_access_kr.available() is False
    with pytest.raises(rail_access_kr.RailAccessError):
        rail_access_kr.get()


def test_frame_keys_follow_the_date_rule():
    frame = pd.DataFrame(
        {
            "latitude": [37.5, 37.5, None, 37.5],
            "longitude": [127.0, 127.0, 127.0, 127.0],
            "contract_date": ["2024-08-12", None, "2024-08-12", "2008-06-30"],
            "closing_date": [None, "2020-03-05", None, None],
        }
    )
    assert rail_access_kr.frame_months(frame) == ["2024-08", "2020-03", "2024-08", "2008-06"]
    assert rail_access_kr.frame_keys(frame) == [
        (37.5, 127.0, "2024-08"),
        (37.5, 127.0, "2020-03"),
        None,  # no latitude
        None,  # 2007 year-end is not published, so a mid-2008 trade has no access
    ]
