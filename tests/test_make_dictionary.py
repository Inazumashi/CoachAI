"""Tests for the data dictionary generator (Step 1.9)."""

from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common import make_dictionary as md  # noqa: E402


def _cells(line: str) -> list[str]:
    """Split a Markdown table row on UNESCAPED pipes."""
    return re.split(r"(?<!\\)\|", line.strip())[1:-1]


def test_escape_md_protects_pipes_and_line_breaks() -> None:
    out = md.escape_md("a|b\nc\r\nd")
    assert "\n" not in out and "\r" not in out
    assert re.search(r"(?<!\\)\|", out) is None
    assert md.escape_md("x" * 200).endswith("…") and len(md.escape_md("x" * 200)) == md.EXAMPLE_MAX_CHARS


def test_column_table_never_breaks_on_hostile_values() -> None:
    df = pd.DataFrame(
        {
            "texte": ["a|b", "ligne1\nligne2", None],
            "nombre": [1.5, np.nan, 3.0],
            "tableau": [np.array([1.0, 2.0]), None, None],
            "dict": [{"k": "v|w"}, None, None],
            "date": pd.to_datetime(["2016-01-01", "2016-02-01", None]),
            "booleen": [True, False, True],
        }
    )
    lines = md.column_table(df)
    assert len(lines) == 2 + df.shape[1]
    for line in lines:
        assert len(_cells(line)) == 5, line
    assert "1 (33.3 %)" in lines[2]


def test_key_status_detects_duplicates_and_missing_columns() -> None:
    df = pd.DataFrame({"id": [1, 1, 2], "team": ["a", "b", "c"]})
    assert "DOUBLONS" in md.key_status(df, ["id"])
    assert "unique" in md.key_status(df, ["id", "team"])
    assert "absente" in md.key_status(df, ["zzz"])
    assert md.key_status(df, None) == "non définie"


def test_describe_range_numeric_date_and_text() -> None:
    assert md.describe_range(pd.Series([3, 1, 2])) == "1 / 3"
    assert md.describe_range(pd.Series(pd.to_datetime(["2016-01-01", "2016-03-07"]))) == "2016-01-01 / 2016-03-07"
    assert md.describe_range(pd.Series(["a", "b", "a"])) == "2 valeurs distinctes"
    assert md.describe_range(pd.Series([None, None], dtype=object)) == "—"


@pytest.mark.skipif(not any(md.PROCESSED_DIR.glob("*.parquet")), reason="data/processed vide")
def test_generated_markdown_tables_are_well_formed() -> None:
    text = md.build_markdown()
    header_cols = 5
    for line in text.splitlines():
        if line.startswith("| "):
            assert len(_cells(line)) == header_cols, line[:120]
    assert "DOUBLONS" not in text
    for stem in md.TABLE_INFO:
        if (md.PROCESSED_DIR / f"{stem}.parquet").exists():
            assert f"## `{stem}`" in text
