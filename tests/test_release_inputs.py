"""Checks for ambiguous inputs and misleading per-row matches."""
import pytest

from der_safeagent.evaluation.replay import compare
from der_safeagent.evaluation.tables import DataSet, InvalidInput


@pytest.mark.parametrize("header", ["id,id", "id,", "id,  "])
def test_ambiguous_headers_rejected(tmp_path, header):
    (tmp_path / "a.csv").write_text(header + "\n1,2\n")
    with pytest.raises(InvalidInput, match="column name"):
        DataSet(tmp_path).rows("a.csv")


def test_utf8_bom_and_quoted_field(tmp_path):
    (tmp_path / "a.csv").write_bytes(b'\xef\xbb\xbfid,note\r\n1,"A,B"\r\n')
    assert DataSet(tmp_path).rows("a.csv") == [{"id": "1", "note": "A,B"}]


def test_replay_rejects_duplicate_generated_ids():
    row = {"id": "1", "a": "2"}
    with pytest.raises(InvalidInput, match="duplicate replay id"):
        compare("demo", [row, row], [row], ("id",))


def test_non_unique_reference_is_not_exported_as_a_match():
    row = {"id": "1", "a": "2"}
    result = compare("demo", [row], [row, row], ("id",))["demo"]
    assert result["differences"] and result["rows"][0]["equal"] == 0


def test_replay_reports_missing_column():
    with pytest.raises(InvalidInput, match="missing stored fields"):
        compare("demo", [{"id": "1", "a": "2"}], [{"id": "1"}], ("id",))
