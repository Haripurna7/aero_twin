import pytest

from src import io_utils


def test_atomic_writer_leaves_no_partial_file_when_finalization_fails(
    tmp_path,
    monkeypatch,
):
    output = tmp_path / "nested" / "result.json"

    def fail_link(source, destination):
        raise OSError("simulated atomic-finalization failure")

    monkeypatch.setattr(io_utils.os, "link", fail_link)

    with pytest.raises(OSError, match="simulated"):
        io_utils.save_json_exclusive({"value": 1}, output)

    assert not output.exists()
    assert list(output.parent.iterdir()) == []


def test_atomic_writer_refuses_to_replace_existing_output(tmp_path):
    output = tmp_path / "result.json"
    output.write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError):
        io_utils.save_json_exclusive({"value": 2}, output)

    assert output.read_text(encoding="utf-8") == "existing"
    assert list(tmp_path.iterdir()) == [output]
