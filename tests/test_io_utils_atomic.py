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


def test_staged_directory_discards_partial_output_and_allows_retry(tmp_path):
    output = tmp_path / "experiment"

    with pytest.raises(RuntimeError, match="simulated interruption"):
        with io_utils.staged_output_directory(output) as staging_path:
            (staging_path / "checkpoint.pth").write_text(
                "partial",
                encoding="utf-8",
            )
            raise RuntimeError("simulated interruption")

    assert not output.exists()
    assert list(tmp_path.iterdir()) == []

    with io_utils.staged_output_directory(output) as staging_path:
        (staging_path / "checkpoint.pth").write_text(
            "complete",
            encoding="utf-8",
        )
        (staging_path / "summary.json").write_text(
            "{}",
            encoding="utf-8",
        )

    assert (output / "checkpoint.pth").read_text(encoding="utf-8") == "complete"
    assert (output / "summary.json").read_text(encoding="utf-8") == "{}"


def test_staged_directory_refuses_to_replace_existing_output(tmp_path):
    output = tmp_path / "experiment"
    output.mkdir()
    existing = output / "summary.json"
    existing.write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        with io_utils.staged_output_directory(output):
            pytest.fail("Existing output should have been rejected.")

    assert existing.read_text(encoding="utf-8") == "existing"
