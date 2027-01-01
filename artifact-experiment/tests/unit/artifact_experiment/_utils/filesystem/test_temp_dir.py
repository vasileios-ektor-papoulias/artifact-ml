import tempfile
from collections.abc import Callable
from pathlib import Path

import pytest
from artifact_experiment._utils.filesystem.temp_dir import ManagedTempDir


@pytest.fixture(autouse=True)
def system_temp_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    temp_dir = tmp_path / "system_temp"
    temp_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp_dir))
    return temp_dir


@pytest.mark.parametrize("name, expected_name", [("tracking_", "tracking_"), (None, "")])
def test_path_valid(system_temp_dir: Path, name: str | None, expected_name: str) -> None:
    temp_dir = ManagedTempDir(name=name)
    assert temp_dir.name == expected_name
    assert temp_dir.path.is_dir()
    assert temp_dir.path.parent == system_temp_dir
    assert temp_dir.path.name.startswith(expected_name)


@pytest.mark.parametrize("path_type", [str, Path])
def test_copy_file_valid(tmp_path: Path, path_type: Callable[[Path], Path | str]) -> None:
    source_path = tmp_path / "model.pt"
    source_path.write_text("weights")
    temp_dir = ManagedTempDir()
    copies = [temp_dir.copy_file(source_path=path_type(source_path)) for _ in range(2)]
    assert copies[0] != copies[1]
    for copy in copies:
        assert copy.parent == temp_dir.path
        assert copy.name.startswith("model_")
        assert copy.suffix == ".pt"
        assert copy.read_text() == "weights"
    assert source_path.is_file()


def test_copy_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ManagedTempDir().copy_file(source_path=tmp_path / "missing.pt")


def test_remove_file_valid(tmp_path: Path) -> None:
    source_path = tmp_path / "model.pt"
    source_path.touch()
    temp_dir = ManagedTempDir()
    copy = temp_dir.copy_file(source_path=source_path)
    temp_dir.remove_file(path=copy)
    assert not copy.exists()
    temp_dir.remove_file(path=copy)


def test_remove_file_raises(tmp_path: Path) -> None:
    outside_path = tmp_path / "outside.txt"
    outside_path.touch()
    with pytest.raises(ValueError, match="is not inside managed temp dir"):
        ManagedTempDir().remove_file(path=outside_path)
    assert outside_path.is_file()


def test_cleanup_valid(tmp_path: Path) -> None:
    source_path = tmp_path / "model.pt"
    source_path.touch()
    temp_dir = ManagedTempDir()
    temp_dir.copy_file(source_path=source_path)
    temp_dir.cleanup()
    assert not temp_dir.path.exists()
    temp_dir.cleanup()


def test_context_manager_valid() -> None:
    with ManagedTempDir() as temp_dir:
        assert temp_dir.path.is_dir()
    assert not temp_dir.path.exists()


def test_context_manager_raises() -> None:
    temp_dir = ManagedTempDir()
    with pytest.raises(KeyError):
        with temp_dir:
            raise KeyError
    assert not temp_dir.path.exists()
