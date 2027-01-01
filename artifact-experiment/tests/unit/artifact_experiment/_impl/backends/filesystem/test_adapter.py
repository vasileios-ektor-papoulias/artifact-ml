from pathlib import Path

import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._impl.backends.filesystem import adapter
from artifact_experiment._impl.backends.filesystem.adapter import (
    FilesystemRunAdapter,
    InactiveFilesystemRunError,
)
from pytest_mock import MockerFixture


def test_build_valid(mocker: MockerFixture) -> None:
    filesystem_run = mocker.patch.object(target=adapter, attribute="FilesystemRun")
    run = FilesystemRunAdapter.build(experiment_id="experiment", run_id="run")
    filesystem_run.assert_called_once_with(experiment_id="experiment", run_id="run")
    native_run = filesystem_run.return_value
    for name in ("experiment_id", "run_id", "is_active", "experiment_dir", "run_dir"):
        assert getattr(run, name) is getattr(native_run, name)
    native_run.stop.assert_not_called()
    run.stop()
    native_run.stop.assert_called_once_with()


def test_log_file_valid(mocker: MockerFixture, tmp_path: Path) -> None:
    source_path = tmp_path / "model.pt"
    source_path.write_text("weights")
    native_run = mocker.Mock(is_active=True, run_dir=str(tmp_path / "run"))
    run = FilesystemRunAdapter.from_native_run(native_run=native_run)
    for _ in range(2):
        run.log_file(backend_dir="files/MODEL", file=File(path_source=str(source_path)))
    copy = tmp_path / "run" / "files" / "MODEL" / "model.pt"
    assert copy.read_text() == "weights"
    assert source_path.is_file()


def test_log_file_raises(mocker: MockerFixture, tmp_path: Path) -> None:
    native_run = mocker.Mock(is_active=False, run_dir=str(tmp_path / "run"))
    run = FilesystemRunAdapter.from_native_run(native_run=native_run)
    with pytest.raises(InactiveFilesystemRunError, match="run is not active"):
        run.log_file(backend_dir="files", file=File(path_source="model.pt"))
    assert not (tmp_path / "run").exists()
