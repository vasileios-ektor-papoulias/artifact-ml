from pathlib import Path

from artifact_experiment._base.primitives.file import File
from artifact_experiment._impl.backends.filesystem.adapter import FilesystemRunAdapter
from artifact_experiment._impl.backends.filesystem.loggers.files import FilesystemFileLogger
from pytest_mock import MockerFixture


def test_log_valid(mocker: MockerFixture, tmp_path: Path) -> None:
    directory = tmp_path / "files" / "MODEL"
    run = mocker.Mock(spec_set=FilesystemRunAdapter, run_dir=str(tmp_path), is_active=True)
    run.log_file.side_effect = lambda backend_dir, file: Path(backend_dir).mkdir()
    logger = FilesystemFileLogger(run=run)
    file = File(path_source="model.pt")
    for step in range(2):
        logger.log(item_name="MODEL", item=file)
        run.log_file.assert_called_with(backend_dir=str(directory / str(step)), file=file)
    assert run.log_file.call_count == 2
