from pathlib import Path

import numpy as np
import pytest
from artifact_experiment._impl.backends.filesystem.adapter import (
    FilesystemRunAdapter,
    InactiveFilesystemRunError,
)
from artifact_experiment._impl.backends.filesystem.loggers.arrays import FilesystemArrayLogger
from pytest_mock import MockerFixture

from tests._support.tracking.results import ARRAY


def test_log_valid(mocker: MockerFixture, tmp_path: Path) -> None:
    run = mocker.Mock(spec_set=FilesystemRunAdapter, run_dir=str(tmp_path), is_active=True)
    logger = FilesystemArrayLogger(run=run)
    for value in (1.0, 2.0):
        logger.log(item_name="RESULT", item=np.array([value, 0.0]))
    directory = tmp_path / "artifacts" / "arrays" / "RESULT"
    assert sorted(path.name for path in directory.iterdir()) == ["0.npy", "1.npy"]
    np.testing.assert_array_equal(np.load(directory / "0.npy"), [1.0, 0.0])
    np.testing.assert_array_equal(np.load(directory / "1.npy"), [2.0, 0.0])


def test_log_raises(mocker: MockerFixture, tmp_path: Path) -> None:
    run = mocker.Mock(spec_set=FilesystemRunAdapter, run_dir=str(tmp_path), is_active=False)
    logger = FilesystemArrayLogger(run=run)
    with pytest.raises(InactiveFilesystemRunError, match="Run is inactive"):
        logger.log(item_name="RESULT", item=ARRAY)
    assert list(tmp_path.iterdir()) == []
