from pathlib import Path

import numpy as np
import pytest
from artifact_experiment._impl.backends.filesystem.adapter import (
    FilesystemRunAdapter,
    InactiveFilesystemRunError,
)
from artifact_experiment._impl.backends.filesystem.loggers.array_collections import (
    FilesystemArrayCollectionLogger,
)
from pytest_mock import MockerFixture

from tests._support.tracking.results import ARRAY_COLLECTION


def test_log_valid(mocker: MockerFixture, tmp_path: Path) -> None:
    run = mocker.Mock(spec_set=FilesystemRunAdapter, run_dir=str(tmp_path), is_active=True)
    logger = FilesystemArrayCollectionLogger(run=run)
    for value in (1.0, 2.0):
        logger.log(item_name="RESULT", item={"first": np.array([value]), "second": np.zeros(2)})
    directory = tmp_path / "artifacts" / "array_collections" / "RESULT"
    assert sorted(path.name for path in directory.iterdir()) == ["0.npz", "1.npz"]
    with np.load(directory / "1.npz") as arrays:
        assert sorted(arrays.files) == ["first", "second"]
        np.testing.assert_array_equal(arrays["first"], [2.0])
        np.testing.assert_array_equal(arrays["second"], [0.0, 0.0])


def test_log_raises(mocker: MockerFixture, tmp_path: Path) -> None:
    run = mocker.Mock(spec_set=FilesystemRunAdapter, run_dir=str(tmp_path), is_active=False)
    logger = FilesystemArrayCollectionLogger(run=run)
    with pytest.raises(InactiveFilesystemRunError, match="Run is inactive"):
        logger.log(item_name="RESULT", item=ARRAY_COLLECTION)
    assert list(tmp_path.iterdir()) == []
