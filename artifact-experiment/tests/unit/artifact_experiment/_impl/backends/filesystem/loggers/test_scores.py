from pathlib import Path

import pandas as pd
import pytest
from artifact_experiment._impl.backends.filesystem.adapter import (
    FilesystemRunAdapter,
    InactiveFilesystemRunError,
)
from artifact_experiment._impl.backends.filesystem.loggers.scores import FilesystemScoreLogger
from pytest_mock import MockerFixture

from tests._support.tracking.results import SCORE


def test_log_valid(mocker: MockerFixture, tmp_path: Path) -> None:
    run = mocker.Mock(spec_set=FilesystemRunAdapter, run_dir=str(tmp_path), is_active=True)
    logger = FilesystemScoreLogger(run=run)
    for item in (0.5, 0.25):
        logger.log(item_name="RESULT", item=item)
    table = pd.read_csv(tmp_path / "artifacts" / "scores" / "RESULT")
    assert table.to_dict(orient="list") == {"value": [0.5, 0.25]}


def test_log_raises(mocker: MockerFixture, tmp_path: Path) -> None:
    run = mocker.Mock(spec_set=FilesystemRunAdapter, run_dir=str(tmp_path), is_active=False)
    logger = FilesystemScoreLogger(run=run)
    with pytest.raises(InactiveFilesystemRunError, match="Run is inactive"):
        logger.log(item_name="RESULT", item=SCORE)
    assert list(tmp_path.iterdir()) == []
