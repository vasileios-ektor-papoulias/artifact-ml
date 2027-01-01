from pathlib import Path

import pandas as pd
import pytest
from artifact_experiment._impl.backends.filesystem.adapter import (
    FilesystemRunAdapter,
    InactiveFilesystemRunError,
)
from artifact_experiment._impl.backends.filesystem.loggers.score_collections import (
    FilesystemScoreCollectionLogger,
)
from pytest_mock import MockerFixture

from tests._support.tracking.results import SCORE_COLLECTION


def test_log_valid(mocker: MockerFixture, tmp_path: Path) -> None:
    run = mocker.Mock(spec_set=FilesystemRunAdapter, run_dir=str(tmp_path), is_active=True)
    logger = FilesystemScoreCollectionLogger(run=run)
    for item in ({"first": 0.5, "second": 1.0}, {"first": 0.25, "second": 2.0}):
        logger.log(item_name="RESULT", item=item)
    table = pd.read_csv(tmp_path / "artifacts" / "score_collections" / "RESULT")
    assert table.to_dict(orient="list") == {"first": [0.5, 0.25], "second": [1.0, 2.0]}


def test_log_raises(mocker: MockerFixture, tmp_path: Path) -> None:
    run = mocker.Mock(spec_set=FilesystemRunAdapter, run_dir=str(tmp_path), is_active=False)
    logger = FilesystemScoreCollectionLogger(run=run)
    with pytest.raises(InactiveFilesystemRunError, match="Run is inactive"):
        logger.log(item_name="RESULT", item=SCORE_COLLECTION)
    assert list(tmp_path.iterdir()) == []
