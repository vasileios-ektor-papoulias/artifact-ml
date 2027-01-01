from pathlib import Path

import pytest
from artifact_experiment._impl.backends.filesystem.adapter import (
    FilesystemRunAdapter,
    InactiveFilesystemRunError,
)
from artifact_experiment._impl.backends.filesystem.loggers.plot_collections import (
    FilesystemPlotCollectionLogger,
)
from matplotlib.figure import Figure
from pytest_mock import MockerFixture

from tests._support.tracking.results import PLOT_COLLECTION

PNG_SIGNATURE = b"\x89PNG"


def test_log_valid(mocker: MockerFixture, tmp_path: Path) -> None:
    run = mocker.Mock(spec_set=FilesystemRunAdapter, run_dir=str(tmp_path), is_active=True)
    logger = FilesystemPlotCollectionLogger(run=run)
    plots = {name: Figure(figsize=(1, 1)) for name in ("v1.0", "v1.1", "n/a", "Cat", "cat")}
    for _ in range(2):
        logger.log(item_name="RESULT", item=plots)
    directory = tmp_path / "artifacts" / "plot_collections" / "RESULT"
    assert sorted(path.name for path in directory.iterdir()) == ["0", "1"]
    for step in ("0", "1"):
        assert sorted(path.name for path in (directory / step).iterdir()) == [
            "Cat.png",
            "cat_2.png",
            "n_a.png",
            "v1.0.png",
            "v1.1.png",
        ]
        assert (directory / step / "v1.0.png").read_bytes().startswith(PNG_SIGNATURE)


def test_log_raises(mocker: MockerFixture, tmp_path: Path) -> None:
    run = mocker.Mock(spec_set=FilesystemRunAdapter, run_dir=str(tmp_path), is_active=False)
    logger = FilesystemPlotCollectionLogger(run=run)
    with pytest.raises(InactiveFilesystemRunError, match="Run is inactive"):
        logger.log(item_name="RESULT", item=PLOT_COLLECTION)
    assert list(tmp_path.iterdir()) == []
