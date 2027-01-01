import os

from tests._support.tracking.adapter import DummyRunAdapter
from tests._support.tracking.logger import DummyScoreLogger


def test_log_valid() -> None:
    run = DummyRunAdapter.build(experiment_id="experiment", run_id="run")
    logger = DummyScoreLogger(run=run)
    logger.log(item_name="LOSS", item=0.5)
    logger.log(item_name="LOSS", item=0.25)
    path = os.path.join("run", "scores", "LOSS")
    assert logger.records == [(path, 0.5), (path, 0.25)]
