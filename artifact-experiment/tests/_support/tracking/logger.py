import os

from artifact_core.typing import Score
from artifact_experiment._base.tracking.backend.logger import BackendLogger

from tests._support.tracking.adapter import DummyRunAdapter


class DummyScoreLogger(BackendLogger[DummyRunAdapter, Score]):
    def __init__(self, run: DummyRunAdapter):
        super().__init__(run=run)
        self.records: list[tuple[str, Score]] = []

    def _append(self, item_path: str, item: Score):
        self.records.append((item_path, item))

    @classmethod
    def _get_relative_path(cls, item_name: str) -> str:
        return os.path.join("scores", item_name)

    def _get_root_dir(self) -> str:
        return self._run.run_id
