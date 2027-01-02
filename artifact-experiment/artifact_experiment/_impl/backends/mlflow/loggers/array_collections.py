import os
import tempfile

from artifact_core.typing import ArrayCollection
from mlflow.entities import FileInfo

from artifact_experiment._base.primitives.file import File
from artifact_experiment._impl.backends.mlflow.adapter import MlflowRunAdapter
from artifact_experiment._impl.backends.mlflow.loggers.artifacts import MlflowArtifactLogger
from artifact_experiment._utils.filesystem.incremental_paths import IncrementalPathFormatter
from artifact_experiment._utils.filesystem.npz_writer import NpzWriter


class MlflowArrayCollectionLogger(MlflowArtifactLogger[ArrayCollection]):
    _fmt = "npz"

    def _append(self, item_path: str, item: ArrayCollection):
        ls_history = self._get_array_collection_history(run=self._run, path=item_path)
        next_step = self._get_next_step_from_history(ls_history=ls_history)
        with tempfile.TemporaryDirectory() as temp_dir:
            local_path = IncrementalPathFormatter.format(
                dir_path=temp_dir,
                next_idx=next_step,
                extension=self._fmt,
            )
            NpzWriter.write(path=local_path, arrays=item)
            file = File(path_source=local_path)
            self._run.log_file(backend_dir=item_path, file=file)

    @staticmethod
    def _get_array_collection_history(run: MlflowRunAdapter, path: str) -> list[FileInfo]:
        ls_history = run.get_ls_artifact_info(backend_path=path)
        return ls_history

    @staticmethod
    def _get_next_step_from_history(ls_history: list[FileInfo]) -> int:
        return 1 + len(ls_history)

    @classmethod
    def _get_relative_path(cls, item_name: str) -> str:
        return os.path.join("array_collections", item_name)
