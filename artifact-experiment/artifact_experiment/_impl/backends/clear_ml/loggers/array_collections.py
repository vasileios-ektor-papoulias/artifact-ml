import os
import tempfile

from artifact_core.typing import ArrayCollection

from artifact_experiment._base.primitives.file import File
from artifact_experiment._impl.backends.clear_ml.adapter import ClearMLRunAdapter
from artifact_experiment._impl.backends.clear_ml.loggers.artifacts import ClearMLArtifactLogger
from artifact_experiment._utils.filesystem.incremental_paths import IncrementalPathFormatter
from artifact_experiment._utils.filesystem.npz_writer import NpzWriter


class ClearMLArrayCollectionLogger(ClearMLArtifactLogger[ArrayCollection]):
    _fmt = ".npz"

    def _append(self, item_path: str, item: ArrayCollection):
        iteration = self._get_array_collection_iteration(run=self._run, path=item_path)
        item_path = IncrementalPathFormatter.format(dir_path=item_path, next_idx=iteration)
        with tempfile.TemporaryDirectory() as temp_dir:
            local_filepath = IncrementalPathFormatter.format(
                dir_path=temp_dir, next_idx=iteration, extension=self._fmt
            )
            NpzWriter.write(path=local_filepath, arrays=item)
            file = File(path_source=local_filepath)
            self._run.log_file(backend_dir=item_path, file=file, delete_after_upload=False)

    @classmethod
    def _get_relative_path(cls, item_name: str) -> str:
        return os.path.join("array_collections", item_name)

    @staticmethod
    def _get_array_collection_iteration(run: ClearMLRunAdapter, path: str) -> int:
        file_store = run.get_exported_files()
        iteration = file_store.get_n_files(path=path)
        return iteration
