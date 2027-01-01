from pathlib import Path

from artifact_experiment._base.primitives.file import File


class UploadRecorder:
    """Stands in for log_file of a run: keeps the content of files that are deleted afterwards."""

    def __init__(self):
        self.records: list[tuple[str, str, bytes]] = []

    def __call__(self, backend_dir: str, file: File, **kwargs: bool):
        path = Path(file.path_source)
        self.records.append((Path(backend_dir).as_posix(), path.name, path.read_bytes()))
