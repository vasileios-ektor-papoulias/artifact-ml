from pathlib import Path

from artifact_experiment._base.primitives.file import File
from artifact_experiment._base.tracking.background.writer import FileWriter


class RecordingFileWriter(FileWriter):
    def __init__(self):
        self.records: list[tuple[str, str, str]] = []

    def write(self, name: str, value: File):
        path = Path(value.path_source)
        self.records.append((name, path.name, path.read_text(encoding="utf-8")))
