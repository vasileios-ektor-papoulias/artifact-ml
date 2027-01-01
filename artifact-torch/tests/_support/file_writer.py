from pathlib import Path
from typing import Any

import torch
from artifact_experiment._base.primitives.file import File
from artifact_experiment._base.tracking.background.writer import FileWriter


class CheckpointRecorder(FileWriter):
    def __init__(self):
        self.checkpoints: dict[str, Any] = {}

    def write(self, name: str, value: File):
        path = Path(value.path_source)
        self.checkpoints[f"{name}/{path.name}"] = torch.load(path, weights_only=True)
