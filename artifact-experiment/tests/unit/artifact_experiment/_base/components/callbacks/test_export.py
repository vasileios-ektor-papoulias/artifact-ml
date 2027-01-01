from pathlib import Path

import pytest
from artifact_experiment._base.components.resources.export import ExportCallbackResources
from artifact_experiment._base.primitives.data_split import DataSplit

from tests._support.components.callbacks import TextExportCallback
from tests._support.tracking.file_writer import RecordingFileWriter


@pytest.mark.parametrize(
    "trigger, data_split, expected_name",
    [
        (None, None, "TEXT"),
        ("EPOCH", None, "TEXT_EPOCH"),
        ("EPOCH", DataSplit.TRAIN, "TEXT_EPOCH_TRAIN"),
    ],
)
def test_execute_valid(
    trigger: str | None, data_split: DataSplit | None, expected_name: str
) -> None:
    writer = RecordingFileWriter()
    callback = TextExportCallback(writer=writer)
    assert callback.base_key == "TEXT"
    callback.execute(
        resources=ExportCallbackResources(
            export_data="content", trigger=trigger, data_split=data_split
        )
    )
    assert writer.records == [(expected_name, f"{expected_name}.txt", "content")]
    assert callback.value is not None
    assert not Path(callback.value.path_source).exists()
