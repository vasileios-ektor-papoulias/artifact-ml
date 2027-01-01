import json

import pytest
from artifact_experiment._base.components.resources.export import ExportCallbackResources

from tests._support.components.callbacks import SettingsExportCallback
from tests._support.tracking.file_writer import RecordingFileWriter


def test_execute_valid() -> None:
    writer = RecordingFileWriter()
    metadata = {"threshold": 0.5, "labels": ["yes", "no"]}
    SettingsExportCallback(writer=writer).execute(
        resources=ExportCallbackResources(export_data=metadata)
    )
    assert len(writer.records) == 1
    name, filename, content = writer.records[0]
    assert (name, filename) == ("SETTINGS", "SETTINGS.json")
    assert json.loads(content) == metadata


def test_execute_raises() -> None:
    writer = RecordingFileWriter()
    callback = SettingsExportCallback(writer=writer)
    resources = ExportCallbackResources(export_data={"value": object()})
    with pytest.raises(TypeError, match="not JSON serializable"):
        callback.execute(resources=resources)
    assert writer.records == []
