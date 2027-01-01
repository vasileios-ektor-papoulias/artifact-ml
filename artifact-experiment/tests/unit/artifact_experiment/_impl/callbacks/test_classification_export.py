import json

from artifact_experiment._base.components.resources.export import ExportCallbackResources
from artifact_experiment._impl.callbacks.classification_export import ClassificationExportCallback

from tests._support.tracking.file_writer import RecordingFileWriter


def test_execute_valid() -> None:
    writer = RecordingFileWriter()
    ClassificationExportCallback(writer=writer).execute(
        resources=ExportCallbackResources(export_data={"true": {"0": "yes"}})
    )
    name, filename, content = writer.records[0]
    assert (name, filename) == ("CLASSIFICATION_RESULTS", "CLASSIFICATION_RESULTS.json")
    assert json.loads(content) == {"true": {"0": "yes"}}
