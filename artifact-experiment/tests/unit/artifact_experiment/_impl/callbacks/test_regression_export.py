import json

from artifact_experiment._base.components.resources.export import ExportCallbackResources
from artifact_experiment._impl.callbacks.regression_export import RegressionExportCallback

from tests._support.tracking.file_writer import RecordingFileWriter


def test_execute_valid() -> None:
    writer = RecordingFileWriter()
    RegressionExportCallback(writer=writer).execute(
        resources=ExportCallbackResources(export_data={"0": {"true": 1.5}})
    )
    name, filename, content = writer.records[0]
    assert (name, filename) == ("REGRESSION_RESULTS", "REGRESSION_RESULTS.json")
    assert json.loads(content) == {"0": {"true": 1.5}}
