import pandas as pd
from artifact_experiment._base.components.resources.export import ExportCallbackResources
from artifact_experiment._impl.callbacks.table_export import TableExportCallback

from tests._support.tracking.file_writer import RecordingFileWriter


def test_execute_valid() -> None:
    writer = RecordingFileWriter()
    table = pd.DataFrame({"age": [30, 40], "city": ["Athens", "Rome"]})
    TableExportCallback(writer=writer).execute(
        resources=ExportCallbackResources(export_data=table, trigger="SYNTHETIC")
    )
    assert writer.records == [
        (
            "TABULAR_DATA_SYNTHETIC",
            "TABULAR_DATA_SYNTHETIC.csv",
            "age,city\n30,Athens\n40,Rome\n",
        )
    ]
