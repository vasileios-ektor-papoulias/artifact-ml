import pandas as pd
import pytest
from artifact_core.table_comparison import TabularDataSpec
from artifact_experiment._base.primitives.data_split import DataSplit
from artifact_experiment._base.tracking.backend.client import TrackingClient
from pytest_mock import MockerFixture

from tests._support.plans.table_comparison import EmptyTableComparisonPlan
from tests._support.tracking.file_writer import RecordingFileWriter

DATASET_REAL = pd.DataFrame({"age": [30.0, 40.0]})
DATASET_SYNTHETIC = pd.DataFrame({"age": [35.0, 45.0]})


@pytest.mark.parametrize(
    "data_split, expected_name",
    [
        (None, "TABULAR_DATA_SYNTHETIC"),
        (DataSplit.ALL, "TABULAR_DATA_SYNTHETIC"),
        (DataSplit.TEST, "TABULAR_DATA_SYNTHETIC_TEST"),
    ],
)
def test_execute_table_comparison_valid(
    mocker: MockerFixture, data_split: DataSplit | None, expected_name: str
) -> None:
    client = mocker.Mock(spec_set=TrackingClient)
    client.queue.file_writer = RecordingFileWriter()
    plan = EmptyTableComparisonPlan.create(
        resource_spec=TabularDataSpec.from_df(df=DATASET_REAL), tracking_client=client
    )
    plan.execute_table_comparison(
        dataset_real=DATASET_REAL, dataset_synthetic=DATASET_SYNTHETIC, data_split=data_split
    )
    assert client.queue.file_writer.records == [
        (expected_name, f"{expected_name}.csv", "age\n35.0\n45.0\n")
    ]


def test_execute_table_comparison_valid_without_client() -> None:
    plan = EmptyTableComparisonPlan.create(resource_spec=TabularDataSpec.from_df(df=DATASET_REAL))
    plan.execute_table_comparison(dataset_real=DATASET_REAL, dataset_synthetic=DATASET_SYNTHETIC)
    assert plan.scores == {}
