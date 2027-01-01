import pandas as pd
from artifact_experiment.table_comparison._callback_resources import (
    TableComparisonCallbackResources,
)


def test_build_valid() -> None:
    dataset_real = pd.DataFrame({"age": [30, 40]})
    dataset_synthetic = pd.DataFrame({"age": [35, 45]})
    resources = TableComparisonCallbackResources.build(
        dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
    )
    assert isinstance(resources, TableComparisonCallbackResources)
    assert resources.artifact_resources.dataset_real is dataset_real
    assert resources.artifact_resources.dataset_synthetic is dataset_synthetic
    assert resources.trigger is None
    assert resources.data_split is None
