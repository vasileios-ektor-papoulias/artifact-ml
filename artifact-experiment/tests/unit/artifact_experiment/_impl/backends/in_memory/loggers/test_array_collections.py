import os

import pytest
from artifact_experiment._impl.backends.in_memory.adapter import InMemoryRunAdapter
from artifact_experiment._impl.backends.in_memory.loggers.array_collections import (
    InMemoryArrayCollectionLogger,
)
from pytest_mock import MockerFixture

from tests._support.tracking.results import ARRAY_COLLECTION


@pytest.mark.parametrize("n_logged, expected_step", [(0, 1), (2, 3)])
def test_log_valid(mocker: MockerFixture, n_logged: int, expected_step: int) -> None:
    run = mocker.Mock(spec_set=InMemoryRunAdapter, experiment_id="experiment", run_id="run")
    run.search_array_collection_store.return_value = ["key"] * n_logged
    InMemoryArrayCollectionLogger(run=run).log(item_name="RESULT", item=ARRAY_COLLECTION)
    path = os.path.join("experiment/run", "array_collections/RESULT")
    run.search_array_collection_store.assert_called_once_with(store_path=path)
    run.log_array_collection.assert_called_once_with(
        path=f"{path}/{expected_step}", array_collection=ARRAY_COLLECTION
    )
