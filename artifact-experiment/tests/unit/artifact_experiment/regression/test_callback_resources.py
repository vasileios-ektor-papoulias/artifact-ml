from collections.abc import Hashable, Mapping

import pytest
from artifact_core.regression import TargetSpec
from artifact_core.regression.collections import TargetStore
from artifact_experiment.regression._callback_resources import RegressionCallbackResources

TRUE: Mapping[Hashable, float] = {0: 1.0, 1: 2.0}
PREDICTED: Mapping[Hashable, float] = {0: 1.5, 1: 2.5}


@pytest.mark.parametrize("target_name, expected", [(None, "target"), ("MaxHR", "MaxHR")])
def test_build_valid(target_name: str | None, expected: str) -> None:
    resources = RegressionCallbackResources.build(
        true=TRUE, predicted=PREDICTED, target_name=target_name
    ).artifact_resources
    assert resources.true_store.id_to_value == TRUE
    assert resources.predicted_store.id_to_value == PREDICTED
    assert resources.true_store.target_name == expected


def test_from_spec_valid() -> None:
    target_spec = TargetSpec(target_name="MaxHR")
    resources = RegressionCallbackResources.from_spec(
        target_spec=target_spec, true=TRUE, predicted=PREDICTED
    ).artifact_resources
    assert resources.true_store.id_to_value == TRUE
    assert resources.predicted_store.id_to_value == PREDICTED
    assert resources.true_store.target_spec is target_spec


def test_from_stores_valid() -> None:
    true_store = TargetStore.build(id_to_value=TRUE)
    predicted_store = TargetStore.build(id_to_value=PREDICTED)
    resources = RegressionCallbackResources.from_stores(
        true_store=true_store, predicted_store=predicted_store
    ).artifact_resources
    assert resources.true_store is true_store
    assert resources.predicted_store is predicted_store


def test_build_raises() -> None:
    with pytest.raises(ValueError, match="Expected a finite number"):
        RegressionCallbackResources.build(true={0: float("nan")}, predicted={0: 1.0})
