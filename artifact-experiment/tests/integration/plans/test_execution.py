import numpy as np
import pandas as pd
import pytest
from artifact_core.binary_classification import BinaryClassSpec
from artifact_core.multiclass_classification import ClassSpec
from artifact_core.regression import TargetSpec
from artifact_core.table_comparison import TabularDataSpec
from artifact_experiment.tracking import DataSplit, InMemoryTrackingClient

from tests._support.plans.binary_classification import FilledBinaryClassificationPlan
from tests._support.plans.multiclass_classification import FilledMulticlassClassificationPlan
from tests._support.plans.regression import FilledRegressionPlan
from tests._support.plans.table_comparison import FilledTableComparisonPlan


def test_execute_table_comparison() -> None:
    dataset = pd.DataFrame({"age": [30.0, 40.0, 50.0], "height": [1.5, 1.75, 2.0]})
    client = InMemoryTrackingClient.build(experiment_id="experiment", run_id="run")
    plan = FilledTableComparisonPlan.create(
        resource_spec=TabularDataSpec.from_df(df=dataset), tracking_client=client
    )
    plan.execute_table_comparison(
        dataset_real=dataset, dataset_synthetic=dataset, data_split=DataSplit.TEST
    )
    client.stop()
    assert plan.scores == {"MEAN_JS_DISTANCE_TEST": pytest.approx(0.0, abs=1e-6)}
    assert set(plan.score_collections["JS_DISTANCE_TEST"]) == {"age", "height"}
    assert list(plan.plots) == ["MEAN_ALIGNMENT_TEST"]
    means = plan.array_collections["MEAN_JUXTAPOSITION_TEST"]
    np.testing.assert_allclose(means["age"], [40.0, 40.0])
    np.testing.assert_allclose(means["height"], [1.75, 1.75])
    root = "experiment/run"
    assert list(client.run.scores) == [f"{root}/scores/MEAN_JS_DISTANCE_TEST/1"]
    assert list(client.run.plots) == [f"{root}/plots/MEAN_ALIGNMENT_TEST/1"]
    assert list(client.run.score_collections) == [f"{root}/score_collections/JS_DISTANCE_TEST/1"]
    assert list(client.run.array_collections) == [
        f"{root}/array_collections/MEAN_JUXTAPOSITION_TEST/1"
    ]
    assert client.run.n_files == 1


def test_execute_binary_classifier_evaluation() -> None:
    client = InMemoryTrackingClient.build(experiment_id="experiment", run_id="run")
    plan = FilledBinaryClassificationPlan.create(
        resource_spec=BinaryClassSpec(
            class_names=["no", "yes"], positive_class="yes", label_name="label"
        ),
        tracking_client=client,
    )
    plan.execute_classifier_evaluation(
        true={0: "yes", 1: "yes", 2: "no", 3: "no"},
        predicted={0: "yes", 1: "no", 2: "no", 3: "no"},
    )
    client.stop()
    assert plan.scores == {"ACCURACY": 0.75, "RECALL": 0.5}
    assert plan.arrays["CONFUSION_MATRIX"].sum() == 4
    assert client.run.scores == {
        "experiment/run/scores/ACCURACY/1": 0.75,
        "experiment/run/scores/RECALL/1": 0.5,
    }
    assert client.run.n_arrays == 1
    plan.clear_cache()
    assert plan.scores == {}


def test_execute_multiclass_classifier_evaluation() -> None:
    client = InMemoryTrackingClient.build(experiment_id="experiment", run_id="run")
    plan = FilledMulticlassClassificationPlan.create(
        resource_spec=ClassSpec(class_names=["a", "b", "c"]), tracking_client=client
    )
    plan.execute_classifier_evaluation(
        true={0: "a", 1: "a", 2: "b", 3: "c"}, predicted={0: "a", 1: "b", 2: "b", 3: "c"}
    )
    client.stop()
    assert plan.scores == {"ACCURACY": 0.75}
    assert plan.score_collections == {"RECALL_BY_CLASS": {"a": 0.5, "b": 1, "c": 1}}
    assert client.run.scores == {"experiment/run/scores/ACCURACY/1": 0.75}
    assert client.run.n_score_collections == 1
    assert client.run.n_files == 1


def test_execute_regression_evaluation() -> None:
    client = InMemoryTrackingClient.build(experiment_id="experiment", run_id="run")
    plan = FilledRegressionPlan.create(
        resource_spec=TargetSpec(target_name="MaxHR"), tracking_client=client
    )
    plan.execute_regression_evaluation(
        true={0: 1.0, 1: 2.0, 2: 4.0, 3: 5.0}, predicted={0: 2.0, 1: 2.0, 2: 3.0, 3: 7.0}
    )
    client.stop()
    assert plan.scores == {"MAE": 1}
    assert plan.score_collections == {
        "MAE_BY_TRUE_VALUE_BIN": {"BIN_1": 1, "BIN_2": 0, "BIN_3": 1, "BIN_4": 2}
    }
    assert client.run.scores == {"experiment/run/scores/MAE/1": 1}
    assert client.run.n_score_collections == 1
    assert client.run.n_files == 1
