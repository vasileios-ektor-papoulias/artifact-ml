import pytest

from tests._support.dataset_comparison.engine.engine import DummyDatasetComparisonEngine
from tests._support.dataset_comparison.resource_spec import DummyDatasetSpec
from tests._support.dataset_comparison.resources import DummyDataset
from tests._support.dataset_comparison.types.scores import (
    DummyDatasetComparisonScores,
    DummyDatasetComparisonScoreType,
)


@pytest.fixture
def ensure_artifact_registration():
    from tests._support.dataset_comparison.artifacts.scores.dummy import (
        DummyDatasetComparisonScore,
        DummyDatasetComparisonScoreHyperparams,
    )

    _ = DummyDatasetComparisonScore, DummyDatasetComparisonScoreHyperparams
    yield


@pytest.mark.parametrize(
    "score_type, resource_spec, dataset_real, dataset_synthetic, expected_result",
    [
        (
            DummyDatasetComparisonScores.DUMMY_SCORE,
            DummyDatasetSpec(scale=1),
            DummyDataset(x=1.0),
            DummyDataset(x=1.0),
            0,
        ),
        (
            DummyDatasetComparisonScores.DUMMY_SCORE,
            DummyDatasetSpec(scale=2),
            DummyDataset(x=1.0),
            DummyDataset(x=1.0),
            0,
        ),
        (
            DummyDatasetComparisonScores.DUMMY_SCORE,
            DummyDatasetSpec(scale=2),
            DummyDataset(x=3.0),
            DummyDataset(x=1.0),
            4,
        ),
        (
            DummyDatasetComparisonScores.DUMMY_SCORE,
            DummyDatasetSpec(scale=1),
            DummyDataset(x=5.0),
            DummyDataset(x=2.0),
            3,
        ),
    ],
)
def test_produce_dataset_comparison_score(
    ensure_artifact_registration,
    score_type: DummyDatasetComparisonScoreType,
    resource_spec: DummyDatasetSpec,
    dataset_real: DummyDataset,
    dataset_synthetic: DummyDataset,
    expected_result: float,
) -> None:
    engine = DummyDatasetComparisonEngine.build(resource_spec=resource_spec)
    result = engine.produce_dataset_comparison_score(
        score_type=score_type, dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
    )
    assert result == expected_result


@pytest.mark.parametrize(
    "score_type, resource_spec, dataset_real, dataset_synthetic",
    [
        (
            DummyDatasetComparisonScores.DUMMY_SCORE,
            DummyDatasetSpec(scale=1),
            DummyDataset(x="invalid"),
            DummyDataset(x=1.0),
        ),
        (
            DummyDatasetComparisonScores.DUMMY_SCORE,
            DummyDatasetSpec(scale=2),
            DummyDataset(x=1.0),
            DummyDataset(x="invalid"),
        ),
        (
            DummyDatasetComparisonScores.DUMMY_SCORE,
            DummyDatasetSpec(scale=1),
            DummyDataset(x="invalid"),
            DummyDataset(x="invalid"),
        ),
    ],
)
def test_produce_dataset_comparison_score_invalid_datasets(
    ensure_artifact_registration,
    score_type: DummyDatasetComparisonScoreType,
    resource_spec: DummyDatasetSpec,
    dataset_real: DummyDataset,
    dataset_synthetic: DummyDataset,
) -> None:
    engine = DummyDatasetComparisonEngine.build(resource_spec=resource_spec)
    with pytest.raises(ValueError, match="Invalid Data: expected float, got"):
        engine.produce_dataset_comparison_score(
            score_type=score_type, dataset_real=dataset_real, dataset_synthetic=dataset_synthetic
        )
