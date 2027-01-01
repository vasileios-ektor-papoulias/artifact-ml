import pytest
from artifact_core._utils.collections.entity_store import IdentifierType

from tests._support.classification.engine.engine import DummyClassificationEngine
from tests._support.classification.resource_spec import DummyClassSpec
from tests._support.classification.stores import (
    make_class_store,
    make_classification_results,
)
from tests._support.classification.types.scores import (
    DummyClassificationScores,
    DummyClassificationScoreType,
)


@pytest.fixture
def ensure_artifact_registration():
    from tests._support.classification.artifacts.scores.dummy import (
        DummyClassificationScore,
        DummyClassificationScoreHyperparams,
    )

    _ = DummyClassificationScore, DummyClassificationScoreHyperparams
    yield


@pytest.mark.parametrize(
    "score_type, resource_spec, id_to_class_idx, id_to_predicted_class_idx, expected_result",
    [
        (
            DummyClassificationScores.DUMMY_SCORE,
            DummyClassSpec(class_names=["cat", "dog"], label_name="target"),
            {0: 0, 1: 1},
            {0: 0, 1: 1},
            1.0,
        ),
        (
            DummyClassificationScores.DUMMY_SCORE,
            DummyClassSpec(class_names=["cat", "dog"], label_name="target"),
            {0: 0, 1: 1},
            {0: 0, 1: 0},
            0.5,
        ),
        (
            DummyClassificationScores.DUMMY_SCORE,
            DummyClassSpec(class_names=["cat", "dog"], label_name="target"),
            {0: 0, 1: 1},
            {0: 1, 1: 0},
            0.0,
        ),
        (
            DummyClassificationScores.DUMMY_SCORE,
            DummyClassSpec(class_names=["a", "b", "c"], label_name="label"),
            {0: 0, 1: 1, 2: 2},
            {0: 0, 1: 1, 2: 0},
            2 / 3,
        ),
    ],
)
def test_produce_classification_score(
    ensure_artifact_registration,
    score_type: DummyClassificationScoreType,
    resource_spec: DummyClassSpec,
    id_to_class_idx: dict[IdentifierType, int],
    id_to_predicted_class_idx: dict[IdentifierType, int],
    expected_result: float,
) -> None:
    true_class_store = make_class_store(resource_spec, id_to_class_idx)
    classification_results = make_classification_results(resource_spec, id_to_predicted_class_idx)
    engine = DummyClassificationEngine.build(resource_spec=resource_spec)
    result = engine.produce_classification_score(
        score_type=score_type,
        true_class_store=true_class_store,
        classification_results=classification_results,
    )
    assert result == pytest.approx(expected_result)
