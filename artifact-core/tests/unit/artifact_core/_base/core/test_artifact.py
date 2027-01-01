import pytest

from tests._support.base.artifacts.scores.dummy import DummyScoreArtifact, DummyScoreHyperparams
from tests._support.base.resource_spec import DummyResourceSpec
from tests._support.base.resources import DummyArtifactResources


@pytest.mark.parametrize(
    "hyperparams, resource_spec, artifact_resources, expected",
    [
        (
            DummyScoreHyperparams(adjust_scale=True),
            DummyResourceSpec(scale=1),
            DummyArtifactResources(valid=True, x=1),
            1,
        ),
        (
            DummyScoreHyperparams(adjust_scale=True),
            DummyResourceSpec(scale=1),
            DummyArtifactResources(valid=False, x=1),
            1,
        ),
        (
            DummyScoreHyperparams(adjust_scale=True),
            DummyResourceSpec(scale=2),
            DummyArtifactResources(valid=True, x=1),
            2,
        ),
        (
            DummyScoreHyperparams(adjust_scale=True),
            DummyResourceSpec(scale=2),
            DummyArtifactResources(valid=True, x=2),
            4,
        ),
        (
            DummyScoreHyperparams(adjust_scale=False),
            DummyResourceSpec(scale=2),
            DummyArtifactResources(valid=True, x=1),
            1,
        ),
        (
            DummyScoreHyperparams(adjust_scale=False),
            DummyResourceSpec(scale=2),
            DummyArtifactResources(valid=True, x=2),
            2,
        ),
    ],
)
def test_compute(
    hyperparams: DummyScoreHyperparams,
    resource_spec: DummyResourceSpec,
    artifact_resources: DummyArtifactResources,
    expected: float,
) -> None:
    artifact = DummyScoreArtifact(resource_spec=resource_spec, hyperparams=hyperparams)
    if artifact_resources.valid:
        result = artifact.compute(resources=artifact_resources)
        assert result == expected
    else:
        with pytest.raises(ValueError, match="Invalid Resources"):
            artifact.compute(resources=artifact_resources)


def test_call() -> None:
    artifact = DummyScoreArtifact(
        resource_spec=DummyResourceSpec(scale=2),
        hyperparams=DummyScoreHyperparams(adjust_scale=True),
    )
    assert artifact(DummyArtifactResources(valid=True, x=3)) == 6
