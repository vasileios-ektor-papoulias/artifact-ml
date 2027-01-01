from artifact_core.spi.artifact import Artifact
from artifact_core.typing import ArtifactResult
from artifact_experiment._base.components.callbacks.artifact import (
    ArtifactArrayCallback,
    ArtifactArrayCollectionCallback,
    ArtifactPlotCallback,
    ArtifactPlotCollectionCallback,
    ArtifactScoreCallback,
    ArtifactScoreCollectionCallback,
)
from artifact_experiment._base.components.handler_suites.artifact import (
    ArtifactCallbackHandlerSuite,
)
from artifact_experiment._base.components.resources.artifact import ArtifactCallbackResources
from pytest_mock import MockerFixture, MockType

from tests._support.dummy.resources import DummyArtifactResources
from tests._support.tracking.results import (
    ARRAY,
    ARRAY_COLLECTION,
    PLOT,
    PLOT_COLLECTION,
    SCORE,
    SCORE_COLLECTION,
)


def _build_artifact(mocker: MockerFixture, result: ArtifactResult) -> MockType:
    artifact = mocker.Mock(spec_set=Artifact)
    artifact.compute.return_value = result
    return artifact


def test_execute_valid(mocker: MockerFixture) -> None:
    handler_suite = ArtifactCallbackHandlerSuite.build(
        score_callbacks=[
            ArtifactScoreCallback(
                base_key="SCORE", artifact=_build_artifact(mocker=mocker, result=SCORE)
            )
        ],
        array_callbacks=[
            ArtifactArrayCallback(
                base_key="ARRAY", artifact=_build_artifact(mocker=mocker, result=ARRAY)
            )
        ],
        plot_callbacks=[
            ArtifactPlotCallback(
                base_key="PLOT", artifact=_build_artifact(mocker=mocker, result=PLOT)
            )
        ],
        score_collection_callbacks=[
            ArtifactScoreCollectionCallback(
                base_key="SCORE_COLLECTION",
                artifact=_build_artifact(mocker=mocker, result=SCORE_COLLECTION),
            )
        ],
        array_collection_callbacks=[
            ArtifactArrayCollectionCallback(
                base_key="ARRAY_COLLECTION",
                artifact=_build_artifact(mocker=mocker, result=ARRAY_COLLECTION),
            )
        ],
        plot_collection_callbacks=[
            ArtifactPlotCollectionCallback(
                base_key="PLOT_COLLECTION",
                artifact=_build_artifact(mocker=mocker, result=PLOT_COLLECTION),
            )
        ],
    )
    resources = DummyArtifactResources(x=1.0)
    handler_suite.execute(resources=ArtifactCallbackResources(artifact_resources=resources))
    assert handler_suite.scores == {"SCORE": SCORE}
    assert handler_suite.arrays == {"ARRAY": ARRAY}
    assert handler_suite.plots == {"PLOT": PLOT}
    assert handler_suite.score_collections == {"SCORE_COLLECTION": SCORE_COLLECTION}
    assert handler_suite.array_collections == {"ARRAY_COLLECTION": ARRAY_COLLECTION}
    assert handler_suite.plot_collections == {"PLOT_COLLECTION": PLOT_COLLECTION}
    handler_suite.clear_cache()
    assert handler_suite.scores == {}
    assert handler_suite.arrays == {}
    assert handler_suite.plots == {}
    assert handler_suite.score_collections == {}
    assert handler_suite.array_collections == {}
    assert handler_suite.plot_collections == {}
