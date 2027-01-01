import pytest
from artifact_core.spi.artifact import Artifact
from artifact_experiment._base.components.callbacks.artifact import ArtifactCallback
from artifact_experiment._base.components.resources.artifact import ArtifactCallbackResources
from artifact_experiment._base.tracking.background.writer import ScoreWriter
from pytest_mock import MockerFixture

from tests._support.dummy.resources import DummyArtifactResources


@pytest.mark.parametrize("with_writer", [False, True])
def test_execute_valid(mocker: MockerFixture, with_writer: bool) -> None:
    artifact = mocker.Mock(spec_set=Artifact)
    artifact.compute.return_value = 0.5
    writer = mocker.Mock(spec_set=ScoreWriter)
    callback = ArtifactCallback(
        base_key="LOSS", artifact=artifact, writer=writer if with_writer else None
    )
    resources = DummyArtifactResources(x=1.0)
    callback.execute(resources=ArtifactCallbackResources(artifact_resources=resources))
    artifact.compute.assert_called_once_with(resources=resources)
    assert callback.cache == {"LOSS": 0.5}
    assert callback.tracking_enabled is with_writer
    assert writer.write.call_args_list == (
        [mocker.call(name="LOSS", value=0.5)] if with_writer else []
    )
