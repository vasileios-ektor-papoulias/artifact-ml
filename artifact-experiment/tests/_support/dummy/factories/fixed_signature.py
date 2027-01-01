from artifact_core.typing import Score
from artifact_experiment._base.components.callbacks.artifact import ArtifactScoreCallback
from artifact_experiment._base.tracking.background.writer import TrackingQueueWriter

from tests._support.dummy.factories.callback_factory import DummyCallbackFactory
from tests._support.dummy.resource_spec import DummyResourceSpec
from tests._support.dummy.resources import DummyArtifactResources
from tests._support.dummy.types.scores import DummyScoreType


class FixedSignatureCallbackFactory(DummyCallbackFactory):
    @classmethod
    def build_score_callback(  # type: ignore[override]
        cls,
        score_type: DummyScoreType | str,
        resource_spec: DummyResourceSpec,
        writer: TrackingQueueWriter[Score] | None = None,
    ) -> ArtifactScoreCallback[DummyArtifactResources, DummyResourceSpec]:
        return super().build_score_callback(
            score_type=score_type, resource_spec=resource_spec, writer=writer
        )
