from typing import Optional, Union

from artifact_core.typing import Score
from artifact_experiment._base.components.callbacks.artifact import ArtifactScoreCallback
from artifact_experiment._base.tracking.background.writer import TrackingQueueWriter

from tests._base.dummy.factories.callback_factory import DummyCallbackFactory
from tests._base.dummy.resource_spec import DummyResourceSpec
from tests._base.dummy.resources import DummyArtifactResources
from tests._base.dummy.types.scores import DummyScoreType


class FixedSignatureCallbackFactory(DummyCallbackFactory):
    @classmethod
    def build_score_callback(
        cls,
        score_type: Union[DummyScoreType, str],
        resource_spec: DummyResourceSpec,
        writer: Optional[TrackingQueueWriter[Score]] = None,
    ) -> ArtifactScoreCallback[DummyArtifactResources, DummyResourceSpec]:
        return super().build_score_callback(
            score_type=score_type, resource_spec=resource_spec, writer=writer
        )
