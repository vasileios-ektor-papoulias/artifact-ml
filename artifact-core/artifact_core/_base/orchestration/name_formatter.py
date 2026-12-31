from typing import Union

from artifact_core._base.primitives.artifact_type import ArtifactType


class ArtifactNameFormatter:
    @staticmethod
    def get_artifact_name(artifact_type: Union[ArtifactType, str]) -> str:
        if isinstance(artifact_type, str):
            name = artifact_type
        else:
            name = artifact_type.name
        return name
