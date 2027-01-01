from typing import Any

from artifact_core._base.typing.artifact_result import Score

from tests._support.base.registries.base import DummyArtifactRegistry


class DummyScoreRegistry(DummyArtifactRegistry[Score]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {
            "DUMMY_SCORE_ARTIFACT": {"adjust_scale": True},
            "CUSTOM_SCORE_ARTIFACT": {"result": 0},
        }


class AlternativeDummyScoreRegistry(DummyArtifactRegistry[Score]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {}


class MissingParamDummyScoreRegistry(DummyArtifactRegistry[Score]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {
            "DUMMY_SCORE_ARTIFACT": {},
        }


class InvalidParamDummyScoreRegistry(DummyArtifactRegistry[Score]):
    @classmethod
    def _get_artifact_configurations(cls) -> dict[str, dict[str, Any]]:
        return {
            "DUMMY_SCORE_ARTIFACT": {"invalid": 0},
        }
