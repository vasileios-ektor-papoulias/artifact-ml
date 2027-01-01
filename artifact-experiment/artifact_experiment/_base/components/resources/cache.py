from dataclasses import KW_ONLY, dataclass

from artifact_experiment._base.components.resources.base import CallbackResources


@dataclass(frozen=True)
class CacheCallbackResources(CallbackResources):
    _: KW_ONLY
    trigger: str | None = None
