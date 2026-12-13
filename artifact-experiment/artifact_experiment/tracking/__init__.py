from importlib import import_module
from typing import TYPE_CHECKING, Any, Dict, List

from artifact_experiment._base.primitives.data_split import DataSplit
from artifact_experiment._base.primitives.file import File
from artifact_experiment._base.tracking.backend.client import TrackingClient
from artifact_experiment._impl.backends.filesystem.client import FilesystemTrackingClient
from artifact_experiment._impl.backends.in_memory.client import InMemoryTrackingClient
from artifact_experiment._impl.backends.mlflow.client import MlflowTrackingClient

if TYPE_CHECKING:
    from artifact_experiment._impl.backends.clear_ml.client import ClearMLTrackingClient
    from artifact_experiment._impl.backends.neptune.client import NeptuneTrackingClient

__all__ = [
    "DataSplit",
    "File",
    "TrackingClient",
    "ClearMLTrackingClient",
    "FilesystemTrackingClient",
    "InMemoryTrackingClient",
    "MlflowTrackingClient",
    "NeptuneTrackingClient",
]

# Clients whose backend SDKs are slow to import (and warn on import) load on first access
# (PEP 562), so that importing the other clients doesn't pay for them.
_LAZY_IMPORTS: Dict[str, str] = {
    "ClearMLTrackingClient": "artifact_experiment._impl.backends.clear_ml.client",
    "NeptuneTrackingClient": "artifact_experiment._impl.backends.neptune.client",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY_IMPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))
