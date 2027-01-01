import subprocess
import sys
import textwrap

import pytest
from artifact_experiment import tracking

_HEAVY_BACKENDS = ("neptune", "clearml")


def test_public_api_exports() -> None:
    import artifact_experiment.tracking as module

    expected_all = [
        "DataSplit",
        "File",
        "TrackingClient",
        "ClearMLTrackingClient",
        "FilesystemTrackingClient",
        "InMemoryTrackingClient",
        "MlflowTrackingClient",
        "NeptuneTrackingClient",
    ]
    assert hasattr(module, "__all__")
    assert set(module.__all__) == set(expected_all)
    assert set(expected_all) <= set(dir(module))
    for name in expected_all:
        assert hasattr(module, name), f"{name} not exported"


def test_tracking_client_is_spi_base() -> None:
    from artifact_experiment.tracking import TrackingClient
    from artifact_experiment.tracking.spi import TrackingClient as SpiTrackingClient

    assert TrackingClient is SpiTrackingClient


def _run_in_clean_interpreter(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_eager_imports_skip_heavy_backends() -> None:
    script = f"""
        import sys

        import artifact_experiment.tracking
        from artifact_experiment.tracking import (
            DataSplit,
            File,
            FilesystemTrackingClient,
            InMemoryTrackingClient,
            MlflowTrackingClient,
            TrackingClient,
        )

        loaded = sorted(
            {{name.split(".")[0] for name in sys.modules}} & set({_HEAVY_BACKENDS!r})
        )
        assert not loaded, f"Heavy backends imported eagerly: {{loaded}}"
    """
    result = _run_in_clean_interpreter(script=script)
    assert result.returncode == 0, result.stderr


def test_lazy_names_resolve_on_access() -> None:
    script = """
        import sys

        import artifact_experiment.tracking as tracking
        from artifact_experiment.tracking import NeptuneTrackingClient

        assert "neptune" in sys.modules
        assert "clearml" not in sys.modules
        ClearMLTrackingClient = tracking.ClearMLTrackingClient
        assert "clearml" in sys.modules

        from artifact_experiment._impl.backends.clear_ml.client import (
            ClearMLTrackingClient as DefinedClearMLTrackingClient,
        )
        from artifact_experiment._impl.backends.neptune.client import (
            NeptuneTrackingClient as DefinedNeptuneTrackingClient,
        )

        assert NeptuneTrackingClient is DefinedNeptuneTrackingClient
        assert ClearMLTrackingClient is DefinedClearMLTrackingClient
        assert "NeptuneTrackingClient" in dir(tracking)
        assert "ClearMLTrackingClient" in dir(tracking)
        try:
            tracking.UnknownTrackingClient
        except AttributeError:
            pass
        else:
            raise AssertionError("Unknown attribute did not raise AttributeError")
    """
    result = _run_in_clean_interpreter(script=script)
    assert result.returncode == 0, result.stderr


def test_unknown_name_raises() -> None:
    with pytest.raises(AttributeError, match="has no attribute 'AnotherTrackingClient'"):
        getattr(tracking, "AnotherTrackingClient")
