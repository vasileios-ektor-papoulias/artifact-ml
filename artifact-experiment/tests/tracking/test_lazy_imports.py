import subprocess
import sys
import textwrap

import pytest

_HEAVY_BACKENDS = ("neptune", "clearml")


def _run_in_clean_interpreter(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.mark.unit
def test_eager_imports_skip_heavy_backends():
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


@pytest.mark.unit
def test_lazy_names_resolve_on_access():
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
