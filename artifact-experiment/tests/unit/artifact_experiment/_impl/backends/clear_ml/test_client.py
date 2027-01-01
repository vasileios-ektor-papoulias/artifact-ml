import pytest
from artifact_experiment._impl.backends.clear_ml.adapter import ClearMLRunAdapter
from artifact_experiment._impl.backends.clear_ml.client import ClearMLTrackingClient
from pytest_mock import MockerFixture, MockType


@pytest.mark.parametrize("from_native_run", [False, True])
def test_build_valid(mocker: MockerFixture, task: MockType, from_native_run: bool) -> None:
    run = mocker.Mock(spec_set=ClearMLRunAdapter)
    name = "from_native_run" if from_native_run else "build"
    build_run = mocker.patch.object(target=ClearMLRunAdapter, attribute=name, return_value=run)
    if from_native_run:
        client = ClearMLTrackingClient.from_native_run(native_run=task)
        build_run.assert_called_once_with(native_run=task)
    else:
        client = ClearMLTrackingClient.build(experiment_id="experiment", run_id="run")
        build_run.assert_called_once_with(experiment_id="experiment", run_id="run")
    client.stop()
    run.stop.assert_called_once_with()
    assert client.run is run
