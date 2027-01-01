import neptune
import pytest
from artifact_experiment._impl.backends.neptune.adapter import NeptuneRunAdapter
from artifact_experiment._impl.backends.neptune.client import NeptuneTrackingClient
from pytest_mock import MockerFixture


@pytest.mark.parametrize("from_native_run", [False, True])
def test_build_valid(mocker: MockerFixture, from_native_run: bool) -> None:
    native_run = mocker.MagicMock(spec=neptune.Run)
    run = mocker.Mock(spec_set=NeptuneRunAdapter)
    name = "from_native_run" if from_native_run else "build"
    build_run = mocker.patch.object(target=NeptuneRunAdapter, attribute=name, return_value=run)
    if from_native_run:
        client = NeptuneTrackingClient.from_native_run(native_run=native_run)
        build_run.assert_called_once_with(native_run=native_run)
    else:
        client = NeptuneTrackingClient.build(experiment_id="experiment", run_id="run")
        build_run.assert_called_once_with(experiment_id="experiment", run_id="run")
    client.stop()
    run.stop.assert_called_once_with()
    assert client.run is run
