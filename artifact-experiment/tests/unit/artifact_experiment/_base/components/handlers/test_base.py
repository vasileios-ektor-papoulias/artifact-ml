import pytest
from artifact_experiment._base.components.callbacks.base import Callback
from artifact_experiment._base.components.handlers.base import CallbackHandler
from artifact_experiment._base.components.resources.base import CallbackResources
from pytest_mock import MockerFixture


@pytest.mark.parametrize("n_callbacks", [0, 1, 3])
def test_execute_valid(mocker: MockerFixture, n_callbacks: int) -> None:
    calls = mocker.Mock()
    callbacks = [mocker.Mock(spec_set=Callback) for _ in range(n_callbacks)]
    for idx, callback in enumerate(callbacks):
        calls.attach_mock(callback.execute, f"execute_{idx}")
    handler: CallbackHandler[Callback[CallbackResources], CallbackResources] = CallbackHandler(
        callbacks=callbacks
    )
    assert handler.n_callbacks == n_callbacks
    assert handler.has_callbacks is (n_callbacks > 0)
    resources = CallbackResources()
    handler.execute(resources=resources)
    assert calls.mock_calls == [
        getattr(mocker.call, f"execute_{idx}")(resources=resources) for idx in range(n_callbacks)
    ]


def test_execute_valid_without_callbacks() -> None:
    handler: CallbackHandler[Callback[CallbackResources], CallbackResources] = CallbackHandler()
    assert not handler.has_callbacks
    handler.execute(resources=CallbackResources())


@pytest.mark.parametrize("n_callbacks, shows_progress", [(0, False), (2, True)])
def test_execute_valid_shows_progress(
    mocker: MockerFixture,
    capsys: pytest.CaptureFixture[str],
    n_callbacks: int,
    shows_progress: bool,
) -> None:
    callbacks = [mocker.Mock(spec_set=Callback) for _ in range(n_callbacks)]
    handler: CallbackHandler[Callback[CallbackResources], CallbackResources] = CallbackHandler(
        callbacks=callbacks
    )
    handler.execute(resources=CallbackResources())
    assert ("Executing Callbacks" in capsys.readouterr().err) is shows_progress
