import os

import pytest
from artifact_experiment._base.primitives.file import File
from artifact_experiment._impl.backends.clear_ml import adapter
from artifact_experiment._impl.backends.clear_ml.adapter import (
    ClearMLRunAdapter,
    InactiveClearMLRunError,
)
from clearml import Task, TaskTypes
from matplotlib.figure import Figure
from pytest_mock import MockerFixture, MockType


def test_build_valid(mocker: MockerFixture, task: MockType) -> None:
    mocker.patch.object(
        target=adapter.ClearMLSetupValidator, attribute="is_configured", return_value=True
    )
    init = mocker.patch.object(target=Task, attribute="init", return_value=task)
    run = ClearMLRunAdapter.build(experiment_id="experiment", run_id="run")
    init.assert_called_once_with(
        project_name="experiment",
        task_name="run",
        task_type=TaskTypes.testing,
        reuse_last_task_id=False,
    )
    with run.native() as native_run:
        assert native_run is task


def test_build_raises(mocker: MockerFixture) -> None:
    mocker.patch.object(
        target=adapter.ClearMLSetupValidator, attribute="is_configured", return_value=False
    )
    init = mocker.patch.object(target=Task, attribute="init")
    with pytest.raises(RuntimeError, match="ClearML is not configured"):
        ClearMLRunAdapter.build(experiment_id="experiment", run_id="run")
    init.assert_not_called()


def test_ids_valid(task: MockType) -> None:
    run = ClearMLRunAdapter.from_native_run(native_run=task)
    for _ in range(2):
        assert run.experiment_id == "experiment_uuid"
        assert run.run_id == "run_uuid"


@pytest.mark.parametrize(
    "status, expected",
    [
        ("in_progress", True),
        ("queued", True),
        ("IN_PROGRESS", True),
        ("completed", False),
        ("stopped", False),
        ("failed", False),
    ],
)
def test_is_active_valid(task: MockType, status: str, expected: bool) -> None:
    task.get_status.return_value = status
    run = ClearMLRunAdapter.from_native_run(native_run=task)
    assert run.run_status == status
    assert run.is_active is expected


@pytest.mark.parametrize("status, n_closed", [("in_progress", 1), ("completed", 0)])
def test_stop_valid(mocker: MockerFixture, task: MockType, status: str, n_closed: int) -> None:
    mocker.patch.object(target=adapter.time, attribute="sleep")
    task.get_status.return_value = status
    ClearMLRunAdapter.from_native_run(native_run=task).stop()
    assert task.close.call_count == n_closed


def test_log_score_valid(task: MockType) -> None:
    run = ClearMLRunAdapter.from_native_run(native_run=task)
    run.log_score(value=0.5, title="LOSS", series="score", iteration=2)
    task.get_logger.return_value.report_scalar.assert_called_once_with(
        title=os.path.join("artifact_ml", "LOSS"), series="score", iteration=2, value=0.5
    )


def test_log_plot_valid(task: MockType) -> None:
    plot = Figure()
    run = ClearMLRunAdapter.from_native_run(native_run=task)
    run.log_plot(plot=plot, title="PDF", series="plot", iteration=2)
    task.get_logger.return_value.report_matplotlib_figure.assert_called_once_with(
        title=os.path.join("artifact_ml", "PDF"), series="plot", iteration=2, figure=plot
    )


def test_claim_iteration_valid(mocker: MockerFixture, task: MockType) -> None:
    run = ClearMLRunAdapter.from_native_run(native_run=task)
    get_first = mocker.Mock(return_value=2)
    assert [run.claim_iteration(path="LOSS", get_first=get_first) for _ in range(3)] == [2, 3, 4]
    get_first.assert_called_once_with()


@pytest.mark.parametrize("delete_after_upload", [False, True])
def test_log_file_valid(task: MockType, delete_after_upload: bool) -> None:
    run = ClearMLRunAdapter.from_native_run(native_run=task)
    run.log_file(
        backend_dir="MODEL",
        file=File(path_source="model.pt"),
        delete_after_upload=delete_after_upload,
    )
    task.upload_artifact.assert_called_once_with(
        name=os.path.join("artifact_ml", "MODEL"),
        artifact_object="model.pt",
        delete_after_upload=delete_after_upload,
        auto_pickle=False,
        wait_on_upload=True,
    )


def test_log_raises(task: MockType) -> None:
    task.get_status.return_value = "completed"
    run = ClearMLRunAdapter.from_native_run(native_run=task)
    with pytest.raises(InactiveClearMLRunError):
        run.log_score(value=0.5, title="LOSS", series="score")
    with pytest.raises(InactiveClearMLRunError):
        run.log_plot(plot=Figure(), title="PDF", series="plot")
    with pytest.raises(InactiveClearMLRunError):
        run.log_file(backend_dir="MODEL", file=File(path_source="model.pt"))
    task.get_logger.assert_not_called()
    task.upload_artifact.assert_not_called()


def test_get_exported_scores_valid(task: MockType) -> None:
    path = os.path.join("artifact_ml", "LOSS")
    task.get_reported_scalars.return_value = {
        path: {"score": {"x": [0.0, 1.0], "y": [0.5, 0.25]}},
        "another": {"score": {"x": [0.0], "y": [1.0]}},
    }
    store = ClearMLRunAdapter.from_native_run(native_run=task).get_exported_scores()
    assert store.n_entries == 1
    assert store.get(path="LOSS")["score"].y == [0.5, 0.25]


def test_get_exported_plots_valid(task: MockType) -> None:
    path = os.path.join("artifact_ml", "PDF")
    task.get_reported_plots.return_value = [
        {"metric": path, "iter": 1},
        {"metric": "another", "iter": 0},
    ]
    store = ClearMLRunAdapter.from_native_run(native_run=task).get_exported_plots()
    assert store.n_entries == 1
    assert [plot.path for plot in store.get(path="PDF")] == [path]


def test_get_exported_files_valid(mocker: MockerFixture, task: MockType) -> None:
    path = os.path.join("artifact_ml", "MODEL")
    task.artifacts = {path: mocker.sentinel.model, "another": mocker.sentinel.another}
    store = ClearMLRunAdapter.from_native_run(native_run=task).get_exported_files()
    assert store.dict_all_files == {path: mocker.sentinel.model}
