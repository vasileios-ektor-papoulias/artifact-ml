import pytest
from artifact_experiment._base.components.plans.build_context import PlanBuildContext
from artifact_experiment._base.tracking.background.queue import TrackingQueue
from pytest_mock import MockerFixture

WRITERS = [
    "score_writer",
    "array_writer",
    "plot_writer",
    "score_collection_writer",
    "array_collection_writer",
    "plot_collection_writer",
    "file_writer",
]


@pytest.mark.parametrize("writer", WRITERS)
def test_writer_valid(mocker: MockerFixture, writer: str) -> None:
    tracking_queue = mocker.Mock(spec_set=TrackingQueue)
    context = PlanBuildContext(tracking_queue=tracking_queue)
    assert getattr(context, writer) is getattr(tracking_queue, writer)


@pytest.mark.parametrize("writer", WRITERS)
def test_writer_valid_without_queue(writer: str) -> None:
    assert getattr(PlanBuildContext(tracking_queue=None), writer) is None
