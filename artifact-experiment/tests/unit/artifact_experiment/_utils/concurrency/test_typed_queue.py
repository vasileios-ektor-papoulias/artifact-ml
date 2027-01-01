from queue import Empty

import pytest
from artifact_experiment._utils.concurrency.typed_queue import TypedQueue


def test_get_valid() -> None:
    queue = TypedQueue[int]()
    for item in (3, 1, 2):
        queue.put(item=item)
    assert queue.qsize() == 3
    assert not queue.empty()
    assert [queue.get() for _ in range(3)] == [3, 1, 2]
    assert queue.qsize() == 0
    assert queue.empty()


@pytest.mark.parametrize("block, timeout", [(False, None), (True, 0.01)])
def test_get_raises(block: bool, timeout: float | None) -> None:
    queue = TypedQueue[int]()
    with pytest.raises(Empty):
        queue.get(block=block, timeout=timeout)


def test_join_valid() -> None:
    queue = TypedQueue[int]()
    queue.put(item=1)
    queue.get()
    queue.task_done()
    queue.join()


def test_task_done_raises() -> None:
    queue = TypedQueue[int]()
    with pytest.raises(ValueError):
        queue.task_done()
