from concurrent.futures import ThreadPoolExecutor

from artifact_experiment._impl.backends.clear_ml.iteration_counter import ClearMLIterationCounter
from pytest_mock import MockerFixture


def test_claim_valid(mocker: MockerFixture) -> None:
    get_first = mocker.Mock(return_value=5)
    counter = ClearMLIterationCounter()
    assert [counter.claim(path="LOSS", get_first=get_first) for _ in range(3)] == [5, 6, 7]
    get_first.assert_called_once_with()
    assert counter.claim(path="ERROR", get_first=lambda: 0) == 0
    assert counter.claim(path="LOSS", get_first=get_first) == 8


def test_claim_valid_several_threads() -> None:
    counter = ClearMLIterationCounter()
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [
            executor.submit(counter.claim, path="LOSS", get_first=lambda: 0) for _ in range(200)
        ]
    assert sorted(future.result() for future in futures) == list(range(200))
