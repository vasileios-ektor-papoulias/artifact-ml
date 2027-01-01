from collections.abc import Hashable, Mapping

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.multiclass_classification.one_vs_rest.splitter import (
    OneVsRestSplitter,
)


def test_split(
    true: Mapping[Hashable, int],
    probs: Mapping[Hashable, Array],
) -> None:
    result = OneVsRestSplitter.split(true=true, probs=probs, class_idx=1)
    assert result.true == {0: False, 1: False, 2: True, 3: False}
    assert result.probs == {0: 0.2, 1: 0.6, 2: 0.5, 3: 0.2}


def test_split_and_pool(
    true: Mapping[Hashable, int],
    probs: Mapping[Hashable, Array],
) -> None:
    result = OneVsRestSplitter.split_and_pool(true=true, probs=probs, n_classes=3)
    assert len(result.true) == 12
    assert {key for key, is_true in result.true.items() if is_true} == {
        (0, 0),
        (1, 0),
        (2, 1),
        (3, 2),
    }
    assert result.probs == {
        (identifier, class_idx): probs[identifier][class_idx]
        for identifier in true
        for class_idx in range(3)
    }
