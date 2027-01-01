from typing import Any

import numpy as np
import pandas as pd
import pytest
from artifact_core._libs.resource_specs.regression.spec import TargetSpec
from artifact_core._libs.resources.regression.target_store import TargetStore


def test_init() -> None:
    spec = TargetSpec(target_name="MaxHR")
    store = TargetStore(target_spec=spec, id_to_value={"a": 1, "b": 2.5})
    assert store.id_to_value == {"a": 1.0, "b": 2.5}
    assert store.target_spec is spec
    assert store.target_name == "MaxHR"


def test_init_without_values() -> None:
    assert len(TargetStore(target_spec=TargetSpec())) == 0


@pytest.mark.parametrize("target_name, expected", [(None, "target"), ("MaxHR", "MaxHR")])
def test_build(target_name: str | None, expected: str) -> None:
    store = TargetStore.build(id_to_value={0: 1.0}, target_name=target_name)
    assert store.id_to_value == {0: 1.0}
    assert store.target_name == expected


@pytest.mark.parametrize("value", [3, 3.0, np.float32(3), np.int64(3)])
def test_set(value: float) -> None:
    store = TargetStore(target_spec=TargetSpec())
    store.set(identifier=0, value=value)
    assert store.get(identifier=0) == 3.0
    assert type(store.get(identifier=0)) is float


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_set_raises(value: float) -> None:
    store = TargetStore(target_spec=TargetSpec())
    with pytest.raises(ValueError, match="Expected a finite number for 'a'"):
        store.set(identifier="a", value=value)


@pytest.mark.parametrize("value", [None, pd.NA, "abc", 10**400])
def test_set_raises_if_not_a_number(value: Any) -> None:  # values that the types refuse
    store = TargetStore(target_spec=TargetSpec())
    with pytest.raises(ValueError, match="Expected a number for 'a'"):
        store.set(identifier="a", value=value)


def test_repr() -> None:
    store = TargetStore.build(id_to_value={0: 1.0, 1: 2.0}, target_name="MaxHR")
    assert repr(store) == "TargetStore(target_name='MaxHR', n_items=2)"
