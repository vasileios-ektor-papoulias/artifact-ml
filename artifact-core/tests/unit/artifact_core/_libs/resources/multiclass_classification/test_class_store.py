import pytest
from artifact_core._libs.resource_specs.classification.spec import ClassSpec
from artifact_core._libs.resources.multiclass_classification.class_store import MulticlassClassStore


@pytest.mark.parametrize("label_name, expected_label_name", [(None, "label"), ("kind", "kind")])
def test_from_class_names(label_name: str | None, expected_label_name: str) -> None:
    store = MulticlassClassStore.from_class_names(
        class_names=["A", "B", "C"], label_name=label_name, id_to_class={"x": "C", "y": "A"}
    )
    assert store.class_spec == ClassSpec(
        class_names=["A", "B", "C"], label_name=expected_label_name
    )
    assert store.id_to_class_idx == {"x": 2, "y": 0}


def test_from_class_names_and_spec() -> None:
    class_spec = ClassSpec(class_names=["A", "B", "C"])
    store = MulticlassClassStore.from_class_names_and_spec(
        class_spec=class_spec, id_to_class={0: "B"}
    )
    assert store.class_spec is class_spec
    assert store.id_to_class_name == {0: "B"}


def test_from_class_names_and_spec_without_items() -> None:
    store = MulticlassClassStore.from_class_names_and_spec(
        class_spec=ClassSpec(class_names=["A", "B", "C"])
    )
    assert len(store) == 0


def test_from_class_names_and_spec_raises() -> None:
    with pytest.raises(ValueError, match="Unknown class 'D'"):
        MulticlassClassStore.from_class_names_and_spec(
            class_spec=ClassSpec(class_names=["A", "B", "C"]), id_to_class={0: "D"}
        )
