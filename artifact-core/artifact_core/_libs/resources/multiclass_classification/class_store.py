from collections.abc import Mapping, Sequence
from typing import Self, TypeVar

from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resource_specs.classification.spec import ClassSpec
from artifact_core._libs.resources.classification.class_store import ClassStore
from artifact_core._utils.collections.entity_store import IdentifierType

IdentifierT = TypeVar("IdentifierT", bound=IdentifierType)


class MulticlassClassStore(ClassStore[ClassSpecProtocol]):
    @classmethod
    def from_class_names(
        cls,
        class_names: Sequence[str],
        label_name: str | None = None,
        id_to_class: Mapping[IdentifierT, str] | None = None,
    ) -> Self:
        class_spec = ClassSpec(class_names=class_names, label_name=label_name)
        return cls.from_class_names_and_spec(class_spec=class_spec, id_to_class=id_to_class)

    @classmethod
    def from_class_names_and_spec(
        cls, class_spec: ClassSpecProtocol, id_to_class: Mapping[IdentifierT, str] | None = None
    ) -> Self:
        store = cls(class_spec=class_spec)
        if id_to_class is not None:
            store.set_multiple_cat(id_to_class=id_to_class)
        return store
