from collections.abc import Mapping, Sequence
from typing import Generic, TypeVar

import numpy as np

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.tools.calculators.softmax_calculator import SoftmaxCalculator
from artifact_core._utils.collections.entity_map_reader import EntityMapReader
from artifact_core._utils.collections.entity_store import EntityStore, IdentifierType
from artifact_core._utils.collections.previewer import Previewer

ClassDistribution = Sequence[float] | Array


IdentifierT = TypeVar("IdentifierT", bound=IdentifierType)
ClassSpecProtocolTCov = TypeVar("ClassSpecProtocolTCov", bound=ClassSpecProtocol, covariant=True)


class ClassDistributionStore(EntityStore[Array], Generic[ClassSpecProtocolTCov]):
    def __init__(
        self,
        class_spec: ClassSpecProtocolTCov,
        id_to_logits: Mapping[IdentifierT, Array] | None = None,
    ):
        self._class_spec = class_spec
        self._id_to_given_probs: dict[IdentifierType, Array] = {}
        super().__init__(initial=None)
        if id_to_logits is not None:
            self.set_logits_multiple(id_to_logits=id_to_logits)

    def __repr__(self) -> str:
        return (
            f"ClassDistributionStore("
            f"label_name={self._class_spec.label_name!r}, "
            f"n_items={self.n_items}, n_classes={self._class_spec.n_classes})"
        )

    @property
    def class_spec(self) -> ClassSpecProtocolTCov:
        return self._class_spec

    @property
    def label_name(self) -> str:
        return self._class_spec.label_name

    @property
    def class_names(self) -> Sequence[str]:
        return self._class_spec.class_names

    @property
    def n_classes(self) -> int:
        return self._class_spec.n_classes

    @property
    def id_to_logits(self) -> dict[IdentifierType, Array]:
        return {identifier: logits.copy() for identifier, logits in self._data.items()}

    @property
    def id_to_probs(self) -> dict[IdentifierType, Array]:
        return {identifier: self.get_probs(identifier=identifier) for identifier in self._data}

    @property
    def arr_logits(self) -> Array:
        if not self._data:
            return np.empty((0, self._class_spec.n_classes), dtype=float)
        return np.vstack([logits for logits in self._data.values()])

    @property
    def arr_probs(self) -> Array:
        if not self._data:
            return np.empty((0, self._class_spec.n_classes), dtype=float)
        return np.vstack([probs for probs in self.id_to_probs.values()])

    def get_logits(self, identifier: IdentifierType) -> Array:
        self._require_id(identifier=identifier)
        arr_logits = self.get(identifier=identifier)
        return arr_logits.copy()

    def get_probs(self, identifier: IdentifierType) -> Array:
        self._require_id(identifier=identifier)
        if identifier in self._id_to_given_probs:
            return self._id_to_given_probs[identifier].copy()
        return SoftmaxCalculator.compute_probs(logits=self._data[identifier])

    def get_logit(self, class_name: str, identifier: IdentifierType) -> float:
        logits = self.get_logits(identifier=identifier)
        class_name = self._validate_class(class_name=class_name)
        class_idx = self._class_spec.get_class_idx(class_name=class_name)
        logit = float(logits[class_idx])
        return logit

    def get_prob(self, class_name: str, identifier: IdentifierType) -> float:
        probs = self.get_probs(identifier=identifier)
        class_name = self._validate_class(class_name=class_name)
        class_idx = self._class_spec.get_class_idx(class_name=class_name)
        prob = float(probs[class_idx])
        return prob

    def set(self, identifier: IdentifierType, value: Array) -> None:
        self._id_to_given_probs.pop(identifier, None)
        super().set(identifier=identifier, value=value)

    def set_logits(self, identifier: IdentifierType, logits: ClassDistribution) -> None:
        arr_logits = self._normalize_distn_shape(arr_distn=logits)
        self._validate_distn_array(arr_distn=arr_logits, n_classes=self._class_spec.n_classes)
        self.set(identifier=identifier, value=arr_logits)

    def set_probs(self, identifier: IdentifierType, probs: ClassDistribution) -> None:
        arr_probs = self._normalize_distn_shape(arr_distn=probs)
        self._validate_distn_array(arr_distn=arr_probs, n_classes=self._class_spec.n_classes)
        self._validate_probs(arr_probs=arr_probs)
        arr_logits = SoftmaxCalculator.compute_logits(probs=arr_probs)
        self.set_logits(identifier=identifier, logits=arr_logits)
        self._id_to_given_probs[identifier] = arr_probs

    def set_nan(self, identifier: IdentifierType) -> None:
        arr_logits = np.full(self._class_spec.n_classes, np.nan, dtype=float)
        self.set(identifier=identifier, value=arr_logits)

    def set_concentrated_idx(self, identifier: IdentifierType, class_idx: int) -> None:
        self._require_class_idx(class_idx=class_idx)
        arr_probs = np.zeros(self._class_spec.n_classes, dtype=float)
        arr_probs[class_idx] = 1.0
        self.set_probs(identifier=identifier, probs=arr_probs)

    def set_concentrated(self, identifier: IdentifierType, class_name: str) -> None:
        class_name = self._validate_class(class_name=class_name)
        self._require_class(class_name=class_name)
        class_idx = self._class_spec.get_class_idx(class_name=class_name)
        self.set_concentrated_idx(identifier=identifier, class_idx=class_idx)

    def set_logits_multiple(self, id_to_logits: Mapping[IdentifierT, ClassDistribution]) -> None:
        for identifier, logits in EntityMapReader.read(mapping=id_to_logits).items():
            self.set_logits(identifier=identifier, logits=logits)

    def set_probs_multiple(self, id_to_probs: Mapping[IdentifierT, ClassDistribution]) -> None:
        for identifier, probs in EntityMapReader.read(mapping=id_to_probs).items():
            self.set_probs(identifier=identifier, probs=probs)

    def delete(self, identifier: IdentifierType) -> None:
        super().delete(identifier=identifier)
        self._id_to_given_probs.pop(identifier, None)

    def clear(self) -> None:
        super().clear()
        self._id_to_given_probs.clear()

    def _require_id(self, identifier: IdentifierType) -> None:
        if identifier not in self._data:
            raise KeyError(
                f"Unknown identifier: {identifier!r}. "
                f"Known identifiers: {Previewer.preview(items=self._data)}"
            )

    def _require_class(self, class_name: str) -> None:
        if not self._class_spec.has_class(class_name):
            raise ValueError(
                f"Unknown class '{class_name}'. "
                f"Known classes (in order): {self._class_spec.class_names}"
            )

    def _require_class_idx(self, class_idx: int) -> None:
        if not isinstance(class_idx, int):
            raise TypeError("`class_idx` must be an integer.")
        if class_idx < 0 or class_idx >= self._class_spec.n_classes:
            raise IndexError(
                f"Class index out of range: "
                f"0 <= class_idx < {self._class_spec.n_classes}, "
                f"got {class_idx}."
            )

    @staticmethod
    def _validate_probs(arr_probs: Array, atol: float = 1e-5) -> None:
        if np.any(arr_probs < 0.0):
            raise ValueError("Probabilities must be non-negative.")
        total_mass = float(np.sum(arr_probs))
        if not np.isclose(a=total_mass, b=1.0, rtol=0.0, atol=atol):
            raise ValueError(
                f"Probability distribution must sum to 1 (±{atol}). Got total mass: {total_mass}"
            )

    @staticmethod
    def _normalize_distn_shape(arr_distn: ClassDistribution) -> Array:
        arr_distn = np.asarray(arr_distn, dtype=float)
        if arr_distn.ndim == 1:
            return arr_distn.copy()
        if arr_distn.ndim == 2 and arr_distn.shape[0] == 1:
            return arr_distn.reshape(-1).copy()
        raise ValueError(
            f"Input must be a 1D array or a row vector of shape (1, n). "
            f"Got shape {arr_distn.shape}."
        )

    @staticmethod
    def _validate_distn_array(arr_distn: Array, n_classes: int) -> None:
        if np.any(np.isnan(arr_distn)):
            raise ValueError("Distribution array must not contain NaN.")
        if arr_distn.ndim != 1 or arr_distn.shape[0] != n_classes:
            raise ValueError(f"Vector must be shape ({n_classes},); got {arr_distn.shape}.")

    @staticmethod
    def _validate_class(class_name: str) -> str:
        return str(class_name)
