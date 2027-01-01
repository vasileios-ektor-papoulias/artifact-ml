from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import pandas as pd
from numpy.linalg import LinAlgError
from sklearn.decomposition import TruncatedSVD
from sklearn.exceptions import NotFittedError

from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.table_comparison.projections.base.plotter import (
    ProjectionPlotter,
    ProjectionPlotterConfig,
)
from artifact_core._libs.artifacts.table_comparison.projections.base.projector import (
    ProjectorBase,
    ProjectorHyperparams,
)


@dataclass(frozen=True)
class TruncatedSVDHyperparams(ProjectorHyperparams):
    pass


class TruncatedSVDProjector(ProjectorBase[TruncatedSVDHyperparams]):
    _n_components = 2
    _random_state = 0

    @classmethod
    def build(
        cls,
        cat_features: Sequence[str],
        cts_features: Sequence[str],
        projector_config: TruncatedSVDHyperparams | None = None,
        plotter_config: ProjectionPlotterConfig | None = None,
    ) -> Self:
        if projector_config is None:
            projector_config = TruncatedSVDHyperparams()
        if plotter_config is None:
            plotter_config = ProjectionPlotterConfig()

        plotter = ProjectionPlotter(config=plotter_config)
        return cls(
            cat_features=cat_features,
            cts_features=cts_features,
            hyperparams=projector_config,
            plotter=plotter,
        )

    def _project(self, dataset_preprocessed: pd.DataFrame) -> Array | None:
        try:
            tsvd_model = self._build_model()
            projection = tsvd_model.fit_transform(X=dataset_preprocessed)
            return projection if self._has_all_components(projection=projection) else None
        except (ValueError, LinAlgError, NotFittedError):
            return None

    def _project_comparison(
        self,
        dataset_real_preprocessed: pd.DataFrame,
        dataset_synthetic_preprocessed: pd.DataFrame,
    ) -> tuple[Array | None, Array | None]:
        try:
            tsvd_model = self._build_model()
            tsvd_model.fit(X=dataset_real_preprocessed)
            projection_real = tsvd_model.transform(X=dataset_real_preprocessed)
            projection_synthetic = tsvd_model.transform(X=dataset_synthetic_preprocessed)
            if not self._has_all_components(projection=projection_real):
                return None, None
            return projection_real, projection_synthetic
        except (ValueError, LinAlgError, NotFittedError):
            return None, None

    def _has_all_components(self, projection: Array) -> bool:
        # A dataset with one row gives one component.
        return projection.shape[1] == self._n_components

    def _build_model(self) -> TruncatedSVD:
        return TruncatedSVD(n_components=self._n_components, random_state=self._random_state)

    @classmethod
    def _get_projection_name(cls) -> str:
        return "TruncatedSVD"
