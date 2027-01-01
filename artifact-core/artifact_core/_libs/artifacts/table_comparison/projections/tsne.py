from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Self

import pandas as pd
from numpy.linalg import LinAlgError
from sklearn.exceptions import NotFittedError
from sklearn.manifold import TSNE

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
class TSNEHyperparams(ProjectorHyperparams):
    perplexity: float = 30.0
    learning_rate: float | Literal["auto"] = "auto"
    max_iter: int = 1000
    random_state: int = 0


class TSNEProjector(ProjectorBase[TSNEHyperparams]):
    _n_components = 2

    @classmethod
    def build(
        cls,
        cat_features: Sequence[str],
        cts_features: Sequence[str],
        projector_config: TSNEHyperparams | None = None,
        plotter_config: ProjectionPlotterConfig | None = None,
    ) -> Self:
        if projector_config is None:
            projector_config = TSNEHyperparams()
        if plotter_config is None:
            plotter_config = ProjectionPlotterConfig()

        plotter = ProjectionPlotter(config=plotter_config)
        projector = cls(
            cat_features=cat_features,
            cts_features=cts_features,
            hyperparams=projector_config,
            plotter=plotter,
        )
        return projector

    def _project(self, dataset_preprocessed: pd.DataFrame) -> Array | None:
        try:
            tsne_model = TSNE(
                n_components=self._n_components,
                perplexity=self._hyperparams.perplexity,
                # scikit-learn has no type hints, so Pyright reads the type off the default.
                learning_rate=self._hyperparams.learning_rate,  # pyright: ignore[reportArgumentType]
                max_iter=self._hyperparams.max_iter,
                random_state=self._hyperparams.random_state,
            )
            return tsne_model.fit_transform(X=dataset_preprocessed)
        except (ValueError, LinAlgError, NotFittedError):
            return None

    def _project_comparison(
        self,
        dataset_real_preprocessed: pd.DataFrame,
        dataset_synthetic_preprocessed: pd.DataFrame,
    ) -> tuple[Array | None, Array | None]:
        # t-SNE cannot place further points on a finished map, so it maps both datasets at once.
        projection = self._project(
            dataset_preprocessed=pd.concat(
                [dataset_real_preprocessed, dataset_synthetic_preprocessed]
            )
        )
        if projection is None:
            return None, None
        n_real = len(dataset_real_preprocessed)
        return projection[:n_real], projection[n_real:]

    @classmethod
    def _get_projection_name(cls) -> str:
        return "t-SNE"
