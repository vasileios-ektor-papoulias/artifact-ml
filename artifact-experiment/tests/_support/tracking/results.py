from collections.abc import Mapping

import numpy as np
from artifact_core.typing import (
    Array,
    ArrayCollection,
    ArtifactResult,
    Plot,
    PlotCollection,
    Score,
    ScoreCollection,
)
from matplotlib.figure import Figure

SCORE: Score = 0.5
ARRAY: Array = np.array([1.0, 2.0])
PLOT: Plot = Figure()
SCORE_COLLECTION: ScoreCollection = {"first": 0.5, "second": 1.5}
ARRAY_COLLECTION: ArrayCollection = {"first": np.array([1.0]), "second": np.array([2.0, 3.0])}
PLOT_COLLECTION: PlotCollection = {"first": Figure(), "second": Figure()}

RESULTS: Mapping[str, ArtifactResult] = {
    "score": SCORE,
    "array": ARRAY,
    "plot": PLOT,
    "score_collection": SCORE_COLLECTION,
    "array_collection": ARRAY_COLLECTION,
    "plot_collection": PLOT_COLLECTION,
}
