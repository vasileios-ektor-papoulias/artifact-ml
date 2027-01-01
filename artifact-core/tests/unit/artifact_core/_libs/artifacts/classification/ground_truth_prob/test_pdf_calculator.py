import numpy as np
import pandas as pd
from artifact_core._libs.artifacts.classification.ground_truth_prob.pdf_calculator import (
    GroundTruthProbPDFCalculator,
)
from artifact_core._libs.resources.classification.class_store import ClassStore
from artifact_core._libs.resources.classification.classification_results import (
    ClassificationResults,
)
from artifact_core._libs.tools.calculators.pdf_calculator import PDFCalculator


def test_compute(
    true_class_store: ClassStore,
    classification_results: ClassificationResults,
) -> None:
    for identifier, true_class in enumerate(["A", "B", "C"]):
        true_class_store.set_class(identifier=identifier, class_name=true_class)
        classification_results.set_single(
            identifier=identifier, predicted_class="A", logits=np.log([0.5, 0.25, 0.25])
        )
    result = GroundTruthProbPDFCalculator.compute(
        classification_results=classification_results, true_class_store=true_class_store
    )
    expected = PDFCalculator.compute(ls_samples=[pd.Series([0.5, 0.25, 0.25])], n_bins=70)
    np.testing.assert_allclose(result, expected)
