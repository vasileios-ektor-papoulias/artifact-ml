import pandas as pd
from artifact_core._base.typing.artifact_result import Array
from artifact_core._libs.artifacts.classification.ground_truth_prob.calculator import (
    GroundTruthProbCalculator,
)
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resources.classification.class_store import ClassStore
from artifact_core._libs.resources.classification.classification_results import (
    ClassificationResults,
)
from artifact_core._libs.tools.calculators.pdf_calculator import PDFCalculator


class GroundTruthProbPDFCalculator:
    _n_bins = 70

    @classmethod
    def compute(
        cls,
        classification_results: ClassificationResults[ClassSpecProtocol],
        true_class_store: ClassStore[ClassSpecProtocol],
    ) -> Array:
        sr_probs = cls._get_sample(
            classification_results=classification_results, true_class_store=true_class_store
        )
        return PDFCalculator.compute(seq_samples=[sr_probs], n_bins=cls._n_bins)

    @classmethod
    def compute_curve(
        cls,
        classification_results: ClassificationResults[ClassSpecProtocol],
        true_class_store: ClassStore[ClassSpecProtocol],
    ) -> Array:
        sr_probs = cls._get_sample(
            classification_results=classification_results, true_class_store=true_class_store
        )
        return PDFCalculator.compute_curves(seq_samples=[sr_probs])

    @staticmethod
    def _get_sample(
        classification_results: ClassificationResults[ClassSpecProtocol],
        true_class_store: ClassStore[ClassSpecProtocol],
    ) -> pd.Series:
        id_to_prob_ground_truth = GroundTruthProbCalculator.compute_id_to_prob_ground_truth(
            classification_results=classification_results, true_class_store=true_class_store
        )
        return pd.Series(data=list(id_to_prob_ground_truth.values()), dtype=float)
