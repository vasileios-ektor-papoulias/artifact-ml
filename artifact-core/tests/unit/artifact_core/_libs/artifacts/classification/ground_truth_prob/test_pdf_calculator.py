import numpy as np
from artifact_core._libs.artifacts.classification.ground_truth_prob.pdf_calculator import (
    GroundTruthProbPDFCalculator,
)
from artifact_core._libs.resource_specs.classification.protocol import ClassSpecProtocol
from artifact_core._libs.resources.classification.class_store import ClassStore
from artifact_core._libs.resources.classification.classification_results import (
    ClassificationResults,
)
from artifact_core._libs.tools.calculators.pdf_calculator import PDFCalculator
from pytest_mock import MockerFixture


def test_compute(
    mocker: MockerFixture,
    true_class_store: ClassStore[ClassSpecProtocol],
    classification_results: ClassificationResults[ClassSpecProtocol],
) -> None:
    fake_array = np.array([[0.0, 0.0, 1.0, 1.0, 1.0]])
    patch_compute = mocker.patch.object(
        target=PDFCalculator, attribute="compute", return_value=fake_array
    )
    for identifier, true_class in enumerate(["A", "B", "C"]):
        true_class_store.set_class(identifier=identifier, class_name=true_class)
        classification_results.set_single(
            identifier=identifier, predicted_class="A", logits=np.log([0.5, 0.25, 0.25])
        )
    result = GroundTruthProbPDFCalculator.compute(
        classification_results=classification_results, true_class_store=true_class_store
    )
    assert result is fake_array
    patch_compute.assert_called_once_with(seq_samples=mocker.ANY, n_bins=70)
    (sr_probs,) = patch_compute.call_args.kwargs["seq_samples"]
    np.testing.assert_allclose(sr_probs, [0.5, 0.25, 0.25])
