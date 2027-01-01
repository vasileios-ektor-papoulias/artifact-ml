import pytest
from artifact_core._libs.resources.regression.target_store import TargetStore
from artifact_core._libs.validation.regression.resource_validator import RegressionResourceValidator


def test_validate() -> None:
    RegressionResourceValidator.validate(
        true_store=TargetStore.build(id_to_value={0: 1.0, 1: 2.0}),
        predicted_store=TargetStore.build(id_to_value={1: 2.0, 0: 1.0}),
    )


@pytest.mark.parametrize(
    "true, predicted, predicted_name, expected_match",
    [
        ({}, {}, "MaxHR", "at least one true value"),
        ({0: 1.0}, {}, "MaxHR", "missing in predictions"),
        ({0: 1.0}, {0: 1.0, 1: 2.0}, "MaxHR", "missing in truths"),
        ({0: 1.0}, {0: 1.0}, "Age", "Target specification mismatch"),
    ],
)
def test_validate_raises(
    true: dict[int, float], predicted: dict[int, float], predicted_name: str, expected_match: str
) -> None:
    with pytest.raises(ValueError, match=expected_match):
        RegressionResourceValidator.validate(
            true_store=TargetStore.build(id_to_value=true, target_name="MaxHR"),
            predicted_store=TargetStore.build(id_to_value=predicted, target_name=predicted_name),
        )
