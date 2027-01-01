import pytest
from artifact_experiment._base.components.handler_suites.tracking import (
    TrackingCallbackHandlerSuite,
)
from artifact_experiment._base.components.handlers.tracking import TrackingCallbackHandler
from artifact_experiment._base.components.resources.tracking import TrackingCallbackResources
from artifact_experiment._base.typing.tracking_data import TrackingData

from tests._support.components.callbacks import ConstantTrackingCallback

Suite = TrackingCallbackHandlerSuite[
    TrackingCallbackHandler[ConstantTrackingCallback, TrackingCallbackResources, TrackingData],
    ConstantTrackingCallback,
    TrackingCallbackResources,
]
MODALITIES = ["score", "array", "plot", "score_collection", "array_collection", "plot_collection"]


def test_execute_valid() -> None:
    handler_suite: Suite = TrackingCallbackHandlerSuite.build(
        **{
            f"{modality}_callbacks": [
                ConstantTrackingCallback(base_key=modality.upper(), value=float(idx))
            ]
            for idx, modality in enumerate(MODALITIES)
        }
    )
    assert [getattr(handler_suite, f"{modality}s") for modality in MODALITIES] == [{}] * 6
    handler_suite.execute(resources=TrackingCallbackResources())
    assert [getattr(handler_suite, f"{modality}s") for modality in MODALITIES] == [
        {modality.upper(): float(idx)} for idx, modality in enumerate(MODALITIES)
    ]
    handler_suite.clear_cache()
    assert [getattr(handler_suite, f"{modality}s") for modality in MODALITIES] == [{}] * 6


@pytest.mark.parametrize("modality", MODALITIES)
def test_build_valid_one_modality(modality: str) -> None:
    callbacks: dict[str, list[ConstantTrackingCallback]] = {
        f"{name}_callbacks": [] for name in MODALITIES
    }
    callbacks[f"{modality}_callbacks"] = [
        ConstantTrackingCallback(base_key="FIRST", value=1.0),
        ConstantTrackingCallback(base_key="SECOND", value=2.0),
    ]
    handler_suite: Suite = TrackingCallbackHandlerSuite.build(**callbacks)
    handler_suite.execute(resources=TrackingCallbackResources())
    for name in MODALITIES:
        expected = {"FIRST": 1.0, "SECOND": 2.0} if name == modality else {}
        assert getattr(handler_suite, f"{name}s") == expected
