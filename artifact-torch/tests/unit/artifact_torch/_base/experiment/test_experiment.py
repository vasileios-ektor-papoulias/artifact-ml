import pytest
from artifact_experiment.tracking import DataSplit

from tests._support.data import build_loader
from tests._support.experiments import BareSynthesisExperiment, SynthesisExperiment
from tests._support.synthesizer import ConstantSynthesizer


def test_run_valid_without_routines() -> None:
    experiment = BareSynthesisExperiment.build(
        model=ConstantSynthesizer(),
        data_loaders={DataSplit.TRAIN: build_loader()},
        artifact_routine_data={},
    )
    experiment.run()
    assert experiment.epoch_scores.empty


def test_run_valid_without_data_spec() -> None:
    experiment = SynthesisExperiment.build(
        model=ConstantSynthesizer(),
        data_loaders={DataSplit.TRAIN: build_loader()},
        artifact_routine_data={},
    )
    experiment.run()
    assert list(experiment.epoch_scores.columns) == ["LOSS_EPOCH"]
    assert len(experiment.epoch_scores) == 2


def test_build_raises_without_training_data() -> None:
    with pytest.raises(AssertionError, match="Training data not provided."):
        SynthesisExperiment.build(
            model=ConstantSynthesizer(),
            data_loaders={DataSplit.VALIDATION: build_loader()},
            artifact_routine_data={},
        )
