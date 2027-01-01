import pytest
from artifact_torch._base.components.resources.hook import HookCallbackResources
from artifact_torch._impl.callbacks.forward_hook.activation_pdf import AllActivationsPDF
from matplotlib.figure import Figure
from torch import nn

from tests._support.data import build_batch
from tests._support.models import LinearModel, PairInput, PairOutput


class SampledActivationsPDF(AllActivationsPDF):
    _max_activation_samples = 2


class SilentLayer(nn.Module):
    def forward(self, model_input: PairInput) -> None:
        return None


class ModelWithSilentLayer(LinearModel):
    def __init__(self, weight: float = 1.0):
        super().__init__(weight=weight)
        self.silent = SilentLayer()

    def forward(self, model_input: PairInput, *args, **kwargs) -> PairOutput:
        self.silent(model_input)
        return super().forward(model_input, *args, **kwargs)


@pytest.mark.parametrize("model_class", [LinearModel, ModelWithSilentLayer])
@pytest.mark.parametrize("callback_class", [AllActivationsPDF, SampledActivationsPDF])
def test_execute_valid(
    callback_class: type[AllActivationsPDF], model_class: type[LinearModel]
) -> None:
    model = model_class(weight=1.0)
    callback = callback_class(period=1)
    resources = HookCallbackResources(model=model, step=1)
    assert callback.attach(resources=resources)
    model(build_batch(features=[1.0, 2.0, 3.0], targets=[0.0, 0.0, 0.0]))
    callback.execute(resources=resources)
    assert callback.key == "ACTIVATIONS_PDF"
    assert isinstance(callback.value, Figure)


def test_execute_valid_without_activations() -> None:
    callback = AllActivationsPDF(period=1)
    callback.execute(resources=HookCallbackResources(model=LinearModel(), step=1))
    assert isinstance(callback.value, Figure)
