from artifact_torch.regression import RegressionParams, Regressor, TargetSpec, TargetStore

from tests._support.models import LinearModel, PairInput, PairOutput

TARGET_SPEC = TargetSpec(target_name="target")


class ScalingRegressor(Regressor[PairInput, PairOutput, RegressionParams, list[float]]):
    def __init__(self, weight: float = 1.0):
        super().__init__()
        self._model = LinearModel(weight=weight)

    def forward(self, model_input: PairInput, *args, **kwargs) -> PairOutput:
        return self._model(model_input)

    def predict(self, data: list[float], params: RegressionParams) -> TargetStore:
        weight = float(self._model.get_weight())
        return build_target_store(values=[weight * value for value in data])


def build_target_store(values: list[float]) -> TargetStore:
    return TargetStore(target_spec=TARGET_SPEC, id_to_value=dict(enumerate(values)))
