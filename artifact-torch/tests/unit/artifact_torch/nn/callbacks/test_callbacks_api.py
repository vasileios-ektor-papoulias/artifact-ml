from artifact_torch.nn import callbacks
from artifact_torch.nn.callbacks import backward_hook, forward_hook, model_io


def test_callbacks_api_exports_every_kind() -> None:
    kinds = {*backward_hook.__all__, *forward_hook.__all__, *model_io.__all__}
    assert set(callbacks.__all__) == kinds
    assert all(hasattr(callbacks, name) for name in callbacks.__all__)
