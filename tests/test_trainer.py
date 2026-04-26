"""Tests for trainer safety helpers."""

from ellora.core.config import TrainingStrategy
from ellora.trainer import lora_trainer


class _FakeParam:
    def __init__(self, n: int, requires_grad: bool) -> None:
        self._n = n
        self.requires_grad = requires_grad

    def numel(self) -> int:
        return self._n


class _FakeModel:
    def __init__(self, params) -> None:
        self._params = params

    def parameters(self):
        return iter(self._params)


def test_resolve_training_device_map_cpu() -> None:
    assert lora_trainer._resolve_training_device_map(TrainingStrategy.CPU) == "cpu"


def test_resolve_training_device_map_gpu_training() -> None:
    assert lora_trainer._resolve_training_device_map(TrainingStrategy.LORA) is None
    assert lora_trainer._resolve_training_device_map(TrainingStrategy.QLORA) is None


def test_ensure_trainable_parameters_accepts_trainable_model() -> None:
    model = _FakeModel([_FakeParam(10, False), _FakeParam(8, True)])
    lora_trainer._ensure_trainable_parameters(model)


def test_ensure_trainable_parameters_rejects_frozen_model() -> None:
    model = _FakeModel([_FakeParam(10, False), _FakeParam(8, False)])
    try:
        lora_trainer._ensure_trainable_parameters(model)
        assert False, "Expected RuntimeError for frozen model"
    except RuntimeError as exc:
        assert "No trainable parameters found" in str(exc)
