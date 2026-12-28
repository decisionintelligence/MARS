import pytest
import torch
from torch import nn

from mars_multivariate.runtime.memory import _load_compatible_trainable_state


class _TinyCompatibleEncoder(nn.Module):
    """Small module with the production encoder's relevant parameter namespaces."""

    def __init__(self) -> None:
        super().__init__()
        self.temporal_encoder = nn.Module()
        block = nn.Module()
        block.convolutions = nn.ModuleList([nn.Linear(3, 2)])
        self.temporal_encoder.blocks = nn.ModuleList([block])
        self.text_encoder = nn.Module()
        self.text_encoder.projection = nn.Linear(2, 2)
        self.gate_network = nn.Sequential(nn.Linear(6, 1))
        self.final_projection = nn.Linear(2, 2)
        self.frozen_base_model = nn.Linear(8, 8)
        self.frozen_base_model.requires_grad_(False)


def _checkpoint_state(model: nn.Module, *, original_names: bool) -> dict[str, torch.Tensor]:
    state = {}
    for index, (name, parameter) in enumerate(model.named_parameters(), start=1):
        if not parameter.requires_grad:
            continue
        checkpoint_name = (
            name.replace(".convolutions.", ".conv_layers.")
            if original_names
            else name
        )
        state[checkpoint_name] = torch.full_like(parameter, float(index))
    return state


@pytest.mark.parametrize("original_names", [False, True])
def test_checkpoint_loader_accepts_consolidated_and_original_dual_channel_names(original_names):
    model = _TinyCompatibleEncoder()
    state = _checkpoint_state(model, original_names=original_names)

    coverage = _load_compatible_trainable_state(model, state)

    assert coverage.tensor_fraction == 1.0
    assert coverage.parameter_fraction == 1.0
    assert "temporal_encoder.blocks.0.conv_layers.0.weight" in _checkpoint_state(
        _TinyCompatibleEncoder(), original_names=True
    )
    for index, (_, parameter) in enumerate(
        ((name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad),
        start=1,
    ):
        assert torch.all(parameter == float(index))


def test_checkpoint_coverage_ignores_missing_frozen_base_model_weights():
    model = _TinyCompatibleEncoder()
    state = _checkpoint_state(model, original_names=False)

    coverage = _load_compatible_trainable_state(model, state)

    assert coverage.matched_tensors == sum(
        parameter.requires_grad for parameter in model.parameters()
    )
    assert all(not name.startswith("frozen_base_model") for name in state)


def test_checkpoint_loader_rejects_zero_compatible_parameters():
    model = _TinyCompatibleEncoder()

    with pytest.raises(RuntimeError, match="zero compatible trainable parameters"):
        _load_compatible_trainable_state(model, {"unrelated.weight": torch.ones(2, 2)})


def test_checkpoint_loader_rejects_low_trainable_parameter_coverage():
    model = _TinyCompatibleEncoder()
    state = {"final_projection.bias": torch.ones_like(model.final_projection.bias)}

    with pytest.raises(RuntimeError, match=r"coverage is unexpectedly low.*required at least 90%"):
        _load_compatible_trainable_state(model, state)


def test_checkpoint_loader_reports_shape_mismatch_as_low_coverage():
    model = _TinyCompatibleEncoder()
    state = _checkpoint_state(model, original_names=False)
    state["final_projection.weight"] = torch.ones(9, 9)

    with pytest.raises(RuntimeError, match=r"Shape mismatches: final_projection.weight"):
        _load_compatible_trainable_state(model, state)
