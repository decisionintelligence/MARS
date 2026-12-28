import types

import numpy as np
import pytest
import torch
from torch import nn

from mars_multivariate.cli.train_encoder import build_parser, config_from_args
from mars_multivariate.channel_selection import select_channel_indices
from mars_multivariate.config import EncoderConfig
from mars_multivariate.data_contract import canonicalize_time_series
from mars_multivariate.encoder import (
    DualGateEncoder,
    DualGateOutput,
    MaskedChannelAggregator,
    TemporalEncoder,
)
from mars_multivariate.runtime.memory import _load_compatible_trainable_state
from mars_multivariate.training.data import BenchmarkCase, prepare_channel_major_batch
from mars_multivariate.training.features import (
    MULTIVARIATE_STAT_FEATURE_KEYS,
    STAT_FEATURE_KEYS,
    extract_statistical_features,
    features_to_array,
)
from mars_multivariate.training.utils import load_shape_compatible_warm_start


def _tiny_temporal() -> TemporalEncoder:
    torch.manual_seed(7)
    return TemporalEncoder(
        d_model=8,
        d_ff=16,
        num_layers=1,
        top_k=2,
        embedding_dim=8,
        dropout=0.0,
        max_seq_len=64,
        patch_size=4,
    ).eval()


def test_d2_ragged_constant_channels_use_masks_and_never_flatten(monkeypatch):
    encoder = _tiny_temporal()
    calls = []

    def fake_encode(self, values):
        calls.append(values.detach().clone())
        base = values.mean(dim=-1).repeat(1, self.embedding_dim)
        offsets = torch.arange(self.embedding_dim, dtype=values.dtype).view(1, -1)
        return torch.nn.functional.normalize(base + offsets, dim=-1)

    monkeypatch.setattr(
        encoder,
        "_encode_univariate",
        types.MethodType(fake_encode, encoder),
    )
    cases = [
        BenchmarkCase("ragged", [[1.0, 2.0, 3.0], [9.0, 9.0, 9.0], []], {}),
        BenchmarkCase("d2", [[4.0, 5.0], [8.0, 10.0]], {}),
    ]
    batch = prepare_channel_major_batch(cases, 8, torch.device("cpu"))
    output = encoder(
        batch.values,
        channel_mask=batch.channel_mask,
        time_mask=batch.time_mask,
        channel_ids=batch.channel_ids,
    )

    assert output.shape == (2, 8)
    assert batch.channel_mask.tolist() == [[True, True], [True, True]]
    assert len(calls) == 2  # grouped by time length, never concatenated through D*T
    assert sorted(tuple(call.shape) for call in calls) == [(2, 1, 2), (2, 1, 3)]
    assert sum(call.shape[0] for call in calls) == 4  # constants remain active; empties do not
    assert all(call.shape[1] == 1 for call in calls)
    assert torch.isfinite(output).all()


def test_d248_selects_16_diverse_variables_and_returns_one_embedding(monkeypatch):
    encoder = _tiny_temporal()
    observed = []

    def fake_encode(self, values):
        observed.append(tuple(values.shape))
        seeds = values[:, 0, 0].unsqueeze(-1)
        offsets = torch.arange(self.embedding_dim, dtype=values.dtype).view(1, -1)
        return torch.nn.functional.normalize(seeds + offsets, dim=-1)

    monkeypatch.setattr(
        encoder,
        "_encode_univariate",
        types.MethodType(fake_encode, encoder),
    )
    series = [[float(index), float(index + 1)] for index in range(248)]
    contract = canonicalize_time_series(series)
    batch = prepare_channel_major_batch(
        [BenchmarkCase("d248", series, {}, contract)], 8, torch.device("cpu")
    )
    output = encoder(
        batch.values,
        channel_mask=batch.channel_mask,
        time_mask=batch.time_mask,
        channel_ids=batch.channel_ids,
    )

    selected = select_channel_indices(contract, "d248")
    assert observed == [(16, 1, 2)]
    assert batch.values.shape == (1, 16, 2)
    assert batch.channel_ids[0] == tuple(contract.channel_ids[index] for index in selected)
    assert output.shape == (1, 8)
    torch.testing.assert_close(output.norm(dim=-1), torch.ones(1), atol=1e-5, rtol=1e-5)


class _TinyText(nn.Module):
    def forward(self, input_ids, attention_mask=None):
        base = input_ids.float().mean(dim=-1, keepdim=True)
        offsets = torch.arange(8, device=input_ids.device, dtype=base.dtype).view(1, -1)
        return torch.nn.functional.normalize(base + offsets, dim=-1)


def test_dual_gate_accepts_channel_contract_and_backpropagates_through_aggregation():
    config = EncoderConfig(
        temporal_dim=8,
        text_dim=8,
        projection_dim=16,
        temporal_d_model=8,
        temporal_d_ff=16,
        temporal_num_layers=1,
        temporal_top_k=2,
        temporal_dropout=0.0,
        meta_feature_dim=18,
    )
    temporal = _tiny_temporal().train()
    model = DualGateEncoder(config, temporal_encoder=temporal, text_encoder=_TinyText())
    values = torch.randn(2, 2, 16)
    mask = torch.ones(2, 2, dtype=torch.bool)
    output = model(
        values,
        torch.randint(0, 10, (2, 5)),
        torch.ones(2, 5),
        torch.randn(2, 18),
        channel_mask=mask,
        time_mask=mask.unsqueeze(-1).expand_as(values),
        channel_ids=(("a", "b"), ("x", "y")),
        return_channels=True,
    )

    assert isinstance(output, DualGateOutput)
    assert output.embedding.shape == (2, 16)
    output.embedding[:, 0].sum().backward()
    assert temporal.patch_embed[0].weight.grad is not None
    assert temporal.channel_aggregator.attention[0].weight.grad is not None


def test_masked_values_have_no_effect_and_single_channel_is_exact_regression():
    encoder = _tiny_temporal()
    values = torch.randn(2, 3, 16)
    channel_mask = torch.tensor([[True, True, False], [True, False, False]])
    time_mask = channel_mask.unsqueeze(-1).expand_as(values)
    channel_ids = (("a", "b", "empty"), ("only",))

    baseline = encoder(
        values,
        channel_mask=channel_mask,
        time_mask=time_mask,
        channel_ids=channel_ids,
    )
    changed = values.clone()
    changed[~channel_mask] = 1_000_000.0
    remasked = encoder(
        changed,
        channel_mask=channel_mask,
        time_mask=time_mask,
        channel_ids=channel_ids,
    )
    torch.testing.assert_close(baseline, remasked)

    legacy = encoder(values[1:2, :1])
    explicit = encoder(
        values[1:2, :1],
        channel_mask=torch.ones(1, 1, dtype=torch.bool),
        time_mask=torch.ones(1, 1, 16, dtype=torch.bool),
        channel_ids=(("only",),),
    )
    torch.testing.assert_close(legacy, explicit, atol=0.0, rtol=0.0)


def test_channel_identity_permutation_semantics():
    torch.manual_seed(11)
    aggregator = MaskedChannelAggregator(embedding_dim=8, dropout=0.0).eval()
    embeddings = torch.nn.functional.normalize(torch.randn(1, 3, 8), dim=-1)
    mask = torch.ones(1, 3, dtype=torch.bool)
    ids = (("cpu", "memory", "network"),)
    permutation = torch.tensor([2, 0, 1])

    original = aggregator(embeddings, mask, ids)
    together = aggregator(
        embeddings[:, permutation],
        mask[:, permutation],
        (tuple(ids[0][index] for index in permutation.tolist()),),
    )
    values_only = aggregator(embeddings[:, permutation], mask, ids)

    torch.testing.assert_close(original, together, atol=1e-6, rtol=1e-6)
    assert not torch.allclose(original, values_only, atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError, match="unique"):
        aggregator(embeddings, mask, (("cpu", "cpu", "network"),))
    with pytest.raises(ValueError, match="every active"):
        aggregator(embeddings, mask, (("cpu",),))


def test_multivariate_gate_adapter_is_finite_18d_and_univariate_schema_is_unchanged():
    univariate = extract_statistical_features([1.0, 2.0, 3.0])
    multivariate = extract_statistical_features(
        [[0.0, 1.0, 2.0], [7.0, 7.0, 7.0], []]
    )

    assert tuple(univariate) == STAT_FEATURE_KEYS
    assert multivariate["declared_channels"] == 3.0
    assert multivariate["active_channels"] == 2.0
    assert multivariate["missing_channel_fraction"] == pytest.approx(1.0 / 3.0)
    assert len(MULTIVARIATE_STAT_FEATURE_KEYS) == len(STAT_FEATURE_KEYS) == 18
    array = features_to_array([univariate, multivariate])
    assert array.shape == (2, 18)
    assert np.isfinite(array).all()


class _WarmStartTarget(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal_encoder = nn.Module()
        self.temporal_encoder.shared = nn.Linear(3, 3)
        self.temporal_encoder.channel_aggregator = nn.Linear(3, 3)
        self.text_encoder = nn.Module()
        self.text_encoder.projection = nn.Linear(3, 3)


def test_legacy_checkpoint_is_partial_warm_start_with_explicit_skips_and_coverage():
    model = _WarmStartTarget()
    aggregator_before = model.temporal_encoder.channel_aggregator.weight.detach().clone()
    source = {
        "temporal_encoder.shared.weight": torch.full((3, 3), 2.0),
        "temporal_encoder.shared.bias": torch.full((3,), 3.0),
        "text_encoder.projection.weight": torch.ones(9, 9),
        "obsolete.weight": torch.ones(2, 2),
    }

    report = load_shape_compatible_warm_start(model, source, source="legacy.pt")

    assert report.mode == "shape_compatible_warm_start"
    assert report.directly_multivariate_compatible is False
    assert report.matched_names == (
        "temporal_encoder.shared.bias",
        "temporal_encoder.shared.weight",
    )
    assert {skip.reason for skip in report.skipped} == {"shape_mismatch", "unknown_target"}
    assert report.component_coverage["temporal_encoder.shared_timesnet"]["matched_tensors"] == 2
    assert report.component_coverage["temporal_encoder.channel_aggregator"]["matched_tensors"] == 0
    assert any("channel_aggregator" in name for name in report.missing_target_names)
    torch.testing.assert_close(
        model.temporal_encoder.channel_aggregator.weight, aggregator_before
    )
    assert torch.all(model.temporal_encoder.shared.weight == 2.0)


def test_training_cli_exposes_warm_start_only_interface():
    parser = build_parser()
    help_text = parser.format_help()
    assert "--warm-start-checkpoint" in help_text
    assert "never inferred" in " ".join(help_text.split())
    config = config_from_args(
        parser.parse_args(
            [
                "--data-dir",
                "data",
                "--output-dir",
                "output",
                "--warm-start-checkpoint",
                "legacy.pt",
            ]
        )
    )
    assert config.warm_start_checkpoint == "legacy.pt"


def test_unrelated_warm_start_and_direct_inference_use_are_rejected():
    model = _WarmStartTarget()
    with pytest.raises(RuntimeError, match="zero compatible"):
        load_shape_compatible_warm_start(model, {"other.weight": torch.ones(2, 2)})

    legacy_state = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if "channel_aggregator" not in name
    }
    with pytest.raises(RuntimeError, match="coverage is unexpectedly low"):
        _load_compatible_trainable_state(model, legacy_state)
