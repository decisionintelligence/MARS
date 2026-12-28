import torch
from torch import nn
from torch.nn import functional as F

from mars_multivariate.config import EncoderConfig
from mars_multivariate.encoder import DualGateEncoder, DualGateOutput, TemporalEncoder


class TinyTemporal(nn.Module):
    def forward(self, values):
        base = values.mean(dim=-1).repeat(1, 8)
        return F.normalize(base + torch.arange(8, device=values.device), dim=-1)


class TinyText(nn.Module):
    def forward(self, input_ids, attention_mask=None):
        base = input_ids.float().mean(dim=-1, keepdim=True).repeat(1, 8)
        return F.normalize(base + torch.arange(8, device=input_ids.device), dim=-1)


def test_temporal_encoder_is_lightweight_and_normalized():
    encoder = TemporalEncoder(
        d_model=8,
        d_ff=16,
        num_layers=1,
        top_k=2,
        embedding_dim=8,
        max_seq_len=64,
        patch_size=4,
    )
    output = encoder(torch.randn(2, 1, 64))
    assert output.shape == (2, 8)
    torch.testing.assert_close(output.norm(dim=-1), torch.ones(2), atol=1e-5, rtol=1e-5)


def test_dual_gate_channel_contract_without_model_downloads():
    config = EncoderConfig(
        temporal_dim=8,
        text_dim=8,
        projection_dim=16,
        temporal_d_model=8,
        temporal_d_ff=16,
        temporal_num_layers=1,
        temporal_top_k=2,
        meta_feature_dim=3,
    )
    encoder = DualGateEncoder(
        config,
        temporal_encoder=TinyTemporal(),
        text_encoder=TinyText(),
    )
    output = encoder(
        torch.randn(3, 1, 32),
        torch.randint(0, 10, (3, 5)),
        torch.ones(3, 5),
        torch.randn(3, 3),
        return_channels=True,
    )
    assert isinstance(output, DualGateOutput)
    assert output.embedding.shape == (3, 16)
    assert output.temporal_embedding.shape == output.text_embedding.shape == (3, 8)
    torch.testing.assert_close(output.gate_weights.sum(dim=-1), torch.ones(3))
    torch.testing.assert_close(output.embedding.norm(dim=-1), torch.ones(3), atol=1e-5, rtol=1e-5)
