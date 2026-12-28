import torch

from mars_multivariate.training.losses import (
    consistency_loss,
    contrastive_triplet_loss,
    selection_objective,
)


def test_loss_construction_and_gradients():
    query = torch.randn(4, 6, requires_grad=True)
    positive = query.detach().clone().requires_grad_()
    negative = -query.detach().clone().requires_grad_()
    temporal = torch.randn(4, 6, requires_grad=True)
    text = torch.randn(4, 6, requires_grad=True)

    contrastive = contrastive_triplet_loss(query, positive, negative)
    consistency = consistency_loss(temporal, text)
    result = selection_objective(
        query,
        positive,
        negative,
        channel_pairs=((temporal, text),),
        consistency_weight=0.25,
    )
    torch.testing.assert_close(result.total, contrastive + 0.25 * consistency)
    result.total.backward()
    assert query.grad is not None
    assert temporal.grad is not None
    assert text.grad is not None


def test_consistency_is_zero_for_identical_channels():
    channel = torch.randn(5, 8)
    assert consistency_loss(channel, channel).abs() < 1e-6
