"""Run mixed-task batching and a strict state reload on generated CPU inputs."""

from io import BytesIO

import pytest
import torch

from batched_v116 import BatchedV116, episode_inputs
from preparations.tabu_v116.synthetic import episode


@pytest.mark.parametrize("recompute", [False, True])
def test_mixed_batch_matches_serial(recompute):
    torch.set_num_threads(1)
    torch.manual_seed(116)
    model = BatchedV116().train()
    generated = [
        episode(target=target, seed=seed, context=12, queries=5)
        for seed, target in enumerate(("nominal", "numeric", "numeric", "nominal"))
    ]
    items = [
        episode_inputs(
            "classification" if data.target.kind == "nominal" else "regression",
            data.table.values[:, : 3 + index % 2],
            data.labels,
        )
        for index, data in enumerate(generated)
    ]

    predictions = model.forward_batch(items, recompute=recompute)
    losses = []
    for pred, item, data in zip(predictions, items, generated, strict=True):
        with torch.no_grad():
            single = model(*item)
        if data.target.kind == "nominal":
            torch.testing.assert_close(pred.logits, single.logits, atol=2e-4, rtol=2e-4)
            torch.testing.assert_close(pred.probabilities.sum(-1), torch.ones(len(data.truth)))
        else:
            torch.testing.assert_close(pred.mean, single.mean, atol=2e-4, rtol=2e-4)
        losses.append(pred.loss(data.truth))

    loss = torch.stack(losses).mean()
    assert loss.isfinite().item()
    loss.backward()
    for parameter in (model.feature_seed, model.temperature_raw, model.sink_bias_raw):
        assert parameter.grad is not None and parameter.grad.isfinite().all().item()


def test_strict_reload_of_synthetic_state():
    torch.set_num_threads(1)
    torch.manual_seed(116)
    model = BatchedV116().eval()
    state = BytesIO()
    torch.save(model.state_dict(), state)
    state.seek(0)
    restored = BatchedV116().eval()
    restored.load_state_dict(torch.load(state, weights_only=True), strict=True)

    data = episode(context=12, queries=5)
    item = (data.table, *data.arguments())
    with torch.no_grad():
        torch.testing.assert_close(model(*item).mean, restored(*item).mean, rtol=0, atol=0)
