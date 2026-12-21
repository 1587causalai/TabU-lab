from __future__ import annotations

import pytest
import torch

from tabu_lab.primitives import OLinearAttention, ONorm


OOF_DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")),
]


@pytest.mark.parametrize("mode", ["A", "B"])
def test_olinear_null_absorption_and_source_invariance(mode: str) -> None:
    torch.manual_seed(7)
    attn = OLinearAttention(dim=32, n_heads=4, num_prototypes=16, mode=mode).eval()
    q = torch.randn(2, 6, 32)
    kv = torch.randn(2, 5, 32)
    q[0, 0] = 0.0
    kv[0, 2] = 0.0

    out = attn(q, kv)
    # Exact Null receiver absorption
    assert torch.equal(out[0, 0], torch.zeros_like(out[0, 0]))
    # Exact Null source invariance (removing zero source leaves output unchanged)
    out_wo_null = attn(q[:1], kv[:1, [0, 1, 3, 4]])
    assert torch.allclose(out[:1], out_wo_null, atol=1.0e-6, rtol=1.0e-5)


def test_olinear_mode_a_duplicate_evidence_invariance() -> None:
    torch.manual_seed(11)
    attn = OLinearAttention(dim=32, n_heads=4, num_prototypes=16, mode="A").eval()
    q = torch.randn(2, 5, 32)
    kv = torch.randn(2, 4, 32)
    out1 = attn(q, kv)
    out2 = attn(q, torch.cat([kv, kv], dim=1))
    assert torch.allclose(out1, out2, atol=1.0e-6, rtol=1.0e-5)


@pytest.mark.parametrize("mode", ["A", "B"])
@pytest.mark.parametrize("n_s,n_folds", [(16, 4), (17, 4), (12, 3)])
@pytest.mark.parametrize("device", OOF_DEVICES)
def test_olinear_oof_kfold_zero_leak_and_stats(
    mode: str, n_s: int, n_folds: int, device: str
) -> None:
    torch.manual_seed(19)
    attn = OLinearAttention(dim=32, n_heads=4, num_prototypes=16, mode=mode).to(device)
    n_q = 5
    q = torch.randn(2, n_s + n_q, 32, device=device)
    kv1 = torch.randn(2, n_s, 32, device=device)
    v1 = torch.randn_like(kv1)
    fold_id = (torch.randperm(n_s) % n_folds).to(device)

    # Perturb ONLY fold 0 support keys/values: fold 0's OOF readout must change by EXACT 0.0!
    kv2 = kv1.clone()
    v2 = v1.clone()
    kv2[:, fold_id == 0] = kv2[:, fold_id == 0] * 10.0 + 5.0
    v2[:, fold_id == 0] = v2[:, fold_id == 0] * 10.0 - 5.0

    out1, (S1, z1, ne1), (Sf1, zf1, nef1) = attn.forward_oof_kfold(
        q, kv1, fold_id, n_folds, v_in=v1, return_fold_stats=True, return_full_stats=True
    )
    out2, (S2, z2, ne2), _ = attn.forward_oof_kfold(
        q, kv2, fold_id, n_folds, v_in=v2, return_fold_stats=True, return_full_stats=True
    )

    fold0_mask = torch.zeros(n_s + n_q, dtype=torch.bool, device=device)
    fold0_mask[:n_s] = fold_id == 0
    assert (out1[:, fold0_mask] - out2[:, fold0_mask]).abs().max().item() == 0.0
    assert (S1[0] - S2[0]).abs().max().item() == 0.0
    assert (z1[0] - z2[0]).abs().max().item() == 0.0
    assert (ne1[0] - ne2[0]).abs().max().item() == 0.0
    assert Sf1.shape == (2, 4, 16, 8)
    assert zf1.shape == (2, 4, 16)
    assert nef1.shape == (2,)
    torch.testing.assert_close(out1[:, n_s:], attn.readout_from_stats(q[:, n_s:], Sf1, zf1, nef1))

    # Both the key and independently provided value must have zero same-fold gradients.
    kv_g = kv1.detach().clone().requires_grad_(True)
    v_g = v1.detach().clone().requires_grad_(True)
    out_g = attn.forward_oof_kfold(q, kv_g, fold_id, n_folds, v_in=v_g)
    grads = torch.autograd.grad(out_g[:, fold0_mask].square().sum(), (kv_g, v_g))
    assert all(grad[:, fold_id == 0].abs().max().item() == 0.0 for grad in grads)


@pytest.mark.parametrize("device", OOF_DEVICES)
def test_olinear_oof_stale_counts_cannot_override_fold_ids(device: str) -> None:
    torch.manual_seed(23)
    attn = OLinearAttention(dim=8, n_heads=2, num_prototypes=4).to(device)
    q = torch.randn(6, 8, device=device)
    kv = torch.randn(4, 8, device=device)
    v = torch.randn(4, 8, device=device, requires_grad=True)
    fid = torch.tensor([0, 0, 0, 1], device=device)
    with pytest.raises(ValueError, match="does not match fold_id"):
        attn.forward_oof_kfold(q, kv, fid.cpu(), 2, v_in=v, fold_counts=(2, 2))
    if device != "cpu":
        out = attn.forward_oof_kfold(q, kv, fid, 2, v_in=v, fold_counts=(2, 2))
        reference = attn.forward_oof_kfold(q, kv, fid, 2, v_in=v)
        torch.testing.assert_close(out, reference, rtol=0.0, atol=0.0)
        (grad,) = torch.autograd.grad(out[:3].square().sum(), v)
        assert torch.count_nonzero(grad[:3]).item() == 0


@pytest.mark.parametrize("device", OOF_DEVICES)
def test_olinear_oof_excluded_fold_sum_can_overflow_without_polluting_complement(device: str) -> None:
    attn = OLinearAttention(dim=1, n_heads=1, num_prototypes=1).to(device)
    with torch.no_grad():
        attn.prototypes.fill_(1.0)
        attn.q_proj.weight.fill_(1.0)
        attn.k_proj.weight.fill_(1.0)
        attn.o_proj.weight.fill_(1.0)
        q = torch.full((4, 1), 4.0, device=device)
        fid = torch.tensor([0, 0, 1, 1], device=device)
        values = torch.ones_like(q)
        reference = attn.forward_oof_kfold(q, q, fid, 2, v_override=values)
        values[:2] = 3e38
        out, (s, _, _) = attn.forward_oof_kfold(
            q, q, fid, 2, v_override=values, return_fold_stats=True
        )
        assert torch.isinf(s[1]).all().item()
        torch.testing.assert_close(out[:2], reference[:2], rtol=0.0, atol=0.0)


def test_onorm_preserves_exact_zero() -> None:
    norm = ONorm(16)
    x = torch.zeros(2, 4, 16)
    assert torch.equal(norm(x), torch.zeros_like(x))
