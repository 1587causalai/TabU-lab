from dataclasses import replace
import math

import pytest
import torch

from . import AuxiliaryV116, Settings
from .model import allocation, rms_normalize
from .solver import (
    diagnose_fit_loo,
    effective_prior_ridge,
    fit_local,
    local_readout,
    pack_rows,
    solve_packed,
    whitening_projection,
)
from .synthetic import episode


@pytest.fixture(autouse=True)
def reproducible_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(116)


def solve_explicit(x, y, penalty):
    # Independent augmented least squares in float64, including a free intercept if penalty[0]=0.
    reg = penalty.sqrt().diag()
    return torch.linalg.lstsq(
        torch.cat((x, reg)), torch.cat((y, y.new_zeros(len(penalty), y.shape[1])))
    ).solution


def test_six_rows():
    z = torch.tensor([[-1.0], [0.0], [1.0]] * 2)
    y = torch.tensor([[-2.0], [0.0], [2.0], [2.0], [0.0], [-2.0]])
    weights = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]])
    units = torch.ones(1, 512)
    keys = torch.cat((units.expand(3, -1), -units.expand(3, -1)))
    q = torch.tensor([[2.0], [2.0]])
    design = torch.cat((torch.ones_like(z), z), 1)
    outer, cross = pack_rows(design, y)
    result, _ = solve_packed(weights, outer, cross, torch.cat((torch.ones_like(q), q), 1), 0.01, 0.03)
    torch.testing.assert_close(result[:, 0], torch.tensor([8 / 2.03, -8 / 2.03]))
    cfg = Settings(rank=1)
    cache = fit_local(z, y, None, None, cfg)
    base, full, _ = local_readout(cache, q, weights, 0.01, 0.03)
    historical = diagnose_fit_loo(cache.prior, z, y)
    _, loo_cross = pack_rows(cache.reference_design, historical.protected_residuals)
    _, loo_prediction, _ = local_readout(replace(cache, cross=loo_cross), q, weights, 0.01, 0.03)
    prior_ridge = effective_prior_ridge(len(z), z.shape[1], cfg)
    h = 1 / 6 + 1 / (4 * (1 + prior_ridge))
    scale2 = (2 / 3 + 1e-8) * ((2 / 3) / (2 / 3 + 1e-8) + cfg.ridge)
    expected = 8 / (2 + 0.03 * scale2)
    torch.testing.assert_close(full[:, 0], torch.tensor([expected, -expected]))
    torch.testing.assert_close(loo_prediction[:, 0], torch.tensor([expected, -expected]) / (1 - h))
    assert base.abs().max() < 1e-6 and torch.max(torch.abs(weights @ cache.residuals)) < 1e-6
    # The hand calculation conditions on ideal group weights. The actual softmax is finite.
    p, sink = allocation(
        rms_normalize(torch.cat((units, -units))),
        rms_normalize(keys),
        8.0,
        torch.zeros(()),
        None,
        cfg.attention_metric,
    )
    score = 8 / (1 + 1e-6)
    mass = 3 * math.exp(score) + 3 * math.exp(-score) + 6
    same, other = 3 * math.exp(score) / mass, 3 * math.exp(-score) / mass
    sink_mass = 6 / mass
    expected_soft = 8 * (same - other) / (2 * (same + other) + (0.03 + 3 * sink_mass) * scale2)
    _, soft, _ = local_readout(cache, q, 3 * p, 0.01, 0.03, sink_weight=3 * sink)
    torch.testing.assert_close(sink, torch.full_like(sink, sink_mass), atol=1e-8, rtol=2e-5)
    torch.testing.assert_close(soft[:, 0], torch.tensor([expected_soft, -expected_soft]))
    print(
        "six-row finite-temperature default (gamma=3): sink, prediction", sink[0].item(), soft[0].item()
    )
    print(
        "six-row trace / whitening / whitening+LOO",
        result[0].item(),
        full[0].item(),
        loo_prediction[0].item(),
    )


@pytest.mark.parametrize("independent, outputs", [(False, 1), (True, 3), (True, 128)])
def test_independent_algorithm_a_oracle(independent, outputs):
    n, width, rank = 27, 7, 3
    x, y = torch.randn(n, width), torch.randn(n, outputs)
    ref, labels = (torch.randn(15, width), torch.randn(15, outputs)) if independent else (x, y)
    q = torch.randn(6, width)
    weights = torch.rand(6, len(ref))
    weights[1] = 0
    cfg = Settings(rank=rank, ridge=0.4)
    cache = fit_local(x, y, ref if independent else None, labels if independent else None, cfg)
    base, out, _ = local_readout(cache, q, weights, cfg.intercept_penalty, cfg.slope_penalty)
    xd, yd, rd, qd = x.double(), y.double(), ref.double(), q.double()
    center = xd.mean(0)
    scale = ((xd - center).square().mean() + 1e-8).sqrt()
    z = (xd - center) / scale
    X = torch.cat((torch.ones(n, 1, dtype=z.dtype), z), dim=1)
    prior_ridge = effective_prior_ridge(n, width, cfg)
    regularizer = z.new_tensor([0] + [n * prior_ridge] * width)
    W = solve_explicit(X, yd, regularizer)

    def aug(values):
        return torch.nn.functional.pad((values - center) / scale, (1, 0), value=1)

    residuals = labels.double() - aug(rd) @ W
    _, sing, right = torch.linalg.svd(z, full_matrices=False)
    transform = right[:rank].T / (sing[:rank].square() / n + cfg.ridge).sqrt()

    def design(values):
        return torch.nn.functional.pad(((values - center) / scale) @ transform, (1, 0), value=1)

    d = design(rd)
    results = []
    for qi, wi in zip(qd, weights.double()):
        w = wi.sqrt()[:, None]
        coef = solve_explicit(
            w * d, w * residuals, z.new_tensor([cfg.intercept_penalty] + [cfg.slope_penalty] * rank)
        )
        results.append(aug(qi) @ W + design(qi) @ coef)
    slow = torch.stack(results)
    torch.testing.assert_close(out.double(), slow, atol=1e-5, rtol=1e-5)
    assert torch.equal(out[1], base[1])
    print("direct LS max gap", independent, outputs, (out.double() - slow).abs().max().item())


@pytest.mark.parametrize(
    "rank, independent, outputs", [(7, False, 1), (3, False, 128), (3, True, 1), (7, True, 128)]
)
def test_direct_local_coefficients_centered_on_full_prior(rank, independent, outputs, monkeypatch):
    # Compare a fit to the response itself, with a nonzero prior in the penalty rows.
    from preparations.tabu_v115.shared_ridge import SharedRidge

    def no_leverage(*args):
        raise AssertionError("default fitting must not evaluate the historical LOO diagnostic")

    monkeypatch.setattr(SharedRidge, "leverage", no_leverage)
    x = torch.randn(24, 7)
    slopes = torch.randn(7, outputs)
    y = 2 + x @ slopes + torch.randn(24, outputs)
    ref = torch.randn(12, 7) if independent else x
    labels = 2 + ref @ slopes + torch.randn(12, outputs) if independent else y
    q = torch.randn(5, 7)
    weights = torch.rand(5, len(ref))
    weights[0] = 0
    sink_weight = torch.tensor([16.0, 0.0, 2.5, 8.0, 12.0])
    cfg = Settings(rank=rank, ridge=0.35, intercept_penalty=0.17, slope_penalty=0.41)
    cache = fit_local(x, y, ref if independent else None, labels if independent else None, cfg)
    base, pred, delta = local_readout(
        cache, q, weights, cfg.intercept_penalty, cfg.slope_penalty, sink_weight=sink_weight
    )
    # Keep the very same FP32-fitted prior and whitening basis, then solve independently in FP64.
    prior, T = cache.prior, cache.projection.double()
    W, b = prior.slopes.double(), prior.intercept.double()
    slope_center = torch.linalg.lstsq(T, W).solution
    theta0 = torch.cat((b[None, :], slope_center))
    unadapted = W - T @ slope_center

    def split_design(v):
        z = (v.double() - prior.center.double()) / prior.scale.double()
        return torch.nn.functional.pad(z @ T, (1, 0), value=1.0), z @ unadapted

    dr, fixed = split_design(ref)
    dq, fixed_q = split_design(q)
    base_penalty = T.new_tensor([cfg.intercept_penalty] + [cfg.slope_penalty] * rank)
    direct, coefs = [], []
    for i, (w, sw) in enumerate(zip(weights.double(), sink_weight.double())):
        root_penalty = (base_penalty + sw).sqrt().diag()
        root = w.sqrt()[:, None]
        lhs = torch.cat((root * dr, root_penalty))
        rhs = torch.cat((root * (labels.double() - fixed), root_penalty @ theta0))
        theta = torch.linalg.lstsq(lhs, rhs).solution
        coefs.append(theta)
        direct.append(fixed_q[i] + dq[i] @ theta)
    direct = torch.stack(direct)
    torch.testing.assert_close(pred.double(), direct, atol=8e-6, rtol=1e-5)
    torch.testing.assert_close(delta.double() + theta0, torch.stack(coefs), atol=8e-6, rtol=1e-5)
    assert torch.equal(base[0], pred[0])
    print(
        "direct prior-centered refit max prediction gap",
        rank,
        independent,
        outputs,
        (pred.double() - direct).abs().max().item(),
    )


@pytest.mark.parametrize(
    "n,d,seed", [(16, 4, 1), (24, 7, 2), (48, 9, 3), (97, 11, 4), (256, 8, 5), (16, 30, 6)]
)
def test_fixed_scale_deleted_row(n, d, seed):
    torch.manual_seed(seed)
    x, y = torch.randn(n, d), torch.randn(n, 2)
    cfg = Settings(rank=3, ridge=0.01 if d > n else 0.3, prior_dim_scale=0.0)
    cache = fit_local(x, y, None, None, cfg)
    floor = 0.1
    diagnostic = diagnose_fit_loo(cache.prior, x, y, floor=floor)
    torch.testing.assert_close(cache.residuals, y - cache.prior(x), rtol=0, atol=0)
    xd = x.double()
    z = (xd - xd.mean(0)) / ((xd - xd.mean(0)).square().mean() + 1e-8).sqrt()
    aug = torch.nn.functional.pad(z, (1, 0), value=1.0)
    gram = aug.T @ aug
    penalty = z.new_tensor([0] + [n * cfg.ridge] * d)
    h = (aug @ torch.linalg.inv(gram + penalty.diag()) * aug).sum(1)
    exact = []
    for j in range(n):
        keep = torch.arange(n) != j
        w = solve_explicit(aug[keep], y[keep].double(), penalty)
        exact.append(y[j].double() - aug[j] @ w)
    exact = torch.stack(exact)
    protected = exact * ((1 - h) / (1 - h).clamp_min(floor))[:, None]
    torch.testing.assert_close(diagnostic.leverage.double(), h, atol=5e-5, rtol=1e-5)
    torch.testing.assert_close(diagnostic.protected_residuals.double(), protected, atol=5e-4, rtol=2e-4)
    if d > n:
        assert (diagnostic.protected_residuals.double() - exact).abs().max() > 0.1
    print(
        "fixed LOO n,d,floored,protected gap,exact gap",
        n,
        d,
        int((1 - h < floor).sum()),
        (diagnostic.protected_residuals.double() - protected).abs().max().item(),
        (diagnostic.protected_residuals.double() - exact).abs().max().item(),
    )


def test_sink_and_residual_limits():
    x, y = torch.randn(24, 5), torch.randn(24, 2)
    c = fit_local(x, y, None, None, Settings(rank=3))
    query = torch.randn(4, 5)
    p = torch.rand(4, 24)
    p = 0.4 * p / p.sum(1, keepdim=True)
    sink = torch.full((4,), 0.6)
    w = 16 * p
    # Without sink prior, locking slopes recovers conditional mean over real rows.
    base, cond_out, _ = local_readout(c, query, w, 1e-7, 1e8)
    expected_cond = (p @ c.residuals) / p.sum(1, keepdim=True)
    torch.testing.assert_close(cond_out - base, expected_cond, atol=1e-6, rtol=3e-6)
    # With the empty chair as diagonal prior mass, locking slopes recovers true 0-vector sink attenuation p @ e.
    _, sink_out, _ = local_readout(c, query, w, 1e-7, 1e8, sink_weight=16 * sink)
    torch.testing.assert_close(sink_out - base, p @ c.residuals, atol=1e-6, rtol=3e-6)
    _, small, _ = local_readout(c, query, w * 1e-14, 0.01, 0.03, sink_weight=torch.full((4,), 16.0))
    assert torch.equal(small, base)
    eligible = torch.tensor([[True, False, True], [False, False, False]])
    real, sink_prob = allocation(
        torch.zeros(2, 3), torch.ones(3, 3), 8.0, torch.tensor(0.0), eligible, Settings().attention_metric
    )
    torch.testing.assert_close(sink_prob, torch.tensor([0.5, 1.0]))
    torch.testing.assert_close(real, torch.tensor([[0.25, 0.0, 0.25], [0.0, 0.0, 0.0]]))


@pytest.mark.parametrize("n,width", [(20, 5), (8, 13)])
def test_spectral_derivative_and_ties(n, width):
    # Compare the invariant local prediction gradient against directional finite differences.
    cfg = Settings(rank=2, ridge=0.4)
    x = torch.randn(n, width, requires_grad=True)
    y = torch.randn(n, 1)
    q = torch.randn(3, width)
    weight = torch.rand(3, n)
    direction = torch.randn_like(x)

    def score(v):
        c = fit_local(v, y, None, None, cfg)
        return local_readout(c, q, weight, 0.1, 0.2)[1].sum()

    (grad,) = torch.autograd.grad(score(x), x)
    analytic = (grad * direction).sum()
    numeric = (score(x.detach() + 0.001 * direction) - score(x.detach() - 0.001 * direction)) / 0.002
    torch.testing.assert_close(analytic, numeric, atol=0.003, rtol=0.006)
    tied = torch.cat((torch.eye(4), -torch.eye(4))).requires_grad_()
    proj = whitening_projection(tied, 2, 0.1)
    assert not proj.any()
    assert torch.autograd.grad(proj.sum(), tied)[0].isfinite().all()
    flat = torch.zeros(10, 5)
    local = fit_local(flat, torch.randn(10, 1), None, None, cfg)
    assert local.outer.shape == (10, 6) and torch.isfinite(local.outer).all()


def mixed_covariates(e):
    from . import Column

    t = e.table
    x = t.values.clone()
    x[:, 3] = torch.bucketize(x[:, 3].contiguous(), x.new_tensor([-0.5, 0.5]))
    columns = (*t.columns[:3], Column("ordinal", (0, 1, 2)))
    return replace(e, table=replace(t, values=x, columns=columns))


@pytest.mark.parametrize(
    "target,refs",
    [("numeric", 0), ("ordinal", 8), ("nominal", 0)],
)
def test_api_cache_permutations_and_visibility(target, refs):
    e = mixed_covariates(episode(panel="S", target=target, context=48, queries=19, refs=refs))
    m = AuxiliaryV116().eval()
    ctx = e.context()
    t = e.table
    c = t.context_rows
    args = e.arguments()
    x = t.values[c:]
    visible = t.observed[c:]
    ids = t.source_rows[c:]
    with torch.inference_mode():
        p = m(t, *args)
        cache = m.fit(ctx, *args)
        cached = m.predict(cache, x, visible, source_rows=ids)
        assert cached.weights.shape == (len(x), refs or c)
        assert cached.coefficients.shape == (len(x), 33, 1 if target == "numeric" else 128)
        assert cache.law.local.outer.shape == (refs or c, 561)

        def measured(pred):
            return pred.standardized if target == "numeric" else pred.probabilities

        results = [measured(cached)]
        for b in (1, 17):
            chunks = [
                measured(m.predict(cache, x[j : j + b], visible[j : j + b], source_rows=ids[j : j + b]))
                for j in range(0, len(x), b)
            ]
            results.append(torch.cat(chunks))
        perm = torch.randperm(len(x))
        results.append(
            measured(m.predict(cache, x[perm], visible[perm], source_rows=ids[perm]))[perm.argsort()]
        )
        # Reorder each role separately and permute all feature columns with their schema.
        select = torch.cat((torch.randperm(t.fit_rows), t.fit_rows + torch.randperm(refs), c + perm))
        cols = torch.tensor([3, 1, 0, 2])
        table = replace(
            t,
            values=t.values[select][:, cols],
            observed=t.observed[select][:, cols],
            source_rows=t.source_rows[select],
            columns=tuple(t.columns[k] for k in cols),
        )
        labels = e.labels[select[:c]]
        other = m(table, labels[: t.fit_rows], labels[t.fit_rows :] if refs else None, e.target)
        results.append(measured(other)[perm.argsort()])
        errors = [(r - measured(p)).abs().max().item() for r in results]
        print(
            "cached/full/partition/shuffle/context+column max differences",
            target,
            m.settings.attention_metric,
            errors,
        )
        for r in results:
            torch.testing.assert_close(r, measured(p), atol=1.5e-3, rtol=1e-3)
        if target == "numeric":
            torch.testing.assert_close(p.mean, p.law.target.restore(p.standardized))
            error = (p.mean - e.truth) / e.labels.std(correction=0)
            torch.testing.assert_close(
                p.loss(e.truth).double(),
                torch.nn.functional.huber_loss(error, torch.zeros_like(error), delta=5.0),
                rtol=2e-5,
                atol=1e-7,
            )
        else:
            expected = -(p.output[:, None] - p.law.candidates).square().sum(-1)
            torch.testing.assert_close(
                p.logits.log_softmax(-1), expected.log_softmax(-1), atol=1e-4, rtol=2e-5
            )
            assert torch.isfinite(p.loss(e.truth))
        # Neither hidden inputs nor another Query row can supply evidence for the probe.
        hidden = visible.clone()
        hidden[:, 1] = False
        polluted = x.clone()
        polluted[:, 1] = float("nan")
        fixed = m.predict(cache, x, hidden, source_rows=ids)
        changed = m.predict(cache, polluted, hidden, source_rows=ids)
        assert torch.equal(fixed.output, changed.output)
        other_x = x.clone()
        other_x[1:] = 0
        isolated = m.predict(cache, other_x, visible, source_rows=ids)
        torch.testing.assert_close(isolated.output[0], cached.output[0], rtol=1e-4, atol=1e-4)
        replica = AuxiliaryV116(m.settings).eval()
        replica.load_state_dict(m.state_dict(), strict=True)
        assert torch.equal(replica(t, *args).output, p.output)


@pytest.mark.parametrize("target", ["numeric", "nominal"])
def test_real_entrypoint_all_masked(target):
    e = episode(panel="O", target=target, queries=3)
    t = replace(e.table, source_rows=torch.zeros_like(e.table.source_rows))
    p = AuxiliaryV116(Settings(rounds=1))(t, *e.arguments())
    assert torch.equal(p.output, p.base)
    assert torch.all(p.sink_mass == 1) and torch.all(p.weights == 0)
    p.loss(e.truth).backward()


@pytest.mark.parametrize("extreme", [False, True])
def test_six_rounds_gradient(extreme):
    e = mixed_covariates(episode("Z", context=48, queries=12, extreme=extreme))
    model = AuxiliaryV116()
    pred = model(e.table, *e.arguments())
    loss = pred.loss(e.truth)
    loss.backward()
    zero = []
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name
        if not torch.count_nonzero(p.grad):
            zero.append(name)
    norms = {
        name: p.grad.double().norm().item()
        for name, p in model.named_parameters()
        if name in ("unit_query.weight", "unit_key.weight", "temperature_raw", "sink_bias_raw")
    }
    print(
        "gradients",
        model.settings.attention_metric,
        extreme,
        "loss",
        loss.item(),
        "sink min/max",
        pred.sink_mass.min().item(),
        pred.sink_mass.max().item(),
        "norms",
        norms,
        "zero",
        zero,
    )
    assert model.feature_seed.grad.abs().max() > 0
    assert ((pred.sink_mass > 0) & (pred.sink_mass < 1)).all()
    assert not zero


def test_dot_range_and_saturation():
    q = rms_normalize(torch.ones(1, 512))
    keys = torch.cat((q, -q), 0)
    t = torch.tensor(8.0, requires_grad=True)
    w, sink = allocation(q, keys, t, torch.tensor(0.0), None, "rms_dot")
    (grad,) = torch.autograd.grad(w[0, 0], t)
    assert (
        (q @ q.T).item() > 511
        and torch.equal(w, torch.tensor([[1.0, 0.0]]))
        and sink.item() == 0
        and grad.item() == 0
    )


def test_default_normalized_score_is_dimension_invariant():
    cfg = Settings()
    q = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    k = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    allowed = torch.tensor([[True, False, True], [True, True, True]])
    for dim in (2, 32, 512):
        copies = dim // 2
        real, sink = allocation(
            rms_normalize(q.repeat(1, copies)),
            rms_normalize(k.repeat(1, copies)),
            8.0,
            torch.zeros(()),
            allowed,
            cfg.attention_metric,
        )
        # A positive and negative parallel key with one masked key. Sink has log mass log(2).
        score = 8 / (1 + 2e-6)
        den = math.exp(score) + math.exp(-score) + 2
        expected = torch.tensor(
            [[math.exp(score) / den, 0.0, math.exp(-score) / den], [1 / 6, 1 / 6, 1 / 6]]
        )
        torch.testing.assert_close(real, expected, rtol=2e-5, atol=1e-9)
        torch.testing.assert_close(sink, torch.tensor([2 / den, 0.5]), rtol=2e-5, atol=1e-9)


def test_original_dot_checkpoint_keeps_its_scoring():
    old = AuxiliaryV116(Settings(rounds=1, attention_metric="rms_dot")).eval()
    state = old.state_dict()
    original = AuxiliaryV116(Settings(**state["_extra_state"]["settings"])).eval()
    original.load_state_dict(state)
    with pytest.raises(ValueError, match="matching V11.6"):
        AuxiliaryV116(Settings(rounds=1)).load_state_dict(state)
    e = episode("S", context=24, queries=3)
    with torch.no_grad():
        a = original(e.table, *e.arguments())
        b = old(e.table, *e.arguments())
        assert torch.equal(a.weights, b.weights) and torch.equal(a.output, b.output)


def test_unmarked_prior_loo_checkpoint_is_not_silently_reinterpreted():
    model = AuxiliaryV116(Settings(rounds=1))
    state = model.state_dict()
    old = dict(state["_extra_state"])
    old.pop("local_target")
    old["settings"] = dict(old["settings"], loo_floor=0.1)
    state["_extra_state"] = old
    with pytest.raises(ValueError, match="ordinary residuals"):
        model.load_state_dict(state)


def test_huber_units_and_constant_labels():
    for target in ("numeric", "nominal"):
        e = episode("H", target=target, context=24, queries=4)
        if target == "numeric":
            e = replace(e, labels=(e.labels * 256).round() / 256, truth=(e.truth * 256).round() / 256)
        m = AuxiliaryV116(Settings(rounds=1)).eval()
        with torch.no_grad():
            p = m(e.table, *e.arguments())
            if target == "numeric":
                e2 = replace(e, labels=4 * e.labels + 2**30, truth=4 * e.truth + 2**30)
                p2 = m(e2.table, *e2.arguments())
                torch.testing.assert_close(p.loss(e.truth), p2.loss(e2.truth), rtol=1e-4, atol=1e-5)
                const = replace(e, labels=torch.full_like(e.labels, 7.0))
                pc = m(e.table, *const.arguments())
                assert (pc.mean == 7).all()
                torch.testing.assert_close(pc.loss(torch.full_like(e.truth, 17.0)), torch.tensor(37.5))
            else:
                assert torch.isfinite(p.loss(e.truth))


def test_local_gradients_against_direct_normal_equations():
    design = torch.nn.functional.pad(torch.randn(13, 3), (1, 0), value=1.0).requires_grad_()
    residuals = torch.randn(13, 4, requires_grad=True)
    weight = torch.rand(7, 13, requires_grad=True)
    query = torch.nn.functional.pad(torch.randn(7, 3), (1, 0), value=1.0).requires_grad_()
    sink_weight = torch.rand(7, requires_grad=True) * 8.0
    args = (design, residuals, weight, query, sink_weight)
    outer, cross = pack_rows(design, residuals)
    y, _ = solve_packed(weight, outer, cross, query, 0.1, 0.3, sink_weight=sink_weight)
    objective = torch.randn_like(y)
    grads = torch.autograd.grad((objective * y).sum(), args)
    d, r, w, q, sw = [a.detach().double().requires_grad_() for a in args]
    base_diag = d.new_tensor([0.1, 0.3, 0.3, 0.3])
    slow = torch.stack(
        [
            qi @ torch.linalg.solve(d.T @ (wi[:, None] * d) + torch.diag(base_diag + si), d.T @ (wi[:, None] * r))
            for qi, wi, si in zip(q, w, sw)
        ]
    )
    oracle = torch.autograd.grad((slow * objective.double()).sum(), (d, r, w, q, sw))
    for actual, expected in zip(grads, oracle):
        torch.testing.assert_close(actual.double(), expected, rtol=3e-5, atol=1e-5)


def test_anonymous_columns_fit_cap_and_same_source():
    from . import Column

    e = episode("O", context=28, queries=6, seed=119)
    m = AuxiliaryV116(
        Settings(rounds=1, rank=4, ridge_max_fit_rows=16, attention_metric="rms_mean_dot")
    ).eval()
    t = replace(e.table, columns=(Column(),) * 4)
    perm = torch.randperm(28)
    cols = torch.tensor([2, 0, 3, 1])
    q = torch.arange(28, 34)
    order = torch.cat((perm, q))
    for ids in (t.source_rows, None):
        t0 = replace(t, source_rows=ids)
        permuted = replace(
            t0,
            values=t.values[order][:, cols],
            observed=t.observed[order][:, cols],
            source_rows=None if ids is None else ids[order],
        )
        with torch.no_grad():
            p = m(t0, *e.arguments())
            other = m(permuted, e.labels[perm], None, e.target)
        torch.testing.assert_close(p.output, other.output, rtol=0, atol=0)
        assert torch.equal(p.law.reference_indices, perm[other.law.reference_indices])
    ctx = e.context()
    group_ids = ctx.source_rows // 3
    cache = m.fit(replace(ctx, source_rows=group_ids), *e.arguments())
    own = cache.law.reference_source_rows[0:1]
    pred = m.predict(cache, ctx.values[0:1], ctx.observed[0:1], source_rows=own)
    eligible = own[:, None] != cache.law.reference_source_rows
    assert not pred.weights[~eligible].any() and pred.weights[eligible].sum() > 0


def test_truncated_slope_counterexample():
    # Group A/B have opposite slopes only on the second, lower-variance axis.
    group = torch.tensor([[-10.0, -1.0], [-10.0, 1.0], [10.0, -1.0], [10.0, 1.0]])
    x = torch.cat((group, group))
    y = torch.cat((group[:, 1], -group[:, 1]))[:, None]
    q = torch.tensor([[0.0, 2.0]])
    weights = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    outputs = []
    for rank in (1, 2):
        cfg = Settings(rank=rank)
        cache = fit_local(x, y, x, y, cfg)
        outputs.append(local_readout(cache, q, weights, 0.01, 0.03)[1].item())
    assert abs(outputs[0]) < 1e-6 and outputs[1] > 1.9
    print("truncation low-variance slope rank 1/2", outputs)


def test_fit_and_reference_source_boundary():
    e = episode("S", context=24, refs=6, queries=2)
    ids = e.table.source_rows.clone()
    ids[e.table.fit_rows] = ids[0]
    with pytest.raises(ValueError, match="share a source"):
        AuxiliaryV116(Settings(rounds=1))(replace(e.table, source_rows=ids), *e.arguments())


def test_principal_subspace_staircase_singular_values_grad_finite():
    # Three closely spaced singular values: [1.0 + 1.5*tol, 1.0 + 0.8*tol, 1.0] where single-pass
    # border shrinkage would land on a <tol gap and blow up 1/gaps in backward.
    tol = 16 * torch.finfo(torch.float32).eps * 1.0
    s = torch.tensor([1.0 + 1.5 * tol, 1.0 + 0.8 * tol, 1.0], dtype=torch.float32)
    x = torch.cat((torch.diag(s), -torch.diag(s)), dim=0).requires_grad_()
    proj = whitening_projection(x, 2, 0.1)
    assert not proj.any()
    (grad,) = torch.autograd.grad(proj.sum(), x)
    assert grad.isfinite().all()


def test_high_dim_small_n_prior_dim_scale_preserves_local_signal():
    # On n=48, d=512 opposite-slope stitched data, fixed ridge=0.01 interpolates Fit (h~0.999)
    # and kills local residuals; default prior_dim_scale=1.0 keeps leverage ~0.5 and preserves sign.
    n, d = 48, 512
    g = torch.cat((torch.zeros(24, dtype=torch.long), torch.ones(24, dtype=torch.long)))
    x = torch.randn(n, d) * 0.25
    x[:, 0] = torch.randn(n)
    y = torch.where(g == 0, 2.0 * x[:, 0], -2.0 * x[:, 0])[:, None]
    q = torch.randn(2, d) * 0.25
    q[:, 0] = 2.0
    w = torch.zeros(2, n)
    w[0, :24] = 16.0 / 24.0
    w[1, 24:] = 16.0 / 24.0
    cfg_fixed = Settings(rank=32, prior_dim_scale=0.0)
    cache_fixed = fit_local(x, y, None, None, cfg_fixed)
    mean_h_fixed = (1 / n + cache_fixed.prior.leverage(x)).mean().item()
    base_fixed, out_fixed, _ = local_readout(
        cache_fixed, q, w, cfg_fixed.intercept_penalty, cfg_fixed.slope_penalty
    )
    cfg_scaled = Settings(rank=32, prior_dim_scale=1.0)
    cache = fit_local(x, y, None, None, cfg_scaled)
    mean_h = (1 / n + cache.prior.leverage(x)).mean().item()
    _, out, _ = local_readout(cache, q, w, cfg_scaled.intercept_penalty, cfg_scaled.slope_penalty)
    assert mean_h_fixed > 0.99 and (out_fixed - base_fixed).abs().max() < 0.02
    assert mean_h < 0.6
    assert out[0, 0] > 1.0 and out[1, 0] < 0.0 and (out[0, 0] - out[1, 0]) > 1.0


def test_principal_subspace_near_tie_grad_bounded():
    # Singular values just above the merge tolerance should not trigger a 1/gap explosion.
    u, _ = torch.linalg.qr(torch.randn(20, 6))
    v, _ = torch.linalg.qr(torch.randn(8, 6))
    s = torch.tensor([5.0, 3.0, 2.0, 1.00002, 1.00000, 0.2])
    z = ((u * s) @ v.T).requires_grad_()
    proj = whitening_projection(z, 4, 0.01)
    sym = torch.randn(8, 8)
    sym = sym + sym.T
    (grad,) = torch.autograd.grad(((proj @ proj.T) * sym).sum(), z)
    assert grad.isfinite().all() and grad.norm().item() < 500.0


def test_sink_prior_retreats_on_homogeneous_panel():
    e = episode("H", context=48, queries=12, seed=116)
    base_model = AuxiliaryV116().eval()
    sat_model = AuxiliaryV116().eval()
    sat_model.load_state_dict(base_model.state_dict())
    with torch.no_grad():
        sat_model.sink_bias_raw.fill_(100.0)
        p0 = base_model(e.table, *e.arguments())
        ps = sat_model(e.table, *e.arguments())
    ratio = (ps.output - ps.base).norm().item() / (p0.output - p0.base).norm().item()
    assert ps.sink_mass.mean().item() > 0.90 and ratio < 0.20


def test_classification_logits_no_orthogonal_cancellation():
    from .model import Law
    from .solver import LocalCache

    m = AuxiliaryV116(Settings(rounds=1)).eval()
    bank = torch.zeros(5, 128)
    bank[:, 0:4] = 1.0
    simp = torch.randn(5, 112)
    simp = simp - simp.mean(0)
    simp = 2.0 * simp / simp.norm(dim=-1, keepdim=True)
    bank[:, 16:] = simp
    h = torch.zeros(3, 128)
    h[:, 4:8] = 5000.0
    h[:, 16:] = 0.3 * simp[:3]
    # Drive AuxiliaryV116._readout directly with zero real-neighbor mass so output == base == h.
    dummy_phi = torch.zeros(3, 512)
    dummy_units = torch.zeros(3, 512)

    class _ConstPrior:
        def __call__(self, _):
            return h

        def normalize(self, x):
            return x

    proj = torch.zeros(512, 1)
    ref_design = torch.ones(2, 2)
    outer, cross = pack_rows(ref_design, torch.zeros(2, 128))
    law = Law(
        LocalCache(_ConstPrior(), proj, ref_design, torch.zeros(2, 128), outer, cross),
        torch.zeros(2, 512),
        None,
        bank,
        None,
        None,
        torch.arange(2),
    )
    with torch.no_grad():
        pred = m._readout(law, dummy_phi, dummy_units, eligible=torch.zeros(3, 2, dtype=torch.bool))
    expected = (2 * h.double() @ bank.double().T - bank.double().square().sum(-1)) / m.settings.temperature
    torch.testing.assert_close(pred.probabilities, expected.softmax(-1).float(), atol=1e-6, rtol=1e-5)


def test_unmarked_sink_prior_checkpoint_rejected():
    model = AuxiliaryV116(Settings(rounds=1))
    state = model.state_dict()
    old = dict(state["_extra_state"])
    old.pop("sink_prior")
    state["_extra_state"] = old
    with pytest.raises(ValueError, match="matching V11.6"):
        model.load_state_dict(state)
