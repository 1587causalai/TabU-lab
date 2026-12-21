"""Small observable-group Stage 0 fixtures; group metadata is kept outside Features."""

from dataclasses import dataclass, replace

import torch
from . import Column, Features


@dataclass(frozen=True)
class Episode:
    table: Features
    labels: torch.Tensor
    truth: torch.Tensor
    target: Column
    group: torch.Tensor | None

    def arguments(self):
        n = self.table.fit_rows
        return self.labels[:n], self.labels[n:] if self.table.reference_rows else None, self.target

    def context(self):
        t, c = self.table, self.table.context_rows
        return replace(
            t,
            values=t.values[:c],
            observed=t.observed[:c],
            source_rows=t.source_rows[:c],
            allow_empty_query=True,
        )


def episode(
    panel="S", target="numeric", seed=116, context=48, queries=19, groups=2, refs=0, extreme=False
):
    if (
        panel not in ("H", "O", "S", "Z")
        or target not in ("numeric", "nominal", "ordinal")
        or context - refs < 2
        or refs < 0
        or queries < 1
        or groups not in (2, 3, 4)
    ):
        raise ValueError("invalid controlled episode")
    rng = torch.Generator().manual_seed(seed)
    count = context + queries

    def normal(*shape):
        return torch.randn(shape, generator=rng, dtype=torch.float64)

    cov = normal(count, 2)
    group = None
    if panel == "Z":
        latent = normal(count, 2)
        proxies = latent.tanh() + 0.15 * normal(count, 2)
        y = latent[:, 0] + (1 + latent[:, 1]) * cov[:, 0] + latent[:, 0].tanh() * cov[:, 1]
    else:
        # Balance the support on these precision probes; training-prior mixture is a separate stage.
        group = torch.cat(
            [torch.arange(n)[torch.randperm(n, generator=rng)] % groups for n in (context, queries)]
        )
        level = (2 * group.double() / (groups - 1) - 1) if panel != "H" else torch.zeros(count)
        proxies = normal(count, 2) * 0.25 + torch.stack((level, -level), dim=1)
        if panel == "H":
            group = None
        slope = 2 * level if panel == "S" else 1.0
        y = cov[:, 0] * slope + 0.4 * cov[:, 1] + (2 * level if panel == "O" else 0.0)
    y = y + 0.05 * normal(count)
    if extreme:
        cov[context, 0] = cov[:context, 0].mean() + 5000 * cov[:context, 0].std(correction=0)
        y[context] = y[:context].mean() + 5000 * y[:context].std(correction=0)
    x = torch.cat((cov, proxies), dim=1)
    columns = tuple(Column(nominal_rank_key=f"x{j}") for j in range(x.shape[1]))
    table = Features(
        x,
        torch.ones_like(x, dtype=torch.bool),
        columns,
        context - refs,
        refs,
        source_rows=torch.arange(count),
    )
    column = Column()
    if target != "numeric":
        cuts = torch.quantile(y[:context], y.new_tensor([1 / 3, 2 / 3]))
        y = torch.bucketize(y, cuts)
        column = Column(target, (0, 1, 2))
    return Episode(table, y[:context], y[context:], column, group)
