"""Deterministic Context reduction order for small, ill-conditioned FP32 PCA problems."""

from collections import Counter
from dataclasses import replace
from hashlib import blake2b

import numpy as np
import torch

from preparations.tabu_v115.encoding import check_values


def canonical_layout(table, y_fit, y_reference):
    """Only Context determines the ordering. Preserve the S/R split and all Query positions."""
    n, c = table.fit_rows, table.context_rows
    check_values(y_fit)
    if y_fit.shape != (n,) or (y_reference is None) != (n == c):
        raise ValueError("expected matching Fit and Reference labels")
    if y_reference is not None:
        check_values(y_reference)
        if y_reference.shape != (c - n,) or y_reference.dtype != y_fit.dtype:
            raise ValueError("Reference label shape or dtype differs from Fit")

    def numpy_values(tensor):
        values = tensor.detach()
        return (values.float() if values.dtype == torch.bfloat16 else values).numpy()

    ctx = numpy_values(table.values[:c])
    seen = table.observed[:c].numpy()
    ids = None if table.source_rows is None else table.source_rows[:c].numpy()
    if ids is not None and n < c and np.intersect1d(ids[:n], ids[n:]).size:
        raise ValueError("independent Reference and Fit share a source row; use disjoint source rows")
    # Declared keys take precedence. Anonymous same-schema columns use their observed Context
    # multiset as a stable tie-breaker. With row IDs, align missingness and values by source too.
    schema = [
        (
            col.kind,
            col.nominal_rank_key is not None,
            col.nominal_rank_key or "",
            col.domain is not None,
            tuple(col.domain or ()),
        )
        for col in table.columns
    ]
    counts = Counter(schema)

    def column_key(j):
        if counts[schema[j]] == 1:
            return schema[j], b""
        h = blake2b(digest_size=16)
        for lo, hi in ((0, n), (n, c)):
            mask, values = seen[lo:hi, j], ctx[lo:hi, j]
            h.update(np.asarray([mask.sum()], dtype=np.int64).tobytes())
            if ids is None:
                h.update(np.sort(values[mask]).tobytes())
            else:
                order = np.lexsort((np.where(mask, values, 0), mask, ids[lo:hi]))
                h.update(mask[order].tobytes())
                h.update(values[order][mask[order]].tobytes())
        return schema[j], h.digest()

    columns = tuple(sorted(range(len(schema)), key=column_key))

    def sort_rows(lo, hi, labels):
        if lo == hi:
            return torch.empty(0, dtype=torch.long)
        if ids is not None and len(np.unique(ids[lo:hi])) == hi - lo:
            return torch.from_numpy(np.argsort(ids[lo:hi], kind="stable")) + lo
        keys = [numpy_values(labels)]
        for j in columns:
            mask = seen[lo:hi, j]
            keys.extend((np.where(mask, ctx[lo:hi, j], 0), mask))
        if ids is not None:
            keys.append(ids[lo:hi])
        return torch.from_numpy(np.lexsort(tuple(keys))) + lo

    s = sort_rows(0, n, y_fit)
    r = sort_rows(n, c, y_reference)
    ordered = torch.cat((s, r, torch.arange(c, len(table.values))))
    arranged = replace(
        table,
        values=table.values[ordered][:, columns],
        observed=table.observed[ordered][:, columns],
        columns=tuple(table.columns[i] for i in columns),
        source_rows=None if ids is None else table.source_rows[ordered],
    )
    return arranged, y_fit[s], None if y_reference is None else y_reference[r - n], ordered[:c], columns
