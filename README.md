# TabU-lab

At WeHub Research, we are training TabU from scratch to see how far a tabular
foundation model can go on a bounded compute budget. We study how it combines
what is known about one individual with patterns learned from other rows, and
how those representations support prediction and causal reasoning.

[Documentation](docs/README.md) ·
[Repository layout](docs/architecture/README.md) ·
[Research questions](docs/research-questions/README.md) ·
[Research website](https://research.wehub.us/tabu-lab/) ·
[中文](https://research.wehub.us/tabu-lab/zh/)

## What exists today

- **TabU V11 base 909 pure-inference runtime.** The frozen 4.62M-parameter joint
  classification and 128-quantile regression predictor (`tabu-lab v11-predict`)
  runs deterministic CPU FP32 inference on Support/Query CSV tables with
  SHA-256 bundle verification and inductive Query isolation.
  [V11 inference guide](docs/tutorials/v11-offline-inference.md) ·
  [Synthetic CSV fixtures](examples/v11-inference/)
- **Presence-decoupled operator primitives.** `tabu_lab.primitives` includes
  `OAttention`, `OMAB`, presence-preserving `ONorm`, and $O(N)$ zero-element
  `OLinearAttention` with pure-additive zero-leakage K-fold OOF readout.
  [Operator implementation](src/tabu_lab/primitives/olinear_attention.py)
- **Unified numeric predictive gains.** `tabu_lab.evaluation.predictive_gains`
  and `tabu-lab evaluate numeric` compute support-median floored-MAD `R²`,
  `S_log`, and optional `S_asinh` with explicit degenerate-target status codes.
  [Numeric metrics guide](docs/tutorials/numeric-predictive-metrics.md)
- **Earlier completion & restoration baselines.** V8.2 masked-cell completion,
  V7 table restoration, and the V10.4 `Kumo Small + CellRidge-1024` checkpoint
  remain available for historical comparison.
  [V8 implementation](src/tabu_lab/models/completion_v8/README.md) ·
  [Version and evidence index](docs/design/README.md#published-research) ·
  [V10.4 weights](https://github.com/1587causalai/kumo-small-cellridge-1024/releases/tag/v1.0)

## Quick start

With Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/1587causalai/TabU-lab.git
cd TabU-lab
uv sync --extra dev
uv run tabu-lab v11-predict --help
uv run tabu-lab evaluate numeric --help
uv run python examples/completion_v8_smoke.py
```

When an immutable `TabU V11 base 909` weight bundle (`manifest.json` +
`model.safetensors`, SHA-256
`bc0be398d70d8d017152a28b3c43d3da77b6a6a0151b9c77bdda3c4542b32ef7`) is downloaded
locally to `<bundle-dir>`, run offline CSV prediction directly:

```bash
uv run tabu-lab v11-predict \
  --bundle <bundle-dir> \
  --support examples/v11-inference/binary.csv \
  --query examples/v11-inference/query.csv \
  --target target --task classification \
  --output outputs/binary_predictions.csv
```

For a smaller checkout, see [lightweight checkout](docs/architecture/README.md#lightweight-checkout).

## Participate

Maintained by Heyang Gong and WeHub Research. Repository source code is licensed
under [Apache-2.0](LICENSE); see [NOTICE](NOTICE) for attribution and the
tripartite boundary between source code, pretrained model weights, and external
datasets.
[Issues](https://github.com/1587causalai/TabU-lab/issues) ·
[Research and support brief](docs/research-support.md)
