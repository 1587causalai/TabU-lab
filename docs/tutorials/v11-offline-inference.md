# TabU V11 base 909 Offline CPU Inference (`tabu-lab v11-predict`)

`tabu_lab.models.v11_inference` provides the pure-PyTorch CPU FP32 inference
runtime for the frozen **TabU V11 base 909** checkpoint (6 alternating
row/column rounds, 24 `OTransformer` blocks, `4×128` Unit carrier, gain-free
classification Q/K RMSNorm, in-forward augmented-QR ridge readout, and
128-quantile original-unit regression readout; 4,618,880 parameters).

## 1. Weight Bundle Contract (External Immutable Release)

Following the repository's tripartite boundary ([`NOTICE`](../../NOTICE)), the
18.90 MB pure-inference tensor archive is distributed via GitHub Releases rather
than stored in the Git source tree:

```bash
curl -fL -O https://github.com/1587causalai/TabU-lab/releases/download/v0.2.0/tabu-v11-base-909-cpu-inference-v1.tar.gz
tar -xzf tabu-v11-base-909-cpu-inference-v1.tar.gz
```

The extracted `v11-base-909-inference/` directory contains:

- `manifest.json` — format `"TabU V11 base 909 CPU inference v1"`, binding
  parent checkpoint SHA-256
  `4c2205f695070dc94f5dfdb84e13bab1e12ca1ea5dfd78828cf8b9603d245d95` and
  training source revision `52465e8de4d378310dc9701074ce9a9b628a5031`.
- `model.safetensors` — `18,902,632` bytes, 64-hex SHA-256
  `bc0be398d70d8d017152a28b3c43d3da77b6a6a0151b9c77bdda3c4542b32ef7`.

Before loading any tensor, `tabu-lab v11-predict` verifies the exact byte size,
64-hex SHA-256 digest, FP32 tensor key set, and model layout signature.

## 2. Running Binary, Multiclass, and Regression Predictions

Synthetic smoke-test CSV tables are included under
[`examples/v11-inference/`](../../examples/v11-inference/):

```bash
mkdir -p outputs

tabu-lab v11-predict \
  --bundle v11-base-909-inference \
  --support examples/v11-inference/binary.csv \
  --query examples/v11-inference/query.csv \
  --target target --task classification \
  --output outputs/binary.csv

tabu-lab v11-predict \
  --bundle v11-base-909-inference \
  --support examples/v11-inference/multiclass.csv \
  --query examples/v11-inference/query.csv \
  --target target --task classification \
  --output outputs/multiclass.csv

tabu-lab v11-predict \
  --bundle v11-base-909-inference \
  --support examples/v11-inference/regression.csv \
  --query examples/v11-inference/query.csv \
  --target target --task regression \
  --output outputs/regression.csv
```

Each command prints a JSON receipt to `stdout` recording `checkpoint_sha256`,
`support_sha256`, `query_sha256`, `fit_rows`, `reference_rows`, `query_rows`,
`output_dtype`, and elapsed `seconds`.

## 3. Input / Output CSV Safety Contracts

- **Support vs. Query columns**: `--support` must contain `--target` plus at
  least one feature column and at least two non-missing labeled rows. `--query`
  must contain the exact same feature columns (column order may differ) and
  **must not** contain the target column (preventing accidental label leakage).
- **Missing values & unseen categories**: Empty strings `""` denote missing
  cells. Column types (numeric vs. nominal) and category vocabularies are
  inferred strictly from the fitted Support slice; unseen categories in Query
  route cleanly through the missing-value presence mask.
- **Inductive Query isolation**: Each Query row reads only the Support context;
  reordering Query rows or changing Query batch size preserves per-row
  predictions.
- **Exclusive output**: `--output` refuses to overwrite an existing file or
  symlink.
