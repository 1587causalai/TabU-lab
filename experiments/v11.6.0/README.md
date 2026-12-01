# TabU V11.6.0

This source snapshot preserves the V11.6 Algorithm A research prototype
associated with the s80 milestone. It is a historical experiment with a
standalone runner for CPU verification.

Algorithm A fits a shared ridge readout on labeled support rows, then uses
similar reference rows to estimate a local ridge correction from their
residuals. The attention allocation reserves mass for a null option, which
shrinks the local correction toward the shared fit when reference support is
weak. Classification outputs logits over the support label domain. Regression
outputs a point prediction in the original target units.

## Reproduce the CPU checks

From the repository root, use Python 3.12 and uv:

```sh
cd experiments/v11.6.0
uv venv --python 3.12
uv pip install --torch-backend cpu -r requirements.txt
.venv/bin/python -m pytest -q preparations/tabu_v116/test_stage0.py test_smoke.py
```

The mechanism suite checks ridge solutions against independent calculations,
reference visibility, row and column permutations, gradient finiteness, and
the null correction. The smoke tests generate their input tables in memory
and compare a four-table mixed batch against serial execution, with and
without activation recomputation. The state reload test uses weights
initialized locally by the test.

## Scope of the evidence

The independent s80 acceptance found early improvements over s40 on small
classification and regression panels. On a separate matched real-table
comparison, s80 remained behind the full Kumo baseline. The public CPU checks
reproduce model mechanics and execution on generated tables.

The snapshot uses the first-party V11.5 components required by V11.6. It omits
the legacy codebook modes that load separate weights and the unused fused
Triton path. PyTorch and NumPy are installed as dependencies, and pytest runs
the tests. The source in this directory is covered by the repository's
[Apache-2.0 license](../../LICENSE).
