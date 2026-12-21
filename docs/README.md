# TabU-lab documentation

## Start here

- [Project overview and quick start](../README.md) introduces the research and
  the runnable code on `main`.
- [TabU V11 base 909 offline inference](tutorials/v11-offline-inference.md)
  documents the `tabu-lab v11-predict` CLI, CSV safety contracts, and SHA-256
  weight bundle verification.
- [Numeric predictive metrics](tutorials/numeric-predictive-metrics.md) covers
  support-median floored-MAD `R²`, `S_log`, `S_asinh`, and `tabu-lab evaluate numeric`.
- [Research questions](research-questions/README.md) records what each study
  has answered and what remains open.
  [V11 research progress](../README.md#v11-research-roadmap)
- [Version and design index](design/README.md) maps each model family to its
  implementation, design, or dated evidence. [Research reports](reports/README.md)
  collects the published results and historical records.

## Follow an implementation or evaluation

- [Repository layout](architecture/README.md) shows where the package, contracts,
  experiments, and generated files live and how to skip the large V6 object archive.
- [Presence-decoupled linear attention (`OLinearAttention` & `ONorm`)](../src/tabu_lab/primitives/olinear_attention.py)
  provides zero-element $O(N)$ linear attention with pure-additive K-fold OOF readout.
- [V8 masked-cell completion](../src/tabu_lab/models/completion_v8/README.md) and
  [V7 and V7.3 restoration](tutorials/v7-restoration-modes.md) cover earlier
  masking modes and supervised settings.
  [Earlier implementations](design/README.md#implementations-and-archives)
  includes the original restoration reference, TAR, and compatibility runtimes.
- [Full-context query-family evaluation](architecture/real-evaluation-default-protocol.md)
  defines its split, support, and metrics. [Tabular model and benchmark references](references/tabular-foundation-models/README.md)
  links the external protocols and model releases used in comparisons.
- [Program manifests](architecture/evolvable-pretraining-programs.md),
  [the data boundary](architecture/compiler-data-boundary.md), and [evidence semantics](architecture/evidence-core.md)
  explain how to identify a run and interpret its receipts.

For collaboration and resourcing, see the [research and support brief](research-support.md).
