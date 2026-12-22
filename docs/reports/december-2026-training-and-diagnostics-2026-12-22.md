# December 2026 Training & Diagnostic Results Summary (Through 2026-12-22)

> **Scope & Evidence Boundary (`Privacy-L0`)**: This report consolidates
> verified local training and diagnostic findings completed between
> **2026-12-11 and 2026-12-22** from archived TabU experiment receipts.
> `Dev48`, `Blind20`, and `Blind30-v2` are **repeatedly inspected local
> diagnostic panels**, not official TabArena leaderboard rankings. Raw
> checkpoints, training logs, and private host details remain in internal
> archival storage; only aggregate metrics, protocol conditions, explicit
> boundaries, and source-receipt SHA-256 digests are published here.
>
> **Companion artifacts**:
> [Structured JSON summary (`december-2026-results.json`)](december-2026-results.json) ·
> [December 11–16 bilingual journal data (`december-2026.json`)](../../site/public/december-2026.json) ·
> [Bilingual research journal (`site/public/blog/`)](../../site/public/blog/index.html)

---

## 1. Training Scale, Joint Budgets & Feature Encoding (2026-12-11 – 2026-12-16)

Detailed bilingual essays and interactive figures for this phase are archived in
[`site/journal/notes.py`](../../site/journal/notes.py) and
[`site/public/december-2026.json`](../../site/public/december-2026.json):

### 1.1 Scaling From 4,096 to 16,384 Steps (32 Synthetic Tables / Step)

All three from-scratch runs progressed from `131,072` tables (`step 4,096`) to
`524,288` tables (`step 16,384`). Mean regression $R^2$ across the five measured
checkpoints (`4096 → 6144 → 8192 → 12288 → 16384`):

| Model (From-Scratch Run) | Params | `Dev48` (12 reg) | `Blind20` (8 reg) | `Blind30-v2` (11 reg) |
|---|---:|---|---|---|
| **TabSil FULL** | ~221.55M | `0.7110 → 0.7232` (`+0.0006` last 4k) | `0.7647 → 0.7848` (`+0.0064` last 4k) | `0.7480 → 0.7692` (`+0.0071` last 4k) |
| **Kumo Small** | ~28.47M | `0.7096 → 0.7200` | `0.7510 → 0.7811` (`-0.0019` last 4k) | `0.7159 → 0.7568` |
| **Lattice FULL** | ~38.34M | `0.7022 → 0.7074` | `0.7611 → 0.7798` (`-0.0010` last 4k) | `0.7292 → 0.7575` |

- **Takeaway**: `Dev48` alone can look plateaued (`+0.0006` in the last 4,096
  steps for TabSil FULL) while `Blind30-v2` (`+0.0071`) and `Blind20`
  (`+0.0064`) still move. Because parameter counts, optimizers, and synthetic
  generators differ across families, equal table counts do not imply equal
  wall-clock cost.

### 1.2 Joint Task Budget & Depth Parameter Sharing (`step 4,096`)

- **Joint vs. regression-only (`TabSil FULL`)**: Alternating classification and
  regression (`65,536` tables each) reached `Dev48` binary AUC `0.8016` and
  `Blind20` binary AUC `0.9054`, while mean regression $R^2$ dropped below the
  `131,072`-table regression-only run (`Dev48 0.7055`, `Blind20 0.7493`,
  `Blind30-v2 0.7388`). Isolating task interference from halved regression
  exposure requires a `65,536`-table regression-only control.
- **Depth weight reuse (`Tab-Loop 4×3` vs. unshared `TabICLv2`)**: With ~60%
  fewer parameters (`11.40M` vs. `28.54M`) at `4,096` steps, `Tab-Loop 4×3`
  outscored unshared `TabICLv2` on regression across all three panels (`Dev48`
  `0.6955` vs `0.6917`; `Blind20` `0.7555` vs `0.7253`; `Blind30-v2` `0.7139` vs
  `0.6957`), while binary AUC was mixed (`Dev48` `0.7915` vs `0.8018`;
  `Blind20` `0.9073` vs `0.9031`).

### 1.3 Categorical Column Mask Audit (`Lattice FULL 12,288`)

- Turning off an unmatched evaluation-time categorical column mask (which had
  been omitted during training) left numerical-only tables bitwise unchanged
  (`max_change = 0.0`) while shifting individual categorical tables sharply in
  opposite directions (`diamonds +0.0344`, `black_friday +0.0438`,
  `ames_housing -0.0841`) — a reversal largely concealed by the `Blind30-v2`
  panel mean (`0.7588 → 0.7580`). All subsequent controlled runs enforce strict
  train/eval `cat_mask` parity.

### 1.4 Unit-Specific Baseline Centering & Offset Grids (`V15a s128`)

- On 32 noise-free synthetic intercept-only cases, subtracting each unit's
  baseline reduced false slope heterogeneity alarms from `20/32 → 5/32` (batch
  1) and `19/32 → 4/32` (replication seed), while preserving `32/32` ordering
  and swap direction on opposite-slope cases. However, amplitude recovery
  remained attenuated (`0.954` vs true mean gap `2.398`) and the replication
  did not clear the zero-regression amplitude gate.
- Short-step (`1/32` step size) re-analysis of saved predictions showed `1/16`
  false positives when two units shared matching condition grids versus `13/16`
  false positives (`11/16` sign flips) when condition grids were offset.

---

## 2. Controlled `Prior 4-Arm` Seed-1 Adjudication (2026-12-20)

Directly testing the synthetic-prior hypothesis under a locked architecture
(`Lattice 38.34M`, matched train/eval `cat_mask`, `padded_cols_fed=0`,
`seed=20261213`, effective batch size `32` tables/step). All four arms were
evaluated under strict `1×` IEEE CPU FP32 (`Support <= 512`) across the final
three checkpoints (`s3072`, `s3584`, `s4096`; `12/12` weights SHA-256 verified).

Mean $R^2$ across the final 3 checkpoints (`Δ` relative to control `C0`):

| Arm | `Dev48` | `Blind20` | `Blind30-v2` | `small20_s64` | `extrap20` | `protein` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **`C0`** (`c0_graph_cat`, control) | `0.6995` | `0.7630` | `0.7285` | `0.5411` | `-0.8374` | `0.3561` | Reference control |
| **`P1`** (`p1_graph_fixed`) | `0.6987` (`-0.0008`) | `0.7543` (`-0.0087`) | `0.7213` (`-0.0072`) | `0.5522` (`+0.0111`) | `-0.6709` (`+0.1665`) | `0.3316` (`-0.0245`) | Mixed; below `C0` on main panels |
| **`P2`** (`p2_kumo`) | **`0.7046`** (`+0.0051`) | **`0.7640`** (`+0.0010`) | **`0.7457`** (`+0.0172`) | `0.5508` (`+0.0098`) | **`-0.5681`** (`+0.2692`) | `0.3424` (`-0.0137`) | **Only winning arm** (`17/23` unique tables; clears `G2/G3/G4`) |
| **`P3`** (`p3_tabu_sota`) | `0.6960` (`-0.0035`) | `0.7425` (`-0.0205`) | `0.7202` (`-0.0084`) | `0.5253` (`-0.0158`) | `-0.9932` (`-0.1558`) | `0.3152` (`-0.0409`) | **Falsified / last place** (`kin8nm -0.0785`; `ames_housing +0.0258`) |

- **Preregistered Hard Stop Triggered**: None of the three treatment arms
  cleared `G1` (`protein >= C0 + 0.020` and `Dev48 >= C0 + 0.008`), so
  additional GPU spend on this 4-arm recipe was halted as preregistered.
- **Explicit Boundaries**: Single seed (`20261213`); `C0/P3` trained on NVIDIA
  L4 (`torch 2.14.1+cu130`, `P3 micro_batch=4`) while `P1/P2` trained on NVIDIA
  GB10 (`torch 2.12.0.dev20260322+cu130`, `micro_batch=2`), all matched at
  effective batch size `32`.
- **Archived receipt SHA-256**:
  `ac8536d7fa9a402ac02d40f5a7372644533a6f3f7b5958a7585f378ac1fe0c23`.

---

## 3. `V23` 6-Arm Representation Dissection & Plateau Diagnostics (2026-12-20 & 2026-12-22)

### 3.1 Separating Raw-Feature Starting Point From Learned Neural Gain (`2026-12-20`)

Evaluated frozen `V23` under strict `1×` CPU FP32 (`Support <= 512`, identical
splits across 68 repeatedly inspected diagnostic tables):

- **Raw-X baseline alone**: Using raw features alone already reaches `Dev48`
  regression $R^2 = 0.7005$ and `Blind20` regression $R^2 = 0.7286$, explaining
  why `V23`'s step-0 score starts so high (`0.6933` / `0.7218`).
- **Neural path without Raw-X**: Removing Raw-X, trained `s384` (EMA) beats
  reconstructed `s0` by **`+0.04866`** mean $R^2$ across the 20 regression
  tables (`16/20` improved).
- **Full readout vs. scalar transplant**: Inside the complete system, net gain
  shrinks to **`+0.00955`**, while transplanting only the 48 scalar parameters
  changes mean $R^2$ by **`-0.00022`**.
- **Boundaries**: Reconstructed `s0` differs in parameter fingerprint from the
  original historical `s0`, and `s384` uses EMA weights. This proves the trained
  neural path carries measurable signal, without claiming pure representation
  attribution, learned individual slopes, or external benchmark generalization.
- **Archived receipt SHA-256s**:
  `3437acfc373485933b1f1e023233f76875ea437eda69fbe2be730541dcfee086` (verdict),
  `7fb7044073e5d1e383224d5292e337520df0d9683a641459ad0d16858521794c` (receipt),
  `5c1791c40df4655b3d0991aa7824b3d25575dbd06f6dd4fd5ab9ab9d4669e477` (per-table CSV).

### 3.2 Plateau Branch Analysis & Residual Chaining Check (`2026-12-22`)

Strict CPU FP32 (`4 threads`, `1×`, `Support <= 512`) comparison of frozen
historical `s128` vs `s384` EMA checkpoints:

| Diagnostic Panel | Standalone Raw-X | Neural Distance Branch (`s128 → s384`) | Full `V23` (`s128 → s384`) |
|---|---:|---:|---:|
| `Dev48` (12 reg) | `0.70047` | `0.69095 → 0.69193` (`+0.00098`) | `0.70200 → 0.69968` (`-0.00232`) |
| `Blind20` (8 reg) | `0.72858` | `0.69085 → 0.70987` (`+0.01901`) | `0.73309 → 0.73621` (`+0.00312`) |

- **Branch asymmetry**: On `Blind20`, the neural distance branch gain
  (`+0.01901`) remains positive under leave-one-table-out deletion, whereas the
  full model's `+0.00312` flips sign when dropping a single table. Meanwhile,
  tables where the full model selects Raw-X distance rose from `17/20` to
  `19/20` (still able to use learned local bases rather than pure Raw-X).
- **4-fold OOF residual chaining check**: Fitting a neural residual model on
  4-fold OOF Support residuals from Raw-X moved `Blind20` late-stage delta from
  `+0.00482` (seed 1) to `-0.00030` (seed 2), and was negative on both seeds
  when excluding `pumadyn32nh`. Simple residual chaining is not a plateau fix.
- **In-flight continuation (not yet scored)**: A controlled continuation
  branching from `s416` (`new-table` vs `32-batch replay`, target `s768`) has
  started training and will only be reported once paired checkpoints complete.

---

## 4. Three-Axis Synthetic Mechanism Diagnostics (2026-12-21)

Evaluated 15 models and controls on three controlled synthetic mechanism axes
(strict `1×` CPU FP32, Support-only preprocessing; zero overlap with `Dev48`,
`Blind20`, or `Blind30-v2`; archived report SHA-256
`870f2fd2d6fcbf53a840dcffe09a6cb9fa26a4d1c0706023672a099bbd33197b`):

1. **Axis 1 · Unit-Specific Local Response (128 Synthetic Worlds)**:
   - `tabu_cf_v23`: `32/32` on opposite slopes, `32/32` on same-sign
     heterogeneous magnitudes, with **`0/32`** false alarms on shared curves and
     **`3/32`** false alarms on intercept-only worlds (all 3 on offset grids).
   - Full `tabu_v23`: `32/32` opposite, `28/32` heterogeneous magnitude, but
     **`20/32`** shared-curve and **`26/32`** intercept-only false alarms.
   - *Boundary*: Compares two readout paths under the original thresholds; does
     not claim real-world individual causal slope identification, and endpoint
     point predictions do not support interval coverage for slope differences.
2. **Axis 2 · Irrelevant-Column Dilution (6 Fixed Signal Columns, Unchanged Target)**:
   - Full `V23` Oracle $R^2$ dropped from `0.552 → 0.223` and `tabu_cf_v23` from
     `0.495 → 0.286`, compared with `Kumo Small` (`0.670 → 0.613`) and
     `Lattice 38M` (`0.655 → 0.620`). Measures sensitivity to uninformative
     columns rather than real wide-table ranking.
3. **Axis 3 · Low-SNR Synthetic Tables (48 Tables, Highest Noise Band)**:
   - Oracle $R^2$ against the generator's latent noiseless mean: full `V23`
     `0.503`, `tabu_cf_v23` `0.517`, `Causilo 1.5` `0.537`. *(Oracle $R^2$
     evaluates against the latent noiseless mean and must not be mixed with
     ordinary noisy-label $R^2$.)*
