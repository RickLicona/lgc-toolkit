# Validation

How the results reported in [CORRECTIONS.md](CORRECTIONS.md#corrected-results) and below are tied to this package.

The validation of v0.1 below is kept as historical evidence: it covers the configurations listed, run with the v0.1
code. The v0.2 additions are validated separately (section [v0.2](#v02)).

## Evidence
1. **Exact per-window agreement on real data.** For every configuration below, the package was run with every subject
   as target and all other subjects as sources, and its predictions were compared by window identifier with those of
   the reference pipelines that produced the results: identical `y_true` and `y_pred`, identical sets of windows, no
   duplicates. Total: 514 864 window predictions compared over all configurations, 0 differences.
2. **Synthetic tests in the package** (`tests/`): LGC against a reference implementation, the label firewall and the
   evaluation-label invariance test with positive controls ([docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md#tests)).
   They test the mechanism of the package; they are not an invariance run on each real configuration.

The comparison scripts read the private reference results and are not part of this repository.

## Configurations (v0.1)
Windows of 4 s, step 2 s, 128 Hz, 32 channels, Ledoit-Wolf covariances; LGC K = 10; random LGC with seed 42.

| Configuration | Dataset, band, task | Target data | Subjects | Windows compared | Also identical |
|---|---|---|:---:|:---:|---|
| RCT + MDM | Team Metrics, alpha 8–13 Hz | without labels | 34 | 40 528 | — |
| LGC (symmetric) + RCT + MDM | Team Metrics, alpha | without labels | 34 | 40 528 | — |
| RCT + MDM | Team Metrics, theta 4–7 Hz | without labels | 34 | 40 528 | — |
| LGC (symmetric) + RCT + MDM | Team Metrics, theta | without labels | 34 | 40 528 | — |
| LGC (random) + RCT + MDM | Team Metrics, alpha | without labels | 34 | 40 528 | MDM class means |
| RCT + MDM | DEAP, 15–36 Hz, valence | without labels | 32 | 38 400 | — |
| LGC (symmetric) + RCT + MDM | DEAP, valence | without labels | 32 | 38 400 | — |
| LGC (random) + RCT + MDM | DEAP, valence | without labels | 32 | 38 400 | — |
| RCT + MDM | DEAP, arousal | without labels | 32 | 38 400 | — |
| LGC (symmetric) + RCT + MDM | DEAP, arousal | without labels | 32 | 38 400 | — |
| LGC (random) + RCT + MDM | DEAP, arousal | without labels | 32 | 38 400 | — |
| TSA-LR | Team Metrics, alpha; blocks 1–6 / 7–8 | calibration | 34 | 10 132 | calibration windows; LR coefficients |
| LGC (symmetric) + TSA-LR | Team Metrics, alpha; blocks 1–6 / 7–8 | calibration | 34 | 10 132 | calibration windows; LR coefficients |
| TSA-LR | DEAP, valence; stratified split | calibration | 32 | 10 290 | calibration/test windows |
| LGC (symmetric) + TSA-LR | DEAP, valence; stratified split | calibration | 32 | 10 290 | calibration/test windows |
| LGC (random) + TSA-LR | DEAP, valence; stratified split | calibration | 32 | 10 290 | calibration/test windows |
| TSA-LR | DEAP, arousal; stratified split | calibration | 32 | 10 230 | calibration/test windows |
| LGC (symmetric) + TSA-LR | DEAP, arousal; stratified split | calibration | 32 | 10 230 | calibration/test windows |
| LGC (random) + TSA-LR | DEAP, arousal; stratified split | calibration | 32 | 10 230 | calibration/test windows |

In the calibrated rows, windows compared are the target's test windows; the target's LGC is applied separately to its
calibration and test parts, and the sources use LGC over the whole subject. The DEAP split puts a quarter of each
class's trials of the target in the test (seed 20261012), built once before evaluation
([docs/PROTOCOLS.md](docs/PROTOCOLS.md)).

**Random neighbourhoods.** For seeds 42, 43 and 44, the ordered list of neighbours of every window equals the
reference: in Team Metrics, the neighbourhoods stored with the reference results (3 × 40 528 windows); in DEAP, the
reference implementation of the algorithm run on the same windows, whole subjects and each task's calibration and test
parts (3 × 115 200 windows). Only seed 42 has a full predictive comparison.

## Figures of additional configurations (v0.1)
Mean accuracy (%) ± standard deviation across subjects for configurations validated above that are not corrections of
published figures. TSA-LR uses labelled calibration windows of the target and is therefore not comparable with the
unlabelled-target rows as if it had the same information. Highest mean per column in bold.

| Method | Target data | Team Metrics, alpha | DEAP, valence | DEAP, arousal |
|---|---|:---:|:---:|:---:|
| LGC (random, seed 42) + RCT + MDM | without labels | 60.71 ± 15.49 | 56.21 ± 10.77 | 51.36 ± 7.16 |
| TSA-LR | calibration | 56.88 ± 7.16 | 58.80 ± 9.15 | 58.30 ± 11.09 |
| LGC (symmetric) + TSA-LR | calibration | **63.41 ± 15.69** | 62.54 ± 13.86 | **60.91 ± 13.83** |
| LGC (random, seed 42) + TSA-LR | calibration | — | **63.37 ± 15.06** | 59.34 ± 11.41 |

Calibration partitions: Team Metrics, recorded blocks 1–6 calibrate and blocks 7–8 are the test; DEAP, a quarter of
each class's trials of the target are the test (stratified by class with seed 20261012, built once before evaluation).
Accuracy is computed on the test windows. Random LGC uses one seed (42) here. Differences between means are
descriptive; no significance test is reported here.

## v0.2
⏳ To be completed before the v0.2.0 release, with hashes and scope, only from the results of the parity runs:

- **Regression with UDN disabled:** the v0.1 configurations above, run with the v0.2 code (one domain per subject).
- **New configurations:** UDN in RCT + MDM and in TSA-LR; random LGC with seeds 42, 43 and 44; the adaptation/test
  evaluation of the examples; MDM without domain adaptation as the reference row of each panel; COG-BCI (2021
  competition release) with one domain per session. Each compared by window identifier with its reference run.
- **Synthetic check of the order of UDN and RCT** (test suite): in exact arithmetic the two orders give the same
  matrices; numerically they differ by about 1e-13 with a converged AIRM mean, 3.5e-10 with the iterative mean of
  `TLCenter` in float64 and 1e-7 with float32 covariances, in that fixture and environment. The pipelines keep the
  reference order (RCT → UDN → MDM); no tolerance on predicted labels follows from it
  ([docs/METHOD.md](docs/METHOD.md#rct--mdm-rctmdm)).

## Environment
Python 3.9.16, NumPy 1.26.4, pandas 2.2.2, SciPy 1.13.1, PyRiemann 0.9, scikit-learn 1.4.2 (macOS arm64, OpenBLAS).
Exact agreement is claimed only in this environment ([docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md#environment)).

## Provenance
The runs of the random-LGC and TSA-LR configurations recorded, at start and at the end, the hashes of the imported
package, the comparison scripts, the references, every input file, the configuration and the environment, and
nothing changed during the runs. The earlier runs of the RCT + MDM and symmetric LGC + RCT + MDM configurations
recorded the hashes of their scripts and outputs but not of the imported package or the input data: they prove the
integrity of the outputs, not a cryptographic link to a given version of the source code or the inputs.

## Scope
Agreement with the reference pipelines shows that this package reproduces them; it does not validate other datasets,
parameters or library versions. Protocol limitations (offline use, block structure, DEAP stimuli):
[docs/PROTOCOLS.md](docs/PROTOCOLS.md#limitations). Team Metrics is private; DEAP and COG-BCI are not redistributed.
