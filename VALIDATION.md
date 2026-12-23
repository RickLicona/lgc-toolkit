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
**Agreement with reference predictions.** The dataset examples at commit `db15918` were compared with archived
reference runs, matching each test window by participant and position within a block or trial, or by participant and
epoch identifier for COG-BCI. The seven evaluations of the
[reproduction table](README.md#reproducing-the-evaluations) were covered: Team Metrics (alpha), DEAP (valence and
arousal) and the COG-BCI competition release. Each random seed (42, 43 and 44) was checked separately, and the
source-only MDM baseline was included.

Across 3 354 realisations and 2 034 088 window comparisons, all test identifiers, observed labels and predicted
classes matched. No duplicate test identifiers were found within a realisation. The count includes repeated
comparisons of the same windows across configurations and seeds. In 2 020 realisations, the complement of the test
set also matched the archived adaptation or calibration identifiers. The Team Metrics adaptation references for the
RCT and symmetric LGC variants did not store these identifiers.

A separate regression check covered Team Metrics theta without UDN. Predictions also matched the original references
for all 19 configurations listed for v0.1 above, with seed 42 for the random variants.

**Fitted windows and parameters (two participants per dataset).** For Team Metrics participants 06 and 100, DEAP
participants 01 and 02 (both tasks) and COG-BCI participants 01 and 13, a further run recorded the windows that
entered each of the 222 fits. The sources were all other participants with their true labels; the target's
calibration or adaptation windows were those of the protocol and of the reference, with true labels only in TSA-LR;
no test window entered a fit; in the evaluations with an unlabelled target and no separate test part, the target
entered only through its own domain. In the 30 TSA-LR fits with UDN, the logistic-regression coefficients and
intercepts were identical to the reference. On the same participants and with the v0.2 code, the checks listed under
"Also identical" in the v0.1 table and the random neighbourhoods for seeds 42, 43 and 44 were repeated and matched.

**Synthetic check of the order of UDN and RCT** (test suite): in exact arithmetic the two orders give the same
matrices; numerically they differ by about 1e-13 with a converged AIRM mean, 3.5e-10 with the iterative mean of
`TLCenter` in float64 and 1e-7 with float32 covariances, in that fixture and environment. The pipelines keep the
reference order (RCT → UDN → MDM); no tolerance on predicted labels follows from it
([docs/METHOD.md](docs/METHOD.md#rct--mdm-rctmdm)).

These results describe prediction agreement in the recorded environment (below). They do not establish the validity
of the methods, equality of all fitted parameters or generalisation to other data or computing environments.

## Environment
Python 3.9.16, NumPy 1.26.4, pandas 2.2.2, SciPy 1.13.1, PyRiemann 0.9, scikit-learn 1.4.2 (macOS arm64, OpenBLAS).
Exact agreement is claimed only in this environment ([docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md#environment)).

## Provenance
The runs of the random-LGC and TSA-LR configurations recorded, at start and at the end, the hashes of the imported
package, the comparison scripts, the references, every input file, the configuration and the environment, and
nothing changed during the runs. The earlier runs of the RCT + MDM and symmetric LGC + RCT + MDM configurations
recorded the hashes of their scripts and outputs but not of the imported package or the input data: they prove the
integrity of the outputs, not a cryptographic link to a given version of the source code or the inputs.

The v0.2 comparison ran from a clean checkout of `db15918`; it recorded the hashes of the package source and the
examples at start and at the end (unchanged), of the references and of the environment, but not of the input files
or of the outputs. The run on two participants per dataset recorded, at start and at the end, the hashes of every
input file, every reference read, every module imported from the checkout and every output, and nothing changed.

## Scope
Agreement with the reference pipelines shows that this package reproduces them; it does not validate other datasets,
parameters or library versions. Protocol limitations (offline use, block structure, DEAP stimuli):
[docs/PROTOCOLS.md](docs/PROTOCOLS.md#limitations). Team Metrics is private; DEAP and COG-BCI are not redistributed.
