# lgc-toolkit

**Local Geometric Consistency for Cross-Subject EEG Transfer Learning**

A Python implementation of Local Geometric Consistency (LGC) for cross-subject EEG classification in passive
brain–computer interfaces. LGC aggregates neighbouring covariance matrices through Riemannian averaging within
recording segments.

The toolkit provides symmetric and random neighbourhoods, unit-determinant normalisation (UDN) and their integration
with the Riemannian Centering Transformation followed by a minimum-distance-to-mean classifier (RCT + MDM) and with
calibrated Tangent Space Alignment followed by logistic regression (TSA-LR).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23522859.svg)](https://doi.org/10.5281/zenodo.23522859)

Version `0.2.0.dev0`. Distribution name `lgc-toolkit`, import name `lgctk`.

---

## Pipeline

Notation, used consistently throughout the diagram:
- C: number of EEG channels.
- T_total: number of samples per recording segment.
- T: number of samples per window.
- N: total number of windows across subjects and recording segments.
- [f_lo, f_hi]: frequency band in Hz (e.g. 8–13 Hz or 15–36 Hz).

```
                      Preprocessed EEG
            Per recording segment: (C, T_total)
                             │
                             ▼
       ┌──────────────────────────────────────────┐
       │           Band-pass filtering            │
       │           Butterworth order 4            │
       │       Frequency band [f_lo, f_hi]        │
       │          Example: alpha 8–13 Hz          │
       └──────────────────────────────────────────┘
                             │
                             ▼
       ┌──────────────────────────────────────────┐
       │             Sliding windows              │
       │       Within each recorded segment       │
       │        Example: 4 s · 50% overlap        │
       └──────────────────────────────────────────┘
                             │  (N, C, T)
                             ▼
       ┌──────────────────────────────────────────┐
       │          Covariance estimation           │
       │               Ledoit–Wolf                │
       └──────────────────────────────────────────┘
                             │  (N, C, C)
                             ▼
       ╔══════════════════════════════════════════╗
       ║    LGC — Local Geometric Consistency     ║
       ║           Riemannian averaging           ║
       ║    Symmetric or random neighbourhoods    ║
       ║         Within recorded segments         ║
       ╚══════════════════════════════════════════╝
                             │  (N, C, C)
              ┌──────────────┴───────────────┐
              ▼                              ▼
     UNSUPERVISED DOMAIN           LABELLED-CALIBRATION
          ADAPTATION                DOMAIN ADAPTATION
      Unlabelled target         Labelled target calibration
              │                              │
              ▼                              ▼
 ┌────────────────────────┐   ┌────────────────────────────┐
 │          RCT           │   │    UDN (optional)          │
 │  Riemannian centring   │   │  Unit-determinant          │
 │    of each domain      │   │  normalisation             │
 └────────────────────────┘   └────────────────────────────┘
              │                              │
              ▼                              ▼
 ┌────────────────────────┐   ┌────────────────────────────┐
 │    UDN (optional)      │   │  Tangent Space Alignment   │
 │  Unit-determinant      │   │ Tangent-space projection,  │
 │  normalisation         │   │   centring, scaling and    │
 │                        │   │    supervised rotation     │
 └────────────────────────┘   └────────────────────────────┘
              │                              │
              ▼                              ▼
 ┌────────────────────────┐   ┌────────────────────────────┐
 │          MDM           │   │    Logistic regression     │
 │    Labelled sources    │   │      Labelled sources      │
 │          only          │   │    + target calibration    │
 └────────────────────────┘   └────────────────────────────┘
              │                              │
              ▼                              ▼
     Classify all target             Classify held-out
           windows                     test windows
              │                              │
              └──────────────┬───────────────┘
                             ▼
       ┌──────────────────────────────────────────┐
       │     Leave-one-subject-out evaluation     │
       │           Accuracy per subject           │
       └──────────────────────────────────────────┘
                             │
                             ▼
       ┌──────────────────────────────────────────┐
       │      Mean accuracy across subjects       │
       └──────────────────────────────────────────┘
```

## Methods

<table>
<thead>
<tr><th>Method</th><th>Components</th><th>Target data used for fitting</th><th>Evaluator</th></tr>
</thead>
<tbody>
<tr><td>RCT + MDM</td><td><code>RCTMDM</code></td>
<td rowspan="3">covariances without labels (unsupervised re-centring)</td>
<td rowspan="3"><code>loso_unlabelled_target</code></td></tr>
<tr><td>LGC + RCT + MDM</td><td><code>lgc_symmetric</code> or <code>lgc_random</code>, then <code>RCTMDM</code></td></tr>
<tr><td>[LGC +] RCT + UDN + MDM</td><td>[LGC, then] <code>RCTMDM(udn=True)</code></td></tr>
<tr><td>TSA-LR</td><td><code>TSALR</code></td>
<td rowspan="3">calibration windows with labels; test windows only classified</td>
<td rowspan="3"><code>loso_calibrated</code></td></tr>
<tr><td>LGC + TSA-LR</td><td><code>lgc_symmetric</code> or <code>lgc_random</code>, then <code>TSALR</code></td></tr>
<tr><td>[LGC +] UDN + TSA-LR</td><td>[LGC, then] <code>TSALR(udn=True)</code></td></tr>
</tbody>
</table>

- **LGC.** For window $i$ with covariance $C_i$, $\bar C_i$ is the Riemannian (affine-invariant) mean of the
  covariances in its neighbourhood. The symmetric neighbourhood holds up to $K$ windows on each side of $i$, clipped at
  the segment edges. The random neighbourhood has the same size and contains $i$ plus windows drawn without
  replacement from the same segment (the seed is mandatory). For symmetric LGC, K is a radius in windows: with a 2 s
  step, K = 10 reaches up to ±20 s between window starts, clipped at the segment boundaries. For random LGC, K sets
  neighbourhood size; neighbours may come from anywhere in the same segment. Neighbourhoods include future windows,
  so LGC is an **offline** method.
- **UDN.** `unit_determinant` divides each matrix by $\det(C)^{1/n}$, so that its determinant is 1. It keeps the
  eigenvectors and the ratios between eigenvalues and removes the overall scale; it has no fitted state and uses no
  labels. In RCT + MDM it follows the re-centring; in TSA-LR it precedes the alignment.
- **RCT + MDM** [1, 2]: each domain (by default each subject) is re-centred to the identity at its own Riemannian
  mean; MDM (log-Euclidean class means, Riemannian distance) is fitted on the source subjects.
- **TSA-LR** [3]: tangent-space alignment with per-domain centring and scaling and a supervised rotation of the
  sources towards the target calibration, followed by logistic regression. The original TSA work uses an SVM.

Details and formulas: [docs/METHOD.md](docs/METHOD.md).

## Evaluation protocols

Cross-subject transfer within one dataset, leave-one-subject-out.

- **Target without labels** (`loso_unlabelled_target`): the target's covariances, without labels, enter the
  unsupervised re-centring; every target window is classified. With `domain_ids` (e.g. participant x session), each
  domain of the target is re-centred and classified on its own, and its other domains never enter that fit.
- **Labelled target calibration** (`loso_calibrated`): a partition assigns each recorded segment of the target to
  `"calibration"` or `"test"`. Calibration windows (with labels) and source windows enter every fitted stage; test
  windows are only classified.

In both, the classification pipeline never receives the evaluation labels: only the evaluator holds them. Segment
identifiers must come from acquisition metadata (recorded block or trial), never from labels. The partition is the
scientist's benchmark design and is validated before any fit. The examples also show a third evaluation, an
unlabelled target with separate adaptation and test parts. See [docs/PROTOCOLS.md](docs/PROTOCOLS.md).

## Installation

```bash
pip install lgc-toolkit
```

Development version from GitHub:

```bash
pip install git+https://github.com/RickLicona/lgc-toolkit
```

### Reference environment (recommended for the examples)

To run the tests and the worked examples with exactly the package versions that produced the validated results,
clone the repository and install the pinned list
[requirements-reference.txt](requirements-reference.txt) in a new Python 3.9 environment (the reference uses
3.9.16; with conda, `conda create -n lgctk python=3.9.16`):

```bash
git clone https://github.com/RickLicona/lgc-toolkit
cd lgc-toolkit
python3.9 -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
pip install --no-deps -r requirements-reference.txt
pip install --no-deps .
pip install pytest
python -m pytest
```

`--no-deps` is required: PyRiemann 0.9 as published on PyPI declares `numpy>=2.0`, while the reference environment
uses NumPy 1.26.4, so pip cannot resolve the list by itself. `pip check` then reports that declared conflict; it is
expected. To use current versions within the supported ranges instead, `pip install ".[test]" pandas` in the clone.

### Dependencies

| Package | Version |
|---|---|
| Python | ≥ 3.9 |
| numpy | ≥ 1.26.4 |
| scipy | ≥ 1.13.1 |
| scikit-learn | ≥ 1.4.2, < 1.8 |
| pyriemann | 0.9 |
| threadpoolctl | ≥ 3.5.0 |
| pandas (examples only) | ≥ 2.2.2 |

Version 0.1 was tested with NumPy 1.26.4 and 2.0.2, scikit-learn 1.4.2 and 1.6.1; version 0.2 with Python 3.9
(NumPy 1.26.4 and 2.0.2, scikit-learn 1.4.2 and 1.6.1) and Python 3.11 (NumPy 2.4, scikit-learn 1.7.2). From
scikit-learn 1.8, the RCT + MDM pipeline built on PyRiemann 0.9 is reported as not fitted, hence the upper bound
([docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md#environment)). The reference results were produced with Python
3.9.16, NumPy 1.26.4, SciPy 1.13.1, scikit-learn 1.4.2 and PyRiemann 0.9
([docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)).

## Quick start

The walkthrough below goes from a CSV file to the two evaluation routes. The complete script, with input checks, is
[examples/csv_quickstart.py](examples/csv_quickstart.py). To try it without data of your own, write a synthetic
recording in the expected format (2 channels, 128 Hz, 3 subjects, 8 trials of 30 s each):

```bash
python examples/csv_quickstart.py --make-synthetic eeg_dataset.csv
python examples/csv_quickstart.py --data eeg_dataset.csv --channels Fp1 Fp2 --fs 128
python examples/csv_quickstart.py --data eeg_dataset.csv --channels Fp1 Fp2 --fs 128 --udn   # the same, with UDN
```

### 1. The input file

One row per **sample** (not per window), in temporal order:

| subject | segment | label | Fp1 | Fp2 |
|---|---|---|---|---|
| S01 | trial_01 | 0 | 0.3232 | -0.1845 |
| S01 | trial_01 | 0 | 0.4150 | -0.0921 |
| S01 | trial_02 | 1 | -0.2710 | 0.5382 |
| S02 | trial_01 | 0 | 0.1984 | -0.3025 |

*Illustrative EEG amplitudes in µV; intermediate samples are omitted.*

- `subject`: participant identifier.
- `segment`: the recorded trial or block, unique within the subject (it may repeat across subjects). With several
  sessions, use identifiers that never merge different trials.
- `label`: the condition, here one integer per segment (0/1 with the same meaning for every subject).
- `Fp1`, `Fp2`: example channels; use any channels, in the same order and with the same meaning for every subject.
- Amplitudes in consistent units across subjects and channels (check your export; nothing is converted).
- One real, common sampling rate. Declaring `fs = 128` does not resample a 256 Hz file.
- `session` (optional): only if a participant was recorded in several sessions; see step 3.

Segments come from acquisition metadata: never build them from label changes. The constant label per segment is a
condition of this example, not a definition of an LGC segment. If your file uses other column names, pandas can
rename and select them (the original names below are only an example; reading your original format, and recovering
missing event markers, depends on your dataset):

```python
import pandas as pd

data = pd.read_csv("original_recording.csv")
data = data.rename(columns={"participant": "subject", "trial": "segment", "condition": "label"})
channels = ["Fp1", "Fp2"]
data[["subject", "segment", "label"] + channels].to_csv("eeg_dataset.csv", index=False)
```

### 2. Windows, covariances and LGC

You declare the channels, the real sampling rate, the window length and the step; windows, covariances, positions
and window IDs are built per segment. `bandpass`, `sliding_windows`, `lw_covariances` and `lgc_symmetric` are package
functions; the loop is example code (`prepare` in the script, which adds input checks).

```python
import numpy as np
import pandas as pd
from lgctk import RCTMDM, TSALR, lgc_symmetric, loso_calibrated, loso_unlabelled_target
from lgctk.preprocessing import bandpass, lw_covariances, sliding_windows

channels = ["Fp1", "Fp2"]
fs = 128                 # the real sampling rate of the file
window_sec, step_sec = 4, 2
data = pd.read_csv("eeg_dataset.csv")

covariances, metadata = [], []
for (subject, segment), rows in data.groupby(["subject", "segment"], sort=False):
    eeg = rows[channels].to_numpy(dtype=float).T                       # (channels, samples)
    filtered = bandpass(eeg, lo=8, hi=13, fs=fs, axis=1, order=4)
    windows, starts = sliding_windows(filtered, window_len=round(window_sec * fs), step_len=round(step_sec * fs))
    covariances.append(lw_covariances(windows))
    label = rows["label"].iloc[0]
    metadata.extend((subject, segment, position, label) for position in range(len(windows)))

covs = np.concatenate(covariances)
meta = pd.DataFrame(metadata, columns=["subject", "segment", "position", "label"])
window_ids = np.arange(len(meta))
X = lgc_symmetric(covs, meta["subject"].to_numpy(), meta["segment"].to_numpy(), meta["position"].to_numpy(),
                  half_window=10)                                       # no labels involved
```

At 128 Hz this gives windows of 512 samples every 256 samples. These are example settings, not requirements; the
band must lie below the Nyquist frequency.

### 3. Route 1: target without labels

Leave-one-subject-out: each participant in turn is the target and the others are the sources. The target's
covariances, without labels, take part in the re-centring; all its windows are classified and scored. The target is
therefore not held out from every fitted stage.

```python
pipeline = RCTMDM()                     # RCT -> MDM
# pipeline = RCTMDM(udn=True)           # optional: RCT -> UDN -> MDM (uncomment this line to add UDN)

result = loso_unlabelled_target(X, meta["subject"].to_numpy(), meta["label"].to_numpy(), pipeline,
                                window_ids=window_ids)
print(f"Mean accuracy: {result.mean_accuracy:.1%}")
```

**Adding UDN.** UDN divides each re-centred covariance by $\det(C)^{1/n}$: it removes the overall scale of the
matrix and keeps its shape (eigenvectors and ratios between eigenvalues). It fits nothing and uses no labels. To add
it, uncomment the second line: the pipeline then runs RCT → UDN → MDM, and everything else stays the same.

**Several sessions per participant.** If your file has a `session` column, carry it into `meta` in step 2 (as is
done with `label`) and pass one domain per participant and session. Each session is then re-centred on its own,
while the folds stay leave-one-subject-out: a target's other sessions are never its sources. Segment identifiers
must still be unique within each participant (step 1). This applies to this route only.

```python
domains = (meta["subject"].astype(str) + "|" + meta["session"].astype(str)).to_numpy()
result = loso_unlabelled_target(X, meta["subject"].to_numpy(), meta["label"].to_numpy(), pipeline,
                                window_ids=window_ids, domain_ids=domains)        # with or without UDN
print(pd.DataFrame(result.per_domain)[["target", "domain", "accuracy"]])  # one row per participant and session
```

### 4. Route 2: labelled calibration and held-out test

```text
Fold 1: all participants except subject 1 are sources.
        Subject 1: labelled calibration -> fit; held-out test -> evaluation.
Fold 2: all participants except subject 2 are sources.
        Subject 2: labelled calibration -> fit; held-out test -> evaluation.
Repeat until every participant has been the target.
```

"Held-out" refers to the target's test part, not to the whole subject: its calibration part enters the fit. No
fitted stage receives the test covariances or the test labels. The test may still be processed offline with LGC
inside its own segment, so held-out does not mean causal. The partition assigns whole segments, is decided before
evaluating and then stays frozen. Two designs:

**A. By acquisition order.** The first six trials of each subject calibrate, the last two are the test. The order is
the order of the file (acquisition order), never a sort of the segment names. Calibration must contain every class.

```python
calibration = {
    (subject, segment)
    for subject, rows in meta.groupby("subject", sort=False)
    for segment in rows["segment"].unique()[:6]                         # first six trials, in file order
}
partition = np.array(["calibration" if key in calibration else "test"
                      for key in zip(meta["subject"], meta["segment"])])
```

**B. Stratified by trials.** About 25 % of each subject's trials go to test, stratified by class, with a fixed seed.
The split is made on the table of trials and then propagated to their windows: never split the windows themselves.

```python
from sklearn.model_selection import train_test_split

trials = meta[["subject", "segment", "label"]].drop_duplicates()
assignment = {}
for subject, rows in trials.groupby("subject"):
    calibration_ids, test_ids = train_test_split(rows["segment"].to_numpy(), test_size=0.25,
                                                 stratify=rows["label"].to_numpy(), random_state=20261012)
    assignment.update({(subject, s): "calibration" for s in calibration_ids})
    assignment.update({(subject, s): "test" for s in test_ids})
partition = np.array([assignment[key] for key in zip(meta["subject"], meta["segment"])])
```

It needs enough trials of each class, and it fails rather than falling back to an unstratified split. It keeps
approximately the proportions of trials, not of windows, does not balance classes and loses the temporal reading of
design A.

**Same call for both designs:**

```python
pipeline = TSALR()                      # TSA -> LR
# pipeline = TSALR(udn=True)            # optional: UDN -> TSA -> LR (uncomment this line to add UDN)

result = loso_calibrated(X, meta["subject"].to_numpy(), meta["label"].to_numpy(), partition, pipeline,
                         segment_ids=meta["segment"].to_numpy(), window_index=meta["position"].to_numpy(),
                         window_ids=window_ids)
print(f"Mean test accuracy: {result.mean_accuracy:.1%}")
```

**Adding UDN.** Uncomment the second line, as in route 1. Here UDN precedes the alignment, which is not invariant to
the scale that UDN removes: the pipeline runs UDN → TSA → LR. Calibration and test windows are normalised one by
one, so the test still enters no fit.

Symmetric LGC was applied to whole segments; since the partition never splits a segment, this equals applying it to
the calibration and test parts separately. Random LGC (`lgc_random(..., seed=42)`) draws differently over the whole
subject and over each part: choose the scope and, for separate parts, pass the target's representation as
`target_covs` ([examples/team_metrics_tsa_lr_calibrated.py](examples/team_metrics_tsa_lr_calibrated.py),
`--target-lgc-scope`). Neighbourhoods never cross a segment with either scope.
Worked examples on Team Metrics, DEAP and COG-BCI (data not included): [examples/](examples/README.md).

## Publications

LGC was introduced in the conference papers below. For each, a dataset example runs the toolkit on the same data.

### NAT'26 (Berlin)

Licona-Muñoz, R., Guetschel, P., Bruin, J., Yilmaz, E., & Brouwer, A.-M. (2026). Local Geometric Consistency for
Cross-Subject Riemannian Transfer Learning. In M. Klug & T. Zander (Eds.), *Proceedings of the Fifth Neuroadaptive
Technology Conference (NAT'26)* (pp. 88–91). BTU open. Volume DOI:
[10.26127/BTUOPEN-7514](https://doi.org/10.26127/BTUOPEN-7514).

Dataset example (Team Metrics, mental workload; RCT + MDM and symmetric LGC + RCT + MDM):
[examples/team_metrics_rct_mdm_unlabelled_target.py](examples/team_metrics_rct_mdm_unlabelled_target.py)
(`--configs RCT+MDM LGC-sym+RCT+MDM`, `--band alpha` or `theta`).

### IEEE MetroXRAINE 2026

Licona-Muñoz, R., Guetschel, P., & Stieglitz, T. (2026). Cross-Subject EEG Emotion Classification Using Local
Geometric Consistency and Riemannian Transfer Learning. In *2026 IEEE International Conference on Metrology for
eXtended Reality, Artificial Intelligence and Neural Engineering (MetroXRAINE)* (pp. 660–665). Chemnitz, Germany.
https://doi.org/10.1109/MetroXRAINE70721.2026.11808065

Dataset example (DEAP, valence and arousal; RCT + MDM and symmetric LGC + RCT + MDM):
[examples/deap_rct_mdm_unlabelled_target.py](examples/deap_rct_mdm_unlabelled_target.py)
(`--configs RCT+MDM LGC-sym+RCT+MDM`, `--task valence` or `arousal`).

## Reproducing the evaluations

The dataset examples run every row of a panel: MDM without domain adaptation (sources only, reference) and the
domain-adaptation pipeline without LGC, with symmetric LGC and with random LGC (seeds 42, 43, 44), each without and
with UDN. They write the predicted class of every window, scores per run and a summary of balanced accuracy,
accuracy and recall per class (seeds averaged within each session, sessions within each participant; mean and sample
standard deviation across participants). Cells shared by several rows apply to all of them.

<table>
<thead>
<tr><th>Dataset</th><th>Preparation</th><th>Regime</th><th>Script and command</th><th>Validation</th><th>Limitation</th></tr>
</thead>
<tbody>
<tr><td rowspan="3">Team Metrics</td>
<td rowspan="3">8 recorded blocks, alpha 8–13 Hz</td>
<td>unsupervised, all blocks</td>
<td><code>team_metrics_rct_mdm_unlabelled_target.py --data …</code></td>
<td><a href="VALIDATION.md#v02">Predicted classes matched the reference for every test window across all 34 participants</a></td>
<td rowspan="3">private dataset</td></tr>
<tr><td>unsupervised, adaptation blocks 1–6, test 7–8</td>
<td><code>team_metrics_rct_mdm_unlabelled_target.py --data … --evaluation adaptation-test</code></td>
<td rowspan="2"><a href="VALIDATION.md#v02">Predicted classes matched the reference for every window in blocks 7–8 across all 34 participants</a></td></tr>
<tr><td>labelled calibration, blocks 1–6 / test 7–8</td>
<td><code>team_metrics_tsa_lr_calibrated.py --data …</code></td></tr>
<tr><td rowspan="3">DEAP</td>
<td rowspan="3">authors' preprocessed release, 15–36 Hz</td>
<td>unsupervised, all trials</td>
<td><code>deap_rct_mdm_unlabelled_target.py --data … --task …</code></td>
<td><a href="VALIDATION.md#v02">Predicted classes matched the reference for every window in both tasks across all 32 participants</a></td>
<td>shared stimuli across participants</td></tr>
<tr><td>unsupervised, adaptation / test trials (frozen stratified split)</td>
<td><code>deap_rct_mdm_unlabelled_target.py --data … --task … --evaluation adaptation-test</code></td>
<td rowspan="2"><a href="VALIDATION.md#v02">Predicted classes matched the reference for every held-out window in both tasks across all 32 participants</a></td>
<td rowspan="2">the split uses the target's trial labels (benchmark design)</td></tr>
<tr><td>labelled calibration (frozen stratified split)</td>
<td><code>deap_tsa_lr_calibrated.py --data … --task …</code></td></tr>
<tr><td>COG-BCI</td>
<td>2021 competition release, 8–13 Hz, 2 s epochs at 250 Hz</td>
<td>unsupervised, one domain per session</td>
<td><code>cogbci_rct_mdm_unlabelled_target.py --data …</code></td>
<td><a href="VALIDATION.md#v02">Predicted classes matched the reference for every evaluated epoch across 15 participants and 29 sessions</a></td>
<td>sensitivity analysis: 15 participants, 29 sessions; does not reproduce any other preprocessing of the raw
recordings; no symmetric LGC (no continuity between epochs is assumed)</td></tr>
</tbody>
</table>

Inputs, options and the decisions that belong to the scientist: [examples/README.md](examples/README.md).

## Reproducibility

- The method is deterministic given the data, except random LGC (seed per call) and TSA-LR (fit seed, default 42),
  whose randomness is controlled and documented. UDN is deterministic.
- Exact per-window agreement with the reference results is claimed only in the registered environment (Python
  3.9.16, NumPy 1.26.4, PyRiemann 0.9, scikit-learn 1.4.2); other versions may change predicted classes near decision
  boundaries.
- Team Metrics is a private dataset and is not redistributed; DEAP and COG-BCI are available from their authors and
  are not redistributed either.

Environment, seeds, tests and data: [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). Validated configurations
and limitations: [VALIDATION.md](VALIDATION.md).

## Dataset availability

The Team Metrics dataset is proprietary (TNO, Netherlands) and cannot be shared. To request access for replication of
the reported results, contact Anne-Marie Brouwer (TNO,
[anne-marie.brouwer@tno.nl](mailto:anne-marie.brouwer@tno.nl)).

The DEAP examples run on the publicly available DEAP dataset [4], distributed by its authors under an end-user
licence agreement and not redistributed here. The COG-BCI example runs on the 2021 competition release of COG-BCI [5,
6] (Zenodo, version 2, CC BY-SA 4.0), downloaded by the user and not redistributed here; the MIT licence of this
repository covers its own code only. See [examples/README.md](examples/README.md#input-formats) for download
instructions.

## Repository structure

```
lgc-toolkit/
├── src/lgctk/                         # Installable Python package (import lgctk)
│   ├── lgc.py                         # LGC: symmetric and random neighbourhoods within recorded segments
│   ├── normalisation.py               # UDN: unit-determinant normalisation
│   ├── pipelines.py                   # RCTMDM (unlabelled target) and TSALR (labelled calibration), optional UDN
│   ├── evaluation.py                  # Leave-one-subject-out evaluators; the only holders of evaluation labels
│   ├── validation.py                  # Checks of identifiers, domains, segments and calibration/test partitions
│   ├── preprocessing.py               # Optional: band-pass, sliding windows, Ledoit–Wolf covariances
│   └── leakage.py                     # Helpers for the evaluation-label invariance test
├── examples/
│   ├── csv_quickstart.py                       # Your own CSV: both evaluation routes (start here)
│   ├── team_metrics_rct_mdm_unlabelled_target.py # Team Metrics (private): [LGC] + RCT + [UDN] + MDM
│   ├── team_metrics_tsa_lr_calibrated.py       # Team Metrics (private): [LGC] + [UDN] + TSA-LR
│   ├── deap_rct_mdm_unlabelled_target.py       # DEAP: [LGC] + RCT + [UDN] + MDM
│   ├── deap_tsa_lr_calibrated.py               # DEAP: [LGC] + [UDN] + TSA-LR, stratified split
│   ├── cogbci_rct_mdm_unlabelled_target.py     # COG-BCI, 2021 competition release: one domain per session
│   ├── _recipes.py, _mdm_reference.py          # Shared panel driver and MDM reference
│   ├── _team_metrics_preprocessing.py          # How to use lgctk.preprocessing (Team Metrics)
│   ├── _deap_data.py, _cogbci_data.py          # Dataset readers
│   └── README.md                               # Input formats, parameters and the scientist's decisions
├── tests/                             # Synthetic data only: LGC, UDN, metadata, label firewall, invariance, examples
├── docs/
│   ├── METHOD.md                      # Formulas and parameters
│   ├── PROTOCOLS.md                   # Data access per protocol, segments, limitations
│   └── REPRODUCIBILITY.md             # Environment, seeds, tests and data
├── CORRECTIONS.md                     # Results obtained with the earlier implementation, lgc-rct
├── VALIDATION.md                      # Validated configurations and their evidence
├── requirements-reference.txt         # Exact package versions of the reference environment
├── CHANGELOG.md
├── CITATION.cff
└── pyproject.toml
```

## Citation

If you use lgc-toolkit, please cite the software version used in your experiments (metadata in
[CITATION.cff](CITATION.cff)). The concept DOI [10.5281/zenodo.23522859](https://doi.org/10.5281/zenodo.23522859)
covers all versions and resolves to the latest one; the DOI of each version is listed on its Zenodo page.

```bibtex
@software{licona2026lgctoolkit,
  author    = {Licona-Mu{\~n}oz, Ricardo and Guetschel, Pierre and Bruin, Juliette and
               Yilmaz, Efecan and Brouwer, Anne-Marie},
  title     = {lgc-toolkit: Local Geometric Consistency for cross-subject {EEG} transfer learning},
  year      = {2026},
  publisher = {Zenodo},
  version   = {0.2.0.dev0},
  doi       = {10.5281/zenodo.23522859},
  url       = {https://github.com/RickLicona/lgc-toolkit}
}
```

Publications introducing LGC:

```bibtex
@inproceedings{licona2026lgc,
  title     = {Local Geometric Consistency for Cross-Subject {Riemannian} Transfer Learning},
  author    = {Licona-Mu{\~n}oz, Ricardo and Guetschel, Pierre and Bruin, Juliette and
               Yilmaz, Efecan and Brouwer, Anne-Marie},
  booktitle = {Proceedings of the Fifth Neuroadaptive Technology Conference ({NAT'26})},
  editor    = {Klug, Marius and Zander, Thorsten},
  pages     = {88--91},
  publisher = {BTU open},
  year      = {2026},
  note      = {Berlin, Germany. DOI of the proceedings volume: 10.26127/BTUOPEN-7514}
}

@inproceedings{licona2026metroxraine,
  title     = {Cross-Subject {EEG} Emotion Classification Using Local Geometric Consistency and {Riemannian}
               Transfer Learning},
  author    = {Licona-Mu{\~n}oz, Ricardo and Guetschel, Pierre and Stieglitz, Thomas},
  booktitle = {2026 IEEE International Conference on Metrology for eXtended Reality, Artificial Intelligence and
               Neural Engineering ({MetroXRAINE})},
  address   = {Chemnitz, Germany},
  pages     = {660--665},
  year      = {2026},
  doi       = {10.1109/MetroXRAINE70721.2026.11808065}
}
```

## References

[1] Zanini, P., Congedo, M., Jutten, C., Said, S., & Berthoumieu, Y. (2018). Transfer learning: A Riemannian
geometry framework with applications to brain–computer interfaces. *IEEE Transactions on Biomedical Engineering*,
65(5), 1107–1116. https://doi.org/10.1109/TBME.2017.2742541

[2] Barachant, A., Bonnet, S., Congedo, M., & Jutten, C. (2012). Multiclass brain–computer interface classification
by Riemannian geometry. *IEEE Transactions on Biomedical Engineering*, 59(4), 920–928.
https://doi.org/10.1109/TBME.2011.2172210

[3] Bleuzé, A., Mattout, J., & Congedo, M. (2022). Tangent space alignment: Transfer learning for brain-computer
interface. *Frontiers in Human Neuroscience*, 16, 1049985. https://doi.org/10.3389/fnhum.2022.1049985

[4] Koelstra, S., Muhl, C., Soleymani, M., Lee, J.-S., Yazdani, A., Ebrahimi, T., Pun, T., Nijholt, A., & Patras, I.
(2012). DEAP: A database for emotion analysis using physiological signals. *IEEE Transactions on Affective
Computing*, 3(1), 18–31. https://doi.org/10.1109/T-AFFC.2011.15

[5] Hinss, M. F., Jahanpour, E. S., Somon, B., Pluchon, L., Dehais, F., & Roy, R. N. (2023). Open multi-session and
multi-task EEG cognitive dataset for passive brain-computer interface applications. *Scientific Data*, 10, 85.
https://doi.org/10.1038/s41597-022-01898-y

[6] Hinss, M. F., Darmet, L., Somon, B., Jahanpour, E., Lotte, F., Ladouce, S., & Roy, R. N. (2021). An EEG dataset
for cross-session mental workload estimation: Passive BCI competition of the Neuroergonomics Conference 2021
(Version 2) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.5055046

This repository supersedes [lgc-rct](https://github.com/RickLicona/lgc-rct) for new work.

## License

MIT License — see [LICENSE](LICENSE).
