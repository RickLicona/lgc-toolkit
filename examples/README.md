# Examples

Worked examples of `lgctk`: a general one for your own CSV file and five on specific datasets. They are **not part of
the package API**: they show one recommended way of building segments, partitions, domains and the LGC scope. The
decisions marked below belong to the scientist. No data are included: Team Metrics is a private dataset, and DEAP and
COG-BCI are not redistributed (download them from their authors).

Requirements: the package plus pandas and a clone of this repository, which contains the examples (the wheel on
PyPI holds the package only; the examples and tests are in the repository and the source distribution). Install the
package from the same clone, so that examples and package are the same version, preferably in the reference
environment, with the exact versions that produced the validated results
([README, Installation](../README.md#reference-environment-recommended-for-the-examples)):
`pip install --no-deps -r requirements-reference.txt` and then `pip install --no-deps .` in a new Python 3.9
environment. Run from the repository root, e.g.
`python examples/csv_quickstart.py --data eeg_dataset.csv --channels Fp1 Fp2 --fs 128`.

| Example | Pipeline | Data access | What you decide |
|---|---|---|---|
| `csv_quickstart.py` | LGC symmetric, then RCT + [UDN] + MDM or [UDN] + TSA-LR | target without labels (one domain per session if a `session` column is given), or labelled calibration with a held-out test | channels, real fs, windows, K, calibration/test design |
| `team_metrics_rct_mdm_unlabelled_target.py` | [LGC] + RCT + [UDN] + MDM | target covariances without labels; all windows classified, or adaptation blocks 1–6 (no labels) and test blocks 7–8 | band, K, LGC kind and seeds, evaluation |
| `team_metrics_tsa_lr_calibrated.py` | [LGC] + [UDN] + TSA-LR | target blocks 1–6 calibrate (labels used), 7–8 test (no labels) | which recorded blocks calibrate |
| `deap_rct_mdm_unlabelled_target.py` | [LGC] + RCT + [UDN] + MDM | target covariances without labels; all trials, or adaptation / test trials of the stratified split | task, K, LGC kind and seeds, evaluation |
| `deap_tsa_lr_calibrated.py` | [LGC] + [UDN] + TSA-LR | per-trial stratified calibration/test split of each target | the split rule and its seed |
| `cogbci_rct_mdm_unlabelled_target.py` | [random LGC] + RCT + [UDN] + MDM | one alignment domain per session, target sessions without labels; folds by person | persons and sessions included |

Every dataset example runs, by default, the whole panel: **MDM without domain adaptation** (fitted on the sources
only; the reference row) and the domain-adaptation pipeline **without LGC, with symmetric LGC and with random LGC**,
each **without and with UDN**. Random LGC runs once per seed (`--seeds`, default 42 43 44). `--configs` selects rows.
COG-BCI is the exception: its default panel is MDM, RCT + MDM and random LGC + RCT + MDM without and with UDN, and
it offers no symmetric LGC (see its input format below).

## Outputs

With `--out DIR`:

- `predictions.csv.gz`: configuration, seed, target, domain, window ID, true and predicted class, one row per scored
  window;
- `scores_per_realisation.csv`: per configuration, seed, target and domain: accuracy, balanced accuracy, macro F1 and,
  per class, support, correctly classified windows and recall;
- `scores_per_subject.csv` and `summary.csv`: metrics averaged over seeds within each domain (session), then over the
  domains of each participant; per configuration, mean and sample standard deviation (ddof = 1) across participants.
  A NaN is never skipped.

The summary is printed in every case. Single-seed runs are possible for general use; they are not the three-seed
summary.

## Input formats
- **Your own CSV** (`csv_quickstart.py`, start here): one row per sample with the columns `subject`, `segment`,
  `label` and the EEG channels, and optionally `session`; walkthrough in the [README quick start](../README.md#quick-start).
  The script checks the input (columns, missing identifiers, numeric and finite channels, contiguous segments and
  subjects, one label per segment, band below Nyquist); it does not check the physical units or the real sampling
  rate of the file. With a `session` column, segments are identified by (session, segment) and only the unlabelled
  route runs; the calibrated routes stop before computing anything. `--make-synthetic eeg_dataset.csv` writes a
  synthetic file in this format (not real EEG; its accuracies mean nothing).
- **Team Metrics** (`_team_metrics_preprocessing.py`): one CSV, one row per sample at 128 Hz, columns = 32 EEG
  channels (`Fp1` … `Cz`), `time`, `block` (the RECORDED block identifier), `class` (condition of the block) and
  `subject`; the rows of each block in temporal order. The helper also shows how to use `lgctk.preprocessing`
  (band-pass, sliding windows, Ledoit-Wolf covariances) one recorded block at a time.
- **DEAP** (`_deap_data.py`): request access from its authors (https://www.eecs.qmul.ac.uk/mmv/datasets/deap/),
  download the **preprocessed MATLAB release**, keep the folder `data_preprocessed_matlab` (`s01.mat` … `s32.mat`:
  `data` 40 trials × 40 channels × 8064 samples at 128 Hz, the first 32 channels EEG; `labels` 40 × 4 ratings) on your
  machine and pass `--data /path/to/data_preprocessed_matlab`. Each whole trial (63 s, 3 s pre-trial baseline
  included) is a segment. The Python (pickle) release is not read.
- **COG-BCI** (`_cogbci_data.py`): the 2021 passive BCI competition release prepared by the dataset authors (Zenodo
  record 5055046, version 2, CC BY-SA 4.0; https://doi.org/10.5281/zenodo.5055046). Keep the archives `P01.zip` …
  `P15.zip` in one folder and pass it as `--data`; the EEGLAB sets are read inside the archives. Conditions MATBeasy
  (class 0) and MATBdiff (class 1) of sessions 1 and 2; 149 epochs of 2 s per file at 250 Hz; the 31 channels of the
  Team Metrics montage without Cz, selected by name. Epochs are filtered one at a time (8–13 Hz) and never
  concatenated: no physical continuity between epochs is assumed, so symmetric LGC is not offered and random LGC draws
  inside each file with a seed derived from (person, session, block, seed). The default cohort, 15 persons and 29
  sessions (`sub-13/ses-S2` left out), is the reference sensitivity cohort; other selections
  (`--persons`, `--exclude`) do not inherit its figures. This preparation differs from the authors' raw recordings;
  the example does not reproduce any other preprocessing of them.

No real recording, label or file of any dataset is part of this repository; the tests use synthetic data only.

## Preprocessing and parameters
The examples use the optional utilities of `lgctk.preprocessing` -- zero-phase Butterworth band-pass of order 4,
sliding windows and Ledoit-Wolf covariances -- applied **one recorded segment at a time**
([docs/METHOD.md](../docs/METHOD.md#preprocessing-optional-utilities)). You may replace them with your own
preprocessing and pass covariances to the core functions. Parameters you can change on the command line:

### CSV quick start
- `--channels` and `--fs` are required for your own data.
- `--band` takes two frequency bounds (default: 8 13 Hz).
- `--window-sec` and `--step-sec` default to 4 and 2 seconds.
- `--half-window` sets symmetric LGC K (default: 10).
- `--udn` adds unit-determinant normalisation (RCT -> UDN -> MDM; UDN -> TSA -> LR).
- Choose `--route unlabelled`, `--route acquisition-order` or `--route stratified`. The default `--route all` runs
  all three and therefore requires data suitable for both calibration designs; `--calibration-segments` defaults
  to 6.

### Dataset-specific examples

| Option | Default (validated configuration) | Meaning |
|---|---|---|
| `--band` | Team Metrics alpha 8–13 Hz; DEAP 15–36 Hz | band-pass (COG-BCI: 8–13 Hz, fixed) |
| `--window-sec`, `--step-sec` | 4 s, 2 s (50 % overlap) | Team Metrics and DEAP; COG-BCI uses its 2 s epochs |
| `--configs` | the whole panel | rows to run |
| `--half-window` | 10 | LGC radius K in **windows**; see the note on K below |
| `--seeds` | 42 43 44 | seeds of random LGC, one run each |
| `--evaluation` | all windows / all trials | unlabelled examples: `adaptation-test` learns the target centre from an adaptation part |
| `--target-lgc-scope` | Team Metrics `subject`; DEAP `partition` | random LGC of the target over the whole subject or per part (the scope of each reference run) |
| `--out` | none | folder for predicted classes, scores and summary |

K is counted in windows: with a 2 s step, symmetric K = 10 spans ±20 s; for random LGC, K only sets how many
neighbours are drawn ([docs/METHOD.md](../docs/METHOD.md#symmetric-neighbourhood-lgc_symmetric)). Other values do
not inherit the reported figures.

## Decisions that belong to the scientist
1. **Segments.** `segment_ids` come from acquisition metadata: the recorded block (Team Metrics), the trial index of
   the file (DEAP) or the file of each condition and session (COG-BCI). Never compute them from labels
   ([docs/PROTOCOLS.md](../docs/PROTOCOLS.md#segments-and-metadata)).
2. **Domains.** With several sessions per participant, `domain_ids` = participant x session, from metadata. Folds
   stay leave-one-subject-out: all sessions of the target leave the sources, and each is re-centred on its own.
3. **Calibration/test or adaptation/test partition.** Assigned per segment, built **once, before evaluation** and
   then frozen. In Team Metrics it comes from metadata (block numbers). In DEAP the example stratifies by class: it
   uses the per-trial labels of the target, test trials included, as a declared benchmark construction, outside the
   classification pipeline, which never receives test labels. The split seed (`--split-seed`) is separate from the LGC
   seeds and from the TSA fit seed. In the adaptation/test evaluation, the adaptation labels are replaced by a
   constant placeholder before the evaluator: no real label of that part reaches the pipeline.
4. **LGC scope.** Sources: LGC over the whole subject. Target: either the same whole-subject LGC or LGC applied
   separately to its two parts (`--target-lgc-scope`), so that no neighbourhood crosses from one trial or block to
   another. Symmetric LGC gives the same result either way; random LGC draws differently, so record the scope with the
   seed. LGC of the test part uses test covariances of the same segment: offline preprocessing, not a fit.

See [docs/PROTOCOLS.md](../docs/PROTOCOLS.md) for what each stage may access.
