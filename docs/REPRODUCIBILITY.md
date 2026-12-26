# Reproducibility

## Data
- **Team Metrics** (mental workload, 34 participants): **private dataset, not publicly available and not
  redistributed.** [examples/](../examples/README.md) document the expected input format; results on it can only be
  obtained with authorised access to the data.
- **DEAP** (emotion, 32 participants): available on request from its authors under their licence; it is **not
  redistributed** here. The DEAP example expects the preprocessed MATLAB release (`data_preprocessed_matlab`:
  `s01.mat` … `s32.mat`), stored locally by the user.
- **COG-BCI** (mental workload, multi-session): the COG-BCI example uses the 2021 passive BCI competition release
  prepared by the dataset authors (Zenodo record 5055046, version 2, CC BY-SA 4.0), downloaded by the user and **not
  redistributed** here.

## Installation
```bash
git clone https://github.com/RickLicona/lgc-toolkit
cd lgc-toolkit
pip install ".[test]" pandas      # pandas is only needed by the examples
python -m pytest
```

## Tests
The suite (`tests/`, synthetic data only, about five minutes) covers:
- **LGC.** Symmetric and random neighbourhoods and means equal to a reference implementation of the algorithm
  (symmetric: K = 1, 3, 10; random: K = 1, 3, 10, 20 and seeds 42, 43, 44), segment boundaries, seed handling and
  input validation.
- **UDN.** Unit determinant, analytic cases, scale invariance, eigenvalue ratios, idempotence, no mutation, invalid
  inputs (including indefinite matrices with a positive determinant) and the numerical-failure branch; its place in
  RCT + MDM and TSA-LR, the equivalence with the algebraic shortcut of the reference runs, and the order of UDN and RCT
  (see [METHOD.md](METHOD.md#rct--mdm-rctmdm)).
- **Metadata and partitions.** Order, composite subject/segment identity, partitions split inside a segment, targets
  without a calibration or a test side; alignment domains (a domain shared by two subjects, a segment crossing domains,
  identifiers that are missing, empty or merged by a conversion to text).
- **Domains.** Several sessions per participant: per-domain fits equal to an independent loop, and no other session
  of the target in any fit.
- **Scores.** Accuracy, balanced accuracy and per-class support, correctly classified windows and recall against manual
  counts and scikit-learn; a class without support gives NaN, never 0.
- **Label firewall.** Each pipeline and evaluator receives only the data its protocol allows; in the calibrated
  protocol, the rows reaching every fitted stage are recorded and no test window may reach a fit.
- **Evaluation-label invariance.** For RCT + MDM and TSA-LR, with and without symmetric or random LGC and UDN, and with
  one or several domains per participant (RCT + MDM), the target's evaluation labels are replaced by fake labels at the
  source (inversion, constants, random per segment and per window) and the whole path is re-run: predicted classes, LGC
  representations and fitted state must not change. Positive controls with a known dependence on the labels (an FgMDM
  fit with weight-0 target labels, segment boundaries inferred from labels, test windows added to the calibration,
  domains built from the labels, another session of the target among the sources) must be detected, so that a pass is
  informative.
- **Examples.** The Team Metrics feature extraction and the CSV quick start (window counts, partitions constant per
  segment, acquisition order taken from the file, no fallback to an unstratified split, input checks, sessions); the
  panel driver (rows equal to direct package calls, the MDM reference fitted on sources only, the adaptation/test
  evaluation against an independent implementation, placeholders and test isolation, the summary over seeds, sessions
  and subjects), the COG-BCI seed derivation, and both Team Metrics examples end to end on a synthetic file.

A pass is evidence for the tested cases and versions; it does not exclude every leakage route (e.g. duplicated data
across partitions, metadata that encode the class, or class information carried by the segment structure; see
[PROTOCOLS.md](PROTOCOLS.md#limitations)).

## Validated figures
The figures in [VALIDATION.md](../VALIDATION.md) come from runs of this package compared, window by window, with the
reference pipelines that produced the results; the comparison scripts read those (private) references and are not
part of this repository.

## Environment
Reference environment for the exact per-window parity checks: Python 3.9.16, NumPy 1.26.4, pandas 2.2.2, PyRiemann 0.9,
scikit-learn 1.4.2 (SciPy 1.13.1, macOS arm64, OpenBLAS). Bit-identical predicted classes are only claimed in this
environment; other platforms or library versions may change predicted classes near decision boundaries.

PyRiemann 0.9 as published on PyPI declares `numpy>=2.0`, so a plain `pip install` resolves NumPy 2. The registered
environment combines it with NumPy 1.26.4; pip reports that combination as a conflict, and it is only obtained by
installing the exact list [requirements-reference.txt](../requirements-reference.txt) without dependency resolution
([README](../README.md#reference-environment-recommended-for-the-examples)). The v0.1 test suite passed in both: NumPy 1.26.4 with scikit-learn 1.4.2, and NumPy
2.0.2 with scikit-learn 1.4.2 and 1.6.1 (Python 3.9.16). The v0.2 suite passed in the registered environment and
in clean installations from the package: Python 3.9.16 with NumPy 2.0.2 and scikit-learn 1.6.1, and Python 3.11 with
NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.2 and scikit-learn 1.7.2.
A new Python 3.9.16 environment installed from `requirements-reference.txt` passed the suite and reproduced, on
real data, the predicted classes of the COG-BCI comparison for two participants (16 realisations, 7 152 epochs,
0 differences).

scikit-learn is limited to versions below 1.8. From 1.8, `Pipeline.predict` raises `NotFittedError` when its last
step does not expose its fitted state in the form that scikit-learn checks; the `TLClassifier` of PyRiemann 0.9 does
not, so `RCTMDM` fails after fitting. With scikit-learn 1.6 and 1.7 the same check gives a `FutureWarning` only.
Bit-identical parity is claimed only for the registered environment.

Numerical details kept for parity: Team Metrics and COG-BCI fits of `loso_unlabelled_target` use the source subjects
followed by the target; DEAP fits use the subjects in numerical order (`fit_order="as_given"`). The parity runs limit
BLAS to one thread (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` set to 1
before importing NumPy). Both orders are valid; they mirror the audited producers. UDN follows RCT in RCT + MDM, as in
the reference runs ([METHOD.md](METHOD.md#rct--mdm-rctmdm)).

## Randomness
- **Random LGC.** `lgc_random` creates a fresh `numpy.random.default_rng(seed)` per subject and per call. The draws
  therefore depend on which windows enter the call: LGC over a whole subject and LGC applied separately to its
  calibration and test parts give different random neighbourhoods (they never leave the segment in either case).
  Record the scope together with the seed. The examples default to the scope of each reference run: Team Metrics,
  the whole subject; DEAP calibrated and adaptation/test, the target's two parts separately; COG-BCI, one call per
  block (file) with a seed derived from (person, session, block, seed) by SHA-256.
- **TSA-LR.** `TLRotate` fits a one-component PCA without `random_state`, and scikit-learn may use its randomised
  solver, which draws from the legacy global NumPy RNG. `TSALR` seeds that RNG with `fit_seed` (default 42) during the
  fit, restores the previous state afterwards and, by default, limits BLAS to one thread during fitting and
  classification (`blas_threads=1`). Do not run `TSALR` fits concurrently in threads of one process: they share the
  global RNG. The validated parity runs also set `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and
  `VECLIB_MAXIMUM_THREADS` to 1 before importing NumPy, as the reference producers did.
- **Partitions.** A seeded partition (e.g. stratified by class) is built once and frozen; its seed is separate from
  the LGC seed and the TSA fit seed.
