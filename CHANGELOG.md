# Changelog

## 0.2.0 (unreleased)
- **UDN.** `unit_determinant` (module `lgctk.normalisation`): unit-determinant normalisation of SPD matrices, no fitted
  state and no labels; validates real, finite, symmetric (within tolerance) and positive definite input and checks
  the output determinant (`NormalisationError`).
- **Pipelines.** `RCTMDM(udn=True)` (RCT -> UDN -> MDM) and `TSALR(udn=True)` (UDN -> TSA -> LR); keyword-only, off by
  default, so the v0.1 pipelines are unchanged.
- **Evaluation.** `loso_unlabelled_target(..., domain_ids=...)`: several alignment domains per subject (e.g. sessions)
  while the folds stay leave-one-subject-out; `check_domains` and `check_identifiers` validate the identifiers in their
  original types before any conversion. Scores gain per-class support, correctly classified windows and recall;
  `LOSOResult` gains `mean_balanced_accuracy`, `domain_ids` and `per_domain`. `CalibratedLOSOResult` keeps its v0.1
  positional order.
- **Examples.** Renamed after dataset, pipeline and regime (`team_metrics_rct_mdm_unlabelled_target.py`,
  `team_metrics_tsa_lr_calibrated.py`, `deap_tsa_lr_calibrated.py`); new `deap_rct_mdm_unlabelled_target.py` and
  `cogbci_rct_mdm_unlabelled_target.py` (COG-BCI 2021 competition release, one domain per session). Each runs a whole
  panel (MDM without domain adaptation, and the pipeline without LGC, with symmetric and with random LGC, each without
  and with UDN; seeds 42, 43 and 44; COG-BCI without symmetric LGC), optionally with separate adaptation and test
  parts of an unlabelled target, and reports balanced accuracy and recall per class. `csv_quickstart.py` gains
  `--udn` and an optional `session` column.
- **Tests.** UDN, domains, scores, example driver, and evaluation-label invariance extended to UDN and to several
  domains per subject, with new positive controls.
- **Reference environment.** `requirements-reference.txt` lists the exact versions of the reference environment,
  installed without dependency resolution (README, Installation).
- **Dependencies.** scikit-learn limited to `<1.8`: from 1.8, `Pipeline.predict` treats the `TLClassifier` step of
  PyRiemann 0.9 as not fitted, and `RCTMDM` fails.
- **Documentation.** README reorganised around the tool (UDN, domains, publications with the examples that run them,
  reproducing the evaluations); the corrected figures of the earlier papers moved to CORRECTIONS.md (with the filter
  settings of the Team Metrics evaluations) and the figures of additional configurations to VALIDATION.md; method,
  protocols and validation updated.

## 0.1.0 (2026-10-21)
First release of `lgc-toolkit` (import `lgctk`), superseding `lgc-rct` for new work.

- **LGC.** Symmetric neighbourhoods (`lgc_symmetric`, `symmetric_neighbourhoods`) and random neighbourhoods
  (`lgc_random`, `random_neighbourhoods`; mandatory seed, fresh generator per subject and call). Neighbourhoods never
  cross a recording segment; subject, segment and window-order metadata are mandatory and validated
  (`lgctk.validation`); data are never reordered; integer covariances are promoted to float64.
- **Pipelines.** `RCTMDM`: Riemannian re-centring with an unlabelled target and MDM fitted on the sources (FgMDM,
  which ignores sample weights in its discriminant step, is not used). `TSALR`: tangent space alignment with a
  labelled target calibration and logistic regression; test covariances enter no fit; fit seed and BLAS threads
  controlled.
- **Evaluation.** Leave-one-subject-out evaluators that alone hold the evaluation labels: `loso_unlabelled_target`
  and `loso_calibrated` (calibration/test partition per recorded segment, validated by `check_partition` before any
  fit; separate LGC of the target's parts through `target_covs`).
- **Preprocessing utilities** (optional): zero-phase Butterworth band-pass, sliding windows, Ledoit-Wolf covariances.
- **Testing utilities** (`lgctk.leakage`): fake-label schemes and recorders of the data reaching each fitted stage.
- **Tests** on synthetic data: LGC against a reference implementation, metadata and partition validation, label
  firewall, evaluation-label invariance with positive controls.
- **Examples.** A quick start from a generic CSV file (one row per sample: subject, segment, label, channels) with
  both evaluation routes; Team Metrics (unlabelled target; calibrated TSA-LR) and DEAP (stratified calibration/test
  split).
- **Corrections** of results obtained with `lgc-rct`: [CORRECTIONS.md](CORRECTIONS.md).
