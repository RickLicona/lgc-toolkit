# Corrections

Corrections of results obtained with the earlier implementation, `lgc-rct`. Updating this repository does not amend
the published proceedings.

Publications concerned:
- NAT 2026: Licona-Muñoz, R., Guetschel, P., Bruin, J., Yilmaz, E., & Brouwer, A.-M. (2026). Local Geometric
  Consistency for Cross-Subject Riemannian Transfer Learning. In M. Klug & T. Zander (Eds.), *Proceedings of the Fifth
  Neuroadaptive Technology Conference (NAT'26)* (pp. 88–91). BTU open. DOI of the proceedings volume:
  https://doi.org/10.26127/BTUOPEN-7514.
- IEEE MetroXRAINE 2026: Licona-Muñoz, R., Guetschel, P., & Stieglitz, T. (2026). Cross-Subject EEG Emotion
  Classification Using Local Geometric Consistency and Riemannian Transfer Learning. In *2026 IEEE International
  Conference on Metrology for eXtended Reality, Artificial Intelligence and Neural Engineering (MetroXRAINE)*
  (pp. 660–665). Chemnitz, Germany. https://doi.org/10.1109/MetroXRAINE70721.2026.11808065

## What went wrong
Two independent routes allowed evaluation-target labels to influence the original pipelines of `lgc-rct`:

1. **FgMDM and sample weights (L1).** In the transductive RCT/FgMDM and LGC-RCT/FgMDM evaluations, assigning zero
   target sample weights did not exclude target labels from FgMDM's internal discriminant fitting step (FGDA uses a
   linear discriminant analysis that does not receive the sample weights) in the implementation used.
2. **Label-inferred segment boundaries (L2).** The DEAP LGC evaluation inferred LGC segment boundaries from the
   true target labels (`infer_blocks_from_labels`), allowing those labels to influence the covariance representation
   before classification. The function is generic: any caller using that route would be affected.

The second issue applies to LGC with K > 0 in the DEAP implementation; it does not apply to RCT with K = 0 or to the
Team Metrics experiments, which use recorded block boundaries. Source-only baselines that excluded target samples from
fitting are outside these two mechanisms. The relative contributions of the two mechanisms have not been isolated.

## Affected published results (mean accuracy across subjects, %)
| Paper | Configuration | Published | Corrected | Notes |
|---|---|---|---|---|
| NAT 2026 (Team Metrics) | RCT, alpha / theta | 57.74 / 57.94 | 53.44 / 51.89 | Also includes the filtering correction (fs = 128 Hz); not attributable to L1 alone |
| NAT 2026 | LGC-RCT K10, alpha / theta | 77.73 / 73.91 | 56.85 / 54.61 | Same caveat |
| IEEE MetroXRAINE 2026 (DEAP) | LGC-RCT K10, valence / arousal | 79.52 / 75.51 | 55.70 / 51.00 | L1 + L2 |
| IEEE MetroXRAINE 2026 | RCT, valence / arousal | 64.74 / 62.17 | 54.19 / 50.53 | L1 |

Other papers are not covered by this table.

## Corrected results
Mean accuracy (%) ± standard deviation across subjects, leave-one-subject-out, every subject as target, target without
labels (`loso_unlabelled_target`, `RCTMDM`, UDN disabled). Windows of 4 s with a 2 s step at 128 Hz, Ledoit-Wolf
covariances, LGC K = 10. Highest mean per column in bold. lgc-toolkit v0.1 reproduces the predicted classes behind every
figure window by window in the registered environment; the regression with v0.2 is recorded in
[VALIDATION.md](VALIDATION.md#v02).

**NAT 2026, Team Metrics** (TNO; mental workload, 34 participants, binary; alpha 8–13 Hz, theta 4–7 Hz):

| Method | Team Metrics, alpha | Team Metrics, theta |
|---|:---:|:---:|
| RCT + MDM | 53.44 ± 4.52 | 51.89 ± 2.70 |
| LGC (symmetric) + RCT + MDM | **56.85 ± 10.19** | **54.61 ± 6.97** |

**IEEE MetroXRAINE 2026, DEAP** (valence or arousal, rating ≥ 5; 32 participants; 15–36 Hz):

| Method | DEAP, valence | DEAP, arousal |
|---|:---:|:---:|
| RCT + MDM | 54.19 ± 8.44 | 50.53 ± 6.05 |
| LGC (symmetric) + RCT + MDM | **55.70 ± 9.89** | **51.00 ± 6.55** |

Run them with `examples/team_metrics_rct_mdm_unlabelled_target.py` and `examples/deap_rct_mdm_unlabelled_target.py`
(`--configs RCT+MDM LGC-sym+RCT+MDM`).

## Filter settings of the Team Metrics evaluations (NAT 2026)
Two further differences concern the band-pass filter. They are independent of L1 and L2 and of each other.

1. **Sampling rate of the filter.** In the published run the band-pass filter was designed with a default sampling
   rate of 256 Hz while the signals were sampled at 128 Hz, which halves the design frequencies (for example, the
   alpha band 8–13 Hz was designed as 4–6.5 Hz; design frequencies, not measured −3 dB cut-offs). The corrected results
   use 128 Hz. This is why the change of the Team Metrics figures is not attributable to L1 alone.
2. **Bands stated in the text.** The NAT 2026 abstract states alpha 8–12 Hz and theta 4–8 Hz; the implementation, in
   the published and in the corrected runs, uses band edges of 8–13 Hz (alpha) and 4–7 Hz (theta). The corrected
   figures above use the implemented bands.

## How the corrected pipelines are protected
- MDM (which honours sample weights) replaces FgMDM; segments come from recording/trial metadata only.
- Label firewall by construction in this package: evaluation labels never reach the classification pipelines
  ([docs/PROTOCOLS.md](docs/PROTOCOLS.md#label-firewall)).
- Evaluation-label invariance tests with positive controls ([docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md#tests)).
