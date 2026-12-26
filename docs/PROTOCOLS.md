# Evaluation protocols

Cross-subject transfer within each dataset (leave-one-subject-out). Each protocol is described by **what each stage
may access**.

## Segments and metadata
LGC averages each window with neighbours of the same **segment**, so segment boundaries define the context LGC may
use. They must be correct and independent of the labels.
- `subject_ids`, `segment_ids` and the window order (`window_index`) are **mandatory**. The package validates them,
  never infers segments from labels and never reorders data.
- Segment identifiers come from **acquisition metadata**: the recorded block or the trial. Receiving `segment_ids`
  does not prove that they are independent of the labels; computing them from `y` reintroduces label leakage.
- The identity of a segment is the pair (subject, segment); segments never cross subjects. Symmetric and random LGC
  draw neighbours from the window's own segment only.
- Window identifiers are unique: across the whole dataset for `loso_unlabelled_target`, within each subject for
  `loso_calibrated`.

## Domains (several sessions per participant)
`loso_unlabelled_target` accepts `domain_ids`, from acquisition metadata (e.g. participant x session). Folds stay
leave-one-subject-out; the domain only says which windows are re-centred together.
- For a target participant, each of its domains is evaluated in turn: the fit receives all windows of the other
  participants (with their own domains and labels) and the windows of that domain only. The other domains of the
  target never enter that fit.
- Each domain belongs to one participant; with `segment_ids`, no segment crosses domains. Identifiers are validated
  in their original types before any conversion to text (missing or empty values, and distinct identifiers that become
  equal as text, are rejected).
- Domains must not be built from labels: a domain per class would make the re-centring depend on the labels (the
  test suite includes this as a positive control).
- The calibrated evaluator keeps one domain per participant in this release.

## Target without labels (`RCTMDM` + `loso_unlabelled_target`)
<table>
<thead>
<tr><th>Stage</th><th>Source subjects</th><th>Target subject</th></tr>
</thead>
<tbody>
<tr><td>Segmentation, covariances, LGC</td><td colspan="2">signals + recorded segment IDs</td></tr>
<tr><td>Re-centring (RCT, unsupervised)</td><td>covariances</td><td>covariances of each target domain (no labels)</td></tr>
<tr><td>UDN (optional, <code>udn=True</code>)</td><td>re-centred covariances, one by one</td><td>re-centred covariances, one by one (not a fit)</td></tr>
<tr><td>Classifier fit (MDM)</td><td>covariances + labels</td><td><strong>not used for fitting</strong> (label firewall)</td></tr>
<tr><td>Classification</td><td>—</td><td>all target windows</td></tr>
<tr><td>Scoring</td><td>—</td><td>target labels, seen <strong>only</strong> by the evaluator</td></tr>
</tbody>
</table>

## Labelled target calibration (`TSALR` + `loso_calibrated`)
<table>
<thead>
<tr><th>Stage</th><th>Source subjects</th><th>Target calibration windows</th><th>Target test windows</th></tr>
</thead>
<tbody>
<tr><td>Segmentation, covariances, LGC</td><td>whole subject</td><td>calibration part only</td><td>test part only (offline: uses test covariances of the same segment; not a fit)</td></tr>
<tr><td>UDN (optional, <code>udn=True</code>)</td><td colspan="2">covariances, one by one</td><td>covariances, one by one (not a fit)</td></tr>
<tr><td>Tangent space, centring, scaling</td><td colspan="2">covariances</td><td rowspan="3"><strong>not used</strong></td></tr>
<tr><td>Rotation (supervised)</td><td colspan="2">covariances + labels</td></tr>
<tr><td>Classifier fit (logistic regression)</td><td colspan="2">covariances + labels</td></tr>
<tr><td>Classification</td><td>—</td><td>—</td><td>every test window</td></tr>
<tr><td>Scoring</td><td>—</td><td>—</td><td>test labels, seen <strong>only</strong> by the evaluator</td></tr>
</tbody>
</table>

### The partition is the user's decision
`partition` gives `"calibration"` or `"test"` for every window. It is part of the benchmark design, chosen by the
user before any evaluation, and is validated by `lgctk.validation.check_partition` before any fit:
- it is constant inside every recorded (subject, segment): a segment is never split between calibration and test;
- every evaluated target has at least one calibration segment and one test segment;
- window identifiers are unique within each subject.

The partition array covers every window, so subjects used only as sources also need valid values (`"calibration"` or
`"test"`); for them the values are not used, and only evaluated targets must have both sides.

Recommended practice, shown in the examples:
- **Partition from metadata when the design allows it** (e.g. Team Metrics: recorded blocks 1–6 calibrate, 7–8
  test).
- **A stratified partition is a benchmark construction.** Stratifying by class (e.g. DEAP: a quarter of each class's
  trials to test) uses the per-trial labels of the target, test trials included. It is done once, outside the
  classification pipeline, and then **frozen**: it is never recomputed, e.g. when an invariance test injects fake
  labels. Its seed is a separate parameter from the LGC seed and the TSA fit seed.
- **Transform the target's parts separately.** Apply LGC to the target's calibration windows and to its test windows
  in two separate calls and pass the result as `target_covs`, so that no neighbourhood mixes calibration with test
  (sources: LGC over the whole subject). With symmetric LGC both give the same matrices; with random LGC they do not
  (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md)).

The classification pipeline's guards use calibration and source labels only (every source and the calibration must have
the same class set); test labels never accept, exclude or configure a fold.

## Target without labels, separate adaptation and test parts (examples)
The unlabelled examples of Team Metrics and DEAP also evaluate with a partition of the target into an **adaptation**
part and a **test** part (`--evaluation adaptation-test`). The target's centre is learnt from the adaptation part
without labels and applied to the test part, which enters no fit; MDM is fitted on the labelled sources. The
adaptation labels are replaced by a constant placeholder before the evaluator, so no real label of that part reaches
the pipeline. It is built from the package pieces (`RCTMDM`, `loso_calibrated`) and is not a separate class of the
API.

| Stage | Source subjects | Target adaptation windows | Target test windows |
|---|---|---|---|
| Re-centring (RCT, unsupervised) | covariances | covariances (no labels) | **not used** (re-centred with the adaptation centre) |
| UDN (optional) | covariances, one by one | covariances, one by one | covariances, one by one (not a fit) |
| Classifier fit (MDM) | covariances + labels | weight 0, placeholder label | **not used** |
| Classification | — | — | every test window |
| Scoring | — | — | test labels, seen **only** by the evaluator |

## Label firewall
The evaluation labels are not passed to the classification pipelines at all; the design does not rely on sample or
domain weights to hide them.
- `lgc_symmetric`, `lgc_random` and `unit_determinant` have no labels argument.
- `RCTMDM.fit_predict` receives the labels of the source windows only. Target windows get a constant placeholder with
  domain weight 0, created inside the pipeline; MDM honours the weights. FgMDM, whose discriminant step ignores the
  sample weights, is not used.
- `TSALR.fit_predict` receives source and calibration labels and the test covariances without labels.
- The evaluators (`loso_unlabelled_target`, `loso_calibrated`) are the only components holding the evaluation labels.

The test suite checks this: see [REPRODUCIBILITY.md](REPRODUCIBILITY.md#tests).

## Limitations
- **Offline.** Symmetric and random neighbourhoods include future windows, and the band-pass filter of
  `lgctk.preprocessing` is zero phase (forward and backward). A causal use would need a past-only neighbourhood and a
  causal pipeline, which are not part of this release.
- **Block structure (Team Metrics).** Each recorded block holds a single experimental condition, so knowing the
  block boundaries already tells which windows share a condition. This is a property of the protocol, not a leak an
  invariance test can detect; state it when reporting LGC results on block-structured data.
- **DEAP.** Participants watched the same 40 videos; cross-subject results are transfer with shared stimuli, not
  generalisation to unseen videos.

## Validated configurations
| Dataset | Band | Configurations |
|---|---|---|
| Team Metrics (workload, 34 participants) | alpha, theta | RCT + MDM; symmetric LGC K=10 + RCT + MDM |
| DEAP (emotion, 32 participants), valence and arousal | beta (15–36 Hz) | RCT + MDM; symmetric LGC K=10 + RCT + MDM |
| Team Metrics | alpha | random LGC K=10 seed 42 + RCT + MDM |
| DEAP, valence and arousal | beta (15–36 Hz) | random LGC K=10 seed 42 + RCT + MDM |
| Team Metrics, blocks 1–6 calibrate, 7–8 test | alpha | TSA-LR; symmetric LGC K=10 + TSA-LR |
| DEAP, valence and arousal, frozen stratified split | beta (15–36 Hz) | TSA-LR; symmetric LGC K=10 + TSA-LR; random LGC K=10 seed 42 + TSA-LR |

The configurations added in v0.2 (UDN; several domains per participant; random LGC with seeds 43 and 44; the
adaptation/test evaluation; COG-BCI) were validated against their reference runs:
[VALIDATION.md](../VALIDATION.md#v02).

Evidence and scope of every row: [VALIDATION.md](../VALIDATION.md).

Window length 4 s, step 2 s, fs 128 Hz, 32 channels, Ledoit-Wolf covariances. DEAP: threshold rating ≥ 5, 3 s
baseline retained.
