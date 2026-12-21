"""Shared driver of the dataset examples (not part of the package API).

The dataset examples build covariances and per-window metadata; this module runs the rows of a panel on them:

- configurations: MDM without domain adaptation (reference), and the domain-adaptation pipeline without LGC, with
  symmetric LGC and with random LGC, each without and with UDN. Random LGC runs once per seed; the other rows once;
- evaluation routes: ``unlabelled`` (every target window re-centred without labels and predicted),
  ``adaptation-test`` (the target centre is learnt without labels from an adaptation part and applied to a separate
  test part) and ``calibrated`` (TSA-LR with labelled target calibration and a separate test part);
- outputs: predictions per window ID, scores per realisation (configuration, seed, target, domain) and a summary in
  which metrics are averaged over seeds within each domain, then over the domains (sessions) of each target subject,
  then reported as mean and sample standard deviation across subjects.

These are choices of the examples, not requirements of the package.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from lgctk import RCTMDM, TSALR, lgc_random, lgc_symmetric, loso_calibrated, loso_unlabelled_target
from lgctk.evaluation import score

from _mdm_reference import CalibratedPanelMDM, UnlabelledTargetMDM

PLACEHOLDER = 0          # constant label handed to the evaluator for the target's adaptation windows (never the truth)
SEEDS = (42, 43, 44)

UNLABELLED_CONFIGS = {
    "MDM": dict(mdm=True),
    "RCT+MDM": dict(lgc="none", udn=False),
    "RCT+UDN+MDM": dict(lgc="none", udn=True),
    "LGC-sym+RCT+MDM": dict(lgc="symmetric", udn=False),
    "LGC-sym+RCT+UDN+MDM": dict(lgc="symmetric", udn=True),
    "LGC-rand+RCT+MDM": dict(lgc="random", udn=False),
    "LGC-rand+RCT+UDN+MDM": dict(lgc="random", udn=True),
}
CALIBRATED_CONFIGS = {
    "MDM": dict(mdm=True),
    "TSA-LR": dict(lgc="none", udn=False),
    "UDN+TSA-LR": dict(lgc="none", udn=True),
    "LGC-sym+TSA-LR": dict(lgc="symmetric", udn=False),
    "LGC-sym+UDN+TSA-LR": dict(lgc="symmetric", udn=True),
    "LGC-rand+TSA-LR": dict(lgc="random", udn=False),
    "LGC-rand+UDN+TSA-LR": dict(lgc="random", udn=True),
}


# ---- LGC ------------------------------------------------------------------------------------------------------------
def apply_lgc(covs, subj, seg, pos, kind, half_window, seed=None, segment_seed=None):
    """LGC over the given windows. ``segment_seed(subject, segment, seed)``, if given, makes random LGC draw each
    (subject, segment) with its own derived seed (one call per segment) instead of one generator per subject."""
    if kind == "none":
        return np.asarray(covs).copy()
    if kind == "symmetric":
        return lgc_symmetric(covs, subj, seg, pos, half_window=half_window)
    if kind != "random":
        raise ValueError(kind)
    if segment_seed is None:
        return lgc_random(covs, subj, seg, pos, half_window=half_window, seed=seed)
    out = np.empty_like(np.asarray(covs))
    keys = pd.Series(list(zip(subj.tolist(), seg.tolist())))
    for (s, g), idx in keys.groupby(keys, sort=False).indices.items():
        out[idx] = lgc_random(covs[idx], subj[idx], seg[idx], pos[idx], half_window=half_window,
                              seed=segment_seed(s, g, seed))
    return out


def target_representation(covs, subj, seg, pos, partition, kind, half_window, seed=None, scope="partition",
                          segment_seed=None):
    """Representation of every window when its subject is the target. ``scope="partition"``: LGC applied separately
    to the calibration (adaptation) part and to the test part, so that no neighbourhood or random stream mixes them.
    ``scope="subject"``: the same whole-subject LGC as for the sources. For symmetric LGC both coincide, because
    neighbourhoods never leave a segment and the partition never splits one; for random LGC they draw differently."""
    if scope == "subject" or kind == "none":
        return apply_lgc(covs, subj, seg, pos, kind, half_window, seed, segment_seed)
    if scope != "partition":
        raise ValueError(scope)
    out = np.empty_like(np.asarray(covs))
    for part in ("calibration", "test"):
        m = partition == part
        out[m] = apply_lgc(covs[m], subj[m], seg[m], pos[m], kind, half_window, seed, segment_seed)
    return out


# ---- evaluation routes ----------------------------------------------------------------------------------------------
class AdaptationRCTMDM:
    """RCT + [UDN] + MDM with separate target adaptation and test parts.

    Each source domain and the target's ADAPTATION part are re-centred to their own Riemannian means; MDM is fitted on
    the labelled sources (the adaptation windows enter with weight 0 and no label of theirs is used); the TEST windows
    are re-centred with the centre learnt from the adaptation part, normalised if ``udn``, and predicted. The test
    windows enter no fit. ``y_calib`` (adaptation labels) is ignored; the driver also hands placeholders only.
    """

    def __init__(self, udn=False):
        self.udn = udn

    def fit_predict(self, X_source, y_source, source_domains, X_calib, y_calib, X_test, target_domain):
        t = str(target_domain)
        X = np.concatenate([np.asarray(X_source), np.asarray(X_calib)])
        domains = np.r_[np.asarray(source_domains).astype(str), np.full(len(X_calib), t)]
        self.model_ = RCTMDM(udn=self.udn)
        self.model_.fit_predict(X, domains, t, y_source)
        return np.asarray(self.model_.pipeline_.predict(np.asarray(X_test))).astype(int)


class WhiteningRCTMDM:
    """RCT + [UDN] + MDM with separate target adaptation and test parts, computed step by step (the sequence of the
    DEAP reference run, kept literally for exact parity).

    Each source subject is re-centred by ``Whitening(metric="riemann")`` fitted on its own windows (uniform weights);
    the target's whitening is fitted on its ADAPTATION part in float64 and applied to its TEST part, whose output is
    symmetrised; with ``udn`` both are normalised (``unit_determinant``); MDM is fitted on the re-centred sources only,
    with one BLAS thread, and predicts the test part. ``y_calib`` (adaptation labels) is ignored; the driver also hands
    placeholders only. The test windows enter no fit.
    """

    def __init__(self, udn=False):
        self.udn = udn

    def fit_predict(self, X_source, y_source, source_domains, X_calib, y_calib, X_test, target_domain):
        from pyriemann.classification import MDM
        from pyriemann.preprocessing import Whitening
        from threadpoolctl import threadpool_limits
        from lgctk import unit_determinant
        from lgctk.pipelines import MDM_METRIC
        X_source, domains = np.asarray(X_source), np.asarray(source_domains).astype(str)
        parts = []
        for d in dict.fromkeys(domains.tolist()):                  # sources are contiguous per subject
            Xd = X_source[domains == d]
            parts.append(Whitening(metric="riemann").fit(Xd, sample_weight=np.ones(len(Xd)) / len(Xd)).transform(Xd))
        X_rc = np.concatenate(parts)
        self.target_whitening_ = Whitening(metric="riemann").fit(np.asarray(X_calib, dtype=np.float64))
        X_t = self.target_whitening_.transform(np.asarray(X_test, dtype=np.float64))
        X_t = 0.5 * (X_t + np.swapaxes(X_t, -1, -2))
        if self.udn:
            X_rc, X_t = unit_determinant(X_rc), unit_determinant(X_t)
        with threadpool_limits(limits=1):
            self.estimator_ = MDM(metric=MDM_METRIC, n_jobs=1).fit(X_rc, np.asarray(y_source).astype(int))
            return np.asarray(self.estimator_.predict(X_t)).astype(int)


ADAPTATION_ADAPTERS = {"pipeline": AdaptationRCTMDM, "whitening": WhiteningRCTMDM}


def _frame(res, config, seed):
    domains = res.subject_ids if res.domain_ids is None else res.domain_ids
    return pd.DataFrame({"config": config, "seed": seed, "target": res.subject_ids, "domain": domains,
                         "window_id": res.window_ids, "y_true": res.y_true, "y_pred": res.y_pred})


def run_unlabelled(X, subj, y, ids, *, mdm=False, udn=False, fit_order="sources_then_target", targets=None,
                   domain_ids=None, segment_ids=None, config="", seed="none"):
    pipe = UnlabelledTargetMDM() if mdm else RCTMDM(udn=udn)
    res = loso_unlabelled_target(X, subj, y, pipe, window_ids=ids, targets=targets, fit_order=fit_order,
                                 domain_ids=domain_ids, segment_ids=segment_ids)
    return _frame(res, config, seed)


def _per_target_placeholder(X_src, X_tgt, subj, y, partition, seg, pos, ids, make_pipeline, targets):
    """loso_calibrated one target at a time, with the target's calibration (adaptation) labels replaced by a constant
    placeholder BEFORE the evaluator, so that no real label of that part can reach the pipeline."""
    frames = []
    for t in targets:
        lab = np.asarray(y).astype(int).copy()
        lab[(subj == t) & (partition == "calibration")] = PLACEHOLDER
        res = loso_calibrated(X_src, subj, lab, partition, make_pipeline(), segment_ids=seg, window_index=pos,
                              window_ids=ids, target_covs=X_tgt, targets=[t])
        frames.append(res)
    return frames


def run_adaptation_test(X_src, X_tgt, subj, y, partition, seg, pos, ids, *, mdm=False, udn=False, targets=None,
                        config="", seed="none", adapter="pipeline"):
    """``adapter="pipeline"``: :class:`AdaptationRCTMDM` (the package's RCTMDM); ``"whitening"``:
    :class:`WhiteningRCTMDM` (step-by-step sequence). Both learn the target centre from the adaptation part only."""
    targets = list(dict.fromkeys(subj.tolist())) if targets is None else targets
    make = CalibratedPanelMDM if mdm else (lambda: ADAPTATION_ADAPTERS[adapter](udn=udn))
    results = _per_target_placeholder(X_src, X_tgt, subj, y, partition, seg, pos, ids, make, targets)
    return pd.concat([_frame(r, config, seed) for r in results], ignore_index=True)


def run_calibrated(X_src, X_tgt, subj, y, partition, seg, pos, ids, *, mdm=False, udn=False, targets=None,
                   config="", seed="none"):
    if mdm:                         # the MDM reference uses no calibration: placeholders, as for adaptation
        return run_adaptation_test(X_src, X_tgt, subj, y, partition, seg, pos, ids, mdm=True, targets=targets,
                                   config=config, seed=seed)
    res = loso_calibrated(X_src, subj, y, partition, TSALR(udn=udn), segment_ids=seg, window_index=pos,
                          window_ids=ids, target_covs=X_tgt, targets=targets)
    return _frame(res, config, seed)


# ---- panels ---------------------------------------------------------------------------------------------------------
def run_panel(route, configs, data, *, half_window=10, seeds=SEEDS, targets=None, fit_order="sources_then_target",
              target_scope="partition", segment_seed=None, adapter="pipeline", log=print):
    """Run every configuration of ``configs`` (names -> specs) on ``data`` and return the predictions.

    ``data``: dict with ``covs``, ``subj``, ``seg``, ``pos``, ``y``, ``ids`` and, depending on the route,
    ``partition`` ("calibration"/"test", from acquisition metadata or a frozen benchmark design) and ``domains``.
    ``route``: "unlabelled", "adaptation-test" or "calibrated".
    """
    covs, subj, seg, pos, y, ids = (data[k] for k in ("covs", "subj", "seg", "pos", "y", "ids"))
    frames, cache = [], {}
    for name, spec in configs.items():
        kind = "none" if spec.get("mdm") else spec["lgc"]
        for seed in (seeds if kind == "random" else (None,)):
            key = (kind, seed)
            if key not in cache:
                X_src = apply_lgc(covs, subj, seg, pos, kind, half_window, seed, segment_seed)
                X_tgt = None
                if route != "unlabelled":
                    X_tgt = X_src if target_scope == "subject" else target_representation(
                        covs, subj, seg, pos, data["partition"], kind, half_window, seed, target_scope, segment_seed)
                cache = {key: (X_src, X_tgt)}           # one representation in memory at a time
            X_src, X_tgt = cache[key]
            tag = "none" if seed is None else str(seed)
            common = dict(mdm=bool(spec.get("mdm")), udn=bool(spec.get("udn")), targets=targets, config=name, seed=tag)
            if route == "unlabelled":
                frames.append(run_unlabelled(X_src, subj, y, ids, fit_order=fit_order, domain_ids=data.get("domains"),
                                             segment_ids=seg if data.get("domains") is not None else None, **common))
            elif route == "adaptation-test":
                frames.append(run_adaptation_test(X_src, X_tgt, subj, y, data["partition"], seg, pos, ids,
                                                  adapter=adapter, **common))
            elif route == "calibrated":
                frames.append(run_calibrated(X_src, X_tgt, subj, y, data["partition"], seg, pos, ids, **common))
            else:
                raise ValueError(route)
            log(f"  {name} seed={tag}: done")
    return pd.concat(frames, ignore_index=True)


# ---- scores and summary ---------------------------------------------------------------------------------------------
def realisation_scores(pred, classes=None):
    """One row per (configuration, seed, target, domain): accuracy, balanced accuracy, macro F1 and, per class, support,
    correct predictions and recall."""
    classes = np.unique(pred["y_true"]) if classes is None else np.asarray(classes)
    rows = []
    for (config, seed, target, domain), g in pred.groupby(["config", "seed", "target", "domain"], sort=False):
        s = score(g["y_true"].to_numpy(), g["y_pred"].to_numpy(), classes)
        row = dict(config=config, seed=seed, target=target, domain=domain, n=s["n"], accuracy=s["accuracy"],
                   balanced_accuracy=s["balanced_accuracy"], f1_macro=s["f1_macro"])
        for c in s["recall"]:
            row.update({f"recall_{c}": s["recall"][c], f"support_{c}": s["support"][c],
                        f"correct_{c}": s["correct"][c]})
        rows.append(row)
    return pd.DataFrame(rows)


def summary(scores):
    """Seeds averaged within each domain, then domains within each target subject; per configuration, mean and sample
    standard deviation (ddof=1) across subjects. NaN is never skipped."""
    metrics = ["balanced_accuracy", "accuracy"] + sorted(c for c in scores.columns if c.startswith("recall_"))
    order = list(dict.fromkeys(scores["config"]))
    per_domain = scores.groupby(["config", "target", "domain"], sort=False)[metrics].agg(lambda v: v.mean(skipna=False))
    per_subject = per_domain.groupby(["config", "target"], sort=False)[metrics].agg(lambda v: v.mean(skipna=False))
    rows = []
    for config in order:
        g = per_subject.loc[config]
        row = dict(config=config, n_subjects=len(g))
        for m in metrics:
            row[f"{m}_mean"] = float(g[m].mean(skipna=False))
            row[f"{m}_sd"] = float(g[m].std(ddof=1, skipna=False)) if len(g) > 1 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows), per_subject.reset_index()


def finish(pred, out=None, classes=None):
    """Scores, summary, optional files and a printed table (percentages)."""
    scores = realisation_scores(pred, classes)
    table, per_subject = summary(scores)
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        pred.to_csv(out / "predictions.csv.gz", index=False)
        scores.to_csv(out / "scores_per_realisation.csv", index=False)
        per_subject.to_csv(out / "scores_per_subject.csv", index=False)
        table.to_csv(out / "summary.csv", index=False)
    show = pd.DataFrame({"config": table["config"], "n": table["n_subjects"]})
    for m in [c[:-5] for c in table.columns if c.endswith("_mean")]:
        show[m] = [f"{100 * a:.2f} ± {100 * b:.2f}" for a, b in zip(table[f"{m}_mean"], table[f"{m}_sd"])]
    print(show.to_string(index=False))
    return table


def add_panel_arguments(ap, configs, *, seeds=SEEDS, half_window=10):
    ap.add_argument("--configs", nargs="+", choices=list(configs), default=list(configs),
                    help="rows to run (default: the whole panel)")
    ap.add_argument("--half-window", type=int, default=half_window, help="LGC radius K in windows")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(seeds), help="seeds of random LGC (one run each)")
    ap.add_argument("--out", help="folder for predictions, scores and summary (optional)")
