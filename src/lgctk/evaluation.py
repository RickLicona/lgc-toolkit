"""Leave-one-subject-out evaluation with a label firewall.

The evaluator is the only component that holds evaluation labels and scores the predictions itself.

- :func:`loso_unlabelled_target`: for each target domain it hands the pipeline the covariances and domains of all
  other subjects and of the current target domain (with one domain per subject: of ALL subjects), plus the labels of
  the SOURCE windows.
- :func:`loso_calibrated`: for each target it hands the pipeline the labelled sources, the labelled CALIBRATION windows
  of the target and the target TEST covariances; the test labels stay here.
"""
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

from .validation import check_covariances, check_domains, check_identifiers, check_partition

FIT_ORDERS = ("sources_then_target", "as_given")
_MISSING = object()          # distinguishes an omitted constructor argument from an explicit None


@dataclass
class LOSOResult:
    """Per-window predictions (aligned with ``window_ids``) and scores.

    ``per_subject`` scores all predicted windows of each target subject together; ``per_domain`` scores each target
    domain (e.g. session) separately, and ``domain_ids`` gives the domain of each prediction. With one domain per
    subject (always the case in :func:`loso_calibrated`) both repeat the subject. Every score holds accuracy, balanced
    accuracy, macro F1 and, per class, its support, correct predictions and recall (see :func:`score`).

    Group summaries over seeds, sessions and subjects (e.g. averaging seeds within a session, then sessions within a
    subject) are left to the caller, who decides the hierarchy.
    """

    window_ids: np.ndarray
    subject_ids: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray
    per_subject: list = field(default_factory=list)
    domain_ids: np.ndarray = None
    per_domain: list = field(default_factory=list)

    @property
    def mean_accuracy(self):
        return float(np.mean([r["accuracy"] for r in self.per_subject]))

    @property
    def mean_balanced_accuracy(self):
        """Mean over target subjects of their balanced accuracy (all windows of a subject scored together).

        NaN if the balanced accuracy of any subject is NaN (no subject is silently left out).
        """
        return float(np.mean([r["balanced_accuracy"] for r in self.per_subject]))


@dataclass(init=False)
class CalibratedLOSOResult(LOSOResult):
    """:class:`LOSOResult` of the test windows plus, per target, the window IDs used as calibration.

    The constructor keeps the v0.1 positional order (``calibration_window_ids`` is the sixth argument); the fields added
    in v0.2, ``domain_ids`` and ``per_domain``, are keyword-only.
    """

    calibration_window_ids: dict = field(default_factory=dict)

    def __init__(self, window_ids, subject_ids, y_true, y_pred, per_subject=_MISSING, calibration_window_ids=_MISSING,
                 *, domain_ids=None, per_domain=_MISSING):
        self.window_ids, self.subject_ids, self.y_true, self.y_pred = window_ids, subject_ids, y_true, y_pred
        self.per_subject = [] if per_subject is _MISSING else per_subject        # omitted -> new empty container;
        self.calibration_window_ids = {} if calibration_window_ids is _MISSING else calibration_window_ids
        self.domain_ids = domain_ids                                              # an explicit value is kept as given
        self.per_domain = [] if per_domain is _MISSING else per_domain


def score(y_true, y_pred, classes=None):
    """Scores of one group of windows (a subject or a domain).

    ``accuracy``, ``balanced_accuracy`` and ``f1_macro`` as in v0.1 (balanced accuracy and macro F1 are NaN when the
    group holds a single true class). Per class, in the order of ``classes`` (default: the classes present in
    ``y_true``): ``support`` (true windows of the class), ``correct`` (of those, correctly predicted) and ``recall``
    (``correct / support``; NaN when the support is 0, never 0).
    """
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    out = dict(n=len(y_true), hits=int((y_true == y_pred).sum()), accuracy=float(np.mean(y_true == y_pred)))
    if len(np.unique(y_true)) > 1:
        out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
        out["f1_macro"] = float(f1_score(y_true, y_pred, average="macro"))
    else:
        out["balanced_accuracy"] = out["f1_macro"] = float("nan")
    classes = np.unique(y_true) if classes is None else np.asarray(classes).astype(int)
    support = {int(c): int((y_true == c).sum()) for c in classes}
    correct = {int(c): int(((y_true == c) & (y_pred == c)).sum()) for c in classes}
    out["support"], out["correct"] = support, correct
    out["recall"] = {c: (correct[c] / support[c] if support[c] else float("nan")) for c in support}
    return out


def loso_unlabelled_target(covs, subject_ids, labels, pipeline, *, window_ids, targets=None,
                           fit_order="sources_then_target", domain_ids=None, segment_ids=None):
    """Leave-one-subject-out evaluation, target unlabelled.

    Parameters
    ----------
    covs : ndarray, shape (n_windows, n_channels, n_channels)
        Window representations (e.g. after :func:`lgctk.lgc.lgc_symmetric`), subjects in contiguous runs.
    subject_ids : array-like of str, shape (n_windows,)
        Subject of each window: defines the folds. Also used as domain names when ``domain_ids`` is not given.
    labels : array-like of int, shape (n_windows,)
        Evaluation labels; only source labels are passed to ``pipeline``.
    pipeline : object with ``fit_predict(X, domains, target_domain, y_source)``
    window_ids : array-like, shape (n_windows,)
        Unique window identifiers, stored with the predictions (parity is checked by ID, never by row position).
    targets : iterable of str, optional
        Target subjects (default: every subject, in data order).
    fit_order : {"sources_then_target", "as_given"}
        Order in which windows enter each fit: the source windows in data order followed by the target windows, or
        the data order itself. Both are valid; they are kept because the reference producers used different orders
        and exact floating-point parity depends on it.
    domain_ids : array-like, shape (n_windows,), optional
        Alignment domain of each window, from acquisition metadata (e.g. subject x session). Each domain must belong
        to one subject (:func:`lgctk.validation.check_domains`). For a target subject ``p``, each of its domains ``d``
        is evaluated in turn, in order of appearance: the pipeline receives every window of the other subjects (with
        their own domains and labels) and the windows of ``d``; the other domains of ``p`` do not enter that fit.
        Default: one domain per subject (the v0.1 behaviour).
    segment_ids : array-like, shape (n_windows,), optional
        Only used with ``domain_ids``, to check that no (subject, segment) crosses domains.

    Returns
    -------
    LOSOResult
        Predictions of the target windows, grouped by target subject and, within it, by domain.
    """
    if fit_order not in FIT_ORDERS:
        raise ValueError(f"fit_order must be one of {FIT_ORDERS}")
    if domain_ids is not None:                                # validated on the ORIGINAL identifiers, before any
        n_raw = len(covs)                                     # conversion to text (the v0.1 path is unchanged)
        domains = check_domains(subject_ids, domain_ids, segment_ids)
        check_identifiers("window_ids", window_ids, n_raw)
    elif segment_ids is not None:
        raise ValueError("segment_ids is only used together with domain_ids")
    covs = np.asarray(covs)
    subject_ids = np.asarray(subject_ids).astype(str)
    labels = np.asarray(labels).astype(int)
    window_ids = np.asarray(window_ids)
    n = len(covs)
    if not (len(subject_ids) == len(labels) == len(window_ids) == n):
        raise ValueError("covs, subject_ids, labels and window_ids differ in length")
    if len(np.unique(window_ids)) != n:
        raise ValueError("window_ids must be unique")
    if domain_ids is None:
        domains = subject_ids
    order_subjects = list(dict.fromkeys(subject_ids.tolist()))
    targets = order_subjects if targets is None else [str(t) for t in targets]
    if domain_ids is not None and len(set(targets)) != len(targets):
        raise ValueError("targets contains duplicates")

    classes = np.unique(labels)                                # fixed class order for per-class scores
    rows_ids, rows_subj, rows_dom, rows_true, rows_pred, per_subject, per_domain = [], [], [], [], [], [], []
    for t in targets:
        is_p = subject_ids == t
        if not is_p.any():
            raise ValueError(f"target {t!r} has no windows")
        subj_true, subj_pred = [], []
        for d in dict.fromkeys(domains[is_p].tolist()):
            sub = np.flatnonzero(~is_p | (domains == d))     # other subjects + this domain of the target
            is_t = domains[sub] == d
            if fit_order == "sources_then_target":
                order = sub[np.r_[np.flatnonzero(~is_t), np.flatnonzero(is_t)]]
            else:
                order = sub
            src_in_order = domains[order] != d
            y_source = labels[order][src_in_order]            # source labels only (label firewall)
            y_hat = np.asarray(pipeline.fit_predict(covs[order], domains[order], d, y_source)).astype(int)
            tgt_rows = order[~src_in_order]                   # target rows, in the order the pipeline saw them
            if len(y_hat) != len(tgt_rows):
                raise RuntimeError(f"pipeline returned {len(y_hat)} predictions for {len(tgt_rows)} target windows")
            y_true = labels[tgt_rows]                         # evaluator only
            per_domain.append(dict(target=t, domain=d, **score(y_true, y_hat, classes)))
            subj_true.append(y_true)
            subj_pred.append(y_hat)
            rows_ids.append(window_ids[tgt_rows])
            rows_subj.append(subject_ids[tgt_rows])
            rows_dom.append(domains[tgt_rows])
            rows_true.append(y_true)
            rows_pred.append(y_hat)
        per_subject.append(dict(target=t, **score(np.concatenate(subj_true), np.concatenate(subj_pred), classes)))
    return LOSOResult(window_ids=np.concatenate(rows_ids), subject_ids=np.concatenate(rows_subj),
                      y_true=np.concatenate(rows_true), y_pred=np.concatenate(rows_pred), per_subject=per_subject,
                      domain_ids=np.concatenate(rows_dom), per_domain=per_domain)


def loso_calibrated(covs, subject_ids, labels, partition, pipeline, *, segment_ids, window_index, window_ids,
                    target_covs=None, targets=None):
    """Leave-one-subject-out evaluation with a labelled calibration part of each target.

    For each target subject: all windows of the other subjects are sources (with labels, in data order); the target's
    windows marked ``"calibration"`` enter the fit with their labels; the windows marked ``"test"`` are predicted
    without labels and scored here.

    Parameters
    ----------
    covs : ndarray, shape (n_windows, n_channels, n_channels)
        Representation of every window as a SOURCE (e.g. after LGC over each whole subject).
    subject_ids : array-like of str, shape (n_windows,)
    labels : array-like of int, shape (n_windows,)
        Only source and calibration labels are passed to ``pipeline``; test labels are used for scoring only.
    partition : array-like of str, shape (n_windows,)
        ``"calibration"`` or ``"test"`` per window, used when that window's subject is the target. Chosen by the user
        (benchmark design), constant inside every recorded segment; validated by
        :func:`lgctk.validation.check_partition` before any fit.
    pipeline : object with ``fit_predict(X_source, y_source, source_domains, X_calib, y_calib, X_test, target_domain)``
    segment_ids, window_index : array-like, shape (n_windows,)
        Acquisition metadata (see :func:`lgctk.validation.segment_runs`).
    window_ids : array-like, shape (n_windows,)
        Window identifiers, unique within each subject; stored with the predictions.
    target_covs : ndarray, optional, same shape as ``covs``
        Representation of every window when its subject is the TARGET (default: ``covs``). Needed when the target's
        calibration and test parts are transformed separately, e.g. random LGC applied per partition. Rows are selected
        with the same masks as ``covs``: the caller is responsible for building it in the same window order.
    targets : iterable of str, optional
        Target subjects (default: every subject, in data order).
    """
    covs = check_covariances(covs)
    subject_ids = np.asarray(subject_ids).astype(str)
    labels = np.asarray(labels).astype(int)
    window_ids = np.asarray(window_ids)
    n = len(covs)
    if not (len(subject_ids) == len(labels) == len(window_ids) == n):
        raise ValueError("covs, subject_ids, labels and window_ids differ in length")
    keys = list(zip(subject_ids.tolist(), window_ids.tolist()))
    if len(set(keys)) != n:
        raise ValueError("window_ids must be unique within each subject")
    order_subjects = list(dict.fromkeys(subject_ids.tolist()))
    targets = order_subjects if targets is None else [str(t) for t in targets]
    part = check_partition(subject_ids, segment_ids, window_index, partition, targets=targets)   # before any fit
    if target_covs is None:
        target_covs = covs
    else:
        target_covs = check_covariances(target_covs)
        if target_covs.shape != covs.shape:
            raise ValueError(f"target_covs has shape {target_covs.shape}, expected {covs.shape}")

    classes = np.unique(labels)                                # fixed class order for per-class scores
    rows_ids, rows_subj, rows_true, rows_pred, per_subject, per_domain, cal_ids = [], [], [], [], [], [], {}
    for t in targets:
        is_t = subject_ids == t
        src = ~is_t
        cal = is_t & (part == "calibration")
        test = is_t & (part == "test")
        if set(window_ids[cal].tolist()) & set(window_ids[test].tolist()):
            raise RuntimeError(f"target {t!r}: calibration and test window IDs overlap")
        y_hat = np.asarray(pipeline.fit_predict(covs[src], labels[src], subject_ids[src], target_covs[cal],
                                                labels[cal], target_covs[test], t)).astype(int)
        if len(y_hat) != int(test.sum()):
            raise RuntimeError(f"pipeline returned {len(y_hat)} predictions for {int(test.sum())} test windows")
        y_true = labels[test]                                 # evaluator only
        scores = score(y_true, y_hat, classes)
        per_subject.append(dict(target=t, n_calibration=int(cal.sum()), **scores))
        per_domain.append(dict(target=t, domain=t, n_calibration=int(cal.sum()), **scores))
        cal_ids[t] = window_ids[cal]
        rows_ids.append(window_ids[test])
        rows_subj.append(subject_ids[test])
        rows_true.append(y_true)
        rows_pred.append(y_hat)
    return CalibratedLOSOResult(window_ids=np.concatenate(rows_ids), subject_ids=np.concatenate(rows_subj),
                                y_true=np.concatenate(rows_true), y_pred=np.concatenate(rows_pred),
                                per_subject=per_subject, calibration_window_ids=cal_ids,
                                domain_ids=np.concatenate(rows_subj), per_domain=per_domain)
