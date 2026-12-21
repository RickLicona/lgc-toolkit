"""Per-group scores: accuracy, balanced accuracy, macro F1 and per-class support, correct and recall."""
import unittest

import numpy as np
from sklearn.metrics import balanced_accuracy_score, recall_score

from lgctk import RCTMDM, TSALR, CalibratedLOSOResult, LOSOResult, lgc_symmetric, loso_calibrated, loso_unlabelled_target
from lgctk.evaluation import score

from synthetic import CAL_BLOCKS, K, featurize, make_recordings
from test_domains import multisession


class TestScore(unittest.TestCase):
    def test_manual_confusion_counts(self):
        y_true = [0, 0, 0, 1, 1]
        y_pred = [0, 1, 0, 1, 0]
        s = score(y_true, y_pred, classes=[0, 1])
        self.assertEqual(s["support"], {0: 3, 1: 2})
        self.assertEqual(s["correct"], {0: 2, 1: 1})
        self.assertAlmostEqual(s["recall"][0], 2 / 3)
        self.assertAlmostEqual(s["recall"][1], 1 / 2)
        self.assertAlmostEqual(s["balanced_accuracy"], (2 / 3 + 1 / 2) / 2)
        self.assertEqual((s["n"], s["hits"]), (5, 3))

    def test_matches_sklearn(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            y_true, y_pred = rng.integers(0, 3, 50), rng.integers(0, 3, 50)
            s = score(y_true, y_pred, classes=[0, 1, 2])
            ref = recall_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=np.nan)
            np.testing.assert_allclose([s["recall"][c] for c in (0, 1, 2)], ref)
            self.assertAlmostEqual(s["balanced_accuracy"], balanced_accuracy_score(y_true, y_pred))

    def test_class_without_support(self):
        s = score([0, 0, 0], [0, 1, 0], classes=[0, 1])
        self.assertEqual(s["support"][1], 0)
        self.assertEqual(s["correct"][1], 0)
        self.assertTrue(np.isnan(s["recall"][1]))
        self.assertTrue(np.isnan(s["balanced_accuracy"]))       # historical behaviour kept
        self.assertEqual(list(s["recall"]), [0, 1])              # explicit, stable class order

    def test_default_classes_are_those_present(self):
        self.assertEqual(list(score([1, 1, 0], [1, 0, 0])["recall"]), [0, 1])

    def test_mean_balanced_accuracy_does_not_hide_nan(self):
        res = LOSOResult(window_ids=np.arange(2), subject_ids=np.array(["a", "b"]), y_true=np.zeros(2),
                         y_pred=np.zeros(2), per_subject=[dict(balanced_accuracy=0.6), dict(balanced_accuracy=np.nan)])
        self.assertTrue(np.isnan(res.mean_balanced_accuracy))
        res.per_subject[1]["balanced_accuracy"] = 0.8
        self.assertAlmostEqual(res.mean_balanced_accuracy, 0.7)


class TestResultConstructors(unittest.TestCase):
    """Codex 83, H2: the v0.1 positional order of CalibratedLOSOResult is kept; v0.2 fields are keyword-only."""

    def test_calibrated_six_positional_arguments(self):
        cal = {"subject_01": np.array(["w1"])}
        r = CalibratedLOSOResult(np.arange(2), np.array(["a", "a"]), np.zeros(2), np.zeros(2), [dict(n=2)], cal)
        self.assertIs(r.calibration_window_ids, cal)
        self.assertIsNone(r.domain_ids)
        self.assertEqual(r.per_domain, [])
        with self.assertRaises(TypeError):
            CalibratedLOSOResult(np.arange(2), np.array(["a", "a"]), np.zeros(2), np.zeros(2), [], cal, None)

    def test_calibrated_by_name_and_defaults_not_shared(self):
        r = CalibratedLOSOResult(window_ids=np.arange(1), subject_ids=np.array(["a"]), y_true=np.zeros(1),
                                 y_pred=np.zeros(1), domain_ids=np.array(["a"]), per_domain=[dict(domain="a")])
        self.assertEqual(r.per_domain, [dict(domain="a")])
        a = CalibratedLOSOResult(np.arange(1), np.array(["a"]), np.zeros(1), np.zeros(1))
        b = CalibratedLOSOResult(np.arange(1), np.array(["a"]), np.zeros(1), np.zeros(1))
        a.per_subject.append(1)
        a.per_domain.append(1)
        a.calibration_window_ids["x"] = 1
        self.assertEqual((b.per_subject, b.per_domain, b.calibration_window_ids), ([], [], {}))

    def test_losoresult_five_positional_arguments_unchanged(self):
        r = LOSOResult(np.arange(1), np.array(["a"]), np.zeros(1), np.zeros(1), [dict(n=1)])
        self.assertEqual(r.per_subject, [dict(n=1)])
        self.assertIsNone(r.domain_ids)


class TestEvaluatorScores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        covs, subj, seg, widx, wid, y = featurize(make_recordings())
        cls.X = lgc_symmetric(covs, subj, seg, widx, half_window=K)
        cls.subj, cls.seg, cls.widx, cls.wid, cls.y = subj, seg, widx, wid, y

    def check_groups(self, res, key, rows, groups):
        for r in rows:
            m = groups == r[key]
            yt, yp = res.y_true[m], res.y_pred[m]
            self.assertEqual(r["n"], int(m.sum()))
            self.assertEqual(r["support"], {c: int((yt == c).sum()) for c in (0, 1)})
            self.assertAlmostEqual(r["balanced_accuracy"], balanced_accuracy_score(yt, yp))
            ref = recall_score(yt, yp, labels=[0, 1], average=None)
            np.testing.assert_allclose([r["recall"][0], r["recall"][1]], ref)

    def test_unlabelled_target(self):
        res = loso_unlabelled_target(self.X, self.subj, self.y, RCTMDM(), window_ids=self.wid)
        self.check_groups(res, "target", res.per_subject, res.subject_ids)
        self.assertAlmostEqual(res.mean_balanced_accuracy, np.mean([r["balanced_accuracy"] for r in res.per_subject]))

    def test_calibrated_per_domain_is_the_subject(self):
        part = np.where(np.isin(self.seg, CAL_BLOCKS), "calibration", "test")
        res = loso_calibrated(self.X, self.subj, self.y, part, TSALR(), segment_ids=self.seg,
                              window_index=self.widx, window_ids=self.wid)
        self.check_groups(res, "target", res.per_subject, res.subject_ids)
        self.assertTrue(np.array_equal(res.domain_ids, res.subject_ids))
        self.assertEqual([{k: v for k, v in r.items() if k != "domain"} for r in res.per_domain], res.per_subject)
        self.assertEqual([r["domain"] for r in res.per_domain], [r["target"] for r in res.per_subject])

    def test_sessions_scored_separately_and_pooled_per_subject(self):
        X, subj, dom, seg, widx, y, ids = multisession()
        res = loso_unlabelled_target(X, subj, y, RCTMDM(), window_ids=ids, domain_ids=dom)
        self.check_groups(res, "domain", res.per_domain, res.domain_ids)
        self.check_groups(res, "target", res.per_subject, res.subject_ids)
        # per_subject pools the windows of all sessions; it is not the mean of the per-session scores
        pooled = {r["target"]: r["balanced_accuracy"] for r in res.per_subject}
        by_session = {p: np.mean([r["balanced_accuracy"] for r in res.per_domain if r["target"] == p]) for p in pooled}
        self.assertTrue(any(not np.isclose(pooled[p], by_session[p]) for p in pooled))


if __name__ == "__main__":
    unittest.main()
