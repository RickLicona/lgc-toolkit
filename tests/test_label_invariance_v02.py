"""Evaluation-label invariance (protocol v1.1) for the v0.2 additions: UDN in both pipelines and alignment domains in
the unlabelled-target evaluator, with their positive controls (synthetic data).

Same design as ``test_label_invariance.py`` (fake labels injected at the source, arms A, A2, B, B2, exact comparison of
predictions, representations, fitted state and fit inputs); its v0.1 tests and controls are kept unchanged. UDN itself
has no fitted state (nothing to compare); the pipelines that contain it do. Legitimate calibration labels are never
changed.
"""
import unittest
from functools import partial
from itertools import product

from lgctk.leakage import arrays_equal

import test_label_invariance as inv
from synthetic import LeakyUnsupervisedTSALR, make_recordings, run_calibrated_path, run_domain_path, run_package_path

SCHEMES = inv.SOURCE_SCHEMES + inv.WINDOW_SCHEMES

UDN_CONFIGS = {
    "RCT+UDN/sources_then_target": dict(half_window=0, fit_order="sources_then_target", udn=True),
    "LGC_K3+RCT+UDN/sources_then_target": dict(half_window=3, fit_order="sources_then_target", udn=True),
    "LGC_random_K3+RCT+UDN/as_given": dict(half_window=3, lgc="random", fit_order="as_given", udn=True),
}
DOMAIN_CONFIGS = {
    "sessions/RCT": dict(lgc="none", udn=False),
    "sessions/RCT+UDN": dict(lgc="none", udn=True),
    "sessions/LGC_random_K3+RCT": dict(lgc="random", udn=False),
    "sessions/LGC_random_K3+RCT+UDN": dict(lgc="random", udn=True),
    "sessions/LGC_K3+RCT/as_given": dict(lgc="symmetric", udn=False, fit_order="as_given"),
    "sessions/LGC_K3+RCT+UDN/as_given": dict(lgc="symmetric", udn=True, fit_order="as_given"),
}
DOMAIN_KEYS = ("y_hat", "window_ids", "X_lgc", "domains", "y_fed", "w_fed", "fit_domains")


class TestUnlabelledUDNInvariance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recs = make_recordings()

    def test_all_configs_targets_schemes(self):
        keys = ("y_hat", "window_ids", "X_lgc", "segments", "y_fed", "w_fed")
        for name, target, scheme in product(UDN_CONFIGS, sorted(self.recs), SCHEMES):
            with self.subTest(config=name, target=target, scheme=scheme):
                A, A2, B, B2, expected = inv.arms(self.recs, target, scheme,
                                                  partial(run_package_path, **UDN_CONFIGS[name]))
                self.assertTrue(inv.same(A, A2, keys) and inv.same(B, B2, keys), "A/A2 or B/B2 not repeatable")
                self.assertTrue(arrays_equal(B["y_true_seen_by_evaluator"], expected))
                self.assertFalse(arrays_equal(A["y_true_seen_by_evaluator"], expected))
                self.assertTrue(inv.same(A, B, keys), "LABEL_DEPENDENCE")


class TestDomainInvariance(unittest.TestCase):
    """Several domains per subject: invariance of every fit and access check (no other session of the target)."""

    @classmethod
    def setUpClass(cls):
        cls.recs = make_recordings()

    def test_all_configs_targets_schemes(self):
        for name, target, scheme in product(DOMAIN_CONFIGS, sorted(self.recs), SCHEMES):
            with self.subTest(config=name, target=target, scheme=scheme):
                A, A2, B, B2, expected = inv.arms(self.recs, target, scheme,
                                                  partial(run_domain_path, **DOMAIN_CONFIGS[name]))
                self.assertEqual(len({k.split(".")[0] for k in A["state"]}), 2, "one fit per session expected")
                self.assertTrue(inv.same(A, A2, DOMAIN_KEYS) and inv.same(B, B2, DOMAIN_KEYS), "not repeatable")
                self.assertTrue(arrays_equal(B["y_true_seen_by_evaluator"], expected))
                self.assertFalse(arrays_equal(A["y_true_seen_by_evaluator"], expected))
                for arm in (A, B):
                    self.assertTrue(all(arm["access"].values()), f"ACCESS_VIOLATION {arm['access']}")
                self.assertTrue(inv.same(A, B, DOMAIN_KEYS), "LABEL_DEPENDENCE")


class TestDomainControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recs = make_recordings()

    def test_c3_domains_inferred_from_labels_are_detected(self):
        """C+3: domains built from the class (not from metadata) change with the labels; with UDN the dependence must
        survive in the domains and in the fitted state or predictions."""
        for udn, target, scheme in product((False, True), sorted(self.recs), ("constant_0", "random_per_window")):
            with self.subTest(udn=udn, target=target, scheme=scheme):
                path = partial(run_domain_path, lgc="none", udn=udn, domains="from_labels")
                A, A2, B, B2, _ = inv.arms(self.recs, target, scheme, path)
                self.assertTrue(inv.same(A, A2, ("y_hat", "domains")) and inv.same(B, B2, ("y_hat", "domains")))
                self.assertFalse(arrays_equal(A["domains"], B["domains"]), "CONTROL_NOT_DETECTED (domains)")
                changed = not arrays_equal(A["y_hat"], B["y_hat"]) or not inv.same(A, B, ())
                self.assertTrue(changed, "CONTROL_NOT_DETECTED (state)")

    def test_c4_other_session_of_the_target_in_the_sources_is_detected(self):
        """C+4: the v0.1 call with sessions as subjects puts the other session of the target among the labelled
        sources. The access check must fail whatever the predictions do."""
        for udn, target in product((False, True), sorted(self.recs)):
            with self.subTest(udn=udn, target=target):
                A = run_domain_path(self.recs, target, lgc="none", udn=udn, evaluator="leaky_sessions")
                self.assertFalse(A["access"]["no_other_target_domain"], "ACCESS_VIOLATION_NOT_DETECTED")


class TestCalibratedUDNInvariance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recs = make_recordings()

    def test_all_configs_targets_schemes(self):
        for name, target, scheme in product(inv.CALIBRATED_CONFIGS, sorted(self.recs), SCHEMES):
            with self.subTest(config=name, target=target, scheme=scheme):
                path = partial(run_calibrated_path, udn=True, **inv.CALIBRATED_CONFIGS[name])
                A, A2, B, B2, expected = inv.calibrated_arms(self.recs, target, scheme, path)
                keys = inv.CALIBRATED_KEYS
                self.assertTrue(inv.same(A, A2, keys) and inv.same(B, B2, keys), "not repeatable")
                self.assertTrue(arrays_equal(B["y_true_seen_by_evaluator"], expected))
                self.assertFalse(arrays_equal(A["y_true_seen_by_evaluator"], expected))
                for arm in (A, B):
                    self.assertTrue(all(arm["access"].values()), f"ACCESS_VIOLATION {arm['access']}")
                self.assertTrue(inv.same(A, B, keys), "LABEL_DEPENDENCE")

    def test_cc1_labelled_test_windows_in_the_fit_are_detected(self):
        for name, target in product(inv.CALIBRATED_CONFIGS, sorted(self.recs)):
            with self.subTest(config=name, target=target):
                path = partial(run_calibrated_path, evaluator="leaky_labelled", udn=True,
                               **inv.CALIBRATED_CONFIGS[name])
                A, A2, B, B2, _ = inv.calibrated_arms(self.recs, target, "invert", path)
                self.assertTrue(inv.same(A, A2, ("y_hat",)) and inv.same(B, B2, ("y_hat",)), "not repeatable")
                self.assertFalse(A["access"]["no_forbidden_rows"], "CONTROL_NOT_DETECTED (access)")
                self.assertFalse(A["access"]["first_stage_rows"], "CONTROL_NOT_DETECTED (access)")
                changed = not arrays_equal(A["y_hat"], B["y_hat"]) or not inv.same(A, B, ())
                self.assertTrue(changed, "CONTROL_NOT_DETECTED (labels)")

    def test_cc2_test_covariances_in_an_unsupervised_fit_are_detected(self):
        """X_test (normalised, without labels) in the tangent space and centring: the access check must fail."""
        for name, target in product(inv.CALIBRATED_CONFIGS, sorted(self.recs)):
            with self.subTest(config=name, target=target):
                path = partial(run_calibrated_path, pipeline_cls=LeakyUnsupervisedTSALR, udn=True,
                               **inv.CALIBRATED_CONFIGS[name])
                A, A2, B, B2, _ = inv.calibrated_arms(self.recs, target, "invert", path)
                self.assertFalse(A["access"]["no_forbidden_rows"], "ACCESS_VIOLATION_NOT_DETECTED")
                self.assertFalse(A["access"]["same_row_count"], "ACCESS_VIOLATION_NOT_DETECTED")
                self.assertTrue(inv.same(A, B, ("y_hat",)), "fixture expected to be label-invariant")


if __name__ == "__main__":
    unittest.main()
