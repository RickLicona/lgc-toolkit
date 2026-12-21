"""UDN inside the pipelines: RCT -> UDN -> MDM and UDN -> TSA -> LR."""
import unittest

import numpy as np
from pyriemann.utils.base import invsqrtm
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.distance import distance

from lgctk import RCTMDM, TSALR, lgc_symmetric, loso_unlabelled_target, unit_determinant

from synthetic import CAL_BLOCKS, K, featurize, make_recordings


def tsa_inputs(X, subj, seg, y, target):
    src = subj != target
    cal = ~src & np.isin(seg, CAL_BLOCKS)
    test = ~src & ~np.isin(seg, CAL_BLOCKS)
    return X[src], y[src], subj[src], X[cal], y[cal], X[test]


def tsa_state(model):
    steps = dict(model.pipeline_.steps)
    state = {"coef_": model.estimator_.coef_, "intercept_": model.estimator_.intercept_,
             "reference_": steps["tangentspace"].reference_}
    for name, attr in (("tlcenter", "centers_"), ("tlscale", "scales_"), ("tlrotate", "rotations_")):
        for d, v in getattr(steps[name], attr).items():
            state[f"{name}.{attr}[{d}]"] = np.asarray(v)
    return state


class TestUDNPipelines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        covs, subj, seg, widx, wid, y = featurize(make_recordings())
        cls.X = lgc_symmetric(covs, subj, seg, widx, half_window=K)
        cls.subj, cls.seg, cls.wid, cls.y = subj, seg, wid, y
        cls.target = "subject_02"

    def rct_call(self, model, X=None):
        X = self.X if X is None else X
        is_t = self.subj == self.target
        order = np.r_[np.flatnonzero(~is_t), np.flatnonzero(is_t)]
        y_hat = model.fit_predict(X[order], self.subj[order], self.target, self.y[order][~is_t[order]])
        return y_hat, order

    def test_udn_is_keyword_only_and_off_by_default(self):
        self.assertFalse(RCTMDM().udn)
        self.assertFalse(TSALR().udn)
        with self.assertRaises(TypeError):
            RCTMDM(1, None, True)
        with self.assertRaises(TypeError):
            TSALR(42, 1, 1000, True)

    def test_rct_udn_step_position(self):
        model = RCTMDM(udn=True)
        self.rct_call(model)
        self.assertEqual([n for n, _ in model.pipeline_.steps], ["tlcenter", "_unitdeterminantstep", "tlclassifier"])
        model = RCTMDM()
        self.rct_call(model)
        self.assertEqual([n for n, _ in model.pipeline_.steps], ["tlcenter", "tlclassifier"])

    def test_rct_udn_equals_shortcut_on_v01_state(self):
        # the MST reference route: N(recentred target) against N(class means of RCT + MDM without UDN)
        y_udn, _ = self.rct_call(RCTMDM(udn=True))
        base = RCTMDM()
        self.rct_call(base)
        steps = dict(base.pipeline_.steps)
        X_hat = steps["tlcenter"].transform(self.X[self.subj == self.target])
        means = np.asarray(base.estimator_.covmeans_)
        d = np.stack([distance(unit_determinant(X_hat), m, "riemann")[:, 0] for m in unit_determinant(means)], axis=1)
        shortcut = np.asarray(base.estimator_.classes_)[np.argmin(d, axis=1)].astype(int)
        np.testing.assert_array_equal(y_udn, shortcut)

    def test_rct_udn_class_means_have_unit_determinant(self):
        model = RCTMDM(udn=True)
        self.rct_call(model)
        logdet = np.linalg.slogdet(np.asarray(model.estimator_.covmeans_))[1]
        self.assertLessEqual(np.abs(logdet).max(), 1e-8)

    def test_udn_before_or_after_rct_same_matrices(self):
        # Exact-arithmetic identity (MST Methods): UDN before or after RCT gives the same matrices when the centre is
        # recomputed on the same matrices. Checked with a converged AIRM mean and the symmetric filter M^-1/2 (what
        # TLCenter/Whitening computes), in float64; the tolerance is numerical only. TLCenter itself stops its
        # iterative mean at tol=1e-8 / 50 iterations and float32 covariances (as produced by lw_covariances) are
        # re-centred in float32, so the two orders differ there by ~1e-10 (float64) or ~1e-7 (float32): the pipelines
        # keep the order of the MST, RCT -> UDN, for exact parity.
        X = self.X.astype(np.float64)

        def rct(X):
            out = np.empty_like(X)
            for d in dict.fromkeys(self.subj.tolist()):
                m = self.subj == d
                W = invsqrtm(mean_riemann(X[m], tol=1e-14, maxiter=2000))
                out[m] = W @ X[m] @ W
            return out

        np.testing.assert_allclose(rct(unit_determinant(X)), unit_determinant(rct(X)), rtol=1e-8, atol=1e-10)

    def test_rct_udn_target_label_invariance(self):
        runs = []
        for flip in (False, True):
            y = self.y.copy()
            if flip:
                y[self.subj == self.target] = 1 - y[self.subj == self.target]
            res = loso_unlabelled_target(self.X, self.subj, y, RCTMDM(udn=True), window_ids=self.wid,
                                         targets=[self.target])
            runs.append((res.y_true, res.y_pred))
        self.assertFalse(np.array_equal(runs[0][0], runs[1][0]))     # the intervention reached the evaluator
        np.testing.assert_array_equal(runs[0][1], runs[1][1])

    def test_tsa_udn_equals_normalised_inputs(self):
        Xs, ys, ds, Xc, yc, Xt = tsa_inputs(self.X, self.subj, self.seg, self.y, self.target)
        a = TSALR(udn=True)
        ya = a.fit_predict(Xs, ys, ds, Xc, yc, Xt, self.target)
        b = TSALR()
        yb = b.fit_predict(unit_determinant(Xs), ys, ds, unit_determinant(Xc), yc, unit_determinant(Xt), self.target)
        np.testing.assert_array_equal(ya, yb)
        sa, sb = tsa_state(a), tsa_state(b)
        self.assertEqual(sorted(sa), sorted(sb))
        for k in sa:
            np.testing.assert_array_equal(sa[k], sb[k], err_msg=k)

    def test_tsa_udn_changes_the_fit(self):
        Xs, ys, ds, Xc, yc, Xt = tsa_inputs(self.X, self.subj, self.seg, self.y, self.target)
        a, b = TSALR(udn=True), TSALR()
        a.fit_predict(Xs, ys, ds, Xc, yc, Xt, self.target)
        b.fit_predict(Xs, ys, ds, Xc, yc, Xt, self.target)
        self.assertFalse(np.array_equal(tsa_state(a)["coef_"], tsa_state(b)["coef_"]))

    def test_tsa_udn_test_windows_enter_no_fit(self):
        Xs, ys, ds, Xc, yc, Xt = tsa_inputs(self.X, self.subj, self.seg, self.y, self.target)
        other = Xt[::-1] * 3.0 + 0.5 * np.eye(Xt.shape[-1])
        states = []
        for X_test in (Xt, other):
            m = TSALR(udn=True)
            m.fit_predict(Xs, ys, ds, Xc, yc, X_test, self.target)
            states.append(tsa_state(m))
        for k in states[0]:
            np.testing.assert_array_equal(states[0][k], states[1][k], err_msg=k)


if __name__ == "__main__":
    unittest.main()
