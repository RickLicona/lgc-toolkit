"""v0.2 examples: the shared driver (routes, MDM reference, adaptation/test, MST summary), the COG-BCI seed derivation,
sessions in the CSV quick start and end-to-end runs of the Team Metrics examples on a synthetic CSV."""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

try:
    import pandas as pd
except ImportError:                       # pandas is only needed by the examples
    pd = None

from lgctk import RCTMDM, lgc_random, lgc_symmetric, loso_unlabelled_target

from synthetic import CAL_BLOCKS, K, featurize, make_recordings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))


def synthetic_data():
    covs, subj, seg, widx, wid, y = featurize(make_recordings())
    ids = np.array([f"{s}|{w}" for s, w in zip(subj, wid)])
    return dict(covs=covs, subj=subj, seg=seg, pos=widx, y=y, ids=ids,
                partition=np.where(np.isin(seg, CAL_BLOCKS), "calibration", "test"))


def direct_source_mdm(X, subj, y, target, test_mask):
    from pyriemann.classification import MDM
    from lgctk.pipelines import MDM_METRIC
    clf = MDM(metric=MDM_METRIC, n_jobs=1).fit(X[subj != target], y[subj != target])
    return clf.predict(X[test_mask]).astype(int)


@unittest.skipIf(pd is None, "pandas not installed")
class TestDriver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import _recipes
        cls.r = _recipes
        cls.d = synthetic_data()

    def test_unlabelled_rows_equal_the_package_calls(self):
        d = self.d
        pred = self.r.run_panel("unlabelled", self.r.UNLABELLED_CONFIGS, d, half_window=K, seeds=(42, 43),
                                log=lambda m: None)
        self.assertEqual(sorted(pred.groupby(["config", "seed"]).groups),
                         sorted([("MDM", "none"), ("RCT+MDM", "none"), ("RCT+UDN+MDM", "none"),
                                 ("LGC-sym+RCT+MDM", "none"), ("LGC-sym+RCT+UDN+MDM", "none")]
                                + [(c, s) for c in ("LGC-rand+RCT+MDM", "LGC-rand+RCT+UDN+MDM") for s in ("42", "43")]))
        meta = (d["subj"], d["seg"], d["pos"])
        for config, seed, X, udn in (("RCT+UDN+MDM", "none", d["covs"], True),
                                     ("LGC-sym+RCT+MDM", "none", lgc_symmetric(d["covs"], *meta, half_window=K), False),
                                     ("LGC-rand+RCT+UDN+MDM", "43",
                                      lgc_random(d["covs"], *meta, half_window=K, seed=43), True)):
            res = loso_unlabelled_target(X, d["subj"], d["y"], RCTMDM(udn=udn), window_ids=d["ids"])
            g = pred[(pred["config"] == config) & (pred["seed"] == seed)]
            np.testing.assert_array_equal(g["y_pred"].to_numpy(), res.y_pred, err_msg=config)
        t = "subject_02"
        g = pred[(pred["config"] == "MDM") & (pred["target"] == t)]
        ref = direct_source_mdm(d["covs"], d["subj"], d["y"], t, d["subj"] == t)
        np.testing.assert_array_equal(g["y_pred"].to_numpy(), ref)

    def test_mdm_reference_in_calibrated_panels_uses_sources_only(self):
        d, t = self.d, "subject_03"
        test = (d["subj"] == t) & (d["partition"] == "test")
        for route in ("calibrated", "adaptation-test"):
            pred = self.r.run_panel(route, {"MDM": dict(mdm=True)}, d, targets=[t], log=lambda m: None)
            ref = direct_source_mdm(d["covs"], d["subj"], d["y"], t, test)
            np.testing.assert_array_equal(pred["y_pred"].to_numpy(), ref)
            self.assertEqual(set(pred["window_id"]), set(d["ids"][test]))

    def test_adaptation_test_equals_an_independent_implementation(self):
        # sources re-centred by their own mean, target centre from its adaptation part only, MDM on the sources only,
        # test re-centred with the adaptation centre (the second reference form); with and without UDN
        from pyriemann.classification import MDM
        from pyriemann.preprocessing import Whitening
        from lgctk import unit_determinant
        from lgctk.pipelines import MDM_METRIC
        d = self.d
        for udn in (False, True):
            pred = self.r.run_panel("adaptation-test", {"x": dict(lgc="none", udn=udn)}, d, log=lambda m: None)
            for t in dict.fromkeys(d["subj"].tolist()):
                own = [d["covs"][d["subj"] == s] for s in dict.fromkeys(d["subj"].tolist()) if s != t]
                X_src = np.concatenate([Whitening(metric="riemann").fit(C).transform(C) for C in own])
                adapt = (d["subj"] == t) & (d["partition"] == "calibration")
                test = (d["subj"] == t) & (d["partition"] == "test")
                X_te = Whitening(metric="riemann").fit(d["covs"][adapt]).transform(d["covs"][test])
                if udn:
                    X_src, X_te = unit_determinant(X_src), unit_determinant(X_te)
                ref = MDM(metric=MDM_METRIC, n_jobs=1).fit(X_src, d["y"][d["subj"] != t]).predict(X_te)
                got = pred[pred["target"] == t]["y_pred"].to_numpy()
                np.testing.assert_array_equal(got, ref, err_msg=f"{t} udn={udn}")

    def test_adaptation_test_access_and_labels(self):
        d, t = self.d, "subject_01"
        seen = []
        real = self.r.AdaptationRCTMDM.fit_predict

        def spy(obj, X_source, y_source, source_domains, X_calib, y_calib, X_test, target_domain):
            seen.append(np.asarray(y_calib).copy())
            out = real(obj, X_source, y_source, source_domains, X_calib, y_calib, X_test, target_domain)
            seen.append(np.array(obj.model_.estimator_.covmeans_))
            return out

        runs = []
        with mock.patch.object(self.r.AdaptationRCTMDM, "fit_predict", spy):
            for flip in (False, True):
                y = d["y"].copy()
                if flip:                                          # every label of the target: adaptation and test
                    y[d["subj"] == t] = 1 - y[d["subj"] == t]
                pred = self.r.run_panel("adaptation-test", {"x": dict(lgc="none", udn=True)}, {**d, "y": y},
                                        targets=[t], log=lambda m: None)
                runs.append(pred)
        self.assertTrue(np.all(seen[0] == self.r.PLACEHOLDER) and np.all(seen[2] == self.r.PLACEHOLDER))
        np.testing.assert_array_equal(seen[1], seen[3])           # fitted class means unchanged
        np.testing.assert_array_equal(runs[0]["y_pred"], runs[1]["y_pred"])
        self.assertFalse(np.array_equal(runs[0]["y_true"], runs[1]["y_true"]))

    def test_adaptation_test_windows_enter_no_fit_and_control(self):
        d, t = self.d, "subject_02"
        adapt = (d["subj"] == t) & (d["partition"] == "calibration")
        test = (d["subj"] == t) & (d["partition"] == "test")
        X_src = d["covs"][d["subj"] != t]
        y_src, dom = d["y"][d["subj"] != t], d["subj"][d["subj"] != t]

        def state(X_test, leak=False):
            m = self.r.AdaptationRCTMDM(udn=True)
            X_cal = np.concatenate([d["covs"][adapt], X_test]) if leak else d["covs"][adapt]
            m.fit_predict(X_src, y_src, dom, X_cal, None, X_test, t)
            tlc = dict(m.model_.pipeline_.steps)["tlcenter"]
            return np.array(m.model_.estimator_.covmeans_), np.array(tlc.centers_[t].filters_)

        other = d["covs"][test][::-1] * 2.0 + 0.3 * np.eye(d["covs"].shape[-1])
        for a, b in zip(state(d["covs"][test]), state(other)):
            np.testing.assert_array_equal(a, b)                   # replacing the test covariances changes no fit
        # positive control: test covariances added to the adaptation part change the target centre
        self.assertFalse(np.array_equal(state(d["covs"][test], leak=True)[1], state(other, leak=True)[1]))

    def test_summary_hierarchy(self):
        rows = []
        for seed, ba in (("42", (0.6, 0.8)), ("43", (0.7, 0.6))):          # two sessions of unequal value per seed
            for (dom, n), b in zip((("p_s1", 10), ("p_s2", 30)), ba):
                rows.append(dict(config="c", seed=seed, target="p", domain=dom, n=n, accuracy=b,
                                 balanced_accuracy=b, recall_0=b, recall_1=b))
        rows.append(dict(config="c", seed="42", target="q", domain="q_s1", n=5, accuracy=0.5, balanced_accuracy=0.5,
                         recall_0=0.5, recall_1=0.5))
        table, per_subject = self.r.summary(pd.DataFrame(rows))
        p = per_subject.set_index("target").loc["p", "balanced_accuracy"]
        self.assertAlmostEqual(p, np.mean([np.mean([0.6, 0.7]), np.mean([0.8, 0.6])]))   # seeds, then sessions
        self.assertAlmostEqual(table.loc[0, "balanced_accuracy_mean"], np.mean([p, 0.5]))
        self.assertAlmostEqual(table.loc[0, "balanced_accuracy_sd"], np.std([p, 0.5], ddof=1))
        rows[-1]["balanced_accuracy"] = np.nan
        table, _ = self.r.summary(pd.DataFrame(rows))
        self.assertTrue(np.isnan(table.loc[0, "balanced_accuracy_mean"]))                   # never skipped


@unittest.skipIf(pd is None, "pandas not installed")
class TestCOGBCIHelpers(unittest.TestCase):
    def test_segment_seed_matches_the_reference_derivation(self):
        import _cogbci_data as cog

        def reference(person, session, block, seed):           # derived_seed of the published sensitivity run
            h = hashlib.sha256(f"{person}|{session}|{block}|{seed}".encode()).digest()
            return int.from_bytes(h[:8], "big") % (2 ** 63)

        for person, block, seed in (("sub-01", 1, 42), ("sub-07", 2, 43), ("sub-12", 3, 44), ("sub-15", 4, 42)):
            session = f"S{(block + 1) // 2}"                   # blocks 1-2: session 1, blocks 3-4: session 2
            self.assertEqual(cog.segment_seed(person, block, seed), reference(person, session, block, seed))
        self.assertEqual([cog.block_id(s, c) for s in ("S1", "S2") for c in ("MATBdiff", "MATBeasy")], [1, 2, 3, 4])
        self.assertEqual(len(cog.sessions()), 29)
        self.assertNotIn("sub-13/ses-S2", cog.sessions())

    def test_random_lgc_one_call_per_block(self):
        import _cogbci_data as cog
        import _recipes
        d = synthetic_data()
        got = _recipes.apply_lgc(d["covs"], d["subj"], d["seg"], d["pos"], "random", K, 42,
                                 lambda s, g, seed: cog.segment_seed(s, g, seed))
        for s in ("subject_01", "subject_04"):
            for b in (1, 3):
                m = (d["subj"] == s) & (d["seg"] == b)
                ref = lgc_random(d["covs"][m], d["subj"][m], d["seg"][m], d["pos"][m], half_window=K,
                                 seed=cog.segment_seed(s, b, 42))
                np.testing.assert_array_equal(got[m], ref)


@unittest.skipIf(pd is None, "pandas not installed")
class TestQuickstartSessions(unittest.TestCase):
    def setUp(self):
        import csv_quickstart as qs
        self.qs = qs
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "eeg.csv"
        qs.make_synthetic_csv(path, n_subjects=3, n_segments=4, segment_sec=20)
        data = pd.read_csv(path)
        data.insert(1, "session", np.where(data["segment"].isin(["trial_01", "trial_02"]), "S1", "S2"))
        self.data = data

    def tearDown(self):
        self.tmp.cleanup()

    def test_unlabelled_route_with_sessions(self):
        X, meta, ids = self.qs.prepare(self.data, ["Fp1", "Fp2"], 128, half_window=3)
        self.assertEqual(sorted(meta["domain"].unique().tolist())[:2], ["S01|S1", "S01|S2"])
        res = self.qs.run(X, meta, ids, "unlabelled", udn=True)
        self.assertEqual(len(res.per_domain), 6)
        self.assertEqual(len(res.per_subject), 3)

    def test_calibrated_routes_refuse_sessions_before_features(self):
        for route in ("acquisition-order", "stratified"):
            with self.assertRaises(ValueError):
                self.qs.check_route(self.data, route)
        self.qs.check_route(self.data, "unlabelled")
        self.qs.check_route(self.data.drop(columns="session"), "stratified")


@unittest.skipIf(pd is None, "pandas not installed")
class TestTeamMetricsExamplesEndToEnd(unittest.TestCase):
    """The two Team Metrics examples run from the command line on a small synthetic CSV (not real EEG)."""

    @classmethod
    def setUpClass(cls):
        import _team_metrics_preprocessing as io
        rng = np.random.default_rng(3)
        frames = []
        for s in (6, 8, 10):
            mix = np.eye(len(io.CHANNELS)) + 0.1 * rng.standard_normal((len(io.CHANNELS), len(io.CHANNELS)))
            for b in range(1, 9):
                n = 16 * io.FS
                x = rng.standard_normal((n, len(io.CHANNELS))) * (1 + 0.5 * (b % 2))
                df = pd.DataFrame(x @ mix.T, columns=io.CHANNELS)
                df["time"], df["block"], df["class"], df["subject"] = np.arange(n) / io.FS, b, b % 2, s
                frames.append(df)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.csv = Path(cls.tmp.name) / "tm.csv"
        pd.concat(frames, ignore_index=True).to_csv(cls.csv, index=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_main(self, module, *args):
        out = Path(self.tmp.name) / f"{module}_{len(args)}"
        with mock.patch.object(sys, "argv", [module, "--data", str(self.csv), "--seeds", "42", "--half-window", "3",
                                             "--out", str(out), *args]):
            __import__(module).main()
        return pd.read_csv(out / "summary.csv"), pd.read_csv(out / "predictions.csv.gz")

    def test_unlabelled_all_windows_and_adaptation_test(self):
        table, pred = self.run_main("team_metrics_rct_mdm_unlabelled_target")
        self.assertEqual(table["config"].tolist(), list(__import__("_recipes").UNLABELLED_CONFIGS))
        self.assertEqual(len(pred[pred["config"] == "MDM"]), len(pred[pred["config"] == "RCT+MDM"]))
        table, pred = self.run_main("team_metrics_rct_mdm_unlabelled_target", "--evaluation", "adaptation-test",
                                    "--configs", "MDM", "RCT+UDN+MDM")
        self.assertTrue(pred["window_id"].str.contains("b7_|b8_").all())                 # test blocks only

    def test_calibrated(self):
        table, pred = self.run_main("team_metrics_tsa_lr_calibrated", "--configs", "MDM", "UDN+TSA-LR",
                                    "LGC-rand+TSA-LR")
        self.assertEqual(table["config"].tolist(), ["MDM", "UDN+TSA-LR", "LGC-rand+TSA-LR"])
        for config in table["config"]:
            self.assertTrue(pred[pred["config"] == config]["window_id"].str.match(r"b[78]_").all())


if __name__ == "__main__":
    unittest.main()
