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
        # algebraic contrast (not a literal reference): sources re-centred by their own mean, target centre from its
        # adaptation part only, MDM on the sources only; the literal DEAP sequence is tested in TestWhiteningAdapter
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


@unittest.skipIf(pd is None, "pandas not installed")
class TestWhiteningAdapter(unittest.TestCase):
    """Codex 84, H2: the DEAP adaptation/test adapter against the literal sequence of the reference run."""

    @staticmethod
    def reference(d, t, udn):
        # literal copy of the reference sequence: per-source whitening with uniform weights, target whitening fitted
        # in float64 on the adaptation part and symmetrised output, N() on sources and test, MDM on sources only
        from pyriemann.classification import MDM
        from pyriemann.preprocessing import Whitening
        from threadpoolctl import threadpool_limits
        from lgctk.pipelines import MDM_METRIC

        def sym(Y):
            return 0.5 * (Y + np.swapaxes(Y, -1, -2))

        def N(X):
            X = np.asarray(X, dtype=np.float64)
            return X / np.exp(np.linalg.slogdet(X)[1] / X.shape[-1])[..., None, None]

        rc = {}
        for s in sorted(set(d["subj"].tolist())):
            X = d["covs"][d["subj"] == s]
            rc[s] = Whitening(metric="riemann").fit(X, sample_weight=np.ones(len(X)) / len(X)).transform(X)
        srcs = [s for s in dict.fromkeys(d["subj"].tolist()) if s != t]
        X_src = np.concatenate([rc[s] for s in srcs])
        y_src = np.concatenate([d["y"][d["subj"] == s] for s in srcs]).astype(int)
        adapt = (d["subj"] == t) & (d["partition"] == "calibration")
        test = (d["subj"] == t) & (d["partition"] == "test")
        w = Whitening(metric="riemann").fit(np.asarray(d["covs"][adapt], dtype=np.float64))
        X_te = sym(w.transform(np.asarray(d["covs"][test], dtype=np.float64)))
        if udn:
            X_src, X_te = N(X_src), N(X_te)
        with threadpool_limits(limits=1):
            clf = MDM(metric=MDM_METRIC, n_jobs=1).fit(X_src, y_src)
            return np.array(w.filters_), np.array(clf.covmeans_), clf.predict(X_te).astype(int)

    def test_literal_sequence(self):
        import _recipes
        d = synthetic_data()
        for t in ("subject_01", "subject_03"):
            for udn in (False, True):
                src = d["subj"] != t
                adapt = (d["subj"] == t) & (d["partition"] == "calibration")
                test = (d["subj"] == t) & (d["partition"] == "test")
                m = _recipes.WhiteningRCTMDM(udn=udn)
                y = m.fit_predict(d["covs"][src], d["y"][src], d["subj"][src], d["covs"][adapt], None,
                                  d["covs"][test], t)
                filt, means, y_ref = self.reference(d, t, udn)
                np.testing.assert_array_equal(np.array(m.target_whitening_.filters_), filt)
                np.testing.assert_array_equal(np.array(m.estimator_.covmeans_), means)
                np.testing.assert_array_equal(y, y_ref)


@unittest.skipIf(pd is None, "pandas not installed")
class TestAdaptationInvarianceMatrix(unittest.TestCase):
    """Arms A, A2 (true labels) and B, B2 (target labels inverted, adaptation and test), partition fixed; for both
    adapters, LGC none/symmetric/random and UDN off/on. Predictions and fitted state must not change."""

    def test_matrix(self):
        import _recipes
        d = synthetic_data()
        t = "subject_02"
        states = []
        real = {k: c.fit_predict for k, c in _recipes.ADAPTATION_ADAPTERS.items()}

        def capture(kind):
            def wrapped(obj, *args):
                out = real[kind](obj, *args)
                if kind == "pipeline":
                    centre = dict(obj.model_.pipeline_.steps)["tlcenter"].centers_[args[-1]].filters_
                    states.append((np.array(centre), np.array(obj.model_.estimator_.covmeans_)))
                else:
                    states.append((np.array(obj.target_whitening_.filters_), np.array(obj.estimator_.covmeans_)))
                return out
            return wrapped

        for adapter, lgc, udn in [(a, g, u) for a in ("pipeline", "whitening") for g in ("none", "symmetric", "random")
                                  for u in (False, True)]:
            with self.subTest(adapter=adapter, lgc=lgc, udn=udn):
                arms = []
                for flip in (False, False, True, True):
                    y = d["y"].copy()
                    if flip:
                        y[d["subj"] == t] = 1 - y[d["subj"] == t]
                    states.clear()
                    with mock.patch.object(_recipes.ADAPTATION_ADAPTERS[adapter], "fit_predict", capture(adapter)):
                        pred = _recipes.run_panel("adaptation-test", {"x": dict(lgc=lgc, udn=udn)}, {**d, "y": y},
                                                  half_window=K, seeds=(42,), targets=[t], adapter=adapter,
                                                  log=lambda m: None)
                    arms.append((pred, states[0]))
                (A, sA), (A2, sA2), (B, sB), (B2, sB2) = arms
                self.assertFalse(np.array_equal(A["y_true"], B["y_true"]))          # the intervention arrived
                for (p, s), (q, r) in (((A, sA), (A2, sA2)), ((B, sB), (B2, sB2)), ((A, sA), (B, sB))):
                    np.testing.assert_array_equal(p["y_pred"], q["y_pred"])
                    for a_, b_ in zip(s, r):
                        np.testing.assert_array_equal(a_, b_)


@unittest.skipIf(pd is None, "pandas not installed")
class TestMDMReferenceRows(unittest.TestCase):
    """The MDM reference is fitted on exactly the source rows (spy on MDM.fit), in every route; a control that adds
    the calibration rows must be detected even when its predictions do not change."""

    def fitted_rows(self, route, data, make=None, **kw):
        import contextlib
        import _recipes
        from pyriemann.classification import MDM
        seen, real = [], MDM.fit

        def spy(obj, X, y, *a, **k):
            seen.append(np.array(X, copy=True))
            return real(obj, X, y, *a, **k)

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(MDM, "fit", spy))
            if make is not None:
                stack.enter_context(mock.patch.object(_recipes, "CalibratedPanelMDM", make))
            _recipes.run_panel(route, {"MDM": dict(mdm=True)}, data, log=lambda m: None, **kw)
        return seen

    def test_source_rows_only(self):
        d = synthetic_data()
        t = "subject_04"
        expected = d["covs"][d["subj"] != t]
        for route in ("unlabelled", "calibrated", "adaptation-test"):
            seen = self.fitted_rows(route, d, targets=[t])
            self.assertEqual(len(seen), 1, route)
            np.testing.assert_array_equal(seen[0], expected, err_msg=route)
        # several sessions per subject: no session of the target among the fitted rows
        dom = np.array([f"{s}_ses{1 if b <= 2 else 2}" for s, b in zip(d["subj"], d["seg"])])
        seen = self.fitted_rows("unlabelled", {**d, "domains": dom}, targets=[t])
        self.assertEqual(len(seen), 2)
        for X in seen:
            np.testing.assert_array_equal(X, expected)

    def test_control_calibration_rows_detected(self):
        import _mdm_reference

        class Leaky(_mdm_reference.CalibratedPanelMDM):
            def fit_predict(self, X_source, y_source, source_domains, X_calib, y_calib, X_test, target_domain):
                self.fit(np.concatenate([X_source, X_calib]), np.r_[y_source, y_calib])
                return self.predict(X_test)

        d = synthetic_data()
        t = "subject_04"
        seen = self.fitted_rows("calibrated", d, make=Leaky, targets=[t])
        self.assertFalse(np.array_equal(seen[0], d["covs"][d["subj"] != t]))


@unittest.skipIf(pd is None, "pandas not installed")
class TestCOGBCIReader(unittest.TestCase):
    """Codex 84, H3: the reader of the competition archives on a small synthetic file of the same format (fewer epochs
    and samples per file; everything else as in the release)."""

    N_EP, N_S = 6, 100

    def make_folder(self, person="sub-01", n_records=None, bad_event=False, sessions=(1, 2)):
        import io
        import zipfile
        import scipy.io
        import _cogbci_data as cog
        rng = np.random.default_rng(0)
        others = [f"X{i}" for i in range(cog.N_CHANNELS - len(cog.TM31))]
        names = list(rng.permutation(cog.TM31 + others))                     # file order differs from TM31
        tmp = tempfile.mkdtemp()
        p = int(person[4:])
        with zipfile.ZipFile(Path(tmp) / f"P{p:02d}.zip", "w") as z:
            for s in sessions:
                for cond in cog.FILES:
                    data = 20 * rng.standard_normal((cog.N_CHANNELS, self.N_S, self.N_EP))
                    chan = np.zeros((cog.N_CHANNELS,), dtype=[("labels", "O")])
                    chan["labels"] = names
                    n = self.N_EP if n_records is None else n_records
                    ep = np.zeros((n,), dtype=[("eventtype", "O")])
                    ep["eventtype"] = cond
                    if bad_event:
                        ep["eventtype"][0] = "other"
                    buf = io.BytesIO()
                    scipy.io.savemat(buf, {"data": data, "chanlocs": chan, "srate": float(cog.FS),
                                           "ref": "average", "epoch": ep})
                    z.writestr(f"P{p:02d}/S{s}/eeg/alldata_sbj{p:02d}_sess{s}_{cond}.set", buf.getvalue())
        return tmp, names

    def load(self, folder, keys):
        import _cogbci_data as cog
        with mock.patch.object(cog, "N_EPOCHS", self.N_EP), mock.patch.object(cog, "EPOCH_SAMPLES", self.N_S):
            return cog.load_dataset(folder, keys, log=lambda m: None)

    def test_valid_file(self):
        import _cogbci_data as cog
        folder, names = self.make_folder()
        d = self.load(folder, ["sub-01/ses-S1", "sub-01/ses-S2"])
        self.assertEqual(d["covs"].shape, (4 * self.N_EP, len(cog.TM31), len(cog.TM31)))
        self.assertEqual(sorted(set(d["seg"].tolist())), [1, 2, 3, 4])            # unique across sessions
        self.assertEqual(sorted(set(d["domains"].tolist())), ["sub-01_S1", "sub-01_S2"])
        self.assertEqual(d["ids"][0], "sub-01|S1|b1|e000")
        self.assertEqual(len(set(d["ids"].tolist())), len(d["ids"]))
        self.assertEqual(d["y"][d["seg"] == 1].tolist(), [1] * self.N_EP)         # block 1 = MATBdiff = class 1
        # channels selected by name: the epochs equal the file rows of the TM31 names, in TM31 order
        m = cog.read_set(folder, "sub-01", "S1", "MATBeasy")
        with mock.patch.object(cog, "N_EPOCHS", self.N_EP), mock.patch.object(cog, "EPOCH_SAMPLES", self.N_S):
            x = cog.epochs(m, "test")
        rows = [names.index(c) for c in cog.TM31]
        np.testing.assert_array_equal(x, np.transpose(np.asarray(m["data"])[rows], (2, 0, 1)))

    def test_epoch_records_must_cover_every_epoch(self):
        for n in (1, self.N_EP - 1, self.N_EP + 1):
            folder, _ = self.make_folder(n_records=n, sessions=(1,))
            with self.subTest(records=n), self.assertRaises(SystemExit):
                self.load(folder, ["sub-01/ses-S1"])

    def test_discrepant_event_type(self):
        folder, _ = self.make_folder(bad_event=True, sessions=(1,))
        with self.assertRaises(SystemExit):
            self.load(folder, ["sub-01/ses-S1"])


@unittest.skipIf(pd is None, "pandas not installed")
class TestQuickstartCollisions(unittest.TestCase):
    """Codex 84, H1: combined session/segment or subject/session identifiers that collide are refused before any
    filtering, so that no two recorded segments or sessions are merged."""

    def frame(self, rows):
        import csv_quickstart as qs
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "e.csv"
        qs.make_synthetic_csv(path, n_subjects=1, n_segments=len(rows), segment_sec=8)
        data = pd.read_csv(path)
        segs = sorted(data["segment"].unique())
        mapping = {g: r for g, r in zip(segs, rows)}
        data["session"] = [mapping[g][1] for g in data["segment"]]
        data["subject"] = [mapping[g][0] for g in data["segment"]]
        data["segment"] = [mapping[g][2] for g in data["segment"]]
        return data

    def test_segment_and_session_collisions_refused_before_filtering(self):
        import csv_quickstart as qs
        cases = {
            # first and third segments share a class (synthetic labels alternate), so only the identifier check
            # can catch their merge
            "segments": [("P", "A", "B/C"), ("P", "A", "D"), ("P", "A/B", "C")],
            "sessions": [("P|Q", "R", "x"), ("P|Q", "R", "y"), ("P", "Q|R", "x"), ("P", "Q|R", "y")],
        }
        for name, rows in cases.items():
            data = self.frame(rows)
            with self.subTest(name), mock.patch.object(qs, "bandpass", side_effect=AssertionError("filtered")):
                with self.assertRaises(ValueError):
                    qs.prepare(data, ["Fp1", "Fp2"], 128, half_window=1)

    def test_valid_sessions_keep_segments_apart(self):
        import csv_quickstart as qs
        data = self.frame([("P", "S1", "t1"), ("P", "S1", "t2"), ("P", "S2", "t1"), ("P", "S2", "t2")])
        X, meta, ids = qs.prepare(data, ["Fp1", "Fp2"], 128, half_window=1)
        self.assertEqual(sorted(meta["segment"].unique()), ["S1/t1", "S1/t2", "S2/t1", "S2/t2"])
        self.assertEqual(sorted(meta["domain"].unique()), ["P|S1", "P|S2"])
        self.assertEqual(len(meta), 4 * 3)                                          # 8 s segments: 3 windows each


if __name__ == "__main__":
    unittest.main()
