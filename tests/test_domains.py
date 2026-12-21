"""Alignment domains distinct from the leave-one-subject-out fold (e.g. subject x session)."""
import unittest

import numpy as np

from lgctk import RCTMDM, MetadataError, check_domains, loso_unlabelled_target


def multisession(seed=3):
    """Synthetic covariances: 4 subjects with 2-3 sessions of unequal length; block IDs 1-2 repeat in every session.

    Each session has its own mixing matrix (a domain shift), each block one class. Returns covariances and metadata.
    """
    rng = np.random.default_rng(seed)
    c = 4
    base = [np.diag([1.0, 1.0, 2.0, 2.0]), np.diag([2.0, 2.0, 1.0, 1.0])]
    covs, subj, sess, seg, widx, y = [], [], [], [], [], []
    for p, n_sess in enumerate((3, 2, 3, 2), start=1):
        for s in range(1, n_sess + 1):
            mix = np.eye(c) + 0.4 * rng.standard_normal((c, c))
            for block, cls in ((1, (p + s) % 2), (2, (p + s + 1) % 2)):
                n = int(rng.integers(5, 12))
                for w in range(n):
                    A = rng.standard_normal((c, 3 * c))
                    noise = A @ A.T / (3 * c)
                    covs.append(mix @ (base[cls] + 0.5 * noise) @ mix.T + 0.05 * np.eye(c))
                    subj.append(f"P{p}")
                    sess.append(f"P{p}_ses{s}")
                    seg.append(f"ses{s}_block{block}")
                    widx.append(w)
                    y.append(cls)
    ids = np.array([f"{a}|{g}|{w:03d}" for a, g, w in zip(sess, seg, widx)])
    return np.array(covs), np.array(subj), np.array(sess), np.array(seg), np.array(widx), np.array(y), ids


class RecordingPipeline:
    def __init__(self):
        self.calls = []

    def fit_predict(self, X, domains, target_domain, y_source):
        self.calls.append(dict(X=np.array(X), domains=np.array(domains), target=target_domain,
                               y_source=np.array(y_source)))
        return np.zeros(int((np.asarray(domains) == target_domain).sum()), dtype=int)


def check_call(call, subj_of, labels_by_domain):
    """Access check of one fit: no other domain of the target subject, only source labels."""
    d = call["target"]
    p = subj_of[d]
    present = set(call["domains"].tolist())
    leaked = sorted(x for x in present if subj_of[x] == p and x != d)
    if leaked:
        raise AssertionError(f"fit for {d} received other domains of {p}: {leaked}")
    expected = np.concatenate([labels_by_domain[x] for x in dict.fromkeys(call["domains"][call["domains"] != d])])
    if not np.array_equal(call["y_source"], expected):
        raise AssertionError(f"fit for {d}: y_source differs from the source labels")


class TestDomains(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.subj, cls.dom, cls.seg, cls.widx, cls.y, cls.ids = multisession()
        cls.subj_of = dict(zip(cls.dom.tolist(), cls.subj.tolist()))

    def labels_by_domain(self, y):
        return {d: y[self.dom == d] for d in dict.fromkeys(self.dom.tolist())}

    def test_default_equals_one_domain_per_subject(self):
        for fit_order in ("sources_then_target", "as_given"):
            a = loso_unlabelled_target(self.X, self.subj, self.y, RCTMDM(), window_ids=self.ids, fit_order=fit_order)
            b = loso_unlabelled_target(self.X, self.subj, self.y, RCTMDM(), window_ids=self.ids, fit_order=fit_order,
                                       domain_ids=self.subj)
            for k in ("window_ids", "subject_ids", "y_true", "y_pred", "domain_ids"):
                self.assertTrue(np.array_equal(getattr(a, k), getattr(b, k)), (fit_order, k))
            self.assertEqual(a.per_subject, b.per_subject)
            self.assertTrue(np.array_equal(a.domain_ids, a.subject_ids))

    def test_matches_independent_per_domain_loop(self):
        # oracle: the COG-BCI producer's loop (one v0.1 call per target domain on its own subset)
        res = loso_unlabelled_target(self.X, self.subj, self.y, RCTMDM(), window_ids=self.ids, domain_ids=self.dom,
                                     segment_ids=self.seg)
        expected = {}
        for p in dict.fromkeys(self.subj.tolist()):
            for d in dict.fromkeys(self.dom[self.subj == p].tolist()):
                sub = np.flatnonzero((self.subj != p) | (self.dom == d))
                r = loso_unlabelled_target(self.X[sub], self.dom[sub], self.y[sub], RCTMDM(),
                                           window_ids=self.ids[sub], targets=[d])
                expected.update(zip(r.window_ids.tolist(), r.y_pred.tolist()))
        self.assertEqual(sorted(expected), sorted(res.window_ids.tolist()))
        self.assertEqual({k: expected[k] for k in res.window_ids.tolist()},
                         dict(zip(res.window_ids.tolist(), res.y_pred.tolist())))

    def test_results_grouping(self):
        res = loso_unlabelled_target(self.X, self.subj, self.y, RCTMDM(), window_ids=self.ids, domain_ids=self.dom)
        self.assertEqual(len(res.window_ids), len(self.X))
        lookup = dict(zip(self.ids.tolist(), self.dom.tolist()))
        self.assertEqual(res.domain_ids.tolist(), [lookup[i] for i in res.window_ids.tolist()])
        self.assertEqual([r["domain"] for r in res.per_domain], list(dict.fromkeys(self.dom.tolist())))
        self.assertEqual([r["target"] for r in res.per_subject], list(dict.fromkeys(self.subj.tolist())))
        for r in res.per_subject:
            m = res.subject_ids == r["target"]
            self.assertEqual(r["n"], int(m.sum()))
            self.assertEqual(r["hits"], int((res.y_true[m] == res.y_pred[m]).sum()))

    def test_access_per_fit_and_target_label_invariance(self):
        for fit_order in ("sources_then_target", "as_given"):
            runs = []
            for flip in (False, True):
                y = self.y.copy()
                if flip:
                    y[self.subj == "P1"] = 1 - y[self.subj == "P1"]
                pipe = RecordingPipeline()
                loso_unlabelled_target(self.X, self.subj, y, pipe, window_ids=self.ids, targets=["P1"],
                                       domain_ids=self.dom, fit_order=fit_order)
                self.assertEqual([c["target"] for c in pipe.calls], ["P1_ses1", "P1_ses2", "P1_ses3"])
                for call in pipe.calls:
                    check_call(call, self.subj_of, self.labels_by_domain(y))
                    self.assertEqual(int((call["domains"] == call["target"]).sum()),
                                     int((self.dom == call["target"]).sum()))
                runs.append(pipe.calls)
            for a, b in zip(*runs):        # what the pipeline received does not change with the target's labels
                for k in ("X", "domains", "y_source"):
                    self.assertTrue(np.array_equal(a[k], b[k]), (fit_order, k))

    def test_positive_control_other_session_in_sources_is_detected(self):
        # v0.1 call with sessions as subjects: the other sessions of P1 become labelled sources
        pipe = RecordingPipeline()
        loso_unlabelled_target(self.X, self.dom, self.y, pipe, window_ids=self.ids, targets=["P1_ses1"])
        with self.assertRaises(AssertionError):
            check_call(pipe.calls[0], self.subj_of, self.labels_by_domain(self.y))

    def test_invalid_domains(self):
        dom_shared = self.dom.copy()
        dom_shared[self.subj == "P2"] = "P1_ses1"
        seg_cross = self.seg.copy()
        seg_cross[self.dom == "P1_ses2"] = np.char.replace(seg_cross[self.dom == "P1_ses2"], "ses2", "ses1")
        collide = self.dom.astype(object)
        collide[:2] = [1, "1"]
        missing = self.dom.astype(object)
        missing[0] = None
        slash, empty = self.dom.copy(), self.dom.copy()
        slash[self.dom == "P1_ses1"] = "P1/ses1"
        empty[self.dom == "P1_ses1"] = ""
        cases = {
            "domain shared by two subjects": dict(domain_ids=dom_shared),
            "segment crossing domains": dict(domain_ids=self.dom, segment_ids=seg_cross),
            "str collision": dict(domain_ids=collide),
            "missing value": dict(domain_ids=missing),
            "slash in name": dict(domain_ids=slash),
            "empty name": dict(domain_ids=empty),
            "wrong length": dict(domain_ids=self.dom[:-1]),
        }
        for name, kw in cases.items():
            with self.subTest(name), self.assertRaises(MetadataError):
                loso_unlabelled_target(self.X, self.subj, self.y, RecordingPipeline(), window_ids=self.ids, **kw)
        with self.assertRaises(ValueError):
            loso_unlabelled_target(self.X, self.subj, self.y, RecordingPipeline(), window_ids=self.ids,
                                   segment_ids=self.seg)
        with self.assertRaises(ValueError):
            loso_unlabelled_target(self.X, self.subj, self.y, RecordingPipeline(), window_ids=self.ids,
                                   domain_ids=self.dom, targets=["P1", "P1"])

    def test_identifiers_validated_before_conversion(self):
        # cases reproduced in the Codex 83 audit (H1): each must be rejected BEFORE any fit, as a list and as an
        # object array (the guarantee must not depend on the container)
        X = self.X[:4]
        y = np.array([0, 1, 0, 1])
        base = dict(subj=["p", "p", "q", "q"], dom=["p1", "p2", "q1", "q1"], seg=["s1", "s2", "s3", "s3"],
                    wid=["w0", "w1", "w2", "w3"])
        cases = {
            "domains 1 and '1' merged": dict(dom=[1, "1", "q1", "q1"]),
            "NaN domains": dict(dom=[np.nan, np.nan, "q1", "q1"]),
            "None domain": dict(dom=[None, "p2", "q1", "q1"]),
            "missing subjects": dict(subj=[None, None, "q", "q"]),
            "empty subjects": dict(subj=["", "", "q", "q"]),
            "subjects 1 and '1' merged": dict(subj=[1, "1", "q", "q"], dom=["a", "b", "q1", "q1"]),
            "NaN window id": dict(wid=["w0", np.nan, "w2", "w3"]),
            "empty segment": dict(seg=["", "s2", "s3", "s3"]),        # no crossing: only the empty name is wrong
        }
        for name, change in cases.items():
            for container in ("list", "object array"):
                kw = {**base, **change}
                if container == "object array":
                    kw = {k: np.array(v, dtype=object) for k, v in kw.items()}
                pipe = RecordingPipeline()
                with self.subTest(name, container=container):
                    with self.assertRaises(ValueError):
                        loso_unlabelled_target(X, kw["subj"], y, pipe, window_ids=kw["wid"], domain_ids=kw["dom"],
                                               segment_ids=kw["seg"])
                    self.assertEqual(pipe.calls, [], "a fit ran before the error")

    def test_valid_mixed_types_accepted(self):
        # distinct identifiers that stay distinct as text are not an error
        out = check_domains(np.array([1, 1, 2, 2]), [1.5, 1.5, "b", "b"])
        self.assertEqual(out.tolist(), ["1.5", "1.5", "b", "b"])

    def test_check_domains_returns_str(self):
        out = check_domains(self.subj, self.dom, self.seg)
        self.assertEqual(out.dtype.kind, "U")
        self.assertTrue(np.array_equal(out, self.dom))


if __name__ == "__main__":
    unittest.main()
