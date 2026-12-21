"""MDM without domain adaptation: the reference row of every panel (not part of the package API).

MDM (log-Euclidean class means, Riemannian distance: ``lgctk.pipelines.MDM_METRIC``) fitted on the labelled SOURCE
windows only, on covariances without LGC, UDN or re-centring. The target is only predicted: none of its windows, and
no calibration or adaptation label, enters the fit. The adapters plug into the package evaluators, so the MDM row is
scored on exactly the same test windows as the domain-adaptation rows of its panel. Fit and predict run with one BLAS
thread, as in the reference runs.
"""
import numpy as np
from pyriemann.classification import MDM
from threadpoolctl import threadpool_limits

from lgctk.pipelines import MDM_METRIC


class SourceOnlyMDM:
    """MDM fitted on the source windows only."""

    def fit(self, X_source, y_source):
        X_source, y_source = np.asarray(X_source), np.asarray(y_source).astype(int)
        if len(X_source) != len(y_source):
            raise ValueError("X_source and y_source differ in length")
        with threadpool_limits(limits=1):
            self.estimator_ = MDM(metric=MDM_METRIC, n_jobs=1).fit(X_source, y_source)
        self.n_fit_ = len(X_source)
        return self

    def predict(self, X):
        with threadpool_limits(limits=1):
            return np.asarray(self.estimator_.predict(np.asarray(X))).astype(int)


class UnlabelledTargetMDM(SourceOnlyMDM):
    """Adapter for :func:`lgctk.loso_unlabelled_target`: the target windows are only predicted."""

    def fit_predict(self, X, domains, target_domain, y_source):
        X, domains = np.asarray(X), np.asarray(domains).astype(str)
        source = domains != str(target_domain)
        self.fit(X[source], y_source)
        return self.predict(X[~source])


class CalibratedPanelMDM(SourceOnlyMDM):
    """Adapter for :func:`lgctk.loso_calibrated`: the target calibration (or adaptation) windows and their labels are
    ignored by construction; the target test windows are only predicted."""

    def fit_predict(self, X_source, y_source, source_domains, X_calib, y_calib, X_test, target_domain):
        self.fit(X_source, y_source)
        return self.predict(X_test)
