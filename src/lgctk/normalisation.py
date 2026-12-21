"""Unit-determinant normalisation (UDN) of symmetric positive definite (SPD) matrices.

For an ``n x n`` SPD matrix ``C``, UDN returns ``N(C) = C / det(C)**(1/n)``, the positive multiple of ``C`` with
determinant 1. It removes the overall scale of each matrix and keeps its eigenvectors and the ratios between its
eigenvalues; it does not preserve the trace. It is computed through the log-determinant,
``C / exp(logdet(C) / n)``, so that large or small determinants do not overflow.

UDN is a pure function: it has no fitted state, receives no labels and transforms every matrix independently. It can
be placed before or after other steps of a pipeline (:class:`lgctk.pipelines.RCTMDM` and
:class:`lgctk.pipelines.TSALR` expose it through ``udn=True``).
"""
import numpy as np

SYMMETRY_RTOL = 1e-6     # max |C - C^T| allowed, relative to max(1, max|C|) of each matrix
LOGDET_TOL = 1e-8        # max |logdet N(C)| accepted on output


class NormalisationError(ArithmeticError):
    """Raised when a valid SPD input cannot be normalised to unit determinant within ``LOGDET_TOL``.

    This can happen for very ill-conditioned matrices, whose log-determinant is not recovered accurately enough.
    """


def unit_determinant(covs):
    """Normalise each matrix of a stack to unit determinant.

    Parameters
    ----------
    covs : array-like of real numbers, shape (n_matrices, n, n)
        Non-empty stack of SPD matrices (e.g. covariance matrices). Symmetry is checked within a tolerance
        (``SYMMETRY_RTOL``), not as exact equality; positive definiteness is checked on the eigenvalues. The input is
        never regularised, clipped or symmetrised.

    Returns
    -------
    ndarray of float64, shape (n_matrices, n, n)
        A new array ``C / exp(logdet(C) / n)`` per matrix; the input is not modified.

    Raises
    ------
    ValueError
        If the input is not a non-empty real stack of square matrices, contains non-finite values, or a matrix is not
        symmetric within tolerance or not positive definite.
    NormalisationError
        If a normalised matrix is not finite or its log-determinant deviates from 0 by more than ``LOGDET_TOL``.
    """
    covs = np.asarray(covs)
    if np.iscomplexobj(covs) or covs.dtype.kind not in "iuf":
        raise ValueError(f"covariances must be real numbers, got dtype {covs.dtype}")
    if covs.ndim != 3 or covs.shape[1] != covs.shape[2] or covs.shape[0] == 0 or covs.shape[1] == 0:
        raise ValueError(f"covariances must be a non-empty stack of shape (n_matrices, n, n), got {covs.shape}")
    X = np.array(covs, dtype=np.float64, copy=True)
    if not np.isfinite(X).all():
        raise ValueError("covariances contain non-finite values")
    asym = np.max(np.abs(X - np.swapaxes(X, -1, -2)), axis=(-2, -1))
    scale = np.maximum(1.0, np.max(np.abs(X), axis=(-2, -1)))
    bad = np.flatnonzero(asym > SYMMETRY_RTOL * scale)
    if len(bad):
        raise ValueError(f"matrix {int(bad[0])} is not symmetric within tolerance ({len(bad)} matrices in total)")
    bad = np.flatnonzero(np.linalg.eigvalsh(X).min(axis=-1) <= 0)
    if len(bad):
        raise ValueError(f"matrix {int(bad[0])} is not positive definite ({len(bad)} matrices in total)")
    sign, logdet = np.linalg.slogdet(X)
    bad = np.flatnonzero((sign != 1) | ~np.isfinite(logdet))
    if len(bad):
        raise ValueError(f"matrix {int(bad[0])} has no finite positive determinant ({len(bad)} matrices in total)")

    with np.errstate(over="ignore"):                          # overflow is detected and reported just below
        out = X / np.exp(logdet / X.shape[-1])[:, None, None]

    if not np.isfinite(out).all():
        raise NormalisationError("normalised matrices contain non-finite values")
    sign_out, logdet_out = np.linalg.slogdet(out)
    bad = np.flatnonzero((sign_out != 1) | ~(np.abs(logdet_out) <= LOGDET_TOL))
    if len(bad):
        raise NormalisationError(f"matrix {int(bad[0])}: |logdet N(C)| exceeds {LOGDET_TOL} or the sign is not +1 "
                                 f"({len(bad)} matrices in total)")
    return out
