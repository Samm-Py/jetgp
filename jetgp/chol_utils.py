"""Linear-algebra helpers shared by the hyperparameter optimizers."""
import numba
import numpy as np
from scipy.linalg.lapack import dpotri


@numba.njit(parallel=True, cache=True)
def _fill_sym_minus_outer(A, alpha, scale):
    """In place, for j >= i: A[i, j] = A[j, i] = scale * (A[i, j] - alpha[i] * alpha[j]).

    Reads only the upper triangle of A (contiguous rows for a C-ordered array) and
    mirrors it. Row i reads only row i's upper part and writes row i plus column i
    below the diagonal, which no other row reads, so the parallel loop is race-free.
    """
    N = A.shape[0]
    for i in numba.prange(N):
        ai = alpha[i]
        for j in range(i, N):
            val = scale * (A[i, j] - ai * alpha[j])
            A[i, j] = val
            A[j, i] = val


def inv_minus_outer_from_cholesky(L, alpha, scale=1.0):
    """
    Return W = scale * (K^-1 - alpha alpha^T) from the lower Cholesky factor of K.

    This is the matrix the NLL gradient needs: dNLL/dtheta = 0.5 * tr(W dK/dtheta)
    with alpha = K^-1 y.

    Parameters
    ----------
    L : ndarray of shape (N, N)
        Lower Cholesky factor of K, e.g. from ``scipy.linalg.cho_factor(K, lower=True)``.
        Its upper triangle is ignored, so cho_factor's output can be passed as is.
    alpha : ndarray of shape (N,) or (N, 1)
        K^-1 y.
    scale : float, default 1.0
        Multiplier applied to the whole matrix (e.g. a submodel weight).

    Returns
    -------
    W : ndarray of shape (N, N), C-contiguous, symmetric.

    Notes
    -----
    LAPACK ``dpotri`` inverts K from its Cholesky factor in about 2N^3/3 flops,
    against about 2N^3 for ``cho_solve((L, True), np.eye(N))``, and needs no N x N
    identity. For N = 3100 this took 0.26 s instead of 0.53 s on an 8-core laptop.
    """
    Kinv, info = dpotri(L, lower=1)  # Fortran-ordered copy; K^-1 in its lower triangle
    if info != 0:
        raise np.linalg.LinAlgError(f"dpotri failed (info={info})")
    A = Kinv.T  # C-contiguous view; K^-1 is in its upper triangle
    if not A.flags.c_contiguous:
        A = np.ascontiguousarray(A)
    _fill_sym_minus_outer(A, np.ascontiguousarray(np.ravel(alpha), dtype=np.float64), float(scale))
    return A
