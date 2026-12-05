"""
Length-scale gradient terms for first-order DEGP from the structure of its training differences.

DEGP's difference along input dimension k carries a single OTI basis with coefficient 1:
diff_k(i, j) = (x_ik - x_jk) + e_{k+1}. For a kernel built on the scaled squared distance, the
derivative of phi with respect to the log length scale of dimension k is c_k * diff_k**2 * base
(base = phi for SE, phi / (1 + s / 2 alpha) for RQ, sigma_f**2 f'(r) / r for Matern), and its
gradient contribution contracts the projected W with the derivatives of that OTI product.

``diff_k**2`` has three nonzero derivatives: D_0 = delta**2, D_{e_k} = 2 delta, D_{2 e_k} = 2. By
the Leibniz rule (see jetgp.full_gddegp.structured for the general case),

    G_k = sum_ij [delta_ijk**2 T_0 + 2 delta_ijk T_{e_k} + 2 T_{2 e_k}],
    T_0 = sum_gamma W_gamma D_gamma(base),
    T_{e_k} = W_{e_k} base_0 + sum_m binom(e_k + e_m, e_k) W_{e_k + e_m} D_{e_m}(base),
    T_{2 e_k} = W_{2 e_k} base_0      (first-order DEGP: derivative arrays of order 2),

so W and the base's derivatives are read about once instead of once per dimension. Measured
2026-12-05 (Morris 20D): 66 -> 7 ms per gradient at n = 100, 255 -> 31 ms at n = 200, against the
per-dimension fused C routine (fused_grad_all_dims); SDEGP blocks of ~22 points: 2.6 -> 0.2 ms.
"""
import numpy as np

from jetgp.full_gddegp.structured import _slot


class DegpStructuredGradient:
    """
    Per-dimension terms G_k = sum_alpha <W_proj[alpha], D_alpha(diff_k**2 * base)>, all k at once.

    Parameters
    ----------
    x_train : ndarray of shape (n, d)
        Training inputs as the differences were built from (normalized if the model is).
        The derivative arrays must have d bases and order 2 (first-order DEGP).
    """

    def __init__(self, x_train=None, delta=None):
        if delta is None:
            X = np.ascontiguousarray(x_train, dtype=np.float64)
            delta = X[:, None, :] - X[None, :, :]
        n, _, d = delta.shape
        self.delta_t = np.ascontiguousarray(delta.transpose(2, 0, 1))    # (d, n, n)
        self.delta_sq_flat = (delta * delta).reshape(n * n, d)
        self.s1 = np.array([_slot((k,), d) for k in range(d)])
        self.s2 = np.array([[_slot(tuple(sorted((k, m))), d) for m in range(d)] for k in range(d)])
        self.c2 = np.where(np.eye(d, dtype=bool), 2.0, 1.0)              # binom(e_k + e_m, e_k)
        self.d = d
        # Small blocks (SDEGP): one vectorized pass over all dimensions is faster; it gathers
        # d * d * n * n numbers, so larger problems loop over dimensions instead.
        self.vectorized = d * d * n * n <= 500_000

    @classmethod
    def from_differences(cls, differences_by_dim):
        """Build from the model's OTI difference arrays (their real parts are the input differences)."""
        return cls(delta=np.stack([np.asarray(dk.real) for dk in differences_by_dim], axis=-1))

    def terms(self, W_proj, base_exp):
        """G of shape (d,), from W_proj and base_exp of shape (n_dir, n, n) in get_all_derivs order."""
        T0 = np.einsum('gij,gij->ij', W_proj, base_exp)
        G = self.delta_sq_flat.T @ T0.ravel()
        base0 = base_exp[0]
        base1 = base_exp[self.s1]
        if self.vectorized:
            T_e = W_proj[self.s1] * base0 + np.einsum('km,kmij,mij->kij', self.c2, W_proj[self.s2], base1)
            G += 2.0 * np.einsum('kij,kij->k', self.delta_t, T_e)
            G += 2.0 * np.einsum('kij,ij->k', W_proj[np.diag(self.s2)], base0)
            return G
        for k in range(self.d):
            T_ek = W_proj[self.s1[k]] * base0
            T_ek += np.einsum('m,mij,mij->ij', self.c2[k], W_proj[self.s2[k]], base1)
            G[k] += 2.0 * np.vdot(self.delta_t[k], T_ek)
            G[k] += 2.0 * np.vdot(W_proj[self.s2[k, k]], base0)
        return G
