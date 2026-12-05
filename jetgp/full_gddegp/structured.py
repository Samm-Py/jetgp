"""
Length-scale gradient terms for GDDEGP from the structure of its training differences.

GDDEGP tags each direction type p with two OTI bases, e_{2p+1} for the first point of a pair and
e_{2p+2} for the second, so the training difference along input dimension k is

    diff_k(i, j) = (x_ik - x_jk) + sum_p r_pik e_{2p+1} - sum_p r_pjk e_{2p+2},

with r_pi the (normalized) ray of direction p at training point i, zero where point i has no
derivative along p. For a kernel built on the scaled squared distance, the derivative of phi with
respect to the log length scale of dimension k is c_k * diff_k**2 * phi, and its contribution to
the gradient is a contraction of the projected W with the derivatives of that OTI product.

``diff_k**2`` has nonzero derivatives up to second order only:

    D_0 = delta**2,  D_{e_a} = 2 delta eps_a,  D_{e_a + e_b} = 2 eps_a eps_b  (a == b included),

where eps_a is the ray component carried by basis a. By the Leibniz rule,

    sum_alpha W_alpha D_alpha(diff_k**2 * phi) = sum_{|beta| <= 2} D_beta(diff_k**2) T_beta,
    T_beta = sum_gamma binom(beta + gamma, beta) W_{beta + gamma} D_gamma(phi),

and T does not depend on k. Each length scale's term then reduces to sums over (i, j) of T times
products of input differences and ray components: matrix products, for all k at once. This
replaces one OTI product and one OTI contraction per input dimension (measured 2026-12-05: Morris
20D, n = 200, three directions: 114 ms -> 6 ms per gradient).
"""
import itertools
from collections import Counter
from math import comb

import numpy as np
import pyoti.core as coti


def _slot(multi_index, n_bases):
    """Position of a derivative (tuple of 0-based bases, repeated by power) in get_all_derivs."""
    if not multi_index:
        return 0
    counts = Counter(multi_index)
    idx, order = coti.imdir([[b + 1, p] for b, p in sorted(counts.items())])
    return sum(coti.ndir_order(n_bases, o) for o in range(order)) + idx


def _binom(alpha, beta):
    ca, cb = Counter(alpha), Counter(beta)
    out = 1
    for b, k in ca.items():
        out *= comb(k, cb.get(b, 0))
    return out


class StructuredGradient:
    """
    Per-dimension terms sum_alpha W_alpha D_alpha(diff_k**2 * phi) for all k at once.

    Parameters
    ----------
    x_train : ndarray of shape (n, d)
        Training inputs, as the differences were built from (normalized if the model is).
    rays_list : list of ndarray
        rays_list[p] has shape (d, len(derivative_locations[p])).
    derivative_locations : list of list of int
        Training points carrying a derivative along each direction type.
    n_bases : int
        OTI bases of the derivative arrays (2 per direction type, or fewer if the last
        directions are unused).
    deriv_order : int
        Order of the derivative arrays (2 * n_order).
    """

    def __init__(self, x_train, rays_list, derivative_locations, n_bases, deriv_order):
        self.X = np.ascontiguousarray(x_train, dtype=np.float64)
        n, d = self.X.shape
        self.n_bases = n_bases
        self.deriv_order = deriv_order
        # eps[a]: ray component carried by basis a, (n, d), and the point it belongs to
        # ('i' = first point of the pair, 'j' = second); the second point enters with a minus.
        self.eps = []
        for a in range(n_bases):
            p, second_point = divmod(a, 2)
            R = np.zeros((n, d))
            if p < len(rays_list):
                R[np.asarray(derivative_locations[p], dtype=int)] = np.asarray(rays_list[p]).T
            self.eps.append((-R, 'j') if second_point else (R, 'i'))
        # Leibniz table for T_beta, |beta| <= 2.
        multis = [()]
        for order in range(1, deriv_order + 1):
            multis += list(itertools.combinations_with_replacement(range(n_bases), order))
        self.beta = [m for m in multis if len(m) <= 2]
        self.slot = {m: _slot(m, n_bases) for m in multis}
        pairs = []
        for kb, b in enumerate(self.beta):
            for g in multis:
                alpha = tuple(sorted(b + g))
                if len(alpha) <= deriv_order:
                    pairs.append((kb, self.slot[g], self.slot[alpha], float(_binom(alpha, b))))
        self.pairs = pairs

    def terms(self, W_proj, phi_exp):
        """
        Return G of shape (d,), G_k = sum_alpha <W_proj[alpha], D_alpha(diff_k**2 * phi)>.

        ``W_proj`` and ``phi_exp`` are the optimizer's projected W and the derivatives of phi,
        both of shape (n_dir, n, n) in get_all_derivs order.
        """
        X = self.X
        T = np.zeros((len(self.beta),) + W_proj.shape[1:])
        for kb, kg, ka, c in self.pairs:
            if c == 1.0:
                T[kb] += W_proj[ka] * phi_exp[kg]
            else:
                T[kb] += c * (W_proj[ka] * phi_exp[kg])
        G = np.zeros(X.shape[1])
        for kb, b in enumerate(self.beta):
            Tb = T[kb]
            if len(b) == 0:      # delta**2 = x_i**2 + x_j**2 - 2 x_i x_j
                X2 = X * X
                G += X2.T @ Tb.sum(1) + X2.T @ Tb.sum(0) - 2 * np.einsum('ik,ik->k', X, Tb @ X)
            elif len(b) == 1:    # 2 delta eps_a
                E, side = self.eps[b[0]]
                if side == 'i':
                    G += 2 * (np.einsum('ik,ik,i->k', E, X, Tb.sum(1)) - np.einsum('ik,ik->k', E, Tb @ X))
                else:
                    G += 2 * (np.einsum('ik,ik->k', X, Tb @ E) - np.einsum('jk,jk,j->k', X, E, Tb.sum(0)))
            else:                # 2 eps_a eps_b
                (Ea, sa), (Eb, sb) = self.eps[b[0]], self.eps[b[1]]
                if sa == sb == 'i':
                    G += 2 * np.einsum('ik,ik,i->k', Ea, Eb, Tb.sum(1))
                elif sa == sb == 'j':
                    G += 2 * np.einsum('jk,jk,j->k', Ea, Eb, Tb.sum(0))
                else:
                    Ei, Ej = (Ea, Eb) if sa == 'i' else (Eb, Ea)
                    G += 2 * np.einsum('ik,ik->k', Ei, Tb @ Ej)
        return G
