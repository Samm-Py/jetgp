"""
Squared distance and length-scale gradient terms for GDDEGP from the structure of its
training differences.

GDDEGP tags each direction type p with two OTI bases, e_{2p+1} for the first point of a pair and
e_{2p+2} for the second, so the training difference along input dimension k is

    diff_k(i, j) = (x_ik - x_jk) + sum_p r_pik e_{2p+1} - sum_p r_pjk e_{2p+2},

with r_pi the (normalized) ray of direction p at training point i, zero where point i has no
derivative along p. For a kernel built on the scaled squared distance, the derivative of phi with
respect to the log length scale of dimension k is c_k * diff_k**2 * phi, and its contribution to
the gradient is a contraction of the projected W with the derivatives of that OTI product.
For RQ and Matern the same holds with phi replaced by a base array (d phi / d s up to a factor:
phi / (1 + s / 2 alpha) for RQ, sigma_f**2 f'(r) / r for Matern).

``diff_k**2`` has nonzero derivatives up to second order only:

    D_0 = delta**2,  D_{e_a} = 2 delta eps_a,  D_{e_a + e_b} = 2 eps_a eps_b  (a == b included),

where eps_a is the ray component carried by basis a. By the Leibniz rule,

    sum_alpha W_alpha D_alpha(diff_k**2 * phi) = sum_{|beta| <= 2} D_beta(diff_k**2) T_beta,
    T_beta = sum_gamma binom(beta + gamma, beta) W_{beta + gamma} D_gamma(phi),

and T does not depend on k. Each length scale's term then reduces to sums over (i, j) of T times
products of input differences and ray components: matrix products, for all k at once. This
replaces one OTI product and one OTI contraction per input dimension (measured 2026-12-05: Morris
20D, n = 200, three directions: 114 ms -> 6 ms per gradient).

DDEGP is the special case with one basis per ray, the same ray at every point and on the first
point only: diff_k(i, j) = (x_ik - x_jk) + sum_p r_kp e_{p+1} (``for_global_rays``).
"""
import itertools
from collections import Counter
from math import comb

import numba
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


def _ray_components(x_train, rays_list, derivative_locations, n_bases):
    """eps[a] = (ray component carried by basis a, (n, d); 'i' or 'j'), second point negated."""
    n, d = np.shape(x_train)
    eps = []
    for a in range(n_bases):
        p, second_point = divmod(a, 2)
        R = np.zeros((n, d))
        if p < len(rays_list):
            R[np.asarray(derivative_locations[p], dtype=int)] = np.asarray(rays_list[p]).T
        eps.append((-R, 'j') if second_point else (R, 'i'))
    return eps


def _global_ray_components(n, rays, n_bases):
    """eps[a] for DDEGP: ray a's (normalized) components at every point, first point only."""
    R = np.asarray(rays, dtype=np.float64)
    return [(np.broadcast_to(R[:, a], (n, R.shape[0])), 'i') for a in range(n_bases)]


@numba.njit(cache=True)
def _sqdist_orders_01(XT, w, EwT, second_point, slots1, out):
    """
    Orders 0 and 1 of sum_k w_k diff_k**2, accumulated pair by pair (no n x n x d arrays):
    out[0, i, j] = sum_k w_k d_ijk**2 and out[slots1[b], i, j] = sum_k d_ijk EwT[b, k, p], with
    d_ijk = x_ik - x_jk and p = j if second_point[b] else i. Exactly zero where points coincide.
    """
    d, n = XT.shape
    nb = EwT.shape[0]
    dk = np.empty(n)
    for i in range(n):
        row0 = out[0, i]
        for k in range(d):
            xik = XT[k, i]
            wk = w[k]
            xk = XT[k]
            # plain loops over j, so they vectorize
            for j in range(n):
                dk[j] = xik - xk[j]
            for j in range(n):
                row0[j] += wk * dk[j] * dk[j]
            for b in range(nb):
                row = out[slots1[b], i]
                if second_point[b]:
                    e = EwT[b, k]
                    for j in range(n):
                        row[j] += dk[j] * e[j]
                else:
                    c = EwT[b, k, i]
                    for j in range(n):
                        row[j] += dk[j] * c


class TrainingStructure:
    """
    Structure of GDDEGP's training differences, to build sum_k w_k diff_k**2 directly.

    The squared distance has nonzero derivatives up to second order only (see the module
    docstring), each a weighted sum over k of products of input differences and ray
    components. ``write_sqdist`` stores them in an OTI array of the module (``n_bases`` bases)
    through ``set_all_derivs_fast``, zeroing higher orders. Measured 2026-12-05 (Morris 20D,
    n = 200, three directions): 26 -> 8 ms per squared distance.

    Orders 0 and 1 are accumulated pair by pair from the input differences x_ik - x_jk
    (``_sqdist_orders_01``), so they are exactly zero where points coincide (rounding residue
    there breaks kernels with a square root, Matern) and only x_train and the ray components
    are stored. Until 2026-12-07 the differences and their squares were stored as n x n x d
    arrays: 320 MB at n = 1000 in 20D.
    """

    def __init__(self, x_train, rays_list, derivative_locations, n_bases, eps=None):
        self.X = np.ascontiguousarray(x_train, dtype=np.float64)
        self.XT = np.ascontiguousarray(self.X.T)
        self.n_bases = n_bases
        self.eps = (eps if eps is not None
                    else _ray_components(self.X, rays_list, derivative_locations, n_bases))
        multis = [()] + [(a,) for a in range(n_bases)]
        multis += list(itertools.combinations_with_replacement(range(n_bases), 2))
        self.multis = multis
        self.slots = [_slot(m, n_bases) for m in multis]
        assert sorted(self.slots) == list(range(len(multis))) and self.slots[0] == 0
        self.factors = np.ones(len(multis))
        for m, k in zip(multis, self.slots):
            if len(m) == 2 and m[0] == m[1]:
                self.factors[k] = 2.0      # derivative of e_a**2 is 2
        nz = [a for a in range(n_bases) if np.any(self.eps[a][0])]
        self.active = set(nz)

    @classmethod
    def for_global_rays(cls, x_train, rays):
        """DDEGP's structure: one basis per column of ``rays`` (normalized like x_train)."""
        n_bases = np.shape(rays)[1]
        return cls(x_train, None, None, n_bases,
                   eps=_global_ray_components(len(x_train), rays, n_bases))

    def sqdist_derivs(self, w):
        """Derivative arrays (orders 0-2, get_all_derivs order) of sum_k w_k diff_k**2."""
        n, d = self.X.shape
        w = np.ascontiguousarray(w, dtype=np.float64)
        out = np.zeros((len(self.multis), n, n))
        # Orders 0 and 1: sum_k w_k delta**2 and 2 sum_k w_k delta eps_a, where eps_a is carried
        # by the first point of the pair (Ew at i) or the second (at j; eps already negated).
        first = [(k, m[0]) for m, k in zip(self.multis, self.slots)
                 if len(m) == 1 and m[0] in self.active]
        EwT = np.empty((len(first), d, n))
        second_point = np.zeros(len(first), dtype=np.bool_)
        for b, (_, a) in enumerate(first):
            E, side = self.eps[a]
            EwT[b] = (2 * (E * w)).T
            second_point[b] = side == 'j'
        slots1 = np.array([k for k, _ in first], dtype=np.int64)
        _sqdist_orders_01(self.XT, w, EwT, second_point, slots1, out)
        # Order 2: 2 sum_k w_k eps_a eps_b (no input differences)
        for m, k in zip(self.multis, self.slots):
            if len(m) < 2 or any(a not in self.active for a in m):
                continue
            (Ea, sa), (Eb, sb) = self.eps[m[0]], self.eps[m[1]]
            if sa == sb == 'i':
                out[k] = 2 * np.einsum('ik,ik->i', Ea * w, Eb)[:, None]
            elif sa == sb == 'j':
                out[k] = 2 * np.einsum('jk,jk->j', Ea * w, Eb)[None, :]
            else:
                Ei, Ej = (Ea, Eb) if sa == 'i' else (Eb, Ea)
                out[k] = 2 * (Ei * w) @ Ej.T
        return out

    def write_sqdist(self, w, sqdist):
        sqdist.set_all_derivs_fast(self.factors, self.sqdist_derivs(w))
        return sqdist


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

    def __init__(self, x_train, rays_list, derivative_locations, n_bases, deriv_order, eps=None):
        self.X = np.ascontiguousarray(x_train, dtype=np.float64)
        self.n_bases = n_bases
        self.deriv_order = deriv_order
        # eps[a]: ray component carried by basis a, (n, d), and the point it belongs to
        # ('i' = first point of the pair, 'j' = second); the second point enters with a minus.
        self.eps = (eps if eps is not None
                    else _ray_components(self.X, rays_list, derivative_locations, n_bases))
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

    @classmethod
    def for_global_rays(cls, x_train, rays, n_bases, deriv_order):
        """DDEGP's structure: basis a carries column a of ``rays`` (normalized like x_train)."""
        return cls(x_train, None, None, n_bases, deriv_order,
                   eps=_global_ray_components(len(x_train), rays, n_bases))

    def terms(self, W_proj, base_exp):
        """
        Return G of shape (d,), G_k = sum_alpha <W_proj[alpha], D_alpha(diff_k**2 * base)>.

        ``W_proj`` is the optimizer's projected W and ``base_exp`` the derivatives of the base
        array (phi for SE), both of shape (n_dir, n, n) in get_all_derivs order.
        """
        X = self.X
        T = np.zeros((len(self.beta),) + W_proj.shape[1:])
        for kb, kg, ka, c in self.pairs:
            if c == 1.0:
                T[kb] += W_proj[ka] * base_exp[kg]
            else:
                T[kb] += c * (W_proj[ka] * base_exp[kg])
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
