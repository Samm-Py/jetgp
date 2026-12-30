// The kernels, each as a function g(s) of ONE number, s = sum_i theta_i^2 (x_i - x'_i)^2, and its derivatives g, g', g'', ... in s.
// Everything else (inputs, directions, orders) is in covariance.hpp and is the same for every kernel.
#pragma once
#include "otinum/otinum.hpp"
#include <Kokkos_Core.hpp>
#include <cmath>

namespace jetgp {

inline constexpr int max_order = 6;                    // the highest derivative order of an observation
inline constexpr int max_jet = 2 * max_order + 1;      // g is needed up to the orders of both observations, plus one for the likelihood's gradient
inline constexpr int max_smoothness = 20;

enum class KernelName { SE, Matern };

// Sparrow differentiates f: g[k] = the k-th derivative of f at s, k = 0..n. A new kernel of s only has to write f.
template <int N = 1, class F>
KOKKOS_INLINE_FUNCTION void sparrow_jet(const F& f, int n, double s, double* g) {
  if constexpr (N < max_jet) {
    if (n > N) { sparrow_jet<N + 1>(f, n, s, g); return; }
  }
  using T = oti::otinum<1, N>;
  const T v = f(T::variable(0, s));
  double factorial = 1;
  for (int k = 0; k <= n; ++k) { if (k > 1) factorial *= k; g[k] = factorial * v[k]; }
}

struct SquaredExponential {
  template <class T> KOKKOS_INLINE_FUNCTION T operator()(const T& s) const { return oti::exp(s * -0.5); }
};

// Matern of smoothness nu = p + 1/2. In z = sqrt(2 nu s) it is w_p(z) / w_p(0) with w_j(z) = z^(j+1/2) K_(j+1/2)(z), up to a constant. It is written with sqrt(s), which
// has no derivative at s = 0 (a point with itself), but each derivative in s is again one of the w's: d w_j / ds = -nu w_(j-1). The w's follow from
//   w_0 = exp(-z),  w_1 = (1 + z) exp(-z),  w_(j+1) = (2j + 1) w_j + z^2 w_(j-1)   (positive terms only, so nothing cancels),
//   w_(-1-j) = w_j / z^(2j+1).
// The last ones grow without limit as z goes to 0, but only for derivatives beyond the p-th, where they multiply products of slopes of s that go to 0 faster (as long as no
// observation has an order above p): there we put 0.
KOKKOS_INLINE_FUNCTION void matern_jet(int p, int n, double s, double* g) {
  const double nu = p + 0.5, z2 = 2 * nu * s, z = Kokkos::sqrt(z2);
  double w[max_smoothness + max_jet + 1];
  const int top = n - p - 1 > p ? n - p - 1 : p;
  w[0] = Kokkos::exp(-z);
  if (top > 0) w[1] = (1 + z) * w[0];
  for (int j = 1; j < top; ++j) w[j + 1] = (2 * j + 1) * w[j] + z2 * w[j - 1];
  double c = 1;
  for (int j = 1; j <= p; ++j) c /= 2 * j - 1;         // 1 / w_p(0)
  double power = z;                                    // z^(2j+1)
  for (int k = 0; k <= n; ++k) {
    if (k <= p) g[k] = c * w[p - k];
    else { g[k] = z < 1e-20 ? 0.0 : c * w[k - p - 1] / power; power *= z2; }
    c *= -nu;
  }
}

struct Kernel {
  KernelName name;
  int smoothness;                                      // Matern's p
  KOKKOS_INLINE_FUNCTION void jet(int n, double s, double* g) const {
    if (name == KernelName::SE) sparrow_jet(SquaredExponential{}, n, s, g);
    else matern_jet(smoothness, n, s, g);
  }
};

}  // namespace jetgp
