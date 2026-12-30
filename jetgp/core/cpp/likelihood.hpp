// The negative log marginal likelihood of any observations and its gradient, in the memory of one matrix that is refilled for every evaluation.
//
//   L = 1/2 y' A^-1 y + 1/2 log det A + N/2 log(2 pi),   A = K + nugget diag(K) + noise,
//   dL = 1/2 sum_re W_re dA_re,   W = A^-1 - alpha alpha',   alpha = A^-1 y.
//
// The length scales reach an entry of K only through s, the slopes u of its rays and the products h = c' H c of its directions (covariance.hpp), so the gradient goes backwards:
// weigh each entry's derivatives in s, u and h by W and add them up in tables as small as those the filling starts from; only then multiply by the derivatives of s, u and h,
//   ds / d ln theta_i = 2 theta_i^2 D_i^2,   du / d ln theta_i = 4 theta_i^2 D_i c_i,   dh / d ln theta_i = 4 theta_i^2 c_i c'_i.
#pragma once
#include "linalg.hpp"
#include <cmath>
#include <numeric>

namespace jetgp {

// From the inverse of A (lower triangle) to the small tables. On the CPU one task takes all the observations at a point and is the only one to write in that point's part of each
// table; on a GPU every entry is its own task and adds atomically.
struct Backward {
  Side A; long d; bool tabled; double nugget;
  Device<const double***> G; Device<const double**> U, H, W, inverse; Device<const double*> alpha;
  Device<const int*> split_start, split_blocks; Device<const int***> split;
  Device<const int*> point_start, point_rows;          // the observations at each point
  Device<double**> S, own, other;                      // the sums of dK/ds (point, point), and of dK/du for the row's rays (ray, point) and the column's rays (point, ray)
  Device<double**> products;                           // the sums of dK/dh: on the CPU already times c_i c'_i (point, input); on a GPU by direction (tabled) or times c_i c'_i by ray

  KOKKOS_INLINE_FUNCTION static void add(double& to, double v) { if constexpr (on_host) to += v; else Kokkos::atomic_add(&to, v); }
  KOKKOS_INLINE_FUNCTION double dot(const double* a, const double* b) const { double h = 0; for (long i = 0; i < d; ++i) h += a[i] * b[i]; return h; }
  KOKKOS_INLINE_FUNCTION double product(int a, int b) const { return tabled ? H(A.ray(a), A.ray(b)) : dot(&A.V(A.ray(a), 0), &W(A.ray(b), 0)); }
  KOKKOS_INLINE_FUNCTION void add_product(int p, int a, int b, double v) const {
    const int c = A.ray(a), e = A.ray(b);
    if constexpr (on_host) { double* z = &products(p, 0); const double *x = &A.V(c, 0), *y = &A.V(e, 0); for (long i = 0; i < d; ++i) z[i] += v * x[i] * y[i]; }
    else if (tabled) add(products(c, e), v);
    else for (long i = 0; i < d; ++i) add(products(a, i), v * A.V(c, i) * A.V(e, i));
  }

  KOKKOS_INLINE_FUNCTION void entry(long r, long e) const {
    const int p = A.row_point(r), q = A.row_point(e), ma = A.row_order(r), mb = A.row_order(e);
    double w = inverse(r, e) - alpha(r) * alpha(e);
    w *= r == e ? 1 + nugget : 2;                      // an entry off the diagonal stands for its mirror image too
    if (ma + mb == 0) add(S(p, q), w * G(p, q, 1));
    else if (mb == 0 && ma == 1) { const int a = A.row_rays(r, 0); add(S(p, q), w * G(p, q, 2) * U(a, q)); add(own(a, q), w * G(p, q, 1)); }
    else if (ma == 0 && mb == 1) { const int b = A.row_rays(e, 0); add(S(p, q), w * G(p, q, 2) * U(b, p)); add(other(p, b), w * G(p, q, 1)); }
    else if (ma == 1 && mb == 1) {
      const int a = A.row_rays(r, 0), b = A.row_rays(e, 0); const double ua = U(a, q), ub = U(b, p), g1 = w * G(p, q, 1), g2 = w * G(p, q, 2);
      add(S(p, q), w * G(p, q, 3) * ua * ub - g2 * product(a, b));
      add(own(a, q), g2 * ub); add(other(p, b), g2 * ua); add_product(p, a, b, -g1);
    } else any_order(r, e, p, q, ma, mb, mb % 2 ? -w : w);
  }

  KOKKOS_INLINE_FUNCTION void any_order(long r, long e, int p, int q, int ma, int mb, double w) const {
    const int m = ma + mb;
    int ray[2 * max_order]; double u[2 * max_order], h[2 * max_order][2 * max_order], du[2 * max_order], dh[2 * max_order][2 * max_order], ds = 0;
    for (int i = 0; i < m; ++i) { ray[i] = i < ma ? A.row_rays(r, i) : A.row_rays(e, i - ma); u[i] = i < ma ? U(ray[i], q) : -U(ray[i], p); du[i] = 0; }
    for (int i = 0; i < m; ++i) for (int j = i + 1; j < m; ++j) { h[i][j] = product(ray[i], ray[j]); dh[i][j] = 0; }
    for (int t = split_start(m); t < split_start(m + 1); ++t) {
      const int blocks = split_blocks(t);
      double before[2 * max_order + 1], after = 1;     // before[b]: the product of the blocks before b; after: of those behind it. No division: a factor may be 0
      before[0] = 1;
      for (int b = 0; b < blocks; ++b) { const int i = split(t, b, 0), j = split(t, b, 1); before[b + 1] = before[b] * (j < 0 ? u[i] : h[i][j]); }
      ds += G(p, q, blocks + 1) * before[blocks];
      const double g = G(p, q, blocks);
      for (int b = blocks - 1; b >= 0; --b) {
        const int i = split(t, b, 0), j = split(t, b, 1); const double v = g * before[b] * after;
        if (j < 0) { du[i] += v; after *= u[i]; } else { dh[i][j] += v; after *= h[i][j]; }
      }
    }
    add(S(p, q), w * ds);
    for (int i = 0; i < m; ++i) { if (i < ma) add(own(ray[i], q), w * du[i]); else add(other(p, ray[i]), -w * du[i]); }
    for (int i = 0; i < m; ++i) for (int j = i + 1; j < m; ++j) add_product(p, ray[i], ray[j], w * dh[i][j]);
  }

  KOKKOS_INLINE_FUNCTION void operator()(const long i, const long j) const {
    if constexpr (on_host) { const long r = point_rows(point_start(i) + j); for (long e = 0; e <= r; ++e) entry(r, e); }
    else entry(i, j);
  }
};

// The CPU's tasks: a point, and its observations one after the other.
struct BackwardPoint {
  Backward f;
  KOKKOS_INLINE_FUNCTION void operator()(const long p, const long) const { for (long j = 0; j < f.point_start(p + 1) - f.point_start(p); ++j) f(p, j); }
};

// From the small tables to dL / d ln theta_i, for one input i.
struct Collect {
  Side A; bool tabled; Device<const double*> t2; Device<const double**> S, own, other, products; Device<double*> out;
  KOKKOS_INLINE_FUNCTION void operator()(const Kokkos::TeamPolicy<Exec>::member_type& team) const {
    const long i = team.league_rank(), n = A.points; double from_s = 0, from_u = 0, from_h = 0;
    Kokkos::parallel_reduce(Kokkos::TeamVectorRange(team, n * n), [&](const long k, double& sum) { const double D = A.X(k / n, i) - A.X(k % n, i); sum += S(k / n, k % n) * D * D; }, from_s);
    Kokkos::parallel_reduce(Kokkos::TeamVectorRange(team, A.rays * n), [&](const long k, double& sum) {
      const long a = k / n, q = k % n; sum += (own(a, q) + other(q, a)) * (A.X(A.ray_point(a), i) - A.X(q, i)) * A.V(A.ray(a), i); }, from_u);
    const bool by_direction = !on_host && tabled; const long columns = by_direction ? A.directions : 1;
    Kokkos::parallel_reduce(Kokkos::TeamVectorRange(team, (long)products.extent(0) * columns), [&](const long k, double& sum) {
      sum += by_direction ? products(k / columns, k % columns) * A.V(k / columns, i) * A.V(k % columns, i) : products(k, i); }, from_h);
    Kokkos::single(Kokkos::PerTeam(team), [&] { out(i) = t2(i) * (from_s + 2 * from_u + 2 * from_h); });
  }
};

struct Evaluation {
  bool ok = false;                                     // false: the factorization failed, or the result is not finite
  double value = 0, signal = 0, noise = 0;             // L, dL / d ln(sigma_f), dL / d ln(sigma_n)
  std::vector<double> theta;                           // dL / d ln(theta_i)
};

class Likelihood {
 public:
  // y; for each observation, the factor on the fitted noise variance and the known noise variance
  Likelihood(const Observations& o, const std::vector<double>& y_, const std::vector<double>& scale_, const std::vector<double>& known_, Kernel kernel)
      : n(o.rows), d(o.inputs), covariance(o, nullptr, kernel, 1), K(fresh<double**>("K", n, n)), y(copy(y_)), scale(copy(scale_)), known(copy(known_)),
        alpha(Kokkos::view_alloc(Kokkos::WithoutInitializing, "alpha"), n), slope(Kokkos::view_alloc(Kokkos::WithoutInitializing, "slope"), d), cholesky(K) {
    if ((long)y_.size() != n || (long)scale_.size() != n || (long)known_.size() != n) throw std::invalid_argument("y and the noises need one number per observation");
    std::vector<int> start(o.points + 1, 0), rows(n);
    for (int p : o.row_point) ++start[p + 1];
    std::partial_sum(start.begin(), start.end(), start.begin());
    std::vector<int> next(start.begin(), start.end() - 1);
    for (long r = 0; r < n; ++r) rows[next[o.row_point[r]]++] = (int)r;
    point_start = copy(start); point_rows = copy(rows);
  }

  Evaluation evaluate(const std::vector<double>& theta, double signal_variance, double noise_variance, double nugget, bool gradient) {
    Evaluation result; result.theta.assign(d, 0.0);
    covariance.fill(theta, signal_variance, K);
    {
      const auto K_ = K; const auto scale_ = scale, known_ = known;
      Kokkos::parallel_for("jetgp::noise", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(const long i) { K_(i, i) = K_(i, i) * (1 + nugget) + noise_variance * scale_(i) + known_(i); });
      Kokkos::fence();
    }
    if (!cholesky.factor()) return result;
    Kokkos::deep_copy(alpha, y);
    if (!cholesky.solve(alpha)) return result;
    double fit = 0, half_log_det = 0;
    {
      const auto K_ = K; const auto y_ = y; const auto alpha_ = alpha;
      Kokkos::parallel_reduce("jetgp::value", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(const long i, double& f, double& l) { f += y_(i) * alpha_(i); l += Kokkos::log(K_(i, i)); }, fit, half_log_det);
    }
    result.value = 0.5 * fit + half_log_det + 0.5 * n * std::log(2 * 3.14159265358979323846);
    result.ok = std::isfinite(result.value);
    if (!gradient || !result.ok) return result;

    result.ok = cholesky.invert();
    if (!result.ok) return result;
    double fitted = 0, all = 0;                        // sum_i W_ii c_i and sum_i W_ii noise_i
    {
      const auto K_ = K; const auto alpha_ = alpha; const auto scale_ = scale, known_ = known;
      Kokkos::parallel_reduce("jetgp::noise_slope", Kokkos::RangePolicy<Exec>(0, n), KOKKOS_LAMBDA(const long i, double& f, double& a) {
        const double w = K_(i, i) - alpha_(i) * alpha_(i); f += w * scale_(i); a += w * (noise_variance * scale_(i) + known_(i)); }, fitted, all);
    }
    result.noise = noise_variance * fitted;
    result.signal = (double)n - fit - all;             // sum W (A - noise), and sum W A = N - y' alpha: no second matrix needed
    backward(nugget);
    Kokkos::deep_copy(Host<double*>(result.theta.data(), d), slope);
    result.ok = std::isfinite(result.noise) && std::isfinite(result.signal);
    for (double g : result.theta) result.ok = result.ok && std::isfinite(g);
    return result;
  }

 private:
  friend class Posterior;                              // predicts with the factor and alpha of the last evaluation
  void backward(double nugget) {
    const auto& c = covariance;
    const long rays = c.A.rays, points = c.A.points;
    if (!S.data()) {                                   // at the first gradient; all four or none: running out of memory halfway must not leave some of them missing
      const auto s = fresh<double**>("S", points, points), o = fresh<double**>("own", rays, points), t = fresh<double**>("other", points, rays);
      const auto h = on_host ? fresh<double**>("products", points, d) : c.tabled ? fresh<double**>("products", c.A.directions, c.A.directions) : fresh<double**>("products", rays, d);
      S = s; own = o; other = t; products = h;
    }
    for (const auto& t : {S, own, other, products}) Kokkos::deep_copy(t, 0.0);
    const Backward f{c.A, d, c.tabled, nugget, c.G, c.UA, c.H, c.WA, K, alpha, c.split_start, c.split_blocks, c.split, point_start, point_rows, S, own, other, products};
    if constexpr (on_host) sweep("jetgp::backward", points, 1, BackwardPoint{f}); else sweep("jetgp::backward", n, n, f, true);
    Kokkos::parallel_for("jetgp::collect", Kokkos::TeamPolicy<Exec>(d, Kokkos::AUTO), Collect{c.A, c.tabled, c.theta2, S, own, other, products, slope});
    Kokkos::fence();
  }

  long n, d; Covariance covariance; Device<double**> K; Device<const double*> y, scale, known; Device<double*> alpha, slope; Cholesky cholesky;
  Device<const int*> point_start, point_rows; Device<double**> S, own, other, products;
};

}  // namespace jetgp
