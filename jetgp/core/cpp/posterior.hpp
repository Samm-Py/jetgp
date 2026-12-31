// Predictions: the mean and the variance of any observations (values, derivatives along any directions) given the data, at fixed hyperparameters.
//   mean = C alpha,   variance = prior - |U^-T C'|^2,   C = the covariance between the new observations (rows) and the data, A = U' U.
#pragma once
#include "likelihood.hpp"

namespace jetgp {

// Observations from .. to - 1, with only the points and directions that they use.
inline Observations slice(const Observations& o, long from, long to) {
  std::vector<int> new_point(o.points, -1), new_dir(o.inputs ? o.V.size() / o.inputs : 0, -1), point, start{0}, list;
  std::vector<double> X, V;
  const auto keep = [&](std::vector<int>& index, const std::vector<double>& all, std::vector<double>& kept, int i) {
    if (index[i] < 0) { index[i] = o.inputs ? (int)(kept.size() / o.inputs) : 0; kept.insert(kept.end(), all.begin() + (long)i * o.inputs, all.begin() + (long)(i + 1) * o.inputs); }
    return index[i];
  };
  for (long r = from; r < to; ++r) {
    point.push_back(keep(new_point, o.X, X, o.row_point[r]));
    for (int k = 0; k < o.row_order[r]; ++k) list.push_back(keep(new_dir, o.V, V, o.ray[o.row_rays[r * max_order + k]]));
    start.push_back((int)list.size());
  }
  const long points = o.inputs ? (long)X.size() / o.inputs : 1;
  return Observations(std::move(X), points, o.inputs, std::move(V), point, start, list);
}

// The prior variance of each observation. At a point with itself every slope of s is 0, so only the splits into pairs remain.
inline std::vector<double> prior_variances(const Observations& o, Kernel kernel, const std::vector<double>& theta, double signal) {
  double g[max_jet + 1];
  kernel.jet(o.order, 0.0, g);
  const Splits splits(2 * o.order);
  std::vector<double> out(o.rows);
  for (long r = 0; r < o.rows; ++r) {
    const int p = o.row_order[r], m = 2 * p;
    double h[2 * max_order][2 * max_order], sum = 0;
    for (int i = 0; i < m; ++i) for (int j = i + 1; j < m; ++j) {
      const double *a = &o.V[(long)o.ray[o.row_rays[r * max_order + i % std::max(p, 1)]] * o.inputs], *b = &o.V[(long)o.ray[o.row_rays[r * max_order + j % std::max(p, 1)]] * o.inputs];
      h[i][j] = 0; for (long k = 0; k < o.inputs; ++k) h[i][j] += 2 * theta[k] * theta[k] * a[k] * b[k];
    }
    for (int t = splits.start[m]; t < splits.start[m + 1]; ++t) {
      if (splits.blocks[t] != p) continue;             // a split with a single
      double v = 1; for (int b = 0; b < p; ++b) v *= h[splits.member[((long)t * splits.width + b) * 2]][splits.member[((long)t * splits.width + b) * 2 + 1]];
      sum += v;
    }
    out[r] = signal * (p % 2 ? -sum : sum) * g[p];
  }
  return out;
}

struct Prediction { std::vector<double> mean, variance, covariance; };       // the last two empty unless asked for; covariance row by row

// For each row of C: its product with alpha, or its squared length.
struct RowSums {
  Device<double**> C; Device<const double*> alpha; bool squares; Device<double*> out;
  KOKKOS_INLINE_FUNCTION void operator()(const Kokkos::TeamPolicy<Exec>::member_type& team) const {
    const long i = team.league_rank(); double sum = 0;
    Kokkos::parallel_reduce(Kokkos::TeamVectorRange(team, (long)C.extent(1)), [&](const long j, double& s) { s += C(i, j) * (squares ? C(i, j) : alpha(j)); }, sum);
    Kokkos::single(Kokkos::PerTeam(team), [&] { out(i) = sum; });
  }
};

class Posterior {
 public:
  bool ok;                                             // false: the factorization failed

  Posterior(const Observations& o, const std::vector<double>& y, const std::vector<double>& scale, const std::vector<double>& known, Kernel kernel_, const std::vector<double>& theta_,
            double signal_, double noise, double nugget)
      : data(o), kernel(kernel_), theta(theta_), signal(signal_), likelihood(o, y, scale, known, kernel_) {
    ok = likelihood.evaluate(theta, signal, noise, nugget, false).ok;       // leaves the factor and alpha in place
  }

  // In blocks of observations whose covariances with the data take at most `memory` bytes (the full covariance needs all of them at once).
  Prediction predict(const Observations& t, bool variance, bool full, double memory) {
    if (t.inputs != data.inputs) throw std::invalid_argument("the numbers of inputs differ");
    if (!ok) throw std::runtime_error("the covariance matrix could not be factorized at these hyperparameters");
    Prediction result; result.mean.resize(t.rows);
    if (variance || full) result.variance = prior_variances(t, kernel, theta, signal);
    const long n = data.rows, block = full ? t.rows : std::min({t.rows, longest, std::max(1L, (long)(memory / (8.0 * n)))});
    if (t.rows == 0) return result;
    const auto C = fresh<double**>("C", block, n);
    Device<double*> sums(Kokkos::view_alloc(Kokkos::WithoutInitializing, "sums"), block);
    const auto add_up = [&](const Device<double**>& rows, bool squares, double* out, bool subtract) {
      const long m = rows.extent(0);
      Kokkos::parallel_for("jetgp::row_sums", Kokkos::TeamPolicy<Exec>(m, Kokkos::AUTO), RowSums{rows, likelihood.alpha, squares, sums});
      const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), sums);
      for (long i = 0; i < m; ++i) out[i] = subtract ? out[i] - host(i) : host(i);
    };
    for (long from = 0; from < t.rows; from += block) {
      const long m = std::min(block, t.rows - from);
      const Observations part = slice(t, from, from + m);
      const Device<double**> rows(C.data(), m, n);
      Covariance(part, &data, kernel).fill(theta, signal, rows);
      add_up(rows, false, &result.mean[from], false);
      if (!variance && !full) continue;
      likelihood.cholesky.half_solve(rows);
      if (!full) { add_up(rows, true, &result.variance[from], true); continue; }
      const auto S = fresh<double**>("S", m, m);
      Covariance(part, nullptr, kernel).fill(theta, signal, S);
      likelihood.cholesky.subtract_products(rows, S);
      Covariance::mirror(S);
      result.covariance.resize(m * m);
      Kokkos::deep_copy(Host<double**>(result.covariance.data(), m, m), S);
      for (long i = 0; i < m; ++i) result.variance[i] = result.covariance[i * m + i];
    }
    return result;
  }

 private:
  static constexpr long longest = 1024;                // observations per block at most: more gains nothing
  Observations data; Kernel kernel; std::vector<double> theta; double signal; Likelihood likelihood;
};

}  // namespace jetgp
