// The covariance matrix of any observations: values, and derivatives of any order along any directions.
//
// An observation is a point and a list of directions: none for a value, one for a slope, two for a second derivative (the same one twice for a pure one). Take one at x_p with
// directions a1.. and one at x_q with directions b1.., and call all the directions together c1..cm. With s = sum_i theta_i^2 D_i^2 and D = x_p - x_q,
//
//   cov = (-1)^(number of b's) * sum, over the ways to split c1..cm into singles and pairs, of
//           g^(singles + pairs)(s) * product over singles of (c . grad s) * product over pairs of (c' H c),
//
// where c . grad s = 2 sum_i theta_i^2 D_i c_i and c' H c = 2 sum_i theta_i^2 c_i c_i. There are no larger groups, because s is a quadratic of D.
#pragma once
#include "kernels.hpp"
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace jetgp {

using Exec = Kokkos::DefaultExecutionSpace;
template <class T> using Host = Kokkos::View<T, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
template <class T> using Device = Kokkos::View<T, Kokkos::LayoutRight, Exec>;

template <class V> auto to_device(const V& host) { return Kokkos::create_mirror_view_and_copy(Exec(), host); }

// The observations, grouped by point. Plain memory, so that a Python object can outlive Kokkos.
struct Observations {
  long points, inputs, rows;
  int order = 0;                                       // the highest
  std::vector<double> X, V;                            // points x inputs; directions x inputs (each direction once)
  std::vector<int> dir_start, dirs;                    // the directions used at point p: dirs[dir_start[p] .. dir_start[p+1])
  std::vector<int> row_start, row;                     // its observations: row[row_start[p] .. row_start[p+1]) are their places in the matrix
  std::vector<int> row_order, row_dirs;                // per observation: its order, and its directions as places in its point's list (max_order each)

  // observation r sits at point_of[r] and has the directions list[start[r] .. start[r+1])
  Observations(std::vector<double> X_, long points_, long inputs_, std::vector<double> V_, const std::vector<int>& point_of, const std::vector<int>& start, const std::vector<int>& list)
      : points(points_), inputs(inputs_), rows((long)point_of.size()), X(std::move(X_)), V(std::move(V_)), dir_start(points + 1, 0), row_start(points + 1, 0),
        row(rows), row_order(rows), row_dirs(rows * max_order, 0) {
    const long directions = inputs ? (long)V.size() / inputs : 0;
    if ((long)start.size() != rows + 1 || start[0] != 0 || start[rows] != (int)list.size()) throw std::invalid_argument("the directions' offsets do not fit the observations");
    for (long r = 0; r < rows; ++r) {
      if (point_of[r] < 0 || point_of[r] >= points) throw std::invalid_argument("an observation names a point that does not exist");
      row_order[r] = start[r + 1] - start[r];
      if (row_order[r] < 0 || row_order[r] > max_order) throw std::invalid_argument("a derivative's order is above the highest one compiled");
      order = std::max(order, row_order[r]);
      ++row_start[point_of[r] + 1];
    }
    for (int v : list) if (v < 0 || v >= directions) throw std::invalid_argument("an observation names a direction that does not exist");
    for (long p = 0; p < points; ++p) row_start[p + 1] += row_start[p];
    std::vector<int> next(row_start.begin(), row_start.end() - 1);
    for (long r = 0; r < rows; ++r) row[next[point_of[r]]++] = (int)r;
    for (long p = 0; p < points; ++p) {
      const auto first = dirs.size();
      for (int k = row_start[p]; k < row_start[p + 1]; ++k) {
        const int r = row[k];
        for (int j = 0; j < row_order[r]; ++j) {
          const int v = list[start[r] + j];
          auto at = std::find(dirs.begin() + first, dirs.end(), v);
          if (at == dirs.end()) { dirs.push_back(v); at = dirs.end() - 1; }
          row_dirs[(long)r * max_order + j] = (int)(at - dirs.begin() - first);
        }
      }
      dir_start[p + 1] = (int)dirs.size();
    }
  }
  int most_dirs() const { int m = 0; for (long p = 0; p < points; ++p) m = std::max(m, dir_start[p + 1] - dir_start[p]); return m; }
};

// The ways to split 1, 2, .., m things into singles and pairs, as a table: 1, 2, 4, 10, 26, 76 ways for m = 1 to 6.
struct Splits {
  int width;                                           // the longest split
  std::vector<int> start, blocks;                      // the splits of m things: start[m] .. start[m+1]; how many blocks each has
  std::vector<int> member;                             // width x 2 per split: the one or two things in each block (-1: a single)
  explicit Splits(int most) : width(std::max(most, 1)), start(1, 0) {
    std::vector<std::vector<std::pair<int, int>>> found;
    for (int m = 0; m <= most; ++m) {
      std::vector<std::pair<int, int>> now; std::vector<char> used(m, 0);
      extend(m, used, now, found);
      start.push_back((int)found.size());
    }
    blocks.resize(found.size()); member.assign(found.size() * width * 2, -1);
    for (size_t t = 0; t < found.size(); ++t) {
      blocks[t] = (int)found[t].size();
      for (int b = 0; b < blocks[t]; ++b) { member[(t * width + b) * 2] = found[t][b].first; member[(t * width + b) * 2 + 1] = found[t][b].second; }
    }
  }
 private:
  static void extend(int m, std::vector<char>& used, std::vector<std::pair<int, int>>& now, std::vector<std::vector<std::pair<int, int>>>& found) {
    int a = 0; while (a < m && used[a]) ++a;
    if (a == m) { found.push_back(now); return; }
    used[a] = 1;
    now.push_back({a, -1}); extend(m, used, now, found); now.pop_back();
    for (int b = a + 1; b < m; ++b) if (!used[b]) { used[b] = 1; now.push_back({a, b}); extend(m, used, now, found); now.pop_back(); used[b] = 0; }
    used[a] = 0;
  }
};

// The observations where the work runs.
struct Side {
  long points; int order;
  Device<const double**> X, V, W;                      // W: the directions times 2 theta^2
  Device<const int*> dir_start, dirs, row_start, row, row_order;
  Device<const int**> row_dirs;
  Side(const Observations& o, const std::vector<double>& t2) : points(o.points), order(o.order) {
    const long d = o.inputs, u = (long)o.V.size() / std::max(d, 1L);
    std::vector<double> w(o.V); for (long a = 0; a < u; ++a) for (long i = 0; i < d; ++i) w[a * d + i] *= 2 * t2[i];
    X = copy2(o.X, points, d); V = copy2(o.V, u, d); W = copy2(w, u, d);
    dir_start = copy(o.dir_start); dirs = copy(o.dirs); row_start = copy(o.row_start); row = copy(o.row); row_order = copy(o.row_order);
    row_dirs = copy2(o.row_dirs, o.rows, max_order);
  }
  template <class T> static Device<const T*> copy(const std::vector<T>& v) { Device<T*> x(Kokkos::view_alloc(Kokkos::WithoutInitializing, "jetgp"), v.size()); Kokkos::deep_copy(x, Host<const T*>(v.data(), v.size())); return x; }
  template <class T> static Device<const T**> copy2(const std::vector<T>& v, long a, long b) { Device<T**> x(Kokkos::view_alloc(Kokkos::WithoutInitializing, "jetgp"), a, b); Kokkos::deep_copy(x, Host<const T**>(v.data(), a, b)); return x; }
};

// One pair of points at a time: all the entries between the observations at p (rows) and those at q (columns). The pairs come in tiles of neighbouring points, because each
// pair's entries are scattered over the matrix, and neighbours write next to each other.
struct FillPair {
  using Team = Kokkos::TeamPolicy<Exec>::member_type;
  using Scratch = Kokkos::View<double*, Exec::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  Side A, B; bool symmetric;                           // symmetric: A and B are the same observations; only p >= q is computed, and mirrored
  Kernel kernel; double signal; long d; int most;      // most: the most directions of a pair of points
  long tile; int level;                                // level: where the scratch memory lives (0: fast and small, 1: large)
  Device<const double*> t2;                            // theta^2
  Device<const double**> table; bool tabled;           // c' H c for every direction of A with every direction of B, when they are few (DEGP and DDEGP share theirs)
  Device<const int*> split_start, split_blocks; Device<const int***> split;
  Device<double**> K;

  KOKKOS_INLINE_FUNCTION double bilinear(const double* a, const double* b) const { double h = 0; for (long i = 0; i < d; ++i) h += a[i] * b[i]; return h; }

  KOKKOS_INLINE_FUNCTION double entry(int m, const int* c, const double* g, const double* u, const double* H) const {
    if (m == 0) return g[0];
    if (m == 1) return g[1] * u[c[0]];
    if (m == 2) return g[2] * u[c[0]] * u[c[1]] + g[1] * H[c[0] * most + c[1]];
    double sum = 0;
    for (int t = split_start(m); t < split_start(m + 1); ++t) {
      double v = g[split_blocks(t)];
      for (int b = 0; b < split_blocks(t); ++b) { const int i = c[split(t, b, 0)], j = split(t, b, 1); v *= j < 0 ? u[i] : H[i * most + c[j]]; }
      sum += v;
    }
    return sum;
  }

  KOKKOS_INLINE_FUNCTION void operator()(const Team& team) const {
    Scratch slopes(team.team_scratch(level), most), D(team.team_scratch(level), d), pairs(team.team_scratch(level), (long)most * most);
    const long index = team.league_rank(); long P, Q;
    if (symmetric) { P = (long)((Kokkos::sqrt(8.0 * index + 1) - 1) / 2); while (P * (P + 1) / 2 > index) --P; while ((P + 1) * (P + 2) / 2 <= index) ++P; Q = index - P * (P + 1) / 2; }
    else { const long across = (B.points + tile - 1) / tile; P = index / across; Q = index % across; }
    for (long p = P * tile; p < Kokkos::min((P + 1) * tile, A.points); ++p)
      for (long q = Q * tile; q < Kokkos::min((Q + 1) * tile, symmetric ? p + 1 : B.points); ++q) pair(p, q, D.data(), slopes.data(), pairs.data());
  }

  KOKKOS_INLINE_FUNCTION void pair(long p, long q, double* D, double* u, double* H) const {
    const int pa = A.dir_start(p), na = A.dir_start(p + 1) - pa, pb = B.dir_start(q), nb = B.dir_start(q + 1) - pb;
    double s = 0;
    for (long i = 0; i < d; ++i) { D[i] = A.X(p, i) - B.X(q, i); s += t2(i) * D[i] * D[i]; }
    double g[max_jet + 1];
    kernel.jet(A.order + B.order, s, g);
    for (int k = 0; k <= A.order + B.order; ++k) g[k] *= signal;

    // the local directions: first those at p, then those at q
    for (int a = 0; a < na; ++a) u[a] = bilinear(&A.W(A.dirs(pa + a), 0), D);
    for (int b = 0; b < nb; ++b) u[na + b] = bilinear(&B.W(B.dirs(pb + b), 0), D);
    for (int a = 0; a < na; ++a) for (int b = 0; b < nb; ++b)
      H[a * most + na + b] = tabled ? table(A.dirs(pa + a), B.dirs(pb + b)) : bilinear(&A.V(A.dirs(pa + a), 0), &B.W(B.dirs(pb + b), 0));
    if (A.order > 1) for (int a = 0; a < na; ++a) for (int b = a; b < na; ++b) H[a * most + b] = H[b * most + a] = bilinear(&A.V(A.dirs(pa + a), 0), &A.W(A.dirs(pa + b), 0));
    if (B.order > 1) for (int a = 0; a < nb; ++a) for (int b = a; b < nb; ++b) H[(na + a) * most + na + b] = H[(na + b) * most + na + a] = bilinear(&B.V(B.dirs(pb + a), 0), &B.W(B.dirs(pb + b), 0));

    const int ra = A.row_start(p), rb = B.row_start(q), la = A.row_start(p + 1) - ra, lb = B.row_start(q + 1) - rb;
    const bool same = symmetric && p == q;
    int c[2 * max_order];
    for (int i = 0; i < la; ++i) {
      const int r = A.row(ra + i), ma = A.row_order(r);
      for (int k = 0; k < ma; ++k) c[k] = A.row_dirs(r, k);
      for (int j = 0; j < (same ? i + 1 : lb); ++j) {
        const int e = B.row(rb + j), mb = B.row_order(e);
        for (int k = 0; k < mb; ++k) c[ma + k] = na + B.row_dirs(e, k);
        const double v = entry(ma + mb, c, g, u, H);
        K(r, e) = mb % 2 ? -v : v;
        if (symmetric) K(e, r) = K(r, e);
      }
    }
  }
};

// K (A.rows x B.rows, row by row) between A and B; B null: A with itself.
inline void covariance(const Observations& a, const Observations* b, Kernel kernel, const std::vector<double>& theta, double signal, double* out) {
  const long d = a.inputs, columns = b ? b->rows : a.rows;
  if ((long)theta.size() != d || (b && b->inputs != d)) throw std::invalid_argument("the numbers of inputs differ");
  if (a.rows == 0 || columns == 0) return;
  std::vector<double> t2(d); for (long i = 0; i < d; ++i) t2[i] = theta[i] * theta[i];
  const Side A(a, t2), B = b ? Side(*b, t2) : A;
  const int most = std::max(a.most_dirs() + (b ? b->most_dirs() : a.most_dirs()), 1);

  const long na = A.V.extent(0), nb = B.V.extent(0);
  const bool tabled = na * nb <= 65536;                // half a megabyte
  std::vector<double> h;
  if (tabled) {
    const std::vector<double>& v = b ? b->V : a.V; h.assign(na * nb, 0.0);
    for (long i = 0; i < na; ++i) for (long j = 0; j < nb; ++j) for (long k = 0; k < d; ++k) h[i * nb + j] += a.V[i * d + k] * 2 * t2[k] * v[j * d + k];
  }
  const Splits splits(a.order + (b ? b->order : a.order));
  Device<int***> split(Kokkos::view_alloc(Kokkos::WithoutInitializing, "jetgp"), splits.blocks.size(), splits.width, 2);
  Kokkos::deep_copy(split, Host<const int***>(splits.member.data(), splits.blocks.size(), splits.width, 2));

  Host<double**> K_host(out, a.rows, columns);
  auto K = Kokkos::create_mirror_view(Kokkos::view_alloc(Kokkos::WithoutInitializing, Exec::memory_space()), K_host);     // on the CPU: the same memory
  const long tile = Kokkos::SpaceAccessibility<Kokkos::HostSpace, Exec::memory_space>::accessible ? 8 : 1;   // 200 points, 20 inputs: 85 ms one by one, 39 ms in tiles of 8
  const long down = (A.points + tile - 1) / tile, across = (B.points + tile - 1) / tile, tiles = b ? down * across : down * (down + 1) / 2;
  using Policy = Kokkos::TeamPolicy<Exec, Kokkos::Schedule<Kokkos::Dynamic>>;
  const size_t scratch = FillPair::Scratch::shmem_size(most) + FillPair::Scratch::shmem_size(d) + FillPair::Scratch::shmem_size((size_t)most * most);
  if (scratch > (size_t)Policy::scratch_size_max(1)) throw std::invalid_argument("too many different directions at one point (the limit is about 1,600)");
  const int level = scratch > (size_t)Policy::scratch_size_max(0) ? 1 : 0;
  const FillPair fill{A, B, !b, kernel, signal, d, most, tile, level, Side::copy(t2), Side::copy2(h, tabled ? na : 0, tabled ? nb : 0), tabled, Side::copy(splits.start), Side::copy(splits.blocks), split, K};
  Kokkos::parallel_for("jetgp::covariance", Policy(tiles, 1).set_scratch_size(level, Kokkos::PerTeam(scratch)), fill);
  Kokkos::fence();
  Kokkos::deep_copy(K_host, K);
}

}  // namespace jetgp
