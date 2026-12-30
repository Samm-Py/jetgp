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
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace jetgp {

using Exec = Kokkos::DefaultExecutionSpace;
template <class T> using Host = Kokkos::View<T, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
template <class T> using Device = Kokkos::View<T, Kokkos::LayoutRight, Exec>;

// The observations. Plain memory, so that a Python object can outlive Kokkos.
struct Observations {
  long points, inputs, rows;
  int order = 0;                                       // the highest
  std::vector<double> X, V;                            // points x inputs; directions x inputs (each direction once)
  std::vector<int> ray, ray_point;                     // a "ray" is a direction in use at a point: which direction, which point
  std::vector<int> row_point, row_order, row_rays;     // per observation: its point, its order, its rays (max_order each)

  // observation r sits at point_of[r] and has the directions list[start[r] .. start[r+1])
  Observations(std::vector<double> X_, long points_, long inputs_, std::vector<double> V_, const std::vector<int>& point_of, const std::vector<int>& start, const std::vector<int>& list)
      : points(points_), inputs(inputs_), rows((long)point_of.size()), X(std::move(X_)), V(std::move(V_)), row_point(point_of), row_order(rows), row_rays(rows * max_order, 0) {
    const long directions = inputs ? (long)V.size() / inputs : 0;
    if ((long)start.size() != rows + 1 || start[0] != 0 || start[rows] != (int)list.size()) throw std::invalid_argument("the directions' offsets do not fit the observations");
    for (long r = 0; r < rows; ++r) if (start[r + 1] < start[r]) throw std::invalid_argument("the directions' offsets must not decrease");    // so all of them lie inside the list
    for (int v : list) if (v < 0 || v >= directions) throw std::invalid_argument("an observation names a direction that does not exist");
    std::map<std::pair<int, int>, int> known;
    for (long r = 0; r < rows; ++r) {
      if (point_of[r] < 0 || point_of[r] >= points) throw std::invalid_argument("an observation names a point that does not exist");
      row_order[r] = start[r + 1] - start[r];
      if (row_order[r] > max_order) throw std::invalid_argument("a derivative's order is above the highest one compiled");
      order = std::max(order, row_order[r]);
      for (int k = 0; k < row_order[r]; ++k) {
        const int v = list[start[r] + k];
        const auto [at, is_new] = known.try_emplace({point_of[r], v}, (int)ray.size());
        if (is_new) { ray.push_back(v); ray_point.push_back(point_of[r]); }
        row_rays[r * max_order + k] = at->second;
      }
    }
  }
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

// Work for every i < rows and every j < columns (or j <= i). On the CPU a thread takes one i after another and walks along j; on a GPU both levels are spread over its threads.
template <class F> struct Sweep {
  using Policy = Kokkos::TeamPolicy<Exec, Kokkos::Schedule<Kokkos::Dynamic>>;
  F f; long columns; bool triangle;
  KOKKOS_INLINE_FUNCTION void operator()(const typename Policy::member_type& team) const {
    const long i = team.league_rank();
    Kokkos::parallel_for(Kokkos::TeamVectorRange(team, triangle ? i + 1 : columns), [&](const long j) { f(i, j); });
  }
};
inline constexpr bool on_host = std::is_same_v<Exec, Kokkos::DefaultHostExecutionSpace>;
template <class F> void sweep(const char* name, long rows, long columns, const F& f, bool triangle = false) {
  using Policy = typename Sweep<F>::Policy;
  if (rows == 0 || columns == 0) return;
  if constexpr (on_host) Kokkos::parallel_for(name, Policy(rows, 1), Sweep<F>{f, columns, triangle});
  else Kokkos::parallel_for(name, Policy(rows, Kokkos::AUTO), Sweep<F>{f, columns, triangle});
}

template <class T> Device<T> fresh(const std::string& name, long a, long b) { return Device<T>(Kokkos::view_alloc(Kokkos::WithoutInitializing, name), a, b); }
template <class T> Device<const T*> copy(const std::vector<T>& v) { Device<T*> x(Kokkos::view_alloc(Kokkos::WithoutInitializing, "jetgp"), v.size()); Kokkos::deep_copy(x, Host<const T*>(v.data(), v.size())); return x; }
template <class T> Device<const T**> copy(const std::vector<T>& v, long a, long b) { auto x = fresh<T**>("jetgp", a, b); Kokkos::deep_copy(x, Host<const T**>(v.data(), a, b)); return x; }

// The observations where the work runs.
struct Side {
  long points, rays, rows, directions; int order;
  Device<const double**> X, V;
  Device<const int*> ray, ray_point, row_point, row_order;
  Device<const int**> row_rays;
  explicit Side(const Observations& o)
      : points(o.points), rays((long)o.ray.size()), rows(o.rows), directions(o.inputs ? (long)o.V.size() / o.inputs : 0), order(o.order), X(copy(o.X, points, o.inputs)),
        V(copy(o.V, directions, o.inputs)), ray(copy(o.ray)), ray_point(copy(o.ray_point)), row_point(copy(o.row_point)), row_order(copy(o.row_order)), row_rays(copy(o.row_rays, rows, max_order)) {}
};

// The steps of filling the matrix. First small tables, each entry on its own:
struct ScaleDirections {                               // 2 theta^2 c
  Device<const double**> V; Device<const double*> t2; Device<double**> W;
  KOKKOS_INLINE_FUNCTION void operator()(long a, long i) const { W(a, i) = 2 * t2(i) * V(a, i); }
};
struct Bilinear {                                      // c' H c for every direction of A with every direction of B
  Device<const double**> V, W; Device<double**> H;
  KOKKOS_INLINE_FUNCTION void operator()(long a, long b) const { double h = 0; for (size_t i = 0; i < V.extent(1); ++i) h += V(a, i) * W(b, i); H(a, b) = h; }
};
struct Jets {                                          // g, g', .. for every pair of points, times the signal variance
  Device<const double**> XA, XB; Device<const double*> t2; Kernel kernel; int n; double signal; Device<double***> G;
  KOKKOS_INLINE_FUNCTION void operator()(long p, long q) const {
    double s = 0; for (size_t i = 0; i < t2.extent(0); ++i) { const double D = XA(p, i) - XB(q, i); s += t2(i) * D * D; }
    double g[max_jet + 1]; kernel.jet(n, s, g);
    for (int k = 0; k <= n; ++k) G(p, q, k) = signal * g[k];
  }
};
struct Slopes {                                        // c . grad s for every ray, with D = the ray's own point - each point of the other side
  Device<const double**> X, other, W; Device<const int*> ray, ray_point; Device<double**> U;
  KOKKOS_INLINE_FUNCTION void operator()(long a, long q) const {
    const long c = ray(a), p = ray_point(a); double u = 0;
    for (size_t i = 0; i < X.extent(1); ++i) u += W(c, i) * (X(p, i) - other(q, i));
    U(a, q) = u;
  }
};
struct OwnPairs {                                      // c' H c for the pairs of an observation's own directions, (i, j) with i < j at j (j - 1) / 2 + i
  Side A; Device<const double**> W; Device<double**> P;
  KOKKOS_INLINE_FUNCTION void operator()(long r, long) const {
    int at = 0;
    for (int j = 1; j < A.row_order(r); ++j) for (int i = 0; i < j; ++i) {
      const int a = A.ray(A.row_rays(r, i)), b = A.ray(A.row_rays(r, j)); double h = 0;
      for (size_t k = 0; k < W.extent(1); ++k) h += A.V(a, k) * W(b, k);
      P(r, at++) = h;
    }
  }
};
// Then the matrix: every entry looks up what it needs.
struct Entries {
  Side A, B; bool tabled; long d;
  Device<const double***> G; Device<const double**> UA, UB, H, WA, WB;
  Device<const int*> split_start, split_blocks; Device<const int***> split;
  Device<double**> K; Device<const double**> PA, PB;

  KOKKOS_INLINE_FUNCTION double dot(const double* a, const double* b) const { double h = 0; for (long i = 0; i < d; ++i) h += a[i] * b[i]; return h; }
  KOKKOS_INLINE_FUNCTION double cross(int a, int b) const { return tabled ? H(A.ray(a), B.ray(b)) : dot(&A.V(A.ray(a), 0), &WB(B.ray(b), 0)); }

  KOKKOS_INLINE_FUNCTION void operator()(const long r, const long e) const {
    const int p = A.row_point(r), q = B.row_point(e), ma = A.row_order(r), mb = B.row_order(e);
    // UB has D from the other side, hence its minus sign; together with the (-1)^mb of the formula, the lowest orders become
    if (ma + mb == 0) K(r, e) = G(p, q, 0);
    else if (ma == 1 && mb == 0) K(r, e) = G(p, q, 1) * UA(A.row_rays(r, 0), q);
    else if (ma == 0 && mb == 1) K(r, e) = G(p, q, 1) * UB(B.row_rays(e, 0), p);
    else if (ma == 1 && mb == 1) { const int a = A.row_rays(r, 0), b = B.row_rays(e, 0); K(r, e) = G(p, q, 2) * (UA(a, q) * UB(b, p)) - G(p, q, 1) * cross(a, b); }
    else if (ma <= 2 && mb <= 2) K(r, e) = second_order(r, e, p, q, ma, mb);
    else K(r, e) = any_order(r, e, p, q, ma, mb);
  }

  // The splits of up to two directions on each side, written out: a, c are the row's and b, f the column's; u, w and v, z their slopes.
  KOKKOS_INLINE_FUNCTION double second_order(long r, long e, int p, int q, int ma, int mb) const {
    const double* g = &G(p, q, 0);
    if (mb == 0) return g[2] * UA(A.row_rays(r, 0), q) * UA(A.row_rays(r, 1), q) + g[1] * PA(r, 0);
    if (ma == 0) return g[2] * UB(B.row_rays(e, 0), p) * UB(B.row_rays(e, 1), p) + g[1] * PB(e, 0);
    const int a = A.row_rays(r, 0), b = B.row_rays(e, 0);
    const double u = UA(a, q), v = UB(b, p), ab = cross(a, b);
    if (mb == 1) { const int c = A.row_rays(r, 1); const double w = UA(c, q); return g[3] * u * w * v + g[2] * (PA(r, 0) * v - ab * w - cross(c, b) * u); }
    const int f = B.row_rays(e, 1); const double z = UB(f, p), af = cross(a, f);
    if (ma == 1) return g[3] * u * v * z + g[2] * (PB(e, 0) * u - ab * z - af * v);
    const int c = A.row_rays(r, 1); const double w = UA(c, q), cb = cross(c, b), cf = cross(c, f), hA = PA(r, 0), hB = PB(e, 0), uw = u * w, vz = v * z;
    return g[4] * uw * vz + g[3] * (hA * vz + hB * uw - w * (ab * z + af * v) - u * (cb * z + cf * v)) + g[2] * (hA * hB + ab * cf + af * cb);
  }

  KOKKOS_INLINE_FUNCTION double any_order(long r, long e, int p, int q, int ma, int mb) const {
    const int m = ma + mb;
    double u[2 * max_order], h[2 * max_order][2 * max_order];
    for (int i = 0; i < m; ++i) {
      const int a = i < ma ? A.row_rays(r, i) : B.row_rays(e, i - ma);
      u[i] = i < ma ? UA(a, q) : -UB(a, p);
      for (int j = i + 1; j < m; ++j) {
        const int b = j < ma ? A.row_rays(r, j) : B.row_rays(e, j - ma);
        h[i][j] = i < ma && j >= ma ? cross(a, b) : i < ma ? PA(r, j * (j - 1) / 2 + i) : PB(e, (j - ma) * (j - ma - 1) / 2 + i - ma);
      }
    }
    double sum = 0;
    for (int t = split_start(m); t < split_start(m + 1); ++t) {
      double v = G(p, q, split_blocks(t));
      for (int b = 0; b < split_blocks(t); ++b) { const int i = split(t, b, 0), j = split(t, b, 1); v *= j < 0 ? u[i] : h[i][j]; }
      sum += v;
    }
    return mb % 2 ? -sum : sum;
  }
};
// The upper triangle from the lower one, in square tiles, so that both ends stay in the processor's cache.
struct Mirror {
  static constexpr long tile = 32;
  Device<double**> K;
  KOKKOS_INLINE_FUNCTION void operator()(long I, long J) const {
    const long n = K.extent(0);
    for (long i = I * tile; i < Kokkos::min((I + 1) * tile, n); ++i) for (long j = J * tile; j < Kokkos::min((J + 1) * tile, i); ++j) K(j, i) = K(i, j);
  }
};

// The covariance between two sets of observations, or of one with itself: gets its memory once, then fills a matrix for any hyperparameters.
// One thread at a time: two fills of the same object would mix their tables.
class Covariance {
 public:
  const bool symmetric;
  const long rows, columns;

  // extra: how many more derivatives of g than the entries need (the likelihood's gradient: 1)
  Covariance(const Observations& a, const Observations* b, Kernel kernel_, int extra = 0)
      : symmetric(!b), rows(a.rows), columns(b ? b->rows : a.rows), d(a.inputs), A(a), B(b ? Side(*b) : A), kernel(kernel_), order(a.order + (b ? b->order : a.order)), jets(order + extra),
        tabled(A.directions * B.directions <= 65536), theta2("theta^2", d), WA(fresh<double**>("WA", A.directions, d)), WB(symmetric ? WA : fresh<double**>("WB", B.directions, d)),
        H(fresh<double**>("H", tabled ? A.directions : 0, tabled ? B.directions : 0)), G(Kokkos::view_alloc(Kokkos::WithoutInitializing, "G"), A.points, B.points, jets + 1),
        UA(fresh<double**>("UA", A.rays, B.points)), UB(symmetric ? UA : fresh<double**>("UB", B.rays, A.points)) {
    if (b && b->inputs != d) throw std::invalid_argument("the numbers of inputs differ");
    PA = fresh<double**>("PA", rows, a.order * (a.order - 1) / 2); PB = symmetric ? PA : fresh<double**>("PB", columns, b->order * (b->order - 1) / 2);
    const Splits s(order);
    split_start = copy(s.start); split_blocks = copy(s.blocks);
    Device<int***> member(Kokkos::view_alloc(Kokkos::WithoutInitializing, "splits"), s.blocks.size(), s.width, 2);
    Kokkos::deep_copy(member, Host<const int***>(s.member.data(), s.blocks.size(), s.width, 2));
    split = member;
  }

  // Of a symmetric matrix, only the lower triangle (column <= row): all that a Cholesky factorization reads. mirror() adds the rest.
  void fill(const std::vector<double>& theta, double signal, const Device<double**>& K) {
    if ((long)theta.size() != d) throw std::invalid_argument("the numbers of inputs differ");
    std::vector<double> t(theta); for (double& x : t) x *= x;
    Kokkos::deep_copy(theta2, Host<const double*>(t.data(), d));
    sweep("jetgp::scale", A.directions, d, ScaleDirections{A.V, theta2, WA});
    if (!symmetric) sweep("jetgp::scale", B.directions, d, ScaleDirections{B.V, theta2, WB});
    if (tabled) sweep("jetgp::bilinear", A.directions, B.directions, Bilinear{A.V, WB, H});
    sweep("jetgp::jets", A.points, B.points, Jets{A.X, B.X, theta2, kernel, jets, signal, G});
    sweep("jetgp::slopes", A.rays, B.points, Slopes{A.X, B.X, WA, A.ray, A.ray_point, UA});
    if (!symmetric) sweep("jetgp::slopes", B.rays, A.points, Slopes{B.X, A.X, WB, B.ray, B.ray_point, UB});
    if (PA.extent(1)) sweep("jetgp::pairs", rows, 1, OwnPairs{A, WA, PA});
    if (!symmetric && PB.extent(1)) sweep("jetgp::pairs", columns, 1, OwnPairs{B, WB, PB});
    sweep("jetgp::entries", rows, columns, Entries{A, B, tabled, d, G, UA, UB, H, WA, WB, split_start, split_blocks, split, K, PA, PB}, symmetric);
  }
  static void mirror(const Device<double**>& K) { const long blocks = (K.extent(0) + Mirror::tile - 1) / Mirror::tile; sweep("jetgp::mirror", blocks, blocks, Mirror{K}, true); }

 private:
  friend class Likelihood;                             // goes backwards through the tables
  long d; Side A, B; Kernel kernel; int order, jets; bool tabled;    // tabled: few enough directions for a table of c' H c (DEGP and DDEGP share theirs); at most half a megabyte
  Device<double*> theta2; Device<double**> WA, WB, H; Device<double***> G; Device<double**> UA, UB, PA, PB;
  Device<const int*> split_start, split_blocks; Device<const int***> split;
};

// K (a.rows x b.rows, row by row, in the computer's memory) between a and b; b null: a with itself.
inline void covariance(const Observations& a, const Observations* b, Kernel kernel, const std::vector<double>& theta, double signal, double* out) {
  Covariance c(a, b, kernel);
  Host<double**> host(out, c.rows, c.columns);
  Device<double**> K = Kokkos::create_mirror_view(Kokkos::view_alloc(Kokkos::WithoutInitializing, Exec::memory_space()), host);     // on the CPU: the same memory
  c.fill(theta, signal, K);
  if (c.symmetric) Covariance::mirror(K);
  Kokkos::fence();
  Kokkos::deep_copy(host, K);
}

}  // namespace jetgp
