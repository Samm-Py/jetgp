// The dense linear algebra of the likelihood, in place on one matrix: LAPACK on the CPU, cuSOLVER on an NVIDIA GPU.
// Our matrices are stored row by row and only their lower triangle is used; to these libraries, which count by columns, that is the upper triangle of the same matrix.
#pragma once
#include "covariance.hpp"
#ifdef KOKKOS_ENABLE_CUDA
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <mutex>
#endif

namespace jetgp {

// SciPy's own LAPACK and BLAS, found when the module starts (module.cpp): the same library, and the same limit on its threads, as the rest of JetGP.
struct Lapack {
  void (*potrf)(char*, int*, double*, int*, int*) = nullptr;
  void (*potrs)(char*, int*, int*, double*, int*, double*, int*, int*) = nullptr;
  void (*potri)(char*, int*, double*, int*, int*) = nullptr;
  void (*trsm)(char*, char*, char*, char*, int*, int*, double*, double*, int*, double*, int*) = nullptr;
  void (*syrk)(char*, char*, int*, int*, double*, double*, int*, double*, double*, int*) = nullptr;
};
inline Lapack lapack;

// factor, solve and invert return false if they fail (the matrix is not positive definite in floating point). With A = U' U:
//   half_solve: each row c of C becomes U^-T c;   subtract_products: S - C C' (lower triangle).
#ifndef KOKKOS_ENABLE_CUDA
static_assert(on_host, "linalg.hpp has no linear algebra for this GPU yet");
class Cholesky {
 public:
  explicit Cholesky(const Device<double**>& A) : a(A.data()), n((int)A.extent(0)) {}
  bool factor() { Kokkos::fence(); char up = 'U'; int info; lapack.potrf(&up, &n, a, &n, &info); return info == 0; }
  bool solve(const Device<double*>& b) { char up = 'U'; int one = 1, info; lapack.potrs(&up, &n, &one, a, &n, b.data(), &n, &info); return info == 0; }
  bool invert() { char up = 'U'; int info; lapack.potri(&up, &n, a, &n, &info); return info == 0; }      // the inverse takes the factor's place
  void half_solve(const Device<double**>& C) {
    Kokkos::fence(); char left = 'L', up = 'U', transposed = 'T', no = 'N'; int m = (int)C.extent(0); double one = 1;
    lapack.trsm(&left, &up, &transposed, &no, &n, &m, &one, a, &n, C.data(), &n);
  }
  void subtract_products(const Device<double**>& C, const Device<double**>& S) {
    Kokkos::fence(); char up = 'U', transposed = 'T'; int m = (int)C.extent(0); double minus = -1, one = 1;
    lapack.syrk(&up, &transposed, &m, &n, &minus, C.data(), &n, &one, S.data(), &m);
  }

 private:
  double* a; int n;
};
#else
inline void check(cublasStatus_t s) { if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS failed with status " + std::to_string((int)s)); }
inline void check(cusolverStatus_t s) { if (s != CUSOLVER_STATUS_SUCCESS) throw std::runtime_error("cuSOLVER failed with status " + std::to_string((int)s)); }

// The two libraries' handles, one pair for the whole process: a pair takes 46 MB on the card, whatever the size of the matrix, and training in groups keeps hundreds of
// small ones. A handle serves one thread at a time, so keep the Solvers only for the duration of a call; the work itself waits its turn on Kokkos's stream in any case.
class Solvers {
 public:
  Solvers() : turn(shared().mutex), lapack(shared().lapack), blas(shared().blas) {}

 private:
  struct Shared {
    std::mutex mutex; cusolverDnHandle_t lapack = nullptr; cublasHandle_t blas = nullptr;
    Shared() {
      try {
        check(cusolverDnCreate(&lapack)); check(cusolverDnSetStream(lapack, Exec().cuda_stream()));
        check(cublasCreate(&blas)); check(cublasSetStream(blas, Exec().cuda_stream()));
      } catch (...) {                                  // the card is full: give back what was made; the next call tries again
        if (blas) cublasDestroy(blas);
        if (lapack) cusolverDnDestroy(lapack);
        throw;
      }
    }
  };
  static Shared& shared() { static Shared* one = new Shared; return *one; }      // never destroyed: the process gives it back when it ends, and CUDA may be gone before
  std::lock_guard<std::mutex> turn;

 public:
  const cusolverDnHandle_t lapack; const cublasHandle_t blas;
};

class Cholesky {
 public:
  explicit Cholesky(const Device<double**>& A) : a(A), n((int)A.extent(0)), info("info") {
    int factoring = 0, inverting = 0;
    {
      const Solvers use;
      check(cusolverDnDpotrf_bufferSize(use.lapack, CUBLAS_FILL_MODE_UPPER, n, a.data(), n, &factoring));
      check(cusolverDnDpotri_bufferSize(use.lapack, CUBLAS_FILL_MODE_UPPER, n, a.data(), n, &inverting));
    }
    size = std::max(factoring, inverting);
    work = Device<double*>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "work"), size);
  }
  bool factor() { check(cusolverDnDpotrf(Solvers().lapack, CUBLAS_FILL_MODE_UPPER, n, a.data(), n, work.data(), size, info.data())); return good(); }
  bool solve(const Device<double*>& b) { check(cusolverDnDpotrs(Solvers().lapack, CUBLAS_FILL_MODE_UPPER, n, 1, a.data(), n, b.data(), n, info.data())); return good(); }
  bool invert() { check(cusolverDnDpotri(Solvers().lapack, CUBLAS_FILL_MODE_UPPER, n, a.data(), n, work.data(), size, info.data())); return good(); }
  void half_solve(const Device<double**>& C) {
    const double one = 1;
    check(cublasDtrsm(Solvers().blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, n, (int)C.extent(0), &one, a.data(), n, C.data(), n));
  }
  void subtract_products(const Device<double**>& C, const Device<double**>& S) {
    const double minus = -1, one = 1; const int m = (int)C.extent(0);
    check(cublasDsyrk(Solvers().blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, m, n, &minus, C.data(), n, &one, S.data(), m));
  }

 private:
  bool good() { int i = 0; Kokkos::deep_copy(i, info); return i == 0; }
  Device<double**> a; int n, size = 0; Kokkos::View<int, Exec> info; Device<double*> work;
};
#endif

}  // namespace jetgp
