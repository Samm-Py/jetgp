// The dense linear algebra of the likelihood, in place on one matrix: LAPACK on the CPU, cuSOLVER on an NVIDIA GPU.
// Our matrices are stored row by row and only their lower triangle is used; to these libraries, which count by columns, that is the upper triangle of the same matrix.
#pragma once
#include "covariance.hpp"
#ifdef KOKKOS_ENABLE_CUDA
#include <cusolverDn.h>
#endif

namespace jetgp {

// SciPy's own LAPACK, found when the module starts (module.cpp): the same library, and the same limit on its threads, as the rest of JetGP.
struct Lapack {
  void (*potrf)(char*, int*, double*, int*, int*) = nullptr;
  void (*potrs)(char*, int*, int*, double*, int*, double*, int*, int*) = nullptr;
  void (*potri)(char*, int*, double*, int*, int*) = nullptr;
};
inline Lapack lapack;

// Each step returns false if it fails (the matrix is not positive definite in floating point).
#ifndef KOKKOS_ENABLE_CUDA
static_assert(on_host, "linalg.hpp has no linear algebra for this GPU yet");
class Cholesky {
 public:
  explicit Cholesky(const Device<double**>& A) : a(A.data()), n((int)A.extent(0)) {}
  bool factor() { Kokkos::fence(); char up = 'U'; int info; lapack.potrf(&up, &n, a, &n, &info); return info == 0; }
  bool solve(const Device<double*>& b) { char up = 'U'; int one = 1, info; lapack.potrs(&up, &n, &one, a, &n, b.data(), &n, &info); return info == 0; }
  bool invert() { char up = 'U'; int info; lapack.potri(&up, &n, a, &n, &info); return info == 0; }      // the inverse takes the factor's place

 private:
  double* a; int n;
};
#else
class Cholesky {
 public:
  explicit Cholesky(const Device<double**>& A) : a(A), n((int)A.extent(0)), info("info") {
    check(cusolverDnCreate(&handle));
    int factoring = 0, inverting = 0;
    check(cusolverDnSetStream(handle, Exec().cuda_stream()));
    check(cusolverDnDpotrf_bufferSize(handle, CUBLAS_FILL_MODE_UPPER, n, a.data(), n, &factoring));
    check(cusolverDnDpotri_bufferSize(handle, CUBLAS_FILL_MODE_UPPER, n, a.data(), n, &inverting));
    size = std::max(factoring, inverting);
    work = Device<double*>(Kokkos::view_alloc(Kokkos::WithoutInitializing, "work"), size);
  }
  ~Cholesky() { cusolverDnDestroy(handle); }
  Cholesky(const Cholesky&) = delete;
  bool factor() { check(cusolverDnDpotrf(handle, CUBLAS_FILL_MODE_UPPER, n, a.data(), n, work.data(), size, info.data())); return good(); }
  bool solve(const Device<double*>& b) { check(cusolverDnDpotrs(handle, CUBLAS_FILL_MODE_UPPER, n, 1, a.data(), n, b.data(), n, info.data())); return good(); }
  bool invert() { check(cusolverDnDpotri(handle, CUBLAS_FILL_MODE_UPPER, n, a.data(), n, work.data(), size, info.data())); return good(); }

 private:
  static void check(cusolverStatus_t s) { if (s != CUSOLVER_STATUS_SUCCESS) throw std::runtime_error("cuSOLVER failed with status " + std::to_string((int)s)); }
  bool good() { int i = 0; Kokkos::deep_copy(i, info); return i == 0; }
  Device<double**> a; int n, size = 0; cusolverDnHandle_t handle = nullptr; Kokkos::View<int, Exec> info; Device<double*> work;
};
#endif

}  // namespace jetgp
