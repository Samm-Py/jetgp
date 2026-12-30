// The door between Python and the C++: checks shapes, hands over plain memory. jetgp/core/covariance.py is the side to call.
#include "covariance.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#ifdef KOKKOS_ENABLE_OPENMP
#include <omp.h>
#endif
#ifndef _WIN32
#include <unistd.h>
#endif

namespace py = pybind11;
template <class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;
template <class T> std::vector<T> flat(const Array<T>& a) { return std::vector<T>(a.data(), a.data() + a.size()); }

// Kokkos works from initialize() until Python exits, in the process that started it. Outside of that it would abort, crash or hang; here that is a Python error instead.
std::atomic<bool> closing{false};
std::thread::id closer;                                // the thread that shuts Python down
std::atomic<int> calls{0};                             // the calls that have not returned to Python yet
#ifndef _WIN32
pid_t home = 0;
bool forked() { return home != 0 && getpid() != home; }
#else
bool forked() { return false; }
#endif
void refuse_after_fork() {
  if (forked()) throw std::runtime_error("jetgp.core was used before this process was forked, and its threads do not survive a fork: start processes with the 'spawn' method instead");
}
void refuse_while_closing() {
  if (!closing) return;
  if (std::this_thread::get_id() != closer) {          // A background thread still at work ends here, silently: Python's threads drop SystemExit. Another error would be printed
    PyErr_SetNone(PyExc_SystemExit);                   // while Python closes its output, which can crash the process; waiting here would hang a program that waits for the
    throw py::error_already_set();                     // thread to stop, or for a lock it holds.
  }
  throw std::runtime_error("jetgp.core is not running: Python is shutting down");
}
// One call that uses Kokkos. Make it before letting go of Python's lock, so that it ends after taking the lock back: Python ends a background thread that asks for its lock
// while Python is shutting down, and a thread ended inside C++ takes the whole process with it. So shutting down waits until every call is back.
struct Call {
  Call() {
    refuse_after_fork();
    refuse_while_closing();
    if (!Kokkos::is_initialized()) throw std::runtime_error("jetgp.core is not running: call initialize() first");
    ++calls;
  }
  ~Call() { --calls; }
  Call(const Call&) = delete;
};

jetgp::Kernel make_kernel(const std::string& name, int smoothness, int order) {
  if (name == "SE") return {jetgp::KernelName::SE, 0};
  if (name != "Matern") throw std::invalid_argument("unknown kernel " + name);
  if (smoothness < order || smoothness < 0 || smoothness > jetgp::max_smoothness) throw std::invalid_argument("this Matern smoothness is out of range for these derivatives");
  return {jetgp::KernelName::Matern, smoothness};
}

PYBIND11_MODULE(_core, m) {
  m.attr("max_order") = jetgp::max_order;
  m.attr("max_smoothness") = jetgp::max_smoothness;

  // Registered at the import: handlers that the program registers later then run first, while calls still work.
  py::module_::import("atexit").attr("register")(py::cpp_function([] {
    if (forked()) return;
    closer = std::this_thread::get_id();
    closing = true;                                  // from here on no call starts
    py::gil_scoped_release free;
    while (calls > 0) std::this_thread::sleep_for(std::chrono::microseconds(50));
    if (Kokkos::is_initialized() && !Kokkos::is_finalized()) Kokkos::finalize();
  }));

  m.def("initialize", [](int threads) {
    refuse_after_fork();
    refuse_while_closing();
    if (Kokkos::is_initialized()) return;
    auto settings = Kokkos::InitializationSettings().set_disable_warnings(true);
    if (threads > 0) settings.set_num_threads(threads);
#ifdef KOKKOS_ENABLE_OPENMP
    const int before = omp_get_max_threads();          // Kokkos changes it for the whole process; other libraries keep theirs
#endif
    Kokkos::initialize(settings);
#ifdef KOKKOS_ENABLE_OPENMP
    omp_set_num_threads(before);
#endif
#ifndef _WIN32
    home = getpid();
#endif
  });
  m.def("backend", [] { return std::string(jetgp::Exec::name()); });
  m.def("threads", [] { const Call call; return Kokkos::DefaultHostExecutionSpace().concurrency(); });

  py::class_<jetgp::Observations>(m, "Observations")
      .def(py::init([](const Array<double>& X, const Array<double>& V, const Array<int>& point, const Array<int>& start, const Array<int>& dirs) {
        if (X.ndim() != 2 || V.ndim() != 2 || V.shape(1) != X.shape(1) || point.ndim() != 1 || start.ndim() != 1 || dirs.ndim() != 1) throw std::invalid_argument("wrong array shapes");
        return jetgp::Observations(flat(X), X.shape(0), X.shape(1), flat(V), flat(point), flat(start), flat(dirs));
      }))
      .def_readonly("rows", &jetgp::Observations::rows)
      .def_readonly("order", &jetgp::Observations::order);

  m.def("covariance", [](const jetgp::Observations& a, const jetgp::Observations* b, const std::string& kernel, int smoothness, const Array<double>& theta, double signal, const py::object& into) {
    const jetgp::Kernel k = make_kernel(kernel, smoothness, std::max(a.order, b ? b->order : 0));
    const long rows = a.rows, columns = b ? b->rows : a.rows;
    using Whole = py::array_t<double, py::array::c_style>;
    if (!into.is_none() && !Whole::check_(into)) throw std::invalid_argument("out must be a row-by-row (C-ordered) array of doubles");
    Whole K = into.is_none() ? Whole({rows, columns}) : py::reinterpret_borrow<Whole>(into);
    if (reinterpret_cast<std::uintptr_t>(K.data()) % alignof(double)) throw std::invalid_argument("out is not aligned to its doubles");
    if (K.ndim() != 2 || K.shape(0) != rows || K.shape(1) != columns) throw std::invalid_argument("out has the wrong shape");
    const auto th = flat(theta); double* out = K.mutable_data();
    {
      const Call call;
      py::gil_scoped_release free;
      jetgp::covariance(a, b, k, th, signal, out);
    }
    return K;
  }, py::arg("a"), py::arg("b").none(true), py::arg("kernel"), py::arg("smoothness"), py::arg("theta"), py::arg("signal"), py::arg("out").none(true));

  // For the tests: one Covariance and one matrix, filled for each theta in turn; returns the last.
  m.def("refill", [](const jetgp::Observations& a, const std::string& kernel, int smoothness, const std::vector<std::vector<double>>& thetas, double signal) {
    const jetgp::Kernel k = make_kernel(kernel, smoothness, a.order);
    py::array_t<double, py::array::c_style> K({a.rows, a.rows});
    double* out = K.mutable_data();
    {
      const Call call;
      py::gil_scoped_release free;
      jetgp::Covariance c(a, nullptr, k);
      auto matrix = jetgp::fresh<double**>("K", a.rows, a.rows);
      for (const auto& theta : thetas) c.fill(theta, signal, matrix);
      jetgp::Covariance::mirror(matrix);
      Kokkos::deep_copy(jetgp::Host<double**>(out, a.rows, a.rows), matrix);
    }
    return K;
  });

  m.def("jet", [](const std::string& kernel, int smoothness, int n, double s) {     // g, g', .., for the tests
    if (n < 0 || n > jetgp::max_jet || smoothness < 0 || smoothness > jetgp::max_smoothness) throw std::invalid_argument("out of range");
    std::vector<double> g(n + 1);
    jetgp::Kernel{kernel == "Matern" ? jetgp::KernelName::Matern : jetgp::KernelName::SE, smoothness}.jet(n, s, g.data());
    return g;
  });
}
