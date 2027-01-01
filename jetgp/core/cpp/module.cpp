// The door between Python and the C++: checks shapes, hands over plain memory. jetgp/core/covariance.py is the side to call.
#include "posterior.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <set>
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

// What Python holds of an object with Kokkos memory. That memory must be freed before Kokkos shuts down, while a Python object can live until the very end (a model in a global
// variable): so all of them are listed, and shutting down empties those still alive. Nobody asks for Python's lock while holding `listing` or `one_at_a_time`.
class Listed {
 public:
  virtual ~Listed() = default;
  // Empties the ones still alive, then runs `last` with no other freeing its memory at the same time.
  template <class F> static void empty_all(F last) {
    std::lock_guard<std::mutex> lock(listing);
    for (Listed* one : alive) one->empty();
    alive.clear();
    last();
  }

 protected:
  virtual void empty() = 0;
  inline static std::mutex listing;
  inline static std::set<Listed*> alive;
};
// final: its destructor takes it off the list, under the lock, before anything of it is gone, so shutting down never meets a half-destroyed object.
template <class T> class Held final : public Listed {
 public:
  template <class Make> explicit Held(Make make) {
    const Call call;
    py::gil_scoped_release free;
    std::unique_ptr<T> made = make();
    std::lock_guard<std::mutex> lock(listing);
    alive.insert(this);
    inner = std::move(made);
  }
  ~Held() override {
    if (forked()) { (void)inner.release(); return; }   // the parent's memory and threads: nothing to free here, and the list may be locked for ever
    std::lock_guard<std::mutex> lock(listing);
    alive.erase(this);
    inner.reset();
  }
  Held(const Held&) = delete;
  // Runs work(object). A second thread waits its turn: the calls share the object's memory.
  template <class F> auto with(F work) {
    const Call call;
    py::gil_scoped_release free;
    std::lock_guard<std::mutex> lock(one_at_a_time);
    if (!inner) throw std::runtime_error("jetgp.core is not running: Python is shutting down");
    return work(*inner);
  }

 private:
  void empty() override { inner.reset(); }
  std::mutex one_at_a_time;
  std::unique_ptr<T> inner;
};
using HeldLikelihood = Held<jetgp::Likelihood>;
using HeldPosterior = Held<jetgp::Posterior>;

// SciPy lends its LAPACK and BLAS to compiled code as capsules around plain function pointers.
void find_lapack() {
  if (jetgp::lapack.potrf) return;
  const auto find = [](const char* library, const char* name, const char* form, auto& function) {
    const py::dict offered = py::module_::import(library).attr("__pyx_capi__");
    const py::capsule c = offered[name];
    if (std::string(c.name()).rfind(form, 0) != 0) throw std::runtime_error(std::string("SciPy's ") + name + " has an unexpected form: " + c.name());
    function = reinterpret_cast<std::decay_t<decltype(function)>>(c.get_pointer());
  };
  const char* lapack = "scipy.linalg.cython_lapack"; const char* blas = "scipy.linalg.cython_blas";
  find(blas, "dtrsm", "void (char *, char *, char *, char *, int *, int *", jetgp::lapack.trsm);
  find(blas, "dsyrk", "void (char *, char *, int *, int *", jetgp::lapack.syrk);
  find(lapack, "dpotri", "void (char *, int *", jetgp::lapack.potri);
  find(lapack, "dpotrs", "void (char *, int *, int *", jetgp::lapack.potrs);
  find(lapack, "dpotrf", "void (char *, int *", jetgp::lapack.potrf);     // last: it says that all are there
}
void check_data(const jetgp::Observations& o, const Array<double>& y, const Array<double>& scale, const Array<double>& known) {
  if (o.rows == 0) throw std::invalid_argument("a model needs at least one observation");
  if (y.size() != o.rows || scale.size() != o.rows || known.size() != o.rows) throw std::invalid_argument("y and the noises need one number per observation");
}
py::array_t<double> as_array(const std::vector<double>& v) { return py::array_t<double>((py::ssize_t)v.size(), v.data()); }

jetgp::Kernel make_kernel(const std::string& name, int smoothness, int order) {
  if (name == "SE") return {jetgp::KernelName::SE, 0};
  if (name != "Matern") throw std::invalid_argument("unknown kernel " + name);
  if (smoothness < order || smoothness < 0 || smoothness > jetgp::max_smoothness) throw std::invalid_argument("this Matern smoothness is out of range for these derivatives");
  return {jetgp::KernelName::Matern, smoothness};
}

PYBIND11_MODULE(_core, m) {
  // Two errors that Kokkos raises as a runtime_error with a text of its own.
  py::register_local_exception_translator([](std::exception_ptr thrown) {
    try {
      if (thrown) std::rethrow_exception(thrown);
    } catch (const std::runtime_error& error) {
      const std::string text = error.what(), full = "failed to allocate ";
      if (const auto at = text.find(full); at != std::string::npos) {
        const std::string size = text.substr(at + full.size(), text.find(" (label", at) - at - full.size());
        PyErr_SetString(PyExc_MemoryError, ("not enough memory" + std::string(text.find("Cuda") < at ? " on the graphics card" : "") + " for a table of " + size).c_str());
      } else if (text.find("cudaErrorNoDevice") != std::string::npos) {
        PyErr_SetString(PyExc_RuntimeError, "this jetgp.core was built for an NVIDIA graphics card, and none can be used here: look at nvidia-smi and CUDA_VISIBLE_DEVICES, or build it for the "
                                            "processor (python -m jetgp.core.build)");
      } else {
        throw;
      }
    }
  });

  m.attr("max_order") = jetgp::max_order;
  m.attr("max_smoothness") = jetgp::max_smoothness;

  // Registered at the import: handlers that the program registers later then run first, while calls still work.
  py::module_::import("atexit").attr("register")(py::cpp_function([] {
    if (forked()) {
#ifdef KOKKOS_ENABLE_CUDA
      // Kokkos' global objects would call CUDA after it has shut down, and crash. So leave before they are destroyed, with the same exit status; Python has finished by then.
      on_exit([](int status, void*) { std::fflush(nullptr); _exit(status); }, nullptr);
#endif
      return;
    }
    closer = std::this_thread::get_id();
    closing = true;                                  // from here on no call starts
    py::gil_scoped_release free;
    while (calls > 0) std::this_thread::sleep_for(std::chrono::microseconds(50));
    Listed::empty_all([] { if (Kokkos::is_initialized() && !Kokkos::is_finalized()) Kokkos::finalize(); });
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

  py::class_<HeldLikelihood>(m, "Likelihood")
      .def(py::init([](const jetgp::Observations& o, const Array<double>& y, const Array<double>& scale, const Array<double>& known, const std::string& kernel, int smoothness) {
        check_data(o, y, scale, known);
        find_lapack();
        return std::make_unique<HeldLikelihood>([&, k = make_kernel(kernel, smoothness, o.order), y_ = flat(y), scale_ = flat(scale), known_ = flat(known)] {
          return std::make_unique<jetgp::Likelihood>(o, y_, scale_, known_, k); });
      }))
      .def("evaluate", [](HeldLikelihood& l, const Array<double>& theta, double signal, double noise, double nugget, bool gradient) {
        const jetgp::Evaluation e = l.with([&, t = flat(theta)](jetgp::Likelihood& inner) { return inner.evaluate(t, signal, noise, nugget, gradient); });
        return py::make_tuple(e.ok, e.value, as_array(e.theta), e.signal, e.noise);
      });

  py::class_<HeldPosterior>(m, "Posterior")
      .def(py::init([](const jetgp::Observations& o, const Array<double>& y, const Array<double>& scale, const Array<double>& known, const std::string& kernel, int smoothness,
                       const Array<double>& theta, double signal, double noise, double nugget) {
        check_data(o, y, scale, known);
        find_lapack();
        return std::make_unique<HeldPosterior>([&, k = make_kernel(kernel, smoothness, o.order), y_ = flat(y), scale_ = flat(scale), known_ = flat(known), t = flat(theta)] {
          return std::make_unique<jetgp::Posterior>(o, y_, scale_, known_, k, t, signal, noise, nugget); });
      }))
      .def("ok", [](HeldPosterior& p) { return p.with([](jetgp::Posterior& inner) { return inner.ok; }); })
      .def("predict", [](HeldPosterior& p, const jetgp::Observations& at, bool variance, bool full, double memory) {
        const jetgp::Prediction r = p.with([&](jetgp::Posterior& inner) { return inner.predict(at, variance, full, memory); });
        return py::make_tuple(as_array(r.mean), as_array(r.variance), as_array(r.covariance));
      });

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
