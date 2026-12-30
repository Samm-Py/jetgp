// The door between Python and the C++: checks shapes, hands over plain memory. jetgp/core/covariance.py is the side to call.
#include "covariance.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#ifdef KOKKOS_ENABLE_OPENMP
#include <omp.h>
#endif

namespace py = pybind11;
template <class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;
template <class T> std::vector<T> flat(const Array<T>& a) { return std::vector<T>(a.data(), a.data() + a.size()); }

PYBIND11_MODULE(_core, m) {
  m.attr("max_order") = jetgp::max_order;
  m.attr("max_smoothness") = jetgp::max_smoothness;

  m.def("initialize", [](int threads) {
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
    py::module_::import("atexit").attr("register")(py::cpp_function([] { if (Kokkos::is_initialized() && !Kokkos::is_finalized()) Kokkos::finalize(); }));
  });
  m.def("backend", [] { return std::string(jetgp::Exec::name()); });
  m.def("threads", [] { return Kokkos::DefaultHostExecutionSpace().concurrency(); });

  py::class_<jetgp::Observations>(m, "Observations")
      .def(py::init([](const Array<double>& X, const Array<double>& V, const Array<int>& point, const Array<int>& start, const Array<int>& dirs) {
        if (X.ndim() != 2 || V.ndim() != 2 || V.shape(1) != X.shape(1) || point.ndim() != 1 || start.ndim() != 1 || dirs.ndim() != 1) throw std::invalid_argument("wrong array shapes");
        return jetgp::Observations(flat(X), X.shape(0), X.shape(1), flat(V), flat(point), flat(start), flat(dirs));
      }))
      .def_readonly("rows", &jetgp::Observations::rows)
      .def_readonly("order", &jetgp::Observations::order);

  m.def("covariance", [](const jetgp::Observations& a, const jetgp::Observations* b, const std::string& kernel, int smoothness, const Array<double>& theta, double signal, const py::object& into) {
    jetgp::Kernel k{jetgp::KernelName::SE, smoothness};
    if (kernel == "Matern") {
      k.name = jetgp::KernelName::Matern;
      if (smoothness < std::max(a.order, b ? b->order : 0) || smoothness < 0 || smoothness > jetgp::max_smoothness) throw std::invalid_argument("this Matern smoothness is out of range for these derivatives");
    } else if (kernel != "SE") throw std::invalid_argument("unknown kernel " + kernel);
    const long rows = a.rows, columns = b ? b->rows : a.rows;
    using Whole = py::array_t<double, py::array::c_style>;
    if (!into.is_none() && !Whole::check_(into)) throw std::invalid_argument("out must be a row-by-row (C-ordered) array of doubles");
    Whole K = into.is_none() ? Whole({rows, columns}) : py::reinterpret_borrow<Whole>(into);
    if (K.ndim() != 2 || K.shape(0) != rows || K.shape(1) != columns) throw std::invalid_argument("out has the wrong shape");
    const auto th = flat(theta); double* out = K.mutable_data();
    { py::gil_scoped_release free; jetgp::covariance(a, b, k, th, signal, out); }
    return K;
  }, py::arg("a"), py::arg("b").none(true), py::arg("kernel"), py::arg("smoothness"), py::arg("theta"), py::arg("signal"), py::arg("out").none(true));

  m.def("jet", [](const std::string& kernel, int smoothness, int n, double s) {     // g, g', .., for the tests
    if (n < 0 || n > jetgp::max_jet || smoothness < 0 || smoothness > jetgp::max_smoothness) throw std::invalid_argument("out of range");
    std::vector<double> g(n + 1);
    jetgp::Kernel{kernel == "Matern" ? jetgp::KernelName::Matern : jetgp::KernelName::SE, smoothness}.jet(n, s, g.data());
    return g;
  });
}
