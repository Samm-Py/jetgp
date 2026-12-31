"""
The new core of JetGP: one Gaussian process on values and derivatives along any directions, in C++ (Kokkos and Sparrow).

    from jetgp.core import GP, Data

It grows beside the models in ``jetgp`` and nothing there uses it yet. Build it with ``python -m jetgp.core.build``.
"""
__all__ = ["GP", "Data", "gradient", "hessian", "main_terms"]


def __getattr__(name):                                  # only when asked for: jetgp.core.build must run before there is a compiled part to load
    if name in __all__:
        from jetgp.core import gp
        return getattr(gp, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
