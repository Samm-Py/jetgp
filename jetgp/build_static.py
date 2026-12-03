#!/usr/bin/env python3
"""
Build a static pyoti onumm module and install it into the active pyoti package.

As a module:
    from jetgp.build_static import build_module
    build_module('m10n4', '/path/to/otilib-master')

As a script:
    python build_static.py m10n4 /path/to/otilib-master [--output-base DIR] [--build-dir DIR]
"""
import argparse
import os
import re


def build_module(module_target, otilib_path, build_dir=None, output_base=None):
    """
    Compile a Cython static onumm module and install it into pyoti.static.

    The .so is placed directly into the pyoti package's static/ directory
    (i.e. wherever pyoti is installed in the active Python environment),
    so it is importable as pyoti.static.<module_name> immediately.

    Parameters
    ----------
    module_target : str
        Module target string, e.g. 'm10n4'.
    otilib_path : str
        Path to the otilib-master root directory.
    build_dir : str, optional
        Intermediate build directory. Defaults to <otilib_path>/build.
    output_base : str, optional
        Directory that contains the installed ``pyoti`` package (the .so goes
        to ``<output_base>/pyoti/static/``). If omitted, it is found by
        importing pyoti. Pass it explicitly to keep pyoti out of this process:
        importing pyoti reserves tens of GB of virtual memory, after which
        fork() (used by distutils to start gcc) can fail with ENOMEM.
    """
    import numpy
    from distutils.core import setup
    from distutils.extension import Extension
    from Cython.Build import cythonize

    match = re.match(r'm(\d+)n(\d+)', module_target)
    if not match:
        raise ValueError(f"Invalid module target '{module_target}', expected mXnY")
    m_val, n_val = match.group(1), match.group(2)
    module_name = f"onumm{m_val}n{n_val}"

    if build_dir is None:
        build_dir = os.path.join(otilib_path, 'build')

    # -b for build_ext is the base output directory; distutils appends the
    # package path, so pyoti.static.onumm* lands at:
    #   <output_base>/pyoti/static/onumm*.so
    # Setting output_base to site-packages puts it alongside the installed pyoti.
    if output_base is None:
        import pyoti
        output_base = os.path.dirname(pyoti.__path__[0])  # .../site-packages
    pyoti_dir = os.path.join(output_base, 'pyoti')

    os.environ['CFLAGS'] = (
        os.environ.get('CFLAGS', '') + f" -I{otilib_path}/include"
    )
    os.environ['LDFLAGS'] = (
        os.environ.get('LDFLAGS', '') + f" -L{build_dir}/lib"
    )

    pyx_path = os.path.join(
        otilib_path, 'src', 'python', 'pyoti', 'cython', 'static',
        f'{module_name}.pyx'
    )
    if not os.path.exists(pyx_path):
        raise RuntimeError(f"Cython source not found: {pyx_path}")

    extensions = [
        Extension(
            f"pyoti.static.{module_name}",
            sources=[pyx_path],
            include_dirs=[
                numpy.get_include(),
                os.path.join(otilib_path, 'include'),
                os.path.join(build_dir, 'lib'),
            ],
            define_macros=[("CYTHON_TRACE_NOGIL", "1")],
            libraries=['oti', 'oticwrap', 'otistatic', 'gfortran', module_target],
            extra_compile_args=["-O1", "-fopenmp"],
            extra_link_args=["-O1", "-fopenmp", f"-L{build_dir}/lib"],
        )
    ]

    orig_dir = os.getcwd()
    os.chdir(build_dir)
    try:
        setup(
            name=f"pyoti_{module_target}",
            ext_modules=cythonize(
                extensions,
                include_path=[os.path.join(otilib_path, 'include')],
                nthreads=4,
            ),
            script_args=['build_ext', f'-b{output_base}', '-j4'],
        )
    finally:
        os.chdir(orig_dir)

    print(f"\nDone! {module_name} installed to {pyoti_dir}/static/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Build a static pyoti onumm module, e.g. "
                    "python build_static.py m10n4 /path/to/otilib-master")
    parser.add_argument("module_target", help="module target, e.g. m10n4")
    parser.add_argument("otilib_path", help="path to the otilib-master root directory")
    parser.add_argument("--output-base", default=None,
                        help="directory containing the installed pyoti package "
                             "(default: found by importing pyoti)")
    parser.add_argument("--build-dir", default=None,
                        help="intermediate build directory (default: <otilib_path>/build)")
    args = parser.parse_args()
    build_module(args.module_target, args.otilib_path,
                 build_dir=args.build_dir, output_base=args.output_base)
