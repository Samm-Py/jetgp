Installation
============

JetGP
-----

Anaconda
~~~~~~~~

Ensure that the Anaconda distribution is installed on your system. `Click here <https://www.anaconda.com/docs/getting-started/anaconda/install>`_ for installation steps.

Cloning the repository
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   $ git clone https://github.com/Samm-Py/jetgp.git

.. _conda-environment:

Conda environment
~~~~~~~~~~~~~~~~~

Set up the dependencies of this repository using the ``environment.yml`` file.

1. Go to the root of the cloned repository. Create and activate the conda environment with the supplied ``environment.yml`` file at root:

.. code-block:: bash

   $ cd <path-to-JetGP>
   $ conda env create -f environment.yml
   $ conda activate jetgp

In the event where dependencies are added, the ``jetgp`` environment can be updated:

.. code-block:: bash

   $ conda env update --file environment.yml --prune

Add JetGP to Python Path
~~~~~~~~~~~~~~~~~~~~~~~~

To make the ``jetgp`` library importable from anywhere, it must be added to your Python path.  
There are two recommended ways to do this:

**Option 1: Temporary addition using ``PYTHONPATH``**

.. code-block:: bash

   # From  ``.\jetgp-main``
   $ export PYTHONPATH=$PYTHONPATH:$(pwd)

   # Optional: verify that JetGP is accessible
   $ python -c "import jetgp; print('JetGP successfully added to PYTHONPATH')"

To make this change permanent, add the export line to your shell configuration file (e.g., ``~/.bashrc`` or ``~/.zshrc``).

**Option 2: Persistent addition using Conda (recommended for Anaconda users)**

If using Anaconda, you can register the repository path with your environment using ``conda develop``  

.. code-block:: bash

   $ cd <path-to-JetGP> (e.g., ``.\jetgp-main``).
   $ conda develop .

This method automatically makes ``jetgp`` importable whenever the ``jetgp`` environment is active.

otilib Setup
------------

JetGP relies on a patched version of `otilib <https://github.com/mauriaristi/otilib>`_ to provide the OTI arithmetic backend. The ``setup_otilib`` utility automates applying the required patches and running the full build workflow.

Clone otilib
~~~~~~~~~~~~

Clone otilib as a sibling directory to ``jetgp``:

.. code-block:: bash

   $ cd ..            # move to the parent of jetgp
   $ git clone https://github.com/mauriaristi/otilib.git otilib-master
   $ cd jetgp         # return to the jetgp directory

Your directory layout should look like:

.. code-block:: text

   parent/
   ├── jetgp/
   └── otilib-master/

Apply patches and build
~~~~~~~~~~~~~~~~~~~~~~~

With the ``jetgp`` environment active and from the ``jetgp`` directory, run:

.. code-block:: bash

   $ python -m jetgp.setup_otilib --otilib ../otilib-master --build --workers 8

This patches otilib with JetGP's required modifications and runs the full build.
To patch without building, omit ``--build``.

What the setup does
~~~~~~~~~~~~~~~~~~~

1. **Copies patched source files** from ``otilib_mods/`` into the correct locations inside otilib-master (CMakeLists files, Cython templates, ``cmod_writer.py``, ``build_static.py``, and ``regenerate_all_c.py``).
2. **Rewrites hardcoded absolute paths** in the otilib build scripts to match your machine and saves the otilib path to ``~/.config/jetgp/otilib_path`` for runtime auto-detection.
3. **Optionally runs the full build** — template regeneration → cmake → make → gendata → writes a ``.pth`` file so ``pyoti`` is importable from ``otilib-master/build/`` → Cython static module compilation.

See ``otilib_mods/README.md`` for the full file map and a description of each change.

Local documentation build
-------------------------

The documentation of the library can be built locally.

1. Ensure that the conda environment is activated:

.. code-block:: bash

   $ conda activate jetgp

2. Change directory to the ``docs`` directory and make a ``build`` directory:

.. code-block:: bash

   $ cd docs
   $ mkdir build

3. Build and open the HTML documentation (e.g., using Firefox browser):

.. code-block:: bash

   $ sphinx-build -M html source build
   $ cd build/html
   $ firefox index.html
