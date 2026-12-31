:orphan:

Installation
============

JetGP isn't on pip yet, so you download it, compile its core once, and tell Python where it is. You need Linux, or Windows with
WSL, and `conda <https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html>`_. Everything else, the compiler
included, comes with the commands below. On our laptop they took about seven minutes, most of it downloading.

Step 1: Download JetGP
----------------------

.. code-block:: bash

   git clone --depth 1 https://github.com/Samm-Py/jetgp.git
   cd jetgp

``--depth 1`` gets only the current version, 45 MB. Without it, you also download the whole history, ten times as much.

Step 2: Create an environment
-----------------------------

.. code-block:: bash

   conda create -n jetgp-core --override-channels -c conda-forge \
       python=3.12 numpy scipy threadpoolctl matplotlib cmake cxx-compiler
   conda activate jetgp-core

This gives JetGP a Python of its own, with a C++ compiler, and changes nothing else on your computer. ``matplotlib`` only draws the
figures in these pages.

Step 3: Compile the core
------------------------

.. code-block:: bash

   python -m jetgp.core.build

This downloads two libraries, Kokkos and Sparrow, and compiles them with JetGP's own code, in a minute or two. When you update
JetGP with ``git pull``, run it again. It then compiles only what has changed.

Step 4: Tell Python where JetGP is
----------------------------------
This command, still in the folder ``jetgp``, makes JetGP available from every folder in this environment:

.. code-block:: bash

   echo "$PWD" > "$(python -c 'import site; print(site.getsitepackages()[0])')/jetgp.pth"

If you move the folder, run it again there.

Step 5: Try it
--------------
Save this as ``first.py`` in any folder and run ``python first.py``:

.. jupyter-execute::

   import numpy as np
   from jetgp.core import GP, Data

   # Six runs of a model that returns a value and a slope
   X = np.linspace(0, 4, 6).reshape(-1, 1)
   values, slopes = np.sin(3 * X[:, 0]), 3 * np.cos(3 * X[:, 0])

   e1 = np.array([1.0])
   model = GP(X, [Data(values), Data(slopes, along=[e1])]).fit()
   print("predicted", model.predict([[1.0]]).mean.round(3), " true value", np.sin(3.0).round(3))

If you see the same numbers, JetGP works. Go on with :doc:`Your Data <your_data>`.
