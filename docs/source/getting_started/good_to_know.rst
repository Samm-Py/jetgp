:orphan:

Good to Know
============

Most scripts never need this page. It is for the day your problem gets big, you want to keep a trained model, or you run many
models at once.

How big can it get?
-------------------
What counts is how many numbers you give the model: every value and every slope is one. A thousand runs with a value and nine
slopes each make 10,000. The model works with a square table that has one row for each number, so twice the numbers take four times
the memory. The table alone is 0.8 GB for 10,000 numbers and 20 GB for 50,000. Training needs little more than that: 10 to 30% more
in our tests with 2,800 and 5,600 numbers.

If training gets slow long before the memory runs out, try ``fit(rough_iterations=20)``, a faster search. The other options of
``fit`` are on :doc:`the API page </api/gp>`.

Predictions work through your new points in blocks, so their number doesn't matter for the memory, unless you ask for
``covariance=True``: that makes a square table too, with one row for each new point.

Keep a trained model
--------------------
``save`` writes a model to a file. ``GP.load`` makes it again, on another day or on another computer:

.. jupyter-execute::

   import os, tempfile
   import numpy as np
   from jetgp.core import GP, Data

   def f(X):
       return np.sin(3 * X[:, 0]) * np.exp(X[:, 1])

   X = np.random.default_rng(1).random((20, 2))
   model = GP(X, [Data(f(X), noise=0)]).fit()

   path = os.path.join(tempfile.mkdtemp(), "model.npz")         # or any name you like
   model.save(path)

   again = GP.load(path)
   print(model.predict([[0.5, 0.5]]).mean, again.predict([[0.5, 0.5]]).mean)

The file holds your data, the kernel, the options and the trained settings. So you can go on with the loaded model as with the old
one: predict, ``add`` data or train it again.

Many models at once
-------------------
To train several models side by side, give each its own process, and start the processes with ``spawn``:

.. code-block:: python

   import multiprocessing
   import numpy as np
   from jetgp.core import GP, Data

   def train(seed):
       X = np.random.default_rng(seed).random((20, 2))
       return GP(X, [Data(np.sin(3 * X[:, 0]) * np.exp(X[:, 1]), noise=0)]).fit()

   if __name__ == "__main__":
       with multiprocessing.get_context("spawn").Pool(4) as pool:
           models = pool.map(train, range(8))

**In a notebook,** put ``train`` in a file of its own, say ``training.py``, and import it. If you define it in the notebook itself,
the cell never finishes, and you see no error.

On Linux, Python versions before 3.14 start processes with ``fork`` unless you say otherwise. A forked process can't use ``GP`` if
the program has used it before, and stops with an error that says so.

Set ``OMP_NUM_THREADS`` before you start the program, so that the processes share the computer: with 16 processor threads and 4
processes, ``OMP_NUM_THREADS=2`` leaves each of them two for ``GP`` and two for the linear algebra.

Threads
-------
On its own, ``GP`` leaves about a quarter of your processor threads, at most four, to other programs. You don't have to set
anything. If your job on a cluster may use only some of the cores, ``GP`` usually sees that; if it doesn't, set ``OMP_NUM_THREADS``
to the number you were given. If other programs need more room, set it to a smaller number.

**If your job has nothing else to do,** and thousands of values and slopes, set ``JETGP_BLAS_THREADS`` to the number of its cores.
This helps on machines with one processor thread per core, like many clusters: there, ``GP`` gives the linear algebra only half of
the cores on its own. In our test with 4 cores of a laptop, set up like that, a training step took 18% less time with 1,500 numbers
and 24% less with 4,000. With 400, it made no difference.

Several threads of your own program may use the same ``GP``. The numbers are right, but the calls take turns.
