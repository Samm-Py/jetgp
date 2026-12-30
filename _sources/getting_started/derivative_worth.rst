Is a Derivative Worth Its Cost?
===============================

Derivatives are rarely free. Whether they come from an adjoint solver, automatic differentiation
or finite differences, they take time that could buy more plain runs of your model instead. Which
is the better buy? For smooth functions, we suggest a simple rule: **a slope is worth almost one
extra run, and never count on more than one.** If a slope costs as much as a run or more, buy plain
runs. If it costs much less, buy the slope.

In numbers: a slope pays if it adds less than about 0.8 of a run to the cost of a point. A full
gradient pays if it adds less than about **0.6 runs for each input that matters**, meaning each input
along which your function really changes; the others add little. We chose the gradient rule on 128
smooth functions, by counting how many extra plain runs gave the same prediction error, and then
tested it on 24 new ones. With 6 inputs that all matter, a gradient was worth 4.0 extra runs (the rule
says 3.6). With 6 more inputs that do nothing, it was worth 3.3 (still 3.6), and with 12 inputs that
all matter, 7.1 (7.2). Single problems vary, so treat a cost close to the limit as a toss-up.

.. list-table:: What a derivative was worth, in extra plain runs. Each function counts once.
   :header-rows: 1
   :widths: 40 14 16 14 16

   * - What you add to the value
     - Functions
     - Rule
     - Measured (median)
     - Middle 80% of functions
   * - **One slope**, along the input where it varies most
     - 64
     - 0.8
     - 0.8
     - 0.6 to 1.1
   * - **Gradient**, 2 inputs that matter
     - 24
     - 1.2
     - 1.6
     - 1.1 to 2.4
   * - **Gradient**, 3 or 4 inputs that matter
     - 47
     - 1.8 to 2.4
     - 2.7
     - 1.8 to 4.6
   * - **Gradient**, 5 or 6 inputs that matter
     - 35
     - 3.0 to 3.6
     - 3.2
     - 2.6 to 5.4
   * - **Gradient**, 7 to 10 inputs that matter
     - 19
     - 4.2 to 6.0
     - 4.8
     - 2.9 to 6.0
   * - *New functions, to test the gradient rule:*
     -
     -
     -
     -
   * - **Gradient**, 6 inputs, all matter
     - 12
     - 3.6
     - 4.0
     - 3.5 to 4.3
   * - **Gradient**, the same 12 with 6 idle inputs added
     - 12
     - 3.6
     - 3.3
     - 2.3 to 3.8
   * - **Gradient**, 12 inputs, all matter
     - 12
     - 7.2
     - 7.1
     - 6.5 to 7.6

*How to read it:* with 3 or 4 inputs that matter, a point with its gradient predicted as well as about
3.7 plain runs, 1 for the value and 2.7 for the gradient. We counted an input as one that matters if
its average squared slope was above 1% of the largest one's (at least 10% in the new functions). Three
functions where only one input matters are not shown: their gradients were worth 1.8 extra runs, where
the rule says 0.6.

**An example.** Your model has 5 inputs that all matter, you have time for 60 plain runs, and you must choose all the
points before seeing any results. By the rule, a point with its gradient is worth about
:math:`1 + 0.6 \times 5 = 4` plain runs. Suppose the gradient adds 1.5 runs to the cost of a point.
Each point then costs 2.5 runs, so you can afford 24 of them, worth about 96 plain runs: take the
gradients. Now suppose it adds 4 runs instead. Each point costs 5 runs, so you can afford only 12,
worth about 48: take the 60 plain runs. The break-even is where the gradient adds
:math:`0.6 \times 5 = 3` runs, whatever the budget.

**Why a slope can stand in for a run.** Think of the Taylor series of a smooth function. You could
learn its first terms from a single point, with a value and many derivatives. You could also spread
plain values across the region, or do something in between: a few points, each with a value and a
slope. Either way, you pin down the same first terms: height, tilt, curvature, and so on. So how many
numbers you have matters much more than what kind they are. Take :math:`e^x` between -2 and 2, where
it grows to 7.4, and a cubic fitted to 4 numbers. The largest error is 1.06 with all four at one
point, 0.30 with a value and a slope at two points, and 0.15 with plain values at four points, all
well placed. Count for count, the plain values win. But they cost four runs, while the middle choice
costs two runs and two slopes. If the two slopes together cost less than one run, that is cheaper than
three plain values, which leave an error of 0.68.

.. figure:: /_static/derivative_worth_taylor_or_spread.png
   :width: 90%
   :align: center
   :alt: Four numbers about the exponential function placed at one, two and four points, and the error of the cubic fitted to them.

   Top: :math:`e^x` (grey) and the cubic fitted to 4 numbers about it (blue), placed three ways.
   Bottom: the error of the cubic. At one point, the error piles up at the ends. Spread out, it is
   shared across the region. The dashed lines mark the points, where the error is zero.

.. admonition:: Why about one run, and not more?

   We proved two things about the GP's own uncertainty, its posterior standard deviation over a
   box-shaped region, for a known smooth kernel and data without noise. Count every number you
   observe, the values included. A third result, about loops, is at the end of this page.

   - **Never more than one run each, counted together.** Any :math:`N` values and derivatives can be
     matched, as closely as you like, by at most :math:`N` well-placed plain runs, if each derivative comes
     with all its lower ones (for :math:`\partial^2 f / \partial x\, \partial y`, that means the
     value and the slopes along :math:`x` and :math:`y`).
   - **Almost one run each, in the limit.** Every point observes its value and its own mix of
     derivatives, chosen beforehand. For the squared-exponential kernel, many numbers and long
     length scales, :math:`N` numbers do as well as almost :math:`N` plain runs, however well those
     are placed. This holds for almost any placement of your points.

   In practice the kernel is learned, the length scales are finite and the points are rarely the
   best ones, so plan with the numbers in the table. With noisy data, a derivative can be worth more
   than one run. The proofs are checked in Lean: see `the proofs folder
   <https://github.com/Samm-Py/jetgp/tree/main/proofs/derivative_worth>`__.

When you don't know which inputs matter
---------------------------------------

The rule asks you to count the inputs that matter, and often you can't know that in advance.
Sometimes it makes no difference. If a gradient adds less than about 0.6 of a run, it pays even if
only one input matters. If it adds more than about :math:`0.6\,d` runs, with :math:`d` inputs in all,
the rule says to skip it even if every input matters. In between, let a model decide. Run a small first design,
fit a GP, and spend the rest of your budget one step at a time with
:doc:`an active-learning loop </JetGP_module_examples/active_learning/active_learning_loop>`. At every
step, JetGP compares a new run with a new derivative by how much uncertainty each removes per unit of
cost, and it can :doc:`pick the best direction
</JetGP_module_examples/active_learning/choosing_directions>` for a derivative of any order. That way,
the derivatives go where they help.

**What the loop asks of you.** The loop needs that first design before it can decide anything, and it
needs the GP refitted along the way, because its choices are only as good as the kernel it has
learned. It helps most when you can buy derivatives one at a time. Forward methods, such as
hypercomplex automatic differentiation, can work that way: each direction is a separate, smaller cost.
An adjoint gives you the whole gradient for one price, so the loop can only decide where to take it,
not which slopes. We haven't compared the loop with the rule head to head, so if the rule already
gives you a clear answer, follow it.

**What we proved about loops.** A GP learns a smooth function in layers: first its height, then its
tilt, then its curvature, and so on. The function doesn't have to be a polynomial. These layers are
the terms of its Taylor expansion, and with long length scales, each one matters much less than the
one before. With two inputs, the layers are complete at 1, 3, 6, 10, 15, ... numbers, the counts that
can pin down a polynomial of degree 0, 1, 2, 3, 4, ... exactly. Pick one of these special counts. If
the length scales are long enough for it, the loop's :math:`N` numbers leave less uncertainty in the
region than any smaller set of numbers. The theorem doesn't say how long is long enough. It holds for a
known squared-exponential kernel and data without noise, and for any loop that skips what it knows
almost perfectly compared with what is still unknown. JetGP's own score isn't proved to do that, but in
126 test loops with our copy of it, at very long length scales, nothing was wasted when a layer was
complete. This proof is checked in Lean too, in `the same folder
<https://github.com/Samm-Py/jetgp/tree/main/proofs/derivative_worth>`__.

.. figure:: /_static/derivative_worth_staircase.png
   :width: 90%
   :align: center
   :alt: The largest uncertainty left against the numbers bought, with large drops at 1, 3, 6, 10 and 15 numbers.

   The largest uncertainty left as a loop buys one number at a time, with two inputs. At the longer
   length scale (dark), it falls a little within a layer and sharply when a layer is complete. At the
   shorter one (light), the steps start to blur. This is one loop, which always buys the most
   uncertain value or slope, measured at 304 places in a square 2 units wide, so the two length
   scales are 5 and 50 times its width.
