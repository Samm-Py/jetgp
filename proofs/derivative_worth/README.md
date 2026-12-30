# What is a derivative worth to a Gaussian process? Proofs in Lean

A Gaussian process can learn from function values and from derivatives. Each point then gives several numbers: its value and some
derivatives. These files prove how much such numbers can be worth, compared with plain runs of the function.

**In short.** Take a known smooth kernel and no noise.

- **Never more than one run each, counted together.** Any N values and derivatives can be matched, as closely as you like, by at most N well-placed plain runs, if each
  derivative comes with all its lower ones (f_xy with f, f_x and f_y). A single extra number can beat a single extra run, but counted together, as many runs always come as close as you like.
- **Planned in advance: almost one run each, in the limit.** Every point observes its value and its own mix of derivatives, chosen beforehand. For the squared-exponential kernel, many numbers and
  long length scales, N numbers do as well as almost N plain runs, however well those are placed. This holds for almost any placement of the points.
- **Chosen by a loop: nothing is wasted each time a layer is complete, in the limit.** Same kernel, long length scales. A loop may choose its numbers one after another, for any reason, as long as
  it skips numbers it already knows almost perfectly compared with what is still unknown. With two inputs, 1 number pins down the height, 3 a plane, 6 all the curvature as well, then 10, 15, and so on.
  Pick one of these totals. If the length scales are long enough for it, then once the loop reaches it, every smaller set of numbers leaves more uncertainty.

"Worth" is about the posterior standard deviation over a region, not about the error of a particular prediction.

## What to read

You do not need to read the proofs; Lean checks them. To know what has been proved, read two short files:

- `DerivativeWorth/Defs.lean`: the definitions
- `Challenge.lean`: the statements, with their proofs left out

`Solution.lean` proves the same statements, using the modules in `DerivativeWorth/` (the two about check points are proved in `LowerBound.lean` there).

## The statements

`d` is the number of inputs. A *layer* is all the terms of one degree in a polynomial of the inputs: with two inputs `1`, then `x, y`, then `x², xy, y²`, and so on. `C(m+d, d)` counts the terms of degree at most `m`, the first `m+1` layers
together: 1, 3, 6, 10, 15, ... with two inputs.

| Name | In words |
|---|---|
| `sd_sq` | The quantity used throughout, a distance, is the usual posterior standard deviation: its square is `k(y,y) - bᵀ G⁻¹ b` when the covariance matrix `G` of the observations is invertible (`b` holds their covariances with the value at `y`). |
| `listDeriv_one_dim` | A check on the definition of derivatives: in one dimension it is the ordinary `k`-th derivative. In several, derivatives are taken one direction after another. |
| `ceiling` | **At most one run each, counted together.** Take any points. Each may observe its own derivatives, along its own directions, as long as every derivative comes with all its lower ones. Count all the numbers, values included, and call the total N. Then for any tolerance, however small, there are N plain runs (or fewer) that do as well: at every place in a bounded region, the posterior standard deviation they leave is larger by at most that tolerance. This holds at any length scale, for any kernel smooth enough for the derivatives observed (its feature map has them, and they are continuous). |
| `next_order` | **Order by order.** Every point observes all derivatives up to order `p`, along the same directions. Keep those below order `p`: the new ones, of order `p`, are together matched by at most as many plain runs, as closely as you like. For `p = 1`: keep the values, and `d` runs per point can replace the gradients. Same kernels as `ceiling`. |
| `exists_isGaussian` | The assumptions of the rest can be met: every squared-exponential kernel has a smooth feature map. |
| `worth_any` | **Planned in advance: almost one run each, in the limit.** For the squared-exponential kernel. First decide what every point observes: its value and any mix of derivatives up to some highest order, along `d` independent directions of its own (it need not use them all). Gaps are allowed: a second derivative does not need the slope. Say this gives N numbers, and pick a share to give up, for example 1%. If N is large enough, almost any placement of the points beats *any* 0.99 N numbers, plain runs included, however well those are placed, once the length scales are long enough. How large N must be depends only on `d`, the highest order and the share. How long the length scales must be depends on the points as well, so the points are placed first. |
| `worth_uncertain` | **Chosen by a loop: nothing is wasted each time a layer is complete, in the limit.** For the squared-exponential kernel.<br>**The loop** buys one number at a time, for any reason: a value or a derivative up to some highest order, anywhere in the region, along any unit direction, at a new point or an old one.<br>**Its one rule** is to skip what it practically knows. Before each purchase, find the largest posterior standard deviation of a value at some fixed check points in the region. The number it buys must have at least a fixed fraction of that, for example 1%. (Slopes and values are compared in the units of the inputs.)<br>**The promise:** once it has `C(m+d, d)` numbers, enough for the first `m+1` layers, it beats *any* set of fewer than `C(m+d, d)` numbers over the whole region, if the length scales are long enough. The check points must be able to tell those layers apart; a grid with more than `m` places per input can.<br>**How long is enough** depends on `m`, the highest order, the fraction, the check points, the region and the kernel, but not on what the loop buys. So the loop is free to decide as it goes. |
| `pinsDown_grid`, `pinsDown_of_interior` | What the check points must do: no polynomial of degree at most `m`, except zero, may vanish at all of them. A grid with more than `m` places per input does it, and so does any region with an interior. |
| `rule_continues`, `exists_loop` | Such a loop never gets stuck: whatever it has bought, the value at some check point may come next (the most uncertain one always qualifies). So loops of every length exist. The fraction must be at most 1. |
| `loop_with_slope` | Loops that buy slopes can follow the rule too: a value, then a slope at the same point, then on to any length, if no check point is too far away for the fraction. With one common length scale and a fraction of 1%, that means within 100 units of the point. (Only this one slope is promised; the rest may be values.) |

"Beats" compares the largest posterior standard deviation over the region, which is closed and bounded. For `worth_any` it must also have an interior, like a box; a finite list of candidate places does not count. All length scales are multiplied by one common factor. *Any* set of numbers means
values, derivatives of every order, or other noise-free linear observations, such as averages.

## What is assumed, and what is not proved

**All three results**

- **Uncertainty, not prediction error.** The results are about the posterior standard deviation. In our tests of prediction error, with smooth functions and learned kernels, adding the gradient to a value was typically worth about 0.6 ordinary, space-filling runs for each input that matters, not 1.
- **A known kernel and no noise.** With noise, a derivative can be worth more than one run, for example when slopes are measured more precisely than values.
- **The limits can be far beyond any real budget.** This concerns `worth_any` and `worth_uncertain`, which are for the squared-exponential kernel only. The length scales must be long, and must grow
  together: if one grows much faster than another, the promise can fail. `worth_any` also needs many numbers, and how many grows very fast with `d`.

**`ceiling`**

- **The lower derivatives matter.** With length scale 1 and a region made of the two places -2 and 2, one slope at 0 *without its value* leaves a largest posterior standard deviation of 0.963; the best single plain run leaves 0.991.
- **The plain runs must be well placed.** The theorem says that good ones exist; an ordinary design with as many runs can do worse than the derivatives. The runs built in the proof sit very close to the
  points they replace, like finite differences, so in floating point they can be badly conditioned. They may also lie outside the region.

**`worth_any`**

- **"Almost any placement" can leave out regular patterns.** Points placed at random work with probability one, but grids can fail: on the unit square, 15 random runs usually beat a 4 by 4 grid at length scale 100 (in 147 of 160 draws). At length scale 1, the grid was better.
- **The directions are fixed before the points.** Chosen afterwards they can waste a lot, for example slopes along a curve through all the points. `worth_uncertain` allows them, because its rule refuses the useless ones.

**`worth_uncertain`**

- **While a layer is incomplete, a loop can fall short.** On the unit square, a value at a corner and a slope there along one side lose to a single run at the centre.
- **The theorem doesn't say how long is long enough.** A smaller fraction can need longer length scales. With a fraction of 1%, a loop can still fall short when the length scale is 70 times the width of the region.
- **JetGP's own score,** the gain per cost, is not proved to keep to the rule. In 126 loops simulated with our own copy of that score (two inputs, up to 28 values and slopes at 16 to 36 candidate places, length scales 10^5 and 10^9), the least uncertain number bought
  was at 1.4 millionths of the largest uncertainty in the region, and nothing was wasted when a layer was complete.

## Checking the proofs

The versions of Lean and Mathlib are pinned in `lean-toolchain` and `lake-manifest.json`. You need
[Lean](https://leanprover-community.github.io/get_started.html), a recent `git`, and about 11 GB of disk space.

```bash
cd proofs/derivative_worth
lake exe cache get          # prebuilt Mathlib, once
lake build                  # Challenge.lean warns about `sorry`: those are the statements without proofs
lake comparator             # is it the same statement, proved with the standard axioms only?
lake comparator --paranoid  # the same, replayed through independent checkers
```

`lake comparator` needs [bubblewrap](https://github.com/containers/bubblewrap) with `--clearenv` (0.5.0 or later; we used 0.13.1, and 0.4.0 stops with `Unknown option --clearenv`). It is the check that matters: a
file that compiles may still prove something else than it seems to. `comparator.json` lists the twelve theorems and the three axioms allowed
(`propext`, `Quot.sound`, `Classical.choice`).

On 2026-12-29 all of these passed: Lean's own kernel and five more checkers (its paranoid mode, lean4lean, nanoda, con-leche and con-ron)
accepted the twelve theorems. After the build, the full check took about five minutes on a laptop.

## Prior work

The ideas have a history.

- **The ceiling.** When points merge, interpolation turns into interpolation of derivatives. R. Schaback showed this for analytic radial basis functions ([*Limit problems for interpolation by
  analytic radial basis functions*](https://doi.org/10.1016/j.cam.2006.11.023), 2008).
- **Planned designs.** For plain points, T. Karvonen and S. Särkkä proved the upper bound on the error used here ([arXiv:1906.02096](https://arxiv.org/abs/1906.02096)), and T. Karvonen and Y. Suzuki gave two-sided
  bounds in one dimension ([arXiv:2209.12473](https://arxiv.org/abs/2209.12473)). When N derivatives at almost any points determine N polynomial coefficients is an old question. R. A. Lorentz wrote a
  book on it, for any mix of partial derivatives along the axes ([*Multivariate Birkhoff Interpolation*](https://doi.org/10.1007/BFb0088788), 1992). J. Alexander and A. Hirschowitz proved that nothing
  is wasted at high enough degree if every point has all derivatives up to a bounded order ([alg-geom/9703037](https://arxiv.org/abs/alg-geom/9703037)). M. C. Brambilla and G. Ottaviani treated values
  with any number of slopes in general directions ([arXiv:0705.4448](https://arxiv.org/abs/0705.4448)). These results are sharper than `worth_any`, which gives up a small share; in return, it allows any
  mix of derivatives, along each point's own directions. The proof here doesn't use them; its key step follows an idea of M. Dumnicki ([math/0503701](https://arxiv.org/abs/math/0503701)).
- **The loop.** Always taking the most uncertain value is known as the P-greedy method. G. Santin and B. Haasdonk proved how fast it converges ([arXiv:1612.02672](https://arxiv.org/abs/1612.02672)),
  building on work of R. DeVore, G. Petrova and P. Wojtaszczyk ([arXiv:1204.2290](https://arxiv.org/abs/1204.2290)), whose rule also takes any choice within a fixed fraction of the best.

- **Values against any linear information.** D. Krieg and M. Ullrich proved that for many kernels, function values are nearly as powerful as arbitrary linear information, derivatives included, when the error is
  averaged over the region ([arXiv:1905.02516](https://arxiv.org/abs/1905.02516)). With K. Pozharska and T. Ullrich they treated the largest error as well, up to a constant factor
  ([arXiv:2305.07539](https://arxiv.org/abs/2305.07539)). There the kernel is fixed; here the limits are for long length scales, known as the *flat limit*, which S. Barthelmé and co-authors studied for Gaussian
  processes ([arXiv:2201.01074](https://arxiv.org/abs/2201.01074)).

We did not find these statements for derivatives elsewhere, but we have not searched thoroughly enough to call them new.

## How it was made

The questions came from Samuel Roberts, who develops JetGP. So did the conjecture that started it all, that a point with its value and full gradient is worth `d + 1` runs. He also asked for every point to have its
own mix of derivatives, and for a loop without fixed lists of directions, and the ellipsoid behind the loop's proof is his picture. The proofs were written by an AI assistant (Claude), and the argument was
worked out together, step by step. Separate AI reviewers, in several rounds, looked for errors in the statements and in this text. They found none in a theorem, but several sentences that promised too much, which
were corrected. No mathematician has reviewed any of this, so the assurance is Lean's, and it covers exactly the statements in `Challenge.lean`.
