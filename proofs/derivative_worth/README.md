# What is a derivative worth to a Gaussian process? Proofs in Lean

A Gaussian process can learn from function values and from derivatives. Each point then gives several numbers: its value and some
derivatives. These files prove how much such a number can be worth, compared with one more plain run of the function.

**In short.** Take a fixed smooth kernel and no noise.

- **At most one.** When each derivative is observed together with all lower ones, a number is worth at most one well-placed plain run.
- **Exactly one, in the limit.** For the squared-exponential kernel, many well-placed points and long length scales, a number is worth as close to one
  plain run as you like. This holds for gradients, for slopes along shared directions, and for all derivatives up to any order along one or two directions.

"Worth" is about the posterior standard deviation over a region, not about the error of a particular prediction.

## What to read

You do not need to read the proofs; Lean checks them. To know what has been proved, read two short files:

- `DerivativeWorth/Defs.lean`: the definitions
- `Challenge.lean`: the statements, with their proofs left out

`Solution.lean` proves the same statements, using the modules in `DerivativeWorth/`.

## The statements

| Name | In words |
|---|---|
| `sd_sq` | The quantity used throughout, a distance, is the usual posterior standard deviation: its square is `k(y,y) - bᵀ G⁻¹ b` when the covariance matrix `G` is invertible. |
| `listDeriv_one_dim` | The derivatives used throughout are the ordinary ones: in one dimension, the `k`-th derivative. |
| `ceiling` | **At most one run each.** Take any points, each observing any derivatives along any directions of its own (with every derivative, all lower ones). Some set of at most as many plain runs as there are numbers leaves no more posterior standard deviation anywhere in a compact region, up to any tolerance you like. Any smooth kernel, any length scale. |
| `next_order` | **Order by order.** Keep all derivatives of order below `p`. The new ones, of order `p`, are matched by one plain run each, as closely as you like. |
| `exists_isGaussian` | The assumptions of the next five can be met: every squared-exponential kernel has a smooth feature map. |
| `worth_at_most` | **At most one run each, in the limit, whatever is observed.** Pick any percentage. For the squared-exponential kernel and large enough `n`, some design with at most that percentage more than `n` plain runs beats *any* `n` numbers, once the length scales are long enough: derivatives of every order, with or without the lower ones, anywhere, and any other linear observation, such as an average. |
| `worth_first` | **At least one run each, in the limit.** The value and the slopes along any of `d` independent directions; all `d` are the full gradient. |
| `worth_one` | The same for all derivatives up to any order along one direction. |
| `worth_two` | The same for all derivatives up to any total order along two directions. |
| `worth_own_slopes` | One slope per point, each along its own direction, for *any* number `n` of points in `d` dimensions and any whole number `m`: if their `2n` numbers are at least `C(m+d, d)`, some choice of points and directions beats every design of fewer than `C(m+d, d)` plain runs, for long length scales. Nothing is wasted when `2n = C(m+d, d)`; between two such counts less is promised. |

"In the limit" means: pick any `δ > 0`. Once there are enough points, some placement of `n` points with `r` numbers each beats *every* design of at
most `(1 - δ) n r` plain runs, once the length scales are long enough. The points of these placements lie inside the region, and all length scales are
stretched together. "Beats" compares the largest posterior standard deviation over the region, which is compact and has an interior.

## What is assumed, and what is not proved

- The kernel is fixed (its hyperparameters are known) and there is no noise. With noise, a derivative can be worth more than one run, for example when
  slopes are measured more precisely than values.
- `ceiling` is false without the lower derivatives. With the squared-exponential kernel of length scale 1 and a region made of the two places -2 and 2,
  one slope at 0 *without its value* leaves a largest posterior standard deviation of 0.963; the best single plain run leaves 0.991. For a
  region with an interior, `worth_at_most` rules out a lasting gain once there are many points and long length scales; at a fixed length scale nothing is
  proved.
- The comparison is with the *best-placed* plain runs. An ordinary design with as many runs, or more, can do worse than the derivatives.
- `ceiling` and `next_order` say that good plain runs *exist*. The ones built in the proofs sit very close to the points they replace, like finite differences, so in floating
  point they can be badly conditioned.
- The limits do not say how many points or how long a length scale is enough, and with many inputs the number of points can be far beyond any real
  budget. In 20 tests of prediction error, with learned kernels on three functions, a Latin hypercube of as many plain runs as numbers beat gradients in 18.
- The limits compare the *largest* posterior standard deviation over the region. JetGP's `Posterior.derivative_worth` estimates the worth of a derivative
  for a kernel you have fitted, and compares the *average* variance.
- `next_order`, `worth_first`, `worth_one` and `worth_two` use the same directions at every point; `ceiling` and `worth_own_slopes` do not.
- Not proved in the limit, that a number is worth *at least* one run for: all derivatives up to order 2 or more along three or more directions, several
  slopes per point with directions of their own, other sets of derivatives, points that observe different sets, and other kernels.
  For other kernels `worth_at_most` is not proved either.

## Checking the proofs

The versions of Lean and Mathlib are pinned in `lean-toolchain` and `lake-manifest.json`. You need
[Lean](https://leanprover-community.github.io/get_started.html), a recent `git`, and about 8 GB of disk space.

```bash
cd proofs/derivative_worth
lake exe cache get          # prebuilt Mathlib, once
lake build                  # Challenge.lean warns about `sorry`: those are the statements without proofs
lake comparator             # is it the same statement, proved with the standard axioms only?
lake comparator --paranoid  # the same, replayed through independent checkers
```

`lake comparator` needs [bubblewrap](https://github.com/containers/bubblewrap) with `--clearenv` (0.13.1 works). It is the check that matters: a
file that compiles may still prove something else than it seems to. `comparator.json` lists the ten theorems and the three axioms allowed
(`propext`, `Quot.sound`, `Classical.choice`).

On 2026-12-28 all of these passed: Lean's own kernel and five more checkers (its paranoid mode, lean4lean, nanoda, con-leche and con-ron)
accepted the ten theorems. The full check took about four minutes on a laptop.

## Prior work

The ideas have a history. That interpolation at merging points tends to interpolation of derivatives is due to R. Schaback (*Limit problems for
interpolation by analytic radial basis functions*). For plain points, T. Karvonen and S. Särkkä proved the error rate of plain designs used here
([arXiv:1906.02096](https://arxiv.org/abs/1906.02096)), and T. Karvonen and Y. Suzuki gave two-sided bounds in one dimension
([arXiv:2209.12473](https://arxiv.org/abs/2209.12473)). For full gradients, the exact number of points needed is a theorem of J. Alexander and
A. Hirschowitz; the proof here does not use it.

## How it was made

The questions, and the conjecture that a gradient is worth `d + 1` runs, came from JetGP's developer. The proofs were written by an AI assistant (Claude), and the argument
was worked out together, step by step. No other mathematician has reviewed them, so the assurance is Lean's: it covers exactly the statements in `Challenge.lean`.
