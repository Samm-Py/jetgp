# What is a derivative worth to a Gaussian process? Proofs in Lean

A Gaussian process can learn from function values and from derivatives. Each point then gives several numbers: its value and some
derivatives. These files prove how much such a number can be worth, compared with one more plain run of the function.

**In short.** For a fixed smooth kernel and no noise, a number is worth *at most* one plain run. For the squared-exponential kernel it
is worth *exactly* one in the limit of long length scales and many well-placed points.

## What to read

You do not need to read the proofs; Lean checks them. To know what has been proved, read two short files:

- `DerivativeWorth/Defs.lean`: the definitions
- `Challenge.lean`: the statements, with their proofs left out

`Solution.lean` proves the same statements, using the modules in `DerivativeWorth/`.

## The statements

| Name | In words |
|---|---|
| `sd_sq` | The quantity used throughout, a distance, is the usual posterior standard deviation: its square is `k(y,y) - bᵀ G⁻¹ b`. |
| `listDeriv_one_dim` | The derivatives used throughout are the ordinary ones: in one dimension, the `k`-th derivative. |
| `ceiling` | **At most one run each.** Take any points, each observing any derivatives along any directions of its own (with every derivative, all lower ones). Some set of at most as many plain runs as there are numbers does as well, as closely as you like. Any smooth kernel, any length scale. |
| `next_order` | **Order by order.** Keep all derivatives of order below `p`. The new ones, of order `p`, are matched by one plain run each. |
| `exists_isGaussian` | The assumptions of the next four can be met: every squared-exponential kernel has a smooth feature map. |
| `worth_first` | **One run each, in the limit.** The value and the slopes along any of `d` independent directions; all `d` are the full gradient. |
| `worth_one` | The same for all derivatives up to any order along one direction. |
| `worth_two` | The same for all derivatives up to any total order along two directions. |
| `worth_own_slopes` | One slope per point, each along its own direction, for *any* number `n` of points: if their `2n` numbers are at least `C(m+d, d)`, some placement beats every design of fewer than `C(m+d, d)` plain runs, for long length scales. |

"In the limit" means: for every `δ > 0`, once there are enough points, some placement of `n` points with `r` numbers each beats *every* design of at
most `(1 - δ) n r` plain runs, once the length scales are long enough. "Beats" compares the largest posterior standard deviation over a region.

## What is assumed, and what is not proved

- The kernel is fixed (its hyperparameters are known) and there is no noise.
- `ceiling` and `next_order` say that good plain runs *exist*. They sit very close to the points they replace, like finite differences, so in floating
  point they can be badly conditioned.
- The limits do not say how many points or how long a length scale is enough. In numerical tests with ordinary designs, derivatives were worth
  less than one run each.
- `next_order`, `worth_first`, `worth_one` and `worth_two` use the same directions at every point; `ceiling` and `worth_own_slopes` do not.
- Not proved: all derivatives of order 2 or more along three or more directions, and several slopes per point with directions of their own.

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
file that compiles may still prove something else than it seems to. `comparator.json` lists the nine theorems and the three axioms allowed
(`propext`, `Quot.sound`, `Classical.choice`).

On 2026-12-28 all of these passed: Lean's own kernel and five more checkers (its paranoid mode, lean4lean, nanoda, con-leche and con-ron)
accepted the nine theorems. The full check took about four minutes on a laptop.

## Prior work

The ideas have a history. That interpolation at merging points tends to interpolation of derivatives is due to R. Schaback (*Limit problems for
interpolation by analytic radial basis functions*). For plain points, T. Karvonen and S. Särkkä proved the error rate behind the upper bound
([arXiv:1906.02096](https://arxiv.org/abs/1906.02096)), and T. Karvonen and Y. Suzuki gave two-sided bounds in one dimension
([arXiv:2209.12473](https://arxiv.org/abs/2209.12473)). For full gradients, the exact number of points needed is a theorem of J. Alexander and
A. Hirschowitz; the proof here does not use it.

## How it was made

The questions, and the conjecture that a gradient is worth `d + 1` runs, came from JetGP's developer. The proofs were written by an AI assistant (Claude), and the argument
was worked out together, step by step. No other mathematician has reviewed them, so the assurance is Lean's: it covers exactly the statements in `Challenge.lean`.
