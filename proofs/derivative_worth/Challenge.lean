import DerivativeWorth.Defs
import Mathlib.Analysis.Calculus.IteratedDeriv.Defs
import Mathlib.Data.Nat.Choose.Basic
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Order.UpperLower.Basic

/-!
# What is a derivative worth to a Gaussian process? The statements

**Trusted file: read this one and `DerivativeWorth/Defs.lean`.** Each theorem is stated here with its proof left as `sorry`. `Solution.lean` proves
the same statements, and `lake comparator` checks that they are the same and that the proofs use only Lean's three standard axioms.
-/

open Set Matrix

namespace DerivativeWorth

/-! ### What `sd` means -/

/-- `sd` is the usual posterior standard deviation: `sd² = k(y, y) - bᵀ G⁻¹ b`, with `G` the covariance matrix of the observations `v i` and `b` their
covariances with the value at `y`. -/
theorem sd_sq {E H : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup H] [InnerProductSpace ℝ H] {ι : Type*} [Fintype ι]
    [DecidableEq ι] (ψ : E → H) (v : ι → H) (y : E) (hG : IsUnit (Matrix.of fun i j => (inner ℝ (v i) (v j) : ℝ)).det) :
    sd ψ (range v) y ^ 2 = inner ℝ (ψ y) (ψ y) -
      (fun i => (inner ℝ (v i) (ψ y) : ℝ)) ⬝ᵥ ((Matrix.of fun i j => (inner ℝ (v i) (v j) : ℝ))⁻¹ *ᵥ fun i => inner ℝ (v i) (ψ y)) := by
  sorry

/-- `listDeriv` is ordinary differentiation: in one dimension, along `1`, `k` times, it is the `k`-th derivative. -/
theorem listDeriv_one_dim {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H] (f : ℝ → H) (k : ℕ) :
    listDeriv (List.replicate k (1 : ℝ)) f = iteratedDeriv k f := by
  sorry

/-! ### Always: a number is worth at most one plain run (any smooth kernel, any length scale, any number of points) -/

section Always
variable {E H : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup H] [NormedSpace ℝ H] {m n p : ℕ}

/-- **The ceiling.** Points may differ in what they observe: `x j` observes the derivatives `α ∈ A j` along directions `V j` of its own (with every
derivative, all lower ones, so also the value). They are matched, up to any `ε > 0` and at all points of a compact region at once, by at most as many plain
runs as there are numbers, `∑ j, |A j|`. -/
theorem ceiling {φ : E → H} (hφ : ContDiff ℝ p φ) (V : Fin n → Fin m → E) (A : Fin n → Finset (Fin m → ℕ))
    (hA : ∀ j, IsLowerSet (A j : Set (Fin m → ℕ))) (hp : ∀ j, ∀ α ∈ A j, ∑ i, α i ≤ p) (x : Fin n → E) {K : Set E} (hK : IsCompact K)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ P : Finset E, P.card ≤ ∑ j, (A j).card ∧ ∀ y ∈ K, sd φ (values φ P) y ≤ sd φ (derivsAt V A φ x) y + ε := by
  sorry

/-- **The next order.** Keep every derivative of order below `p`. The new ones, of order `p`, are matched by one plain run each:
`C(m + p - 1, p)` per point, for `m` directions. -/
theorem next_order {φ : E → H} (hφ : ContDiff ℝ p φ) (V : Fin m → E) (x : Fin n → E) {K : Set E} (hK : IsCompact K) {ε : ℝ} (hε : 0 < ε) :
    ∃ P : Finset E, P.card ≤ n * (m + p - 1).choose p ∧ ∀ y ∈ K,
      sd φ (derivs V (fun α : {α : Fin m → ℕ // ∑ i, α i < p} => times α.1) φ x ∪ values φ P) y ≤
        sd φ (derivs V (fun α : {α : Fin m → ℕ // ∑ i, α i ≤ p} => times α.1) φ x) y + ε := by
  sorry

end Always

/-! ### In the limit: a number is worth one plain run (squared-exponential kernel, long length scales) -/

section Limit
variable {d : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] {B : Matrix (Fin d) (Fin d) ℝ} {φ : (Fin d → ℝ) → H}
  {V : Fin d → Fin d → ℝ}

/-- The hypotheses below can be met: every squared-exponential kernel has a smooth feature map. -/
theorem exists_isGaussian {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ) :
    ∃ (H : Type) (_ : NormedAddCommGroup H) (_ : InnerProductSpace ℝ H) (φ : (Fin d → ℝ) → H), IsGaussian B φ := by
  sorry

/-- **First order.** The value and the slopes along any `|J|` of `d` independent directions: `|J| + 1` numbers. All `d` of them are the full gradient. -/
theorem worth_first (hd : 0 < d) (hφ : IsGaussian B φ) (hB : IsUnit B.det) (hV : LinearIndependent ℝ V) (J : Finset (Fin d)) :
    WorthOneRunPerNumber V (slopes J) (J.card + 1) φ := by
  sorry

/-- **One direction, any order:** the derivatives of order `0, ..., p` along `V i`, `p + 1` numbers. -/
theorem worth_one (hφ : IsGaussian B φ) (hB : IsUnit B.det) (hV : LinearIndependent ℝ V) (p : ℕ) (i : Fin d) :
    WorthOneRunPerNumber V (alongOne p i) (p + 1) φ := by
  sorry

/-- **Two directions, any order:** all derivatives of total order at most `p` along `V i₀` and `V i₁`, `C(p + 2, 2)` numbers. -/
theorem worth_two (hφ : IsGaussian B φ) (hB : IsUnit B.det) (hV : LinearIndependent ℝ V) (p : ℕ) {i₀ i₁ : Fin d} (h : i₀ ≠ i₁) :
    WorthOneRunPerNumber V (alongTwo p i₀ i₁) ((p + 2).choose 2) φ := by
  sorry

/-- **One slope per point, each along its own direction: no waste for ANY `n`.** `n` such points carry `2 n` numbers. If `C(m + d, d) ≤ 2 n`, some of them
beat every design of fewer than `C(m + d, d)` plain runs, once the length scales are long enough. -/
theorem worth_own_slopes {n m : ℕ} (hcount : (m + d).choose d ≤ 2 * n) (hφ : IsGaussian B φ) (hB : IsUnit B.det) {K : Set (Fin d → ℝ)}
    (hK : IsCompact K) (hKi : (interior K).Nonempty) :
    ∃ x v : Fin n → Fin d → ℝ, ∃ ℓ₀ : ℝ, 0 < ℓ₀ ∧ ∀ ℓ > ℓ₀, ∀ P : Finset (Fin d → ℝ), P.card < (m + d).choose d →
      Beats (stretch ℓ φ) K (ownSlopes (stretch ℓ φ) x v) (values (stretch ℓ φ) P) := by
  sorry

end Limit

end DerivativeWorth
