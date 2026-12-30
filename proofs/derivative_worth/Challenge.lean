import DerivativeWorth.Defs
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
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

/-! ### Always: `N` numbers are worth at most `N` plain runs, counted together, if every derivative comes with all lower ones

Any smooth kernel, any length scale, any number of points. -/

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

/-- **The next order.** Keep every derivative of order below `p`. The new ones, of order `p`, are together matched by at most as many plain runs,
`C(m + p - 1, p)` per point for `m` directions, up to any `ε > 0`. -/
theorem next_order {φ : E → H} (hφ : ContDiff ℝ p φ) (V : Fin m → E) (x : Fin n → E) {K : Set E} (hK : IsCompact K) {ε : ℝ} (hε : 0 < ε) :
    ∃ P : Finset E, P.card ≤ n * (m + p - 1).choose p ∧ ∀ y ∈ K,
      sd φ (derivs V (fun α : {α : Fin m → ℕ // ∑ i, α i < p} => times α.1) φ x ∪ values φ P) y ≤
        sd φ (derivs V (fun α : {α : Fin m → ℕ // ∑ i, α i ≤ p} => times α.1) φ x) y + ε := by
  sorry

end Always

/-! ### In the limit: a number is worth one plain run on average (squared-exponential kernel, long length scales) -/

section Limit
variable {d : ℕ}
/-- The hypotheses below can be met: every squared-exponential kernel has a smooth feature map. -/
theorem exists_isGaussian {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ) :
    ∃ (H : Type) (_ : NormedAddCommGroup H) (_ : InnerProductSpace ℝ H) (φ : (Fin d → ℝ) → H), IsGaussian B φ := by
  sorry

/-! #### All choices made in advance -/

open MeasureTheory in
/-- **`N` numbers, derivatives included, beat any `(1 - δ) N` numbers, in the limit.** First fix what every point observes: its value and any other
derivatives of order at most `p`, the set `A j`, along `d` independent directions of its own, `V j` (order `α i` along `V j i`; cross terms included). Let
`N` be the number of observations in all. For every `δ > 0`, if `N` is large enough (how large depends on `d`, `p` and `δ` only), then for almost every placement
`x` of the points (all but a set of volume zero) they beat ANY `(1 - δ) N` numbers, once the length scales are long enough. How long depends on the placement,
on `V`, `A` and the region, not on the other numbers. These can be plain runs, derivatives of every order, or any other linear observations.
With values only (`A j = {0}`) it says that almost any `N` plain runs beat any `(1 - δ) N` numbers: so in the limit a number is worth one plain run on average,
neither more nor less. Directions that depend on where a point landed are not covered. Chosen after all the points, they can waste a lot: slopes along a curve through all the points. -/
theorem worth_any.{u} (hd : 0 < d) (p : ℕ) {δ : ℝ} (hδ : 0 < δ) :
    ∃ N₀ : ℕ, ∀ {H : Type u} [NormedAddCommGroup H] [InnerProductSpace ℝ H] {B : Matrix (Fin d) (Fin d) ℝ} {φ : (Fin d → ℝ) → H}, IsGaussian B φ → IsUnit B.det →
      ∀ (n : ℕ) (V : Fin n → Fin d → Fin d → ℝ) (A : Fin n → Finset (Fin d → ℕ)), (∀ j, LinearIndependent ℝ (V j)) → (∀ j, 0 ∈ A j) →
      (∀ j, ∀ α ∈ A j, ∑ i, α i ≤ p) → N₀ ≤ ∑ j, (A j).card → ∀ K : Set (Fin d → ℝ), IsCompact K → (interior K).Nonempty →
      ∀ᵐ x : Fin n → Fin d → ℝ, ∃ ℓ₀ : ℝ, 0 < ℓ₀ ∧ ∀ ℓ > ℓ₀, ∀ (k : ℕ) (v : Fin k → H), (k : ℝ) ≤ (1 - δ) * ∑ j, (A j).card →
        Beats (stretch ℓ φ) K (derivsAt V A (stretch ℓ φ) x) (range v) := by
  sorry

/-! #### Choices made one after another, for any reason, by a loop that skips what it already knows -/

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] {B : Matrix (Fin d) (Fin d) ℝ} {φ : (Fin d → ℝ) → H}

/-- A finite grid with more than `m` places per input, `G i` for input `i`, pins down the polynomials of degree at most `m`. -/
theorem pinsDown_grid (m : ℕ) (G : Fin d → Finset ℝ) (hG : ∀ i, m < (G i).card) : PinsDown m ((Fintype.piFinset G : Finset (Fin d → ℝ)) : Set (Fin d → ℝ)) := by
  sorry

/-- So does every set with an interior, for instance the whole region. -/
theorem pinsDown_of_interior (m : ℕ) {K : Set (Fin d → ℝ)} (hK : (interior K).Nonempty) : PinsDown m K := by
  sorry

/-- **A loop that buys what it is uncertain about, in the limit.** Fix a compact region `K`, a degree `m`, a highest order `p`, a fraction `γ > 0` (useful for `γ ≤ 1`) and
check points `G` in `K` that pin down the polynomials of degree at most `m`, for instance a finite grid. Multiply all length scales by one factor. For every large enough factor,
EVERY sequence of at least `C(m + d, d)` numbers (values and derivatives of order at most `p`, at any places in `K`, new or old, along any unit directions, chosen for any reason) that
follows the rule `BuysUncertain γ`, checked at `G`, beats ANY fewer than `C(m + d, d)` numbers of any kind, over all of `K`. How large the factor must be depends on the kernel,
`K`, `G`, `m`, `p` and `γ`, but not on the sequence, which may itself depend on the factor. Between two counts `C(m + d, d)` only the lower one is promised. -/
theorem worth_uncertain (hφ : IsGaussian B φ) (hB : IsUnit B.det) {K G : Set (Fin d → ℝ)} (hK : IsCompact K) (hG : IsCompact G) (hGK : G ⊆ K) (m p : ℕ)
    (hpin : PinsDown m G) {γ : ℝ} (hγ : 0 < γ) :
    ∃ ℓ₀ : ℝ, 0 < ℓ₀ ∧ ∀ ℓ > ℓ₀, ∀ (n : ℕ) (v : Fin n → H), (m + d).choose d ≤ n → (∀ j, v j ∈ Offer (stretch ℓ φ) K p) → BuysUncertain γ (stretch ℓ φ) G v →
      ∀ (k : ℕ) (u : Fin k → H), k < (m + d).choose d → Beats (stretch ℓ φ) K (range v) (range u) := by
  sorry

/-- **The rule can always be followed.** Whatever was bought so far, the value at the most uncertain check point may come next (`γ ≤ 1`). -/
theorem rule_continues {ψ : (Fin d → ℝ) → H} (hψ : Continuous ψ) {G : Set (Fin d → ℝ)} (hG : IsCompact G) (hGn : G.Nonempty) {γ : ℝ} (hγ : γ ≤ 1) {n : ℕ} {v : Fin n → H}
    (hv : BuysUncertain γ ψ G v) : ∃ z ∈ G, BuysUncertain γ ψ G (Fin.snoc v (ψ z) : Fin (n + 1) → H) := by
  sorry

/-- **The theorem is not empty:** loops of every length that follow the rule exist, for instance with values only. -/
theorem exists_loop {ψ : (Fin d → ℝ) → H} (hψ : Continuous ψ) {K G : Set (Fin d → ℝ)} (hG : IsCompact G) (hGn : G.Nonempty) (hGK : G ⊆ K) {γ : ℝ} (hγ : γ ≤ 1)
    (p n : ℕ) : ∃ v : Fin n → H, (∀ j, v j ∈ Offer ψ K p) ∧ BuysUncertain γ ψ G v := by
  sorry

/-- **Loops with slopes follow the rule too.** The value at `x₀`, then the slope at `x₀` along `e`, then on to any length: at every length scale, as long as
`γ |B (y - x₀)| ≤ |B e|` for the check points `y`. (With one common length scale: no check point is farther from `x₀` than `|e| / γ`.) -/
theorem loop_with_slope (hφ : IsGaussian B φ) {K G : Set (Fin d → ℝ)} (hG : IsCompact G) (hGn : G.Nonempty) (hGK : G ⊆ K) {x₀ e : Fin d → ℝ} (hx₀ : x₀ ∈ K) (he : ‖e‖ ≤ 1) {p : ℕ} (hp : 1 ≤ p)
    {γ : ℝ} (hγ : γ ≤ 1) (hGe : ∀ y ∈ G, γ ^ 2 * ((B *ᵥ (y - x₀)) ⬝ᵥ (B *ᵥ (y - x₀))) ≤ (B *ᵥ e) ⬝ᵥ (B *ᵥ e)) {ℓ : ℝ} (hℓ : 0 < ℓ) (n : ℕ) :
    ∃ v : Fin (n + 2) → H, (∀ j, v j ∈ Offer (stretch ℓ φ) K p) ∧ BuysUncertain γ (stretch ℓ φ) G v ∧ v 0 = stretch ℓ φ x₀ ∧ v 1 = listDeriv [e] (stretch ℓ φ) x₀ := by
  sorry

end Limit

end DerivativeWorth
