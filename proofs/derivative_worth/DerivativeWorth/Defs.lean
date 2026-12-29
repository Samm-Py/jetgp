import Mathlib.Analysis.Calculus.ContDiff.Defs
import Mathlib.Analysis.Calculus.LineDeriv.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Topology.MetricSpace.HausdorffDistance

/-!
# What is a derivative worth to a Gaussian process? Definitions

**Trusted file: read this one and `Challenge.lean`.** Everything else is proof, which Lean checks.

A noise-free Gaussian process with kernel `k` is described by a feature map `ψ` into a real inner product space, with
`k x y = ⟪ψ x, ψ y⟫`. Observing a value at `x` means knowing the direction `ψ x`; observing a derivative means knowing the
same derivative of `ψ` at `x`. The posterior variance at `y` is the squared distance from `ψ y` to the span of what was observed
(`sd_sq` in `Challenge.lean` states this as the usual formula with the covariance matrix).
-/

open Metric Set

namespace DerivativeWorth

section General
variable {E H : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup H] [NormedSpace ℝ H]

/-- The derivative of `f` along each direction in the list, the last one first. The empty list gives `f` itself. -/
noncomputable def listDeriv : List E → (E → H) → E → H
  | [], f => f
  | v :: l, f => fun x => lineDeriv ℝ (listDeriv l f) x v

/-- The posterior standard deviation at `y` of a noise-free Gaussian process with feature map `ψ`, after observing `S`. -/
noncomputable def sd (ψ : E → H) (S : Set H) (y : E) : ℝ := infDist (ψ y) (Submodule.span ℝ S)

/-- Plain runs: the function values at the points `P`. -/
def values (ψ : E → H) (P : Finset E) : Set H := ψ '' P

/-- Points with derivatives: at every point `x j`, the derivative along the directions `V i`, `i ∈ L a`, for every `a`. Each `a` is one
number per point; an empty list `L a` is the value. -/
def derivs {κ : Type*} {m n : ℕ} (V : Fin m → E) (L : κ → List (Fin m)) (ψ : E → H) (x : Fin n → E) : Set H :=
  {w | ∃ j a, w = listDeriv ((L a).map V) ψ (x j)}

/-- The list in which direction `i` occurs `α i` times. -/
def times {m : ℕ} (α : Fin m → ℕ) : List (Fin m) := (List.finRange m).flatMap fun i => List.replicate (α i) i

/-- Points that differ in what they observe: at `x j`, the derivatives `α ∈ A j` along its own directions `V j` (order `α i` along `V j i`). -/
def derivsAt {m n : ℕ} (V : Fin n → Fin m → E) (A : Fin n → Finset (Fin m → ℕ)) (ψ : E → H) (x : Fin n → E) : Set H :=
  {w | ∃ j, ∃ α ∈ A j, w = listDeriv ((times α).map (V j)) ψ (x j)}

/-- The same process with every length scale multiplied by `ℓ`. -/
noncomputable def stretch (ℓ : ℝ) (φ : E → H) : E → H := fun y => φ (ℓ⁻¹ • y)

/-- Over the region `K`, the largest posterior standard deviation after observing `S` is below the largest one after observing `T`. -/
def Beats (ψ : E → H) (K : Set E) (S T : Set H) : Prop := ∃ y ∈ K, ∀ z ∈ K, sd ψ S z < sd ψ T y

end General

variable {d : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

open Matrix in
/-- `φ` is a smooth feature map of the squared-exponential kernel `exp (-|B (x - y)|² / 2)`. One length scale per input is the diagonal
matrix `B` with entries `1 / ℓᵢ`. (`exists_isGaussian` in `Challenge.lean`: such a `φ` exists.) -/
structure IsGaussian (B : Matrix (Fin d) (Fin d) ℝ) (φ : (Fin d → ℝ) → H) : Prop where
  smooth : ∀ k : ℕ, ContDiff ℝ k φ
  kernel : ∀ x y, inner ℝ (φ x) (φ y) = Real.exp (-((B *ᵥ (x - y)) ⬝ᵥ (B *ᵥ (x - y))) / 2)

/-- **A point is worth at least `r` plain runs, in the limit.** Each point observes the derivatives `L` along `V`. For every compact region `K` with an
interior and every `δ > 0`: if `n` is large enough, some `n` points inside `K` beat EVERY design of at most `(1 - δ) n r` plain runs, once the length scales
are long enough. (How large `n` must be depends on `K` and `δ`, and how long the length scales must be depends on the points.) -/
def WorthAtLeast {κ : Type*} (V : Fin d → Fin d → ℝ) (L : κ → List (Fin d)) (r : ℕ) (φ : (Fin d → ℝ) → H) : Prop :=
  ∀ K : Set (Fin d → ℝ), IsCompact K → (interior K).Nonempty → ∀ δ : ℝ, 0 < δ →
    ∃ N : ℕ, ∀ n ≥ N, ∃ x : Fin n → Fin d → ℝ, (∀ j, x j ∈ interior K) ∧ ∃ ℓ₀ : ℝ, 0 < ℓ₀ ∧ ∀ ℓ > ℓ₀, ∀ P : Finset (Fin d → ℝ),
      (P.card : ℝ) ≤ (1 - δ) * (n * r) →
      Beats (stretch ℓ φ) K (derivs V L (stretch ℓ φ) x) (values (stretch ℓ φ) P)

/-- The value, and the slope along each direction in `J`. -/
def slopes (J : Finset (Fin d)) : Option J → List (Fin d)
  | none => []
  | some i => [i.1]

/-- All derivatives of order `0, ..., p` along direction `i`. -/
def alongOne (p : ℕ) (i : Fin d) : Fin (p + 1) → List (Fin d) := fun a => List.replicate a.1 i

/-- The pairs `(a, b)` with `a + b ≤ p`. -/
abbrev Pairs (p : ℕ) := {a : ℕ × ℕ // a ∈ (Finset.range (p + 1) ×ˢ Finset.range (p + 1)).filter fun a => a.1 + a.2 ≤ p}

/-- All derivatives of total order at most `p` along directions `i₀` and `i₁`. -/
def alongTwo (p : ℕ) (i₀ i₁ : Fin d) : Pairs p → List (Fin d) := fun a => List.replicate a.1.1 i₀ ++ List.replicate a.1.2 i₁

/-- Points with their value and ONE slope, each along its own direction `v j`. -/
def ownSlopes {n : ℕ} (ψ : (Fin d → ℝ) → H) (x v : Fin n → Fin d → ℝ) : Set H :=
  {w | ∃ j, w = ψ (x j)} ∪ {w | ∃ j, w = lineDeriv ℝ ψ (x j) (v j)}

end DerivativeWorth
