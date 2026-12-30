import Mathlib.Algebra.MvPolynomial.Degrees
import Mathlib.Algebra.MvPolynomial.Eval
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

/-! ### A loop: one number after another -/

/-- What was observed before step `j`. -/
def earlier {H : Type*} {n : ℕ} (v : Fin n → H) (j : Fin n) : Set H := v '' {i | i < j}

/-- The numbers on offer: at any place in `K`, any derivative of order at most `p` along directions whose entries are at most one in size (so all unit vectors).
The empty list is the value. -/
def Offer (ψ : (Fin d → ℝ) → H) (K : Set (Fin d → ℝ)) (p : ℕ) : Set H :=
  {w | ∃ x ∈ K, ∃ l : List (Fin d → ℝ), l.length ≤ p ∧ (∀ v ∈ l, ‖v‖ ≤ 1) ∧ w = listDeriv l ψ x}

/-- The places `G` pin down the polynomials of degree at most `m`: only the zero polynomial vanishes on all of `G`. A finite grid with more than `m` places per input
does, and so does every set with an interior (`pinsDown_grid` and `pinsDown_of_interior` in `Challenge.lean`). -/
def PinsDown (m : ℕ) (G : Set (Fin d → ℝ)) : Prop := ∀ P : MvPolynomial (Fin d) ℝ, P.totalDegree ≤ m → (∀ y ∈ G, MvPolynomial.eval y P = 0) → P = 0

/-- The rule, checked at the places `G`: at every step, the number bought has a posterior standard deviation of at least `γ` times that of the value at any place in `G`. (The
distance from a number to the span of what is known is its posterior standard deviation, exactly as in `sd`.) Slopes and values are compared in the units of the inputs. -/
def BuysUncertain (γ : ℝ) (ψ : (Fin d → ℝ) → H) (G : Set (Fin d → ℝ)) {n : ℕ} (v : Fin n → H) : Prop :=
  ∀ j, ∀ y ∈ G, γ * sd ψ (earlier v j) y ≤ infDist (v j) (Submodule.span ℝ (earlier v j))

end DerivativeWorth
