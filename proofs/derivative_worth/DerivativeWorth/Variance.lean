import DerivativeWorth.Defs
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Tactic

/-! The distance to the span of the observations is the posterior standard deviation. -/

open Metric Matrix

namespace DerivativeWorth

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

local notation "⟪" x ", " y "⟫" => inner ℝ x y

/-- **The squared distance is the GP's posterior variance.** With observations `v i`, covariance matrix `G i j = ⟪v i, v j⟫`
and covariances `b i = ⟪v i, u⟫` with the target: `dist² = k(u,u) - bᵀ G⁻¹ b`. -/
theorem infDist_sq_eq {ι : Type*} [Fintype ι] [DecidableEq ι] (v : ι → H) (u : H)
    (hG : IsUnit (Matrix.of fun i j => ⟪v i, v j⟫).det) :
    infDist u (Submodule.span ℝ (Set.range v) : Set H) ^ 2 =
      ⟪u, u⟫ - (fun i => ⟪v i, u⟫) ⬝ᵥ ((Matrix.of fun i j => ⟪v i, v j⟫)⁻¹ *ᵥ fun i => ⟪v i, u⟫) := by
  set G : Matrix ι ι ℝ := Matrix.of fun i j => ⟪v i, v j⟫ with hGdef
  set b : ι → ℝ := fun i => ⟪v i, u⟫ with hb
  set c : ι → ℝ := G⁻¹ *ᵥ b with hc
  have hGc : G *ᵥ c = b := by rw [hc, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hG, Matrix.one_mulVec]
  set w : H := ∑ i, c i • v i with hw
  have hwmem : w ∈ Submodule.span ℝ (Set.range v) :=
    Submodule.sum_mem _ fun i _ => Submodule.smul_mem _ _ (Submodule.subset_span ⟨i, rfl⟩)
  have horth : ∀ y ∈ Submodule.span ℝ (Set.range v), ⟪y, u - w⟫ = 0 := by
    intro y hy
    induction hy using Submodule.span_induction with
    | mem y hy =>
      obtain ⟨i, rfl⟩ := hy
      have := congrFun hGc i
      simp only [Matrix.mulVec, dotProduct, hGdef, Matrix.of_apply, hb] at this
      rw [inner_sub_right, hw, inner_sum, ← this, sub_eq_zero]
      exact Finset.sum_congr rfl fun j _ => by rw [real_inner_smul_right, mul_comm]
    | zero => simp
    | add a b _ _ ha hb => rw [inner_add_left, ha, hb, add_zero]
    | smul r a _ ha => rw [real_inner_smul_left, ha, mul_zero]
  have hdist : infDist u (Submodule.span ℝ (Set.range v) : Set H) = ‖u - w‖ := by
    refine le_antisymm (by simpa [dist_eq_norm] using infDist_le_dist_of_mem (x := u) hwmem) ?_
    refine (le_infDist (Submodule.nonempty _)).2 fun y hy => ?_
    rw [dist_eq_norm]
    have h0 : ⟪u - w, w - y⟫ = 0 := by
      rw [real_inner_comm]; exact horth _ (Submodule.sub_mem _ hwmem hy)
    have h1 : ‖u - y‖ ^ 2 = ‖u - w‖ ^ 2 + ‖w - y‖ ^ 2 := by
      rw [show u - y = (u - w) + (w - y) by abel, norm_add_sq_real, h0]; ring
    by_contra hlt
    push Not at hlt
    nlinarith [sq_nonneg ‖w - y‖, norm_nonneg (u - y)]
  rw [hdist, ← real_inner_self_eq_norm_sq, inner_sub_left, horth w hwmem, sub_zero, inner_sub_right]
  congr 1
  rw [hw, inner_sum, dotProduct]
  exact Finset.sum_congr rfl fun i _ => by rw [real_inner_smul_right, mul_comm, real_inner_comm]

end DerivativeWorth
