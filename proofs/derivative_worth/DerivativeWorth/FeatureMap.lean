import DerivativeWorth.Defs
import Mathlib.Analysis.Analytic.Constructions
import Mathlib.Analysis.InnerProductSpace.l2Space
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Normed.Module.Multilinear.Basic
import Mathlib.Tactic

/-!
# The hypotheses can be met

`exists_isGaussian_aux`: for every matrix `B` there is a smooth feature map of the kernel `exp (-|B (x - y)|² / 2)`, so the theorems about `IsGaussian`
are not empty. The feature map is the exponential of the Fock space: `x ↦ exp (-|x|² / 2) ∑ₙ x^{⊗n} / √n!`.
-/

open Matrix Finset
open scoped ENNReal NNReal

namespace DerivativeWorth

variable {d : ℕ}

/-- The space of all tensors: level `n` has one coordinate for each word of length `n` in the inputs. -/
noncomputable abbrev Fock (d : ℕ) := lp (fun n : ℕ => EuclideanSpace ℝ (Fin n → Fin d)) 2

/-- `v₁ ⊗ ... ⊗ vₙ`, in coordinates. -/
noncomputable def word (n : ℕ) (v : Fin n → Fin d → ℝ) : EuclideanSpace ℝ (Fin n → Fin d) := WithLp.toLp 2 fun s => ∏ k, v k (s k)

lemma inner_word (n : ℕ) (x y : Fin d → ℝ) : (inner ℝ (word n fun _ => x) (word n fun _ => y) : ℝ) = (x ⬝ᵥ y) ^ n := by
  simp only [word, PiLp.inner_apply, dotProduct]
  rw [Fintype.sum_pow]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [prod_mul_distrib]; simp [mul_comm]

lemma norm_word_le (n : ℕ) (v : Fin n → Fin d → ℝ) : ‖word n v‖ ≤ (Real.sqrt d) ^ n * ∏ k, ‖v k‖ := by
  refine le_of_sq_le_sq ?_ (by positivity)
  rw [EuclideanSpace.norm_sq_eq]
  calc ∑ s : Fin n → Fin d, ‖∏ k, v k (s k)‖ ^ 2 ≤ ∑ _s : Fin n → Fin d, (∏ k, ‖v k‖) ^ 2 := by
        refine sum_le_sum fun s _ => pow_le_pow_left₀ (norm_nonneg _) ?_ 2
        rw [norm_prod]
        gcongr with k
        exact norm_le_pi_norm (v k) (s k)
    _ = ((Real.sqrt d) ^ n * ∏ k, ‖v k‖) ^ 2 := by
        rw [sum_const, card_univ, Fintype.card_fun, Fintype.card_fin, Fintype.card_fin, nsmul_eq_mul, mul_pow, ← pow_mul, mul_comm n 2, pow_mul,
          Real.sq_sqrt (Nat.cast_nonneg d)]
        push_cast; ring

/-- `(v₁, ..., vₙ) ↦ v₁ ⊗ ... ⊗ vₙ / √n!`, placed at level `n`. -/
noncomputable def tens (n : ℕ) : MultilinearMap ℝ (fun _ : Fin n => Fin d → ℝ) (Fock d) :=
  ((Real.sqrt n.factorial)⁻¹ • ((lp.lsingle (𝕜 := ℝ) (E := fun n : ℕ => EuclideanSpace ℝ (Fin n → Fin d)) 2 n) ∘ₗ
    (WithLp.linearEquiv 2 ℝ ((Fin n → Fin d) → ℝ)).symm.toLinearMap)).compMultilinearMap
      (MultilinearMap.pi fun s => (MultilinearMap.mkPiAlgebra ℝ (Fin n) ℝ).compLinearMap fun k => LinearMap.proj (s k))

lemma tens_apply (n : ℕ) (v : Fin n → Fin d → ℝ) : tens n v = (Real.sqrt n.factorial)⁻¹ • lp.single 2 n (word n v) := rfl

lemma norm_tens_le (n : ℕ) (v : Fin n → Fin d → ℝ) : ‖tens n v‖ ≤ (Real.sqrt d) ^ n / Real.sqrt n.factorial * ∏ k, ‖v k‖ := by
  rw [tens_apply, norm_smul, lp.norm_single (by norm_num), norm_inv, Real.norm_of_nonneg (Real.sqrt_nonneg _), div_mul_eq_mul_div, inv_mul_eq_div]
  exact div_le_div_of_nonneg_right (norm_word_le n v) (Real.sqrt_nonneg _)

/-- The exponential series of the Fock space. -/
noncomputable def fockSeries (d : ℕ) : FormalMultilinearSeries ℝ (Fin d → ℝ) (Fock d) := fun n => (tens n).mkContinuous _ (norm_tens_le n)

lemma summable_pow_div_sqrt (a : ℝ) (ha : 0 ≤ a) : Summable fun n : ℕ => a ^ n / Real.sqrt n.factorial := by
  rcases ha.eq_or_lt with rfl | hpos
  · exact summable_of_ne_finset_zero (s := {0}) fun n hn => by rw [zero_pow (by simpa using hn), zero_div]
  refine summable_of_ratio_test_tendsto_lt_one (l := 0) one_pos (Filter.Eventually.of_forall fun n => by positivity) ?_
  have h : ∀ n : ℕ, ‖a ^ (n + 1) / Real.sqrt (n + 1).factorial‖ / ‖a ^ n / Real.sqrt n.factorial‖ = a / Real.sqrt ((n : ℝ) + 1) := fun n => by
    rw [Real.norm_of_nonneg (by positivity), Real.norm_of_nonneg (by positivity), Nat.factorial_succ]
    push_cast
    rw [Real.sqrt_mul (by positivity)]
    have h1 : Real.sqrt (n.factorial : ℝ) ≠ 0 := by positivity
    have h2 : Real.sqrt ((n : ℝ) + 1) ≠ 0 := by positivity
    field_simp
    ring
  simp only [h]
  refine Filter.Tendsto.div_atTop tendsto_const_nhds ?_
  exact Real.tendsto_sqrt_atTop.comp (Filter.tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop)

lemma radius_fock : (fockSeries d).radius = ⊤ := by
  refine FormalMultilinearSeries.radius_eq_top_of_summable_norm _ fun r => ?_
  refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_) (summable_pow_div_sqrt (Real.sqrt d * r) (by positivity))
  calc ‖fockSeries d n‖ * (r : ℝ) ^ n ≤ (Real.sqrt d) ^ n / Real.sqrt n.factorial * (r : ℝ) ^ n :=
        mul_le_mul_of_nonneg_right (MultilinearMap.mkContinuous_norm_le _ (by positivity) _) (by positivity)
    _ = _ := by rw [mul_pow]; ring

lemma hasSeries : HasFPowerSeriesOnBall (fockSeries d).sum (fockSeries d) 0 ⊤ := by
  have h := (fockSeries d).hasFPowerSeriesOnBall (by rw [radius_fock]; exact ENNReal.zero_lt_top)
  rwa [radius_fock] at h

lemma contDiff_fock (k : ℕ) : ContDiff ℝ k (fockSeries d).sum := by
  have h : AnalyticOnNhd ℝ (fockSeries d).sum Set.univ := by
    have := (hasSeries (d := d)).analyticOnNhd
    rwa [Metric.eball_top] at this
  exact h.contDiff

lemma hasSum_fock (x : Fin d → ℝ) : HasSum (fun n => tens n fun _ => x) ((fockSeries d).sum x) := by
  have := (hasSeries (d := d)).hasSum (y := x) (by simp)
  rw [zero_add] at this
  exact this

lemma inner_tens (n m : ℕ) (x y : Fin d → ℝ) :
    (inner ℝ (tens n fun _ => x) (tens m fun _ => y) : ℝ) = if m = n then (x ⬝ᵥ y) ^ n / n.factorial else 0 := by
  rw [tens_apply, tens_apply, real_inner_smul_left, real_inner_smul_right, lp.inner_single_left]
  split_ifs with h
  · subst h
    rw [lp.single_apply_self, inner_word]
    have h1 : Real.sqrt (m.factorial : ℝ) * Real.sqrt (m.factorial : ℝ) = m.factorial := Real.mul_self_sqrt (Nat.cast_nonneg _)
    rw [← mul_assoc, ← mul_inv, h1, inv_mul_eq_div]
  · rw [lp.single_apply_ne _ _ _ (Ne.symm h), inner_zero_right, mul_zero, mul_zero]

/-- The inner products of the exponential series are exponentials of inner products. -/
lemma inner_fock (x y : Fin d → ℝ) : (inner ℝ ((fockSeries d).sum x) ((fockSeries d).sum y) : ℝ) = Real.exp (x ⬝ᵥ y) := by
  have h1 : ∀ n, (inner ℝ (tens n fun _ => x) ((fockSeries d).sum y) : ℝ) = (x ⬝ᵥ y) ^ n / n.factorial := fun n => by
    have h := (hasSum_fock y).mapL (innerSL ℝ (tens n fun _ => x))
    simp only [innerSL_apply_apply, inner_tens] at h
    exact h.unique (hasSum_ite_eq n _)
  have h2 := (hasSum_fock x).mapL (innerSL ℝ ((fockSeries d).sum y))
  simp only [innerSL_apply_apply] at h2
  have h3 : ∀ n, (inner ℝ ((fockSeries d).sum y) (tens n fun _ => x) : ℝ) = (x ⬝ᵥ y) ^ n / n.factorial := fun n => by rw [real_inner_comm]; exact h1 n
  simp only [h3] at h2
  rw [real_inner_comm]
  refine h2.unique ?_
  rw [Real.exp_eq_exp_ℝ]
  exact NormedSpace.expSeries_div_hasSum_exp (x ⬝ᵥ y)

/-- **The hypotheses can be met:** every squared-exponential kernel has a smooth feature map. -/
theorem exists_isGaussian_aux (B : Matrix (Fin d) (Fin d) ℝ) : ∃ φ : (Fin d → ℝ) → Fock d, IsGaussian B φ := by
  have hB : ∀ k : ℕ, ContDiff ℝ k fun x : Fin d → ℝ => B *ᵥ x := fun k => (LinearMap.toContinuousLinearMap (Matrix.mulVecLin B)).contDiff
  have hq : ∀ k : ℕ, ContDiff ℝ k fun x : Fin d → ℝ => (B *ᵥ x) ⬝ᵥ (B *ᵥ x) := fun k => by
    simp only [dotProduct]
    exact ContDiff.sum fun i _ => ((contDiff_pi.1 (hB k)) i).mul ((contDiff_pi.1 (hB k)) i)
  refine ⟨fun x => Real.exp (-((B *ᵥ x) ⬝ᵥ (B *ᵥ x)) / 2) • (fockSeries d).sum (B *ᵥ x), fun k => ?_, fun x y => ?_⟩
  · exact (Real.contDiff_exp.comp ((hq k).neg.div_const 2)).smul ((contDiff_fock k).comp (hB k))
  · rw [real_inner_smul_left, real_inner_smul_right, inner_fock, ← Real.exp_add, ← Real.exp_add]
    congr 1
    rw [Matrix.mulVec_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm (B *ᵥ y) (B *ᵥ x)]
    ring

end DerivativeWorth
