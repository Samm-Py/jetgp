import DerivativeWorth.Polynomials
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Topology.Algebra.Module.FiniteDimension

/-! A length scale for each input (or a full invertible matrix `B`), by a change of coordinates. -/

open Metric Filter Topology Set Module Matrix

namespace DerivativeWorth

variable {d : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- `exp (-ε² s(z) / 2 + z · y)`. -/
noncomputable def bumpS (s : (Fin d → ℝ) → ℝ) (y : Fin d → ℝ) (q : ℝ × (Fin d → ℝ)) : ℝ :=
  Real.exp (-(q.1 ^ 2 * s q.2) / 2 + ∑ i, q.2 i * y i)

lemma contDiff_bumpS {s : (Fin d → ℝ) → ℝ} (hs : ∀ k : ℕ, ContDiff ℝ k s) (y : Fin d → ℝ) (k : ℕ) : ContDiff ℝ k (bumpS s y) := by
  have hc : ∀ i : Fin d, ContDiff ℝ k fun q : ℝ × (Fin d → ℝ) => q.2 i := fun i =>
    (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin d => ℝ) i).contDiff.comp contDiff_snd
  unfold bumpS
  exact Real.contDiff_exp.comp ((((contDiff_fst.pow 2).mul ((hs k).comp contDiff_snd)).neg.div_const 2).add
    (ContDiff.sum fun i _ => (hc i).mul contDiff_const))

/-- Independence for every kernel that is, up to a factor in `y`, `exp (-s(x) / 2 + x · y)` with `s` quadratic. -/
theorem independent_of_quadratic {φ : (Fin d → ℝ) → H} (hφ : ∀ k : ℕ, ContDiff ℝ k φ) {s : (Fin d → ℝ) → ℝ} (hs : ∀ k : ℕ, ContDiff ℝ k s)
    (hhom : ∀ (c : ℝ) x, s (c • x) = c ^ 2 * s x) {σ : (Fin d → ℝ) → (Fin d → ℝ)} {e : (Fin d → ℝ) → ℝ} (he : ∀ y, e y ≠ 0)
    (hker : ∀ x y, inner ℝ (φ x) (φ (σ y)) = e y * Real.exp (-(s x) / 2 + ∑ i, x i * y i)) (m : ℕ) :
    LinearIndependent ℝ fun α : shapes d m => mixedDeriv ax (α.1 : Fin d → ℕ) φ 0 := by
  classical
  rw [Fintype.linearIndependent_iff]
  intro c hc
  -- strong downward induction on the degree
  suffices hdeg : ∀ j k, k + j = m + 1 → ∀ α : shapes d m, k ≤ ∑ i, α.1 i → c α = 0 from
    fun α => hdeg (m + 1) 0 (by omega) α (Nat.zero_le _)
  intro j
  induction j with
  | zero => intro k hk α hα; have := mem_shapes.1 α.2; omega
  | succ j ih =>
    intro k hk
    have hhigh := ih (k + 1) (by omega)
    -- the top-degree polynomial vanishes everywhere
    let lst : (Fin d →₀ ℕ) → List (Fin d) := fun α => (List.finRange d).flatMap fun i => List.replicate (α i) i
    have hlst : ∀ α : Fin d →₀ ℕ, dirs (ax (d := d)) (α : Fin d → ℕ) = (lst α).map ax := fun α => rfl
    have hlen : ∀ α : Fin d →₀ ℕ, (lst α).length = ∑ i, α i := fun α => by
      have := length_dirs (ax (d := d)) (α : Fin d → ℕ)
      rwa [hlst, List.length_map] at this
    have hprod : ∀ (α : Fin d →₀ ℕ) (y : Fin d → ℝ), ((lst α).map y).prod = ∏ i, y i ^ α i := fun α y => by
      rw [Finset.prod_list_map_count]
      rw [Finset.prod_subset (Finset.subset_univ _) (fun i _ hi => by rw [List.count_eq_zero.2 (by simpa using hi), pow_zero])]
      exact Finset.prod_congr rfl fun i _ => by rw [count_idx (fun i => α i) i]
    have hzero : ∀ y : Fin d → ℝ, ∑ α : shapes d m, (if ∑ i, α.1 i = k then c α else 0) * ∏ i, y i ^ α.1 i = 0 := by
      intro y
      set G : (Fin d →₀ ℕ) → ℝ → ℝ := fun α ε => listDeriv (((lst α).map ax).map fun v => ((0:ℝ), v)) (bumpS s y) (ε, 0) with hG
      have hGcont : ∀ α, Continuous (G α) := fun α =>
        (listDeriv_contDiff (n := 0) _ (contDiff_bumpS hs y _)).continuous.comp (continuous_id.prodMk continuous_const)
      have hG0 : ∀ α, G α 0 = ∏ i, y i ^ α i := fun α => by
        have h1 := congrFun (listDeriv_slice (F := bumpS s y) 0 ((lst α).map ax)) 0
        have h2 : (fun z : Fin d → ℝ => bumpS s y (0, z)) = fun x => Real.exp (∑ i, x i * y i) := by funext z; simp [bumpS]
        rw [h2, listDeriv_exp] at h1
        rw [hG]; simp only [← h1, hprod]; simp
      -- the relation at scale `ε`
      have hrel : ∀ ε : ℝ, 0 < ε → ∑ α : shapes d m, c α * ((ε⁻¹) ^ (∑ i, α.1 i) * G α.1 ε) = 0 := by
        intro ε hε
        have h0 : (inner ℝ (∑ α : shapes d m, c α • mixedDeriv ax (α.1 : Fin d → ℕ) φ 0) (φ (σ (ε⁻¹ • y))) : ℝ) = 0 := by rw [hc, inner_zero_left]
        rw [sum_inner] at h0
        set a : ℝ := e (ε⁻¹ • y) with ha
        have hterm : ∀ α : shapes d m, (inner ℝ (c α • mixedDeriv ax (α.1 : Fin d → ℕ) φ 0) (φ (σ (ε⁻¹ • y))) : ℝ) =
            a * (c α * ((ε⁻¹) ^ (∑ i, α.1 i) * G α.1 ε)) := by
          intro α
          have h1 := congrFun (listDeriv_inner (dirs ax (α.1 : Fin d → ℕ)) (hφ _) (φ (σ (ε⁻¹ • y)))) 0
          have h2 : (fun x => (inner ℝ (φ x) (φ (σ (ε⁻¹ • y))) : ℝ)) = fun x => a * bumpS s y (ε, ε⁻¹ • x) := by
            funext x
            rw [hker, ha, bumpS]
            congr 3
            · simp only [hhom]
              rw [← mul_assoc, ← mul_pow, mul_inv_cancel₀ hε.ne', one_pow, one_mul]
            · exact Finset.sum_congr rfl fun i _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring
          have hsm : ContDiff ℝ (dirs ax (α.1 : Fin d → ℕ)).length (fun z : Fin d → ℝ => bumpS s y (ε, z)) :=
            (contDiff_bumpS hs y _).comp (contDiff_const.prodMk contDiff_id)
          rw [h2, listDeriv_const_mul a _ (fun x => bumpS s y (ε, ε⁻¹ • x)) (hsm.comp (contDiff_id.const_smul ε⁻¹)),
            listDeriv_comp_smul ε⁻¹ _ (fun z => bumpS s y (ε, z)) hsm, listDeriv_slice] at h1
          rw [real_inner_smul_left]
          unfold mixedDeriv
          rw [← h1, length_dirs]
          simp only [hG, hlst, smul_zero]; ring
        simp only [hterm, ← Finset.mul_sum] at h0
        exact (mul_eq_zero.1 h0).resolve_left (he _)
      have hlim : Tendsto (fun ε : ℝ => ∑ α : shapes d m, c α * (ε ^ k * (ε⁻¹) ^ (∑ i, α.1 i) * G α.1 ε)) (𝓝[>] 0)
          (𝓝 (∑ α : shapes d m, (if ∑ i, α.1 i = k then c α else 0) * ∏ i, y i ^ α.1 i)) := by
        refine tendsto_finsetSum _ fun α _ => ?_
        have hGl : Tendsto (G α.1) (𝓝[>] 0) (𝓝 (∏ i, y i ^ α.1 i)) := by
          rw [← hG0]; exact ((hGcont α.1).tendsto 0).mono_left nhdsWithin_le_nhds
        rcases lt_trichotomy (∑ i, α.1 i) k with hlt | heq | hgt
        · rw [if_neg hlt.ne, zero_mul]
          have hp : Tendsto (fun ε : ℝ => ε ^ (k - ∑ i, α.1 i)) (𝓝[>] 0) (𝓝 0) := by
            have := (continuous_pow (M := ℝ) (k - ∑ i, α.1 i)).tendsto 0
            rw [zero_pow (by omega)] at this
            exact this.mono_left nhdsWithin_le_nhds
          have := (hp.mul hGl).const_mul (c α)
          simp only [zero_mul, mul_zero] at this
          refine this.congr' ?_
          filter_upwards [self_mem_nhdsWithin] with ε hε
          have hε' : ε ≠ 0 := ne_of_gt hε
          congr 2
          rw [inv_pow, ← div_eq_mul_inv, eq_div_iff (pow_ne_zero _ hε'), ← pow_add]; congr 1; omega
        · rw [if_pos heq]
          refine (hGl.const_mul (c α)).congr' ?_
          filter_upwards [self_mem_nhdsWithin] with ε hε
          have hε' : ε ≠ 0 := ne_of_gt hε
          rw [heq, ← mul_pow, mul_inv_cancel₀ hε', one_pow, one_mul]
        · rw [hhigh α hgt, if_neg hgt.ne']; simp
      refine tendsto_nhds_unique hlim (tendsto_const_nhds.congr' ?_)
      filter_upwards [self_mem_nhdsWithin] with ε hε
      have := congrArg (fun r => ε ^ k * r) (hrel ε hε)
      simp only [mul_zero, Finset.mul_sum] at this
      rw [← this]
      exact Finset.sum_congr rfl fun α _ => by ring
    -- so its coefficients vanish
    set P : MvPolynomial (Fin d) ℝ := ∑ α : shapes d m, MvPolynomial.monomial α.1 (if ∑ i, α.1 i = k then c α else 0) with hP
    have hP0 : P = 0 := MvPolynomial.funext fun y => by
      rw [hP, map_sum, map_zero]
      refine (Finset.sum_congr rfl fun α _ => ?_).trans (hzero y)
      rw [MvPolynomial.eval_monomial, Finsupp.prod_fintype _ _ (by simp)]
    intro α hα
    rcases Nat.eq_or_lt_of_le hα with heq | hlt
    · have h1 := congrArg (MvPolynomial.lcoeff (R := ℝ) α.1) hP0
      simp only [hP, map_sum, map_zero, MvPolynomial.lcoeff_apply, MvPolynomial.coeff_monomial] at h1
      rw [Finset.sum_eq_single α (fun β _ hβ => if_neg fun h => hβ (Subtype.ext h)) (by simp)] at h1
      simpa [heq.symm] using h1
    · exact hhigh α hlt


lemma dot_mulVec_self (B : Matrix (Fin d) (Fin d) ℝ) (x y : Fin d → ℝ) : (B *ᵥ x) ⬝ᵥ (B *ᵥ y) = x ⬝ᵥ ((Bᵀ * B) *ᵥ y) := by
  rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec x, Matrix.vecMul_transpose]

/-- Kernels `exp (-|B (x - y)|² / 2)` with `B` invertible: one length scale per input is `B` diagonal. -/
theorem independent_of_matrix {φ : (Fin d → ℝ) → H} (hφ : ∀ k : ℕ, ContDiff ℝ k φ) {B : Matrix (Fin d) (Fin d) ℝ} (hB : IsUnit B.det)
    (hker : ∀ x y, inner ℝ (φ x) (φ y) = Real.exp (-((B *ᵥ (x - y)) ⬝ᵥ (B *ᵥ (x - y))) / 2)) (m : ℕ) :
    LinearIndependent ℝ fun α : shapes d m => mixedDeriv ax (α.1 : Fin d → ℕ) φ 0 := by
  have hdet : IsUnit (Bᵀ * B).det := by rw [Matrix.det_mul, Matrix.det_transpose]; exact hB.mul hB
  have hlin : ∀ k : ℕ, ContDiff ℝ k fun x : Fin d → ℝ => (B *ᵥ x) ⬝ᵥ (B *ᵥ x) := fun k => by
    have h : ∀ i, ContDiff ℝ k fun x : Fin d → ℝ => (B *ᵥ x) i := fun i => by
      simp only [Matrix.mulVec, dotProduct]
      exact ContDiff.sum fun j _ => contDiff_const.mul (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin d => ℝ) j).contDiff
    simp only [dotProduct]
    exact ContDiff.sum fun i _ => (h i).mul (h i)
  refine independent_of_quadratic hφ (s := fun x => (B *ᵥ x) ⬝ᵥ (B *ᵥ x)) hlin (fun c x => ?_) (σ := fun y => (Bᵀ * B)⁻¹ *ᵥ y)
    (e := fun y => Real.exp (-((B *ᵥ ((Bᵀ * B)⁻¹ *ᵥ y)) ⬝ᵥ (B *ᵥ ((Bᵀ * B)⁻¹ *ᵥ y))) / 2)) (fun y => (Real.exp_pos _).ne') (fun x y => ?_) m
  · simp only [Matrix.mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]; ring
  · rw [hker, ← Real.exp_add]
    congr 1
    set z := (Bᵀ * B)⁻¹ *ᵥ y with hz
    have hxz : (B *ᵥ x) ⬝ᵥ (B *ᵥ z) = ∑ i, x i * y i := by
      rw [dot_mulVec_self, hz, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hdet, Matrix.one_mulVec]; rfl
    have hzx : (B *ᵥ z) ⬝ᵥ (B *ᵥ x) = ∑ i, x i * y i := by rw [dotProduct_comm]; exact hxz
    rw [Matrix.mulVec_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub, hxz, hzx]; ring

lemma listDeriv_comp_linear (A : (Fin d → ℝ) →ₗ[ℝ] (Fin d → ℝ)) (φ : (Fin d → ℝ) → H) (l : List (Fin d → ℝ)) :
    listDeriv l (fun x => φ (A x)) = fun x => listDeriv (l.map A) φ (A x) := by
  induction l with
  | nil => rfl
  | cons v l ih => funext x; simp only [listDeriv, List.map_cons, ih, lineDeriv, map_add, map_smul]

end DerivativeWorth
