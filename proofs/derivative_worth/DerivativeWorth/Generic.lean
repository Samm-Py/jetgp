import DerivativeWorth.Design
import DerivativeWorth.AlmostAll

/-! If one placement decides every polynomial of degree at most `m`, almost every placement does. -/

open Set Module MeasureTheory

namespace DerivativeWorth

variable {d n : ℕ}

/-- What the numbers `l q`, at the points `k q`, say about the monomials of degree at most `m`. -/
noncomputable def table {ι : Type*} (l : ι → List (Fin d → ℝ)) (k : ι → Fin n) (m : ℕ) (x : Fin n → Fin d → ℝ) : Matrix ι (shapes d m) ℝ :=
  Matrix.of fun q γ => MvPolynomial.eval (x (k q)) (listP (l q) (MvPolynomial.monomial γ.1 1))

lemma sum_monomials {m : ℕ} {P : MvPolynomial (Fin d) ℝ} (hP : P.totalDegree ≤ m) : P = ∑ γ : shapes d m, P.coeff γ.1 • MvPolynomial.monomial γ.1 (1:ℝ) := by
  classical
  have hsupp : ∀ α, α ∉ shapes d m → P.coeff α = 0 := fun α hα => by
    by_contra hne
    refine hα (mem_shapes.2 (le_trans ?_ hP))
    have := MvPolynomial.le_totalDegree (MvPolynomial.mem_support_iff.2 hne)
    rwa [Finsupp.sum_fintype _ _ (by simp)] at this
  rw [Finset.sum_coe_sort (shapes d m) fun γ => P.coeff γ • MvPolynomial.monomial γ (1:ℝ)]
  conv_lhs => rw [MvPolynomial.as_sum P]
  refine (Finset.sum_subset (fun α hα => by
    by_contra hne; exact MvPolynomial.mem_support_iff.1 hα (hsupp α hne)) fun α _ hα => ?_).trans (Finset.sum_congr rfl fun α _ => ?_)
  · rw [MvPolynomial.notMem_support_iff.1 hα, map_zero]
  · rw [MvPolynomial.smul_monomial, smul_eq_mul, mul_one]

lemma table_mulVec {ι : Type*} (l : ι → List (Fin d → ℝ)) (k : ι → Fin n) (m : ℕ) (x : Fin n → Fin d → ℝ) (v : shapes d m → ℝ) (q : ι) :
    ((table l k m x).mulVec v) q = MvPolynomial.eval (x (k q)) (listP (l q) (∑ γ : shapes d m, v γ • MvPolynomial.monomial γ.1 (1:ℝ))) := by
  have h : listP (l q) (∑ γ : shapes d m, v γ • MvPolynomial.monomial γ.1 (1:ℝ)) = ∑ γ : shapes d m, v γ • listP (l q) (MvPolynomial.monomial γ.1 (1:ℝ)) := by
    have := map_sum (listPL (l q)) (fun γ : shapes d m => v γ • MvPolynomial.monomial γ.1 (1:ℝ)) Finset.univ
    simp only [map_smul] at this; exact this
  rw [h, map_sum]
  simp only [Matrix.mulVec, dotProduct, table, Matrix.of_apply, MvPolynomial.smul_eval]
  exact Finset.sum_congr rfl fun γ _ => mul_comm _ _

/-- The numbers decide every polynomial of degree at most `m` exactly when this determinant is not zero. -/
lemma decides_iff {ι : Type*} [Fintype ι] (l : ι → List (Fin d → ℝ)) (k : ι → Fin n) (m : ℕ) (x : Fin n → Fin d → ℝ) :
    Decides l m (fun q => x (k q)) ↔ ((table l k m x).transpose * table l k m x).det ≠ 0 := by
  classical
  have hind : ∀ v : shapes d m → ℝ, ∑ γ : shapes d m, v γ • MvPolynomial.monomial γ.1 (1:ℝ) = 0 → v = 0 := fun v hv => by
    funext γ
    have := congrArg (MvPolynomial.lcoeff ℝ γ.1) hv
    simp only [map_sum, map_smul, MvPolynomial.lcoeff_apply, MvPolynomial.coeff_monomial, smul_eq_mul, mul_ite, mul_one, mul_zero, map_zero] at this
    rw [Finset.sum_eq_single γ (fun b _ hb => by rw [if_neg]; exact fun h => hb (Subtype.ext h)) (by simp), if_pos rfl] at this
    exact this
  constructor
  · intro h hdet
    obtain ⟨v, hv, h0⟩ := Matrix.exists_mulVec_eq_zero_iff.2 hdet
    have h1 : (table l k m x).mulVec v = 0 := by
      have : v ∈ LinearMap.ker ((table l k m x).transpose * table l k m x).mulVecLin := by rw [LinearMap.mem_ker]; exact h0
      rw [Matrix.ker_mulVecLin_transpose_mul_self, LinearMap.mem_ker] at this; exact this
    refine hv (hind v (h _ ?_ fun q => ?_))
    · refine MvPolynomial.totalDegree_finsetSum_le fun γ _ => (MvPolynomial.totalDegree_smul_le _ _).trans ((MvPolynomial.totalDegree_monomial_le _ _).trans ?_)
      rw [Finsupp.sum_fintype _ _ (by simp)]; exact mem_shapes.1 γ.2
    · rw [← table_mulVec l k m x v q, h1]; rfl
  · intro hdet P hP h
    have h1 : (table l k m x).mulVec (fun γ => P.coeff γ.1) = 0 := by
      funext q; rw [table_mulVec, ← sum_monomials hP]; exact h q
    have h2 : (fun γ : shapes d m => P.coeff γ.1) = 0 := by
      by_contra hne
      refine hdet (Matrix.exists_mulVec_eq_zero_iff.1 ⟨_, hne, ?_⟩)
      rw [← Matrix.mulVec_mulVec, h1, Matrix.mulVec_zero]
    rw [sum_monomials hP]
    exact Finset.sum_eq_zero fun γ _ => by rw [show P.coeff γ.1 = 0 from congrFun h2 γ, zero_smul]

/-- **Almost every placement decides as much as the best one.** -/
theorem ae_decides {ι : Type*} [Fintype ι] {l : ι → List (Fin d → ℝ)} {k : ι → Fin n} {m : ℕ} (h : ∃ x : Fin n → Fin d → ℝ, Decides l m fun q => x (k q)) :
    ∀ᵐ x : Fin n → Fin d → ℝ, Decides l m fun q => x (k q) := by
  classical
  let T : Matrix ι (shapes d m) (MvPolynomial (Fin n × Fin d) ℝ) :=
    Matrix.of fun q γ => MvPolynomial.rename (fun i => (k q, i)) (listP (l q) (MvPolynomial.monomial γ.1 1))
  have hT : ∀ x : Fin n → Fin d → ℝ, MvPolynomial.eval (fun i => x i.1 i.2) (T.transpose * T).det = ((table l k m x).transpose * table l k m x).det := fun x => by
    rw [RingHom.map_det]
    congr 1
    ext γ γ'
    simp only [RingHom.mapMatrix_apply, Matrix.map_apply, Matrix.mul_apply, Matrix.transpose_apply, map_sum, map_mul, T, table, Matrix.of_apply, MvPolynomial.eval_rename]
    rfl
  obtain ⟨x₀, hx₀⟩ := h
  have hne : (T.transpose * T).det ≠ 0 := fun h0 => (decides_iff l k m x₀).1 hx₀ (by rw [← hT, h0, map_zero])
  filter_upwards [ae_ne_zero hne] with x hx
  exact (decides_iff l k m x).2 (by rwa [← hT])

end DerivativeWorth
