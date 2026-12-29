import DerivativeWorth.UpperBound

/-! Which polynomials the points can tell apart does not change when they are shifted and rescaled together, so they can be put inside the region. -/

open Metric Set Module

namespace DerivativeWorth

variable {d : ℕ} {κ : Type*} [Fintype κ]

/-- `P (b + c y)`, as a polynomial in `y`. -/
noncomputable def affP (b : Fin d → ℝ) (c : ℝ) (P : MvPolynomial (Fin d) ℝ) : MvPolynomial (Fin d) ℝ :=
  MvPolynomial.aeval (fun i => MvPolynomial.C (b i) + MvPolynomial.C c * MvPolynomial.X i) P

lemma eval_affP (b : Fin d → ℝ) (c : ℝ) (P : MvPolynomial (Fin d) ℝ) (y : Fin d → ℝ) :
    MvPolynomial.eval y (affP b c P) = MvPolynomial.eval (b + c • y) P := by
  unfold affP
  rw [MvPolynomial.aeval_def, MvPolynomial.eval_eval₂, ← MvPolynomial.eval₂_id]
  simp only [MvPolynomial.eval₂_eq', MvPolynomial.eval_add, MvPolynomial.eval_mul, MvPolynomial.eval_C, MvPolynomial.eval_X, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  refine Finset.sum_congr rfl fun α _ => ?_
  simp

lemma deg_affP (b : Fin d → ℝ) (c : ℝ) (P : MvPolynomial (Fin d) ℝ) : (affP b c P).totalDegree ≤ P.totalDegree := by
  unfold affP
  rw [MvPolynomial.aeval_def, MvPolynomial.eval₂_eq']
  refine MvPolynomial.totalDegree_finsetSum_le fun α hα => ?_
  refine (MvPolynomial.totalDegree_mul _ _).trans ?_
  have h1 : (algebraMap ℝ (MvPolynomial (Fin d) ℝ) (P.coeff α)).totalDegree = 0 := MvPolynomial.totalDegree_C _
  rw [h1, zero_add]
  refine (MvPolynomial.totalDegree_finsetProd _ _).trans ?_
  have h2 := MvPolynomial.le_totalDegree hα
  rw [Finsupp.sum_fintype _ _ (by simp)] at h2
  refine le_trans (Finset.sum_le_sum fun i _ => ?_) h2
  refine (MvPolynomial.totalDegree_pow _ _).trans ?_
  have : (MvPolynomial.C (b i) + MvPolynomial.C c * MvPolynomial.X i : MvPolynomial (Fin d) ℝ).totalDegree ≤ 1 := by
    refine (MvPolynomial.totalDegree_add _ _).trans (max_le (by simp) ((MvPolynomial.totalDegree_mul _ _).trans (by simp)))
  calc _ ≤ α i * 1 := Nat.mul_le_mul_left _ this
    _ = α i := mul_one _

lemma listDeriv_translate (b : Fin d → ℝ) (l : List (Fin d → ℝ)) (f : (Fin d → ℝ) → ℝ) :
    listDeriv l (fun x => f (b + x)) = fun x => listDeriv l f (b + x) := by
  induction l with
  | nil => rfl
  | cons v l ih => funext x; simp only [listDeriv, ih, lineDeriv, add_assoc]

/-- seeing polynomials does not depend on where the points are or how spread out they are -/
lemma sees_affine {L : κ → List (Fin d)} {m n : ℕ} {x : Fin n → Fin d → ℝ} (h : SeesL L m x) (b : Fin d → ℝ) {c : ℝ} (hc : c ≠ 0) :
    SeesL L m fun j => b + c • x j := by
  intro P hP h0
  have hQ := h (affP b c P) ((deg_affP b c P).trans hP) fun j a => by
    have e : (fun y : Fin d → ℝ => MvPolynomial.eval y (affP b c P)) = fun y => (fun z => (fun w => MvPolynomial.eval w P) (b + z)) (c • y) := by
      funext y; exact eval_affP b c P y
    have hs : ContDiff ℝ ((L a).map (ax (d := d))).length (fun z => (fun w => MvPolynomial.eval w P) (b + z)) :=
      ((contDiff_eval P).comp (contDiff_const.add contDiff_id)).of_le le_top
    rw [e, congrFun (listDeriv_comp_smul c _ _ hs) (x j)]
    have t1 := congrFun (listDeriv_translate b ((L a).map (ax (d := d))) (fun w => MvPolynomial.eval w P)) (c • x j)
    have t2 := h0 j a
    simp only at t1 t2 ⊢
    rw [t1, t2, mul_zero]
  refine MvPolynomial.funext fun y => ?_
  have := eval_affP b c P (c⁻¹ • (y - b))
  rw [hQ, smul_smul, mul_inv_cancel₀ hc, one_smul, add_sub_cancel] at this
  rw [← this]; simp

/-- so the points can be put inside the region -/
lemma sees_in {L : κ → List (Fin d)} {m n : ℕ} {x : Fin n → Fin d → ℝ} (h : SeesL L m x) {K : Set (Fin d → ℝ)} (hK : (interior K).Nonempty) :
    ∃ x' : Fin n → Fin d → ℝ, (∀ j, x' j ∈ interior K) ∧ SeesL L m x' := by
  obtain ⟨b, hb⟩ := hK
  obtain ⟨ρ, hρ, hball⟩ := Metric.isOpen_iff.1 isOpen_interior b hb
  set M : ℝ := ∑ j, ‖x j‖ with hM
  have hM0 : 0 ≤ M := Finset.sum_nonneg fun _ _ => norm_nonneg _
  refine ⟨fun j => b + (ρ / (M + 1)) • x j, fun j => hball ?_, sees_affine h b (by positivity)⟩
  have h1 : ‖x j‖ ≤ M := Finset.single_le_sum (f := fun j => ‖x j‖) (fun _ _ => norm_nonneg _) (Finset.mem_univ j)
  rw [mem_ball, dist_eq_norm, add_sub_cancel_left, norm_smul, Real.norm_of_nonneg (by positivity), div_mul_eq_mul_div, div_lt_iff₀ (by positivity)]
  nlinarith

/-- Slopes of a shifted and rescaled polynomial. -/
lemma eval_pderiv_affP (b : Fin d → ℝ) (c : ℝ) (P : MvPolynomial (Fin d) ℝ) (y : Fin d → ℝ) (i : Fin d) :
    MvPolynomial.eval y (MvPolynomial.pderiv i (affP b c P)) = c * MvPolynomial.eval (b + c • y) (MvPolynomial.pderiv i P) := by
  have h1 := hasLineDerivAt_eval (affP b c P) y i
  have h2 := hasLineDerivAt_eval P (b + c • y) i
  unfold HasLineDerivAt at h1 h2
  have h3 : HasDerivAt (fun s : ℝ => MvPolynomial.eval (b + c • y + (c * s) • ax i) P) (c * MvPolynomial.eval (b + c • y) (MvPolynomial.pderiv i P)) 0 := by
    have hm : HasDerivAt (fun s : ℝ => c * s) c 0 := by simpa using (hasDerivAt_id (0:ℝ)).const_mul c
    have h2' : HasDerivAt (fun s : ℝ => MvPolynomial.eval (b + c • y + s • ax i) P) (MvPolynomial.eval (b + c • y) (MvPolynomial.pderiv i P)) (c * 0) := by
      simpa using h2
    simpa [Function.comp_def] using h2'.scomp (0:ℝ) hm
  refine h1.unique (h3.congr_of_eventuallyEq (Filter.Eventually.of_forall fun s => ?_))
  simp only [eval_affP, smul_add, smul_smul, add_assoc]

/-- A point `b` and a factor `c > 0` that move finitely many points into the region. -/
lemma exists_shrink {n : ℕ} (x : Fin n → Fin d → ℝ) {K : Set (Fin d → ℝ)} (hK : (interior K).Nonempty) :
    ∃ (b : Fin d → ℝ) (c : ℝ), 0 < c ∧ ∀ j, b + c • x j ∈ interior K := by
  obtain ⟨b, hb⟩ := hK
  obtain ⟨ρ, hρ, hball⟩ := Metric.isOpen_iff.1 isOpen_interior b hb
  set M : ℝ := ∑ j, ‖x j‖ with hM
  have hM0 : 0 ≤ M := Finset.sum_nonneg fun _ _ => norm_nonneg _
  refine ⟨b, ρ / (M + 1), by positivity, fun j => hball ?_⟩
  have h1 : ‖x j‖ ≤ M := Finset.single_le_sum (f := fun j => ‖x j‖) (fun _ _ => norm_nonneg _) (Finset.mem_univ j)
  rw [mem_ball, dist_eq_norm, add_sub_cancel_left, norm_smul, Real.norm_of_nonneg (by positivity), div_mul_eq_mul_div, div_lt_iff₀ (by positivity)]
  nlinarith

end DerivativeWorth
