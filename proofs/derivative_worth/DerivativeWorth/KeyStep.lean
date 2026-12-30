import DerivativeWorth.Polynomials
import Mathlib.Algebra.MvPolynomial.SchwartzZippel
import Mathlib.RingTheory.MvPolynomial.MonomialOrder
import Mathlib.LinearAlgebra.Matrix.Rank

/-! A point at a well-chosen place wastes nothing, while more than `p (m + 1) ^ (d - 1)` polynomials of degree at most `m` are undecided. -/

open Set Module

namespace DerivativeWorth

variable {d : ℕ}

/-- `β (β - 1) ... (β - α + 1)`, multiplied over the inputs: what `∂^α` does to the coefficient of `x^β`. -/
def fall (α β : Fin d → ℕ) : ℝ := ∏ i, ((β i).descFactorial (α i) : ℝ)

/-- The polynomial in `β` with the value `fall α β`. -/
noncomputable def fallPoly (α : Fin d → ℕ) : MvPolynomial (Fin d) ℝ :=
  ∏ i, ∏ k ∈ Finset.range (α i), (MvPolynomial.X i - MvPolynomial.C (k : ℝ))

lemma prod_range_sub (n a : ℕ) : ∏ k ∈ Finset.range a, ((n : ℝ) - k) = (n.descFactorial a : ℝ) := by
  induction a with
  | zero => simp
  | succ a ih =>
    rw [Finset.prod_range_succ, ih, Nat.descFactorial_succ]
    rcases le_or_gt a n with h | h
    · push_cast [Nat.cast_sub h]; ring
    · rw [Nat.descFactorial_of_lt h]; simp

lemma eval_fallPoly (α β : Fin d → ℕ) : MvPolynomial.eval (fun i => (β i : ℝ)) (fallPoly α) = fall α β := by
  simp only [fallPoly, fall, map_prod, map_sub, MvPolynomial.eval_X, MvPolynomial.eval_C, prod_range_sub]

lemma totalDegree_fallPoly (α : Fin d → ℕ) : (fallPoly α).totalDegree ≤ ∑ i, α i := by
  unfold fallPoly
  refine (MvPolynomial.totalDegree_finsetProd _ _).trans (Finset.sum_le_sum fun i _ => ?_)
  refine (MvPolynomial.totalDegree_finsetProd _ _).trans ?_
  calc _ ≤ ∑ _k ∈ Finset.range (α i), 1 := Finset.sum_le_sum fun k _ =>
        (MvPolynomial.totalDegree_sub_C_le _ _).trans (by simp)
    _ = α i := by simp

lemma fall_self_ne (α : Fin d → ℕ) : fall α α ≠ 0 := by
  unfold fall
  exact Finset.prod_ne_zero_iff.2 fun i _ => by rw [Nat.descFactorial_self]; exact_mod_cast Nat.factorial_ne_zero _

lemma fall_eq_zero {α β : Fin d → ℕ} (h : ¬ α ≤ β) : fall α β = 0 := by
  obtain ⟨i, hi⟩ : ∃ i, β i < α i := by simpa [Pi.le_def] using h
  exact Finset.prod_eq_zero (Finset.mem_univ i) (by exact_mod_cast Nat.descFactorial_of_lt hi)

/-- The weights of different derivatives are independent. -/
lemma sum_fallPoly_ne {A : Finset (Fin d → ℕ)} {c : (Fin d → ℕ) → ℝ} (hc : ∃ α ∈ A, c α ≠ 0) :
    ∑ α ∈ A, MvPolynomial.C (c α) * fallPoly α ≠ 0 := by
  classical
  obtain ⟨α₀, hα₀⟩ := (A.filter fun α => c α ≠ 0).exists_minimal (by obtain ⟨α, h1, h2⟩ := hc; exact ⟨α, by simp [h1, h2]⟩)
  have hmem := Finset.mem_filter.1 hα₀.1
  intro h0
  have h1 := congrArg (MvPolynomial.eval fun i => (α₀ i : ℝ)) h0
  simp only [map_sum, map_mul, MvPolynomial.eval_C, eval_fallPoly, map_zero] at h1
  rw [Finset.sum_eq_single α₀] at h1
  · exact (mul_ne_zero hmem.2 (fall_self_ne α₀)) h1
  · intro α hα hne
    by_cases hz : c α = 0
    · rw [hz, zero_mul]
    · rw [fall_eq_zero, mul_zero]
      intro hle
      exact hne (le_antisymm hle (hα₀.2 (Finset.mem_filter.2 ⟨hα, hz⟩) hle))
  · exact fun h => absurd hmem.1 h

/-- **Schwartz-Zippel:** a nonzero polynomial of degree at most `p` vanishes at no more than `p (m + 1) ^ (d - 1)` exponents of degree at most `m`. -/
lemma card_zeros_le (hd : 0 < d) {p m : ℕ} {q : MvPolynomial (Fin d) ℝ} (hq : q ≠ 0) (hqp : q.totalDegree ≤ p) (S : Finset (Fin d →₀ ℕ))
    (hS : ∀ β ∈ S, ∑ i, β i ≤ m) (h0 : ∀ β ∈ S, MvPolynomial.eval (fun i => (β i : ℝ)) q = 0) : S.card ≤ p * (m + 1) ^ (d - 1) := by
  classical
  set T : Finset ℝ := (Finset.range (m + 1)).image (fun k : ℕ => (k : ℝ)) with hT
  have hTc : T.card = m + 1 := by
    rw [hT, Finset.card_image_of_injective _ Nat.cast_injective, Finset.card_range]
  have h1 := MvPolynomial.schwartz_zippel_totalDegree hq T
  set F := (Fintype.piFinset fun _ : Fin d => T).filter fun f => MvPolynomial.eval f q = 0 with hF
  have hle : S.card ≤ F.card := by
    refine Finset.card_le_card_of_injOn (fun β i => (β i : ℝ)) (fun β hβ => ?_) fun β _ γ _ h => ?_
    · refine Finset.mem_coe.2 (Finset.mem_filter.2 ⟨Fintype.mem_piFinset.2 fun i => ?_, h0 β hβ⟩)
      refine Finset.mem_image.2 ⟨β i, Finset.mem_range.2 (Nat.lt_succ_of_le ?_), rfl⟩
      exact (Finset.single_le_sum (f := fun i => β i) (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)).trans (hS β hβ)
    · ext i; have h' := congrFun h i; simpa using h'
  rw [hTc] at h1
  have hpos : (0 : ℚ≥0) < ((m + 1 : ℕ) : ℚ≥0) := by positivity
  have h2 : (F.card : ℚ≥0) ≤ (p : ℚ≥0) * ((m + 1 : ℕ) : ℚ≥0) ^ (d - 1) := by
    have h3 : (F.card : ℚ≥0) / ((m + 1 : ℕ) : ℚ≥0) ^ d ≤ (p : ℚ≥0) / ((m + 1 : ℕ) : ℚ≥0) :=
      h1.trans (div_le_div_of_nonneg_right (by exact_mod_cast hqp) hpos.le)
    rw [div_le_div_iff₀ (pow_pos hpos _) hpos] at h3
    obtain ⟨e, rfl⟩ : ∃ e, d = e + 1 := ⟨d - 1, by omega⟩
    rw [pow_succ, ← mul_assoc] at h3
    exact le_of_mul_le_mul_right h3 hpos
  exact hle.trans (by exact_mod_cast h2)

/-- A matrix with independent rows has a square part of full size that is not singular. -/
lemma exists_minor {A S : Type*} [Fintype A] [DecidableEq A] [Fintype S] (M : Matrix A S ℝ) (hM : LinearIndependent ℝ M.row) :
    ∃ e : A → S, (M.submatrix id e).det ≠ 0 := by
  classical
  have h1 : finrank ℝ (Submodule.span ℝ (range M.col)) = Fintype.card A := by
    rw [← Matrix.rank_eq_finrank_span_cols, hM.rank_matrix]
  obtain ⟨b, hb, hspan, hind⟩ := exists_linearIndependent ℝ (range M.col)
  have hfin : b.Finite := (finite_range _).subset hb
  have : Fintype b := hfin.fintype
  have hcard : Fintype.card b = Fintype.card A := by
    rw [← h1, ← hspan]
    have := finrank_span_eq_card hind
    rw [Subtype.range_coe] at this; exact this.symm
  let g : A ≃ b := (Fintype.equivOfCardEq hcard).symm
  choose e he using fun a : A => hb (g a).2
  refine ⟨e, ?_⟩
  have h2 : LinearIndependent ℝ (M.submatrix id e).col := by
    have : (M.submatrix id e).col = fun a => ((g a : b) : A → ℝ) := by
      funext a i; exact congrFun (he a) i
    rw [this]; exact hind.comp g g.injective
  exact ((Matrix.isUnit_iff_isUnit_det _).1 (Matrix.linearIndependent_col_iff_isUnit.1 h2)).ne_zero

/-! ### `x^α ∂^α` multiplies every coefficient by a number -/

/-- `∂^α`, as a linear map on polynomials. -/
noncomputable def pD (r : List (Fin d)) : MvPolynomial (Fin d) ℝ →ₗ[ℝ] MvPolynomial (Fin d) ℝ := Classical.choose (foldr_linear r)

lemma pD_apply (r : List (Fin d)) (P : MvPolynomial (Fin d) ℝ) : pD r P = r.foldr (fun i q => MvPolynomial.pderiv i q) P :=
  Classical.choose_spec (foldr_linear r) P

lemma count_times (α : Fin d → ℕ) (i : Fin d) : (times α).count i = α i := count_idx α i

/-- `x^α ∂^α P`. -/
noncomputable def euler (α : Fin d → ℕ) (P : MvPolynomial (Fin d) ℝ) : MvPolynomial (Fin d) ℝ :=
  MvPolynomial.monomial (cnt (times α)) (1 : ℝ) * pD (times α) P

lemma coeff_euler (α : Fin d → ℕ) (P : MvPolynomial (Fin d) ℝ) (γ : Fin d →₀ ℕ) : (euler α P).coeff γ = fall α γ * P.coeff γ := by
  classical
  induction P using MvPolynomial.monomial_add_induction_on with
  | C a =>
    simp only [euler, pD_apply]
    rw [← MvPolynomial.monomial_zero', foldr_pderiv, MvPolynomial.monomial_mul_monomial, MvPolynomial.coeff_monomial, MvPolynomial.coeff_monomial]
    simp only [zero_tsub, add_zero, one_mul, count_times]
    by_cases h : ∀ i, α i = 0
    · have h1 : cnt (times α) = 0 := by ext i; simp [cnt, count_times, h i]
      rw [h1]; split_ifs with hγ
      · subst hγ; simp [fall, h]
      · simp
    · push Not at h
      obtain ⟨i, hi⟩ := h
      have h2 : ∏ i, ((((0 : Fin d →₀ ℕ) i).descFactorial (α i) : ℕ) : ℝ) = 0 :=
        Finset.prod_eq_zero (Finset.mem_univ i) (by
          have : (0 : ℕ).descFactorial (α i) = 0 := Nat.descFactorial_of_lt (Nat.pos_of_ne_zero hi)
          exact_mod_cast this)
      rw [h2]; split_ifs with h3 h4 h4
      · subst h4; rw [show fall α ⇑(0 : Fin d →₀ ℕ) = 0 from h2]; simp
      · simp
      · subst h4; rw [show fall α ⇑(0 : Fin d →₀ ℕ) = 0 from h2]; simp
      · simp
  | monomial_add β a P _ _ ih =>
    have hadd : euler α (MvPolynomial.monomial β a + P) = euler α (MvPolynomial.monomial β a) + euler α P := by
      simp only [euler, map_add, mul_add]
    rw [hadd, AddMonoidAlgebra.coeff_add, AddMonoidAlgebra.coeff_add, Finsupp.add_apply, Finsupp.add_apply, ih, mul_add]
    congr 1
    simp only [euler, pD_apply]
    rw [foldr_pderiv, MvPolynomial.monomial_mul_monomial, one_mul]
    simp only [count_times]
    by_cases h : α ≤ β
    · have h1 : cnt (times α) + (β - cnt (times α)) = β := by
        ext i; have h' : α i ≤ β i := h i; simp only [Finsupp.add_apply, Finsupp.tsub_apply, cnt, Finsupp.equivFunOnFinite_symm_apply_apply, count_times]; omega
      rw [h1, MvPolynomial.coeff_monomial, MvPolynomial.coeff_monomial]
      split_ifs with h2
      · subst h2; unfold fall; ring
      · simp
    · have h2 : ∏ i, ((β i).descFactorial (α i) : ℝ) = 0 := fall_eq_zero h
      rw [h2, mul_zero, MvPolynomial.monomial_zero, AddMonoidAlgebra.coeff_zero, MvPolynomial.coeff_monomial]
      split_ifs with h3
      · subst h3; rw [fall_eq_zero h, zero_mul]; rfl
      · simp

lemma eval_euler (α : Fin d → ℕ) (P : MvPolynomial (Fin d) ℝ) (x : Fin d → ℝ) :
    MvPolynomial.eval x (euler α P) = (∏ i, x i ^ α i) * MvPolynomial.eval x (pD (times α) P) := by
  rw [euler, map_mul, MvPolynomial.eval_monomial, one_mul, Finsupp.prod_fintype _ _ (by simp)]
  simp [cnt, count_times]

/-- The coefficient of a product at the sum of the leading exponents. -/
lemma coeff_prod_of_degree_le (mo : MonomialOrder (Fin d)) {ι : Type*} (s : Finset ι) (f : ι → MvPolynomial (Fin d) ℝ) (b : ι → Fin d →₀ ℕ)
    (h : ∀ i ∈ s, mo.toSyn (mo.degree (f i)) ≤ mo.toSyn (b i)) : (∏ i ∈ s, f i).coeff (∑ i ∈ s, b i) = ∏ i ∈ s, (f i).coeff (b i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    rw [Finset.prod_insert ha, Finset.sum_insert ha, Finset.prod_insert ha, ← ih fun i hi => h i (Finset.mem_insert_of_mem hi)]
    refine mo.coeff_mul_of_add_of_degree_le (h a (Finset.mem_insert_self _ _)) (mo.degree_prod_le.trans ?_)
    rw [map_sum, map_sum]
    exact Finset.sum_le_sum fun i hi => h i (Finset.mem_insert_of_mem hi)

/-- What a space `U` of polynomials still hides after the derivatives `A` along the inputs at `x`. -/
noncomputable def hiddenA (U : Submodule ℝ (MvPolynomial (Fin d) ℝ)) (A : Finset (Fin d → ℕ)) (x : Fin d → ℝ) : Submodule ℝ (MvPolynomial (Fin d) ℝ) where
  carrier := {P | P ∈ U ∧ ∀ α ∈ A, MvPolynomial.eval x (pD (times α) P) = 0}
  add_mem' := by rintro P Q ⟨h1, h2⟩ ⟨h3, h4⟩; exact ⟨U.add_mem h1 h3, fun α hα => by rw [map_add, map_add, h2 α hα, h4 α hα, add_zero]⟩
  zero_mem' := ⟨U.zero_mem, fun α _ => by simp⟩
  smul_mem' := by rintro c P ⟨h1, h2⟩; exact ⟨U.smul_mem c h1, fun α hα => by rw [map_smul, MvPolynomial.smul_eval, h2 α hα, mul_zero]⟩

/-- **Nothing is wasted.** If more than `p (m + 1) ^ (d - 1)` independent polynomials of degree at most `m` are undecided, some point decides as many
of them as it has derivatives, whatever these are, up to order `p`. -/
theorem never_wasted (hd : 0 < d) {p m : ℕ} (U : Submodule ℝ (MvPolynomial (Fin d) ℝ)) [FiniteDimensional ℝ U] (hU : ∀ P ∈ U, P.totalDegree ≤ m)
    (A : Finset (Fin d → ℕ)) (hA : ∀ α ∈ A, ∑ i, α i ≤ p) (hbig : p * (m + 1) ^ (d - 1) < finrank ℝ U) :
    ∃ x : Fin d → ℝ, finrank ℝ (hiddenA U A x) + A.card ≤ finrank ℝ U := by
  classical
  let mo : MonomialOrder (Fin d) := MonomialOrder.lex
  -- the leading exponents of `U`
  let S : Finset (Fin d →₀ ℕ) := (shapes d m).filter fun β => ∃ P ∈ U, P ≠ 0 ∧ mo.degree P = β
  have hdegS : ∀ P ∈ U, P ≠ 0 → mo.degree P ∈ S := fun P hP h0 => by
    refine Finset.mem_filter.2 ⟨mem_shapes.2 (le_trans ?_ (hU P hP)), P, hP, h0, rfl⟩
    have := MvPolynomial.le_totalDegree (mo.degree_mem_support h0)
    rwa [Finsupp.sum_fintype _ _ (by simp)] at this
  have hScard : finrank ℝ U ≤ S.card := by
    let T : U →ₗ[ℝ] (S → ℝ) := LinearMap.pi fun β => (MvPolynomial.lcoeff ℝ β.1) ∘ₗ U.subtype
    have hinj : Function.Injective T := by
      rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
      intro P hP
      by_contra hne
      have h0 : P.1 ≠ 0 := fun h => hne (Subtype.ext h)
      have := congrFun hP ⟨mo.degree P.1, hdegS P.1 P.2 h0⟩
      exact (MvPolynomial.mem_support_iff.1 (mo.degree_mem_support h0)) this
    have := LinearMap.finrank_le_finrank_of_injective hinj
    simpa using this
  -- the weights are independent on them
  have hrow : LinearIndependent ℝ (Matrix.of fun (α : A) (β : S) => fall α.1 β.1).row := by
    rw [Fintype.linearIndependent_iff]
    intro c hc
    by_contra hcon; push Not at hcon
    obtain ⟨α₁, hα₁⟩ := hcon
    let c' : (Fin d → ℕ) → ℝ := fun α => if h : α ∈ A then c ⟨α, h⟩ else 0
    have hne := sum_fallPoly_ne (A := A) (c := c') ⟨α₁.1, α₁.2, by simpa [c'] using hα₁⟩
    have hdeg : (∑ α ∈ A, MvPolynomial.C (c' α) * fallPoly α).totalDegree ≤ p := by
      refine MvPolynomial.totalDegree_finsetSum_le fun α hα => (MvPolynomial.totalDegree_mul _ _).trans ?_
      rw [MvPolynomial.totalDegree_C, zero_add]
      exact (totalDegree_fallPoly α).trans (hA α hα)
    have := card_zeros_le hd hne hdeg S (fun β hβ => mem_shapes.1 (Finset.mem_filter.1 hβ).1) fun β hβ => by
      have h1 := congrFun hc ⟨β, hβ⟩
      simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Matrix.row, Matrix.of_apply, Pi.zero_apply] at h1
      simp only [map_sum, map_mul, MvPolynomial.eval_C, eval_fallPoly]
      rw [← h1, ← Finset.sum_coe_sort A]
      exact Finset.sum_congr rfl fun α _ => by simp [c']
    omega
  obtain ⟨e, he⟩ := exists_minor _ hrow
  -- polynomials of `U` with these leading exponents
  choose f hfU hf0 hfd using fun β : S => (Finset.mem_filter.1 β.2).2
  let N : Matrix A A (MvPolynomial (Fin d) ℝ) := Matrix.of fun α α' => euler α.1 (f (e α'))
  have hN : N.det ≠ 0 := by
    intro h0
    have h1 := congrArg (MvPolynomial.lcoeff ℝ (∑ a : A, (e a).1)) h0
    rw [Matrix.det_apply, map_sum, map_zero] at h1
    have h2 : ∀ σ : Equiv.Perm A, MvPolynomial.lcoeff ℝ (∑ a : A, (e a).1) (Equiv.Perm.sign σ • ∏ a, N (σ a) a) =
        (∏ a, (f (e a)).coeff (e a).1) * (Equiv.Perm.sign σ • ∏ a, fall (σ a).1 (e a).1) := fun σ => by
      have h3 : MvPolynomial.lcoeff ℝ (∑ a : A, (e a).1) (∏ a, N (σ a) a) = ∏ a, (N (σ a) a).coeff (e a).1 := by
        rw [MvPolynomial.lcoeff_apply]
        refine coeff_prod_of_degree_le mo _ _ _ fun a _ => ?_
        rw [← hfd (e a)]
        refine mo.degree_le_degree_of_support_subset fun γ hγ => ?_
        rw [MvPolynomial.mem_support_iff] at hγ ⊢
        intro h4; exact hγ (by simp only [N, Matrix.of_apply]; rw [coeff_euler, h4, mul_zero])
      have h5 : ∏ a, (N (σ a) a).coeff (e a).1 = (∏ a, (f (e a)).coeff (e a).1) * ∏ a, fall (σ a).1 (e a).1 := by
        rw [← Finset.prod_mul_distrib]
        exact Finset.prod_congr rfl fun a _ => by simp only [N, Matrix.of_apply]; rw [coeff_euler, mul_comm]
      rcases Int.units_eq_one_or (Equiv.Perm.sign σ) with h | h
      · rw [h, one_smul, one_smul, h3, h5]
      · rw [h, Units.neg_smul, one_smul, Units.neg_smul, one_smul, map_neg, h3, h5, mul_neg]
    simp only [h2, ← Finset.mul_sum] at h1
    rcases mul_eq_zero.1 h1 with h | h
    · obtain ⟨a, -, ha⟩ := Finset.prod_eq_zero_iff.1 h
      have := mo.degree_mem_support (hf0 (e a))
      rw [hfd] at this
      exact MvPolynomial.mem_support_iff.1 this ha
    · refine he ?_
      rw [Matrix.det_apply]; exact h
  obtain ⟨x, hx⟩ : ∃ x, MvPolynomial.eval x (N.det * ∏ i, MvPolynomial.X i) ≠ 0 := by
    by_contra hcon; push Not at hcon
    refine mul_ne_zero hN (Finset.prod_ne_zero_iff.2 fun i _ => MvPolynomial.X_ne_zero i) (MvPolynomial.funext fun x => by simpa using hcon x)
  rw [map_mul, map_prod] at hx
  have hx1 := left_ne_zero_of_mul hx
  have hx2 : ∀ i, x i ≠ 0 := fun i => by
    have := Finset.prod_ne_zero_iff.1 (right_ne_zero_of_mul hx) i (Finset.mem_univ i); simpa using this
  refine ⟨x, ?_⟩
  -- the numbers of the point, as a linear map on `U`
  let F : U →ₗ[ℝ] (A → ℝ) := LinearMap.pi fun α => (MvPolynomial.aeval x).toLinearMap ∘ₗ pD (times α.1) ∘ₗ U.subtype
  have hF : ∀ P α, F P α = MvPolynomial.eval x (pD (times α.1) P.1) := fun P α => by simp [F, MvPolynomial.aeval_eq_eval]
  have hdet : (Matrix.of fun (α α' : A) => F ⟨f (e α'), hfU _⟩ α).det ≠ 0 := by
    intro h0
    refine hx1 ?_
    rw [RingHom.map_det]
    have : (MvPolynomial.eval x).mapMatrix N = Matrix.of fun α α' : A => (∏ i, x i ^ α.1 i) * (Matrix.of fun (α α' : A) => F ⟨f (e α'), hfU _⟩ α) α α' := by
      ext α α'; simp only [RingHom.mapMatrix_apply, Matrix.map_apply, N, Matrix.of_apply, eval_euler, hF]
    rw [this, Matrix.det_mul_column, h0, mul_zero]
  have hsurj : LinearMap.range F = ⊤ := by
    have h1 : LinearIndependent ℝ (Matrix.of fun (α α' : A) => F ⟨f (e α'), hfU _⟩ α).col :=
      Matrix.linearIndependent_col_iff_isUnit.2 ((Matrix.isUnit_iff_isUnit_det _).2 (isUnit_iff_ne_zero.2 hdet))
    have h2 := h1.span_eq_top_of_card_eq_finrank' (by simp)
    rw [eq_top_iff, ← h2, Submodule.span_le]
    rintro _ ⟨a, rfl⟩
    exact ⟨⟨f (e a), hfU _⟩, rfl⟩
  have hker : finrank ℝ (LinearMap.ker F) = finrank ℝ (hiddenA U A x) := by
    refine LinearEquiv.finrank_eq ?_
    refine LinearEquiv.ofBijective (((U.subtype ∘ₗ (LinearMap.ker F).subtype)).codRestrict (hiddenA U A x) fun P => ?_) ⟨fun P Q h => ?_, fun P => ?_⟩
    · exact ⟨P.1.2, fun α hα => by have h := hF P.1 ⟨α, hα⟩; rw [LinearMap.mem_ker.1 P.2] at h; exact h.symm⟩
    · exact Subtype.ext (Subtype.ext (by have h2 := congrArg (fun z : hiddenA U A x => (z : MvPolynomial (Fin d) ℝ)) h; exact h2))
    · refine ⟨⟨⟨P.1, P.2.1⟩, ?_⟩, rfl⟩
      rw [LinearMap.mem_ker]; funext α; rw [hF]; exact P.2.2 α.1 α.2
  have h3 := LinearMap.finrank_range_add_finrank_ker F
  rw [hsurj, finrank_top, hker] at h3
  simp only [finrank_fintype_fun_eq_card, Fintype.card_coe] at h3
  omega

end DerivativeWorth
