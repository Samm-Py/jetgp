import DerivativeWorth.KeyStep
import DerivativeWorth.Data

/-! Points placed one after another decide every polynomial of degree at most `m`, with little waste, whatever derivatives of order at most `p` each of them observes besides its value. -/

open Set Module

namespace DerivativeWorth

variable {d : ℕ}

/-- `P` in the coordinates of the directions `V`: `y ↦ P (∑ y k • V k)`. -/
noncomputable def turn (V : Fin d → Fin d → ℝ) : MvPolynomial (Fin d) ℝ →ₗ[ℝ] MvPolynomial (Fin d) ℝ :=
  (MvPolynomial.aeval fun i => ∑ k, MvPolynomial.C (V k i) * MvPolynomial.X k).toLinearMap

lemma eval_turn (V : Fin d → Fin d → ℝ) (P : MvPolynomial (Fin d) ℝ) (y : Fin d → ℝ) :
    MvPolynomial.eval y (turn V P) = MvPolynomial.eval (Fintype.linearCombination ℝ V y) P := by
  unfold turn
  rw [AlgHom.toLinearMap_apply, MvPolynomial.aeval_def, MvPolynomial.eval_eval₂, ← MvPolynomial.eval₂_id]
  simp only [MvPolynomial.eval₂_eq', map_sum, MvPolynomial.eval_mul, MvPolynomial.eval_C, MvPolynomial.eval_X, Fintype.linearCombination_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  refine Finset.sum_congr rfl fun α _ => ?_
  simp [mul_comm]

lemma deg_turn (V : Fin d → Fin d → ℝ) (P : MvPolynomial (Fin d) ℝ) : (turn V P).totalDegree ≤ P.totalDegree := by
  unfold turn
  rw [AlgHom.toLinearMap_apply, MvPolynomial.aeval_def, MvPolynomial.eval₂_eq']
  refine MvPolynomial.totalDegree_finsetSum_le fun α hα => ?_
  refine (MvPolynomial.totalDegree_mul _ _).trans ?_
  have h1 : (algebraMap ℝ (MvPolynomial (Fin d) ℝ) (P.coeff α)).totalDegree = 0 := MvPolynomial.totalDegree_C _
  rw [h1, zero_add]
  refine (MvPolynomial.totalDegree_finsetProd _ _).trans ?_
  have h2 := MvPolynomial.le_totalDegree hα
  rw [Finsupp.sum_fintype _ _ (by simp)] at h2
  refine le_trans (Finset.sum_le_sum fun i _ => ?_) h2
  refine (MvPolynomial.totalDegree_pow _ _).trans ?_
  have : (∑ k, MvPolynomial.C (V k i) * MvPolynomial.X k : MvPolynomial (Fin d) ℝ).totalDegree ≤ 1 :=
    MvPolynomial.totalDegree_finsetSum_le fun k _ => (MvPolynomial.totalDegree_mul _ _).trans (by simp)
  calc _ ≤ α i * 1 := Nat.mul_le_mul_left _ this
    _ = α i := mul_one _

lemma turn_injective {V : Fin d → Fin d → ℝ} (hV : LinearIndependent ℝ V) : Function.Injective (turn V) := by
  rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
  intro P hP
  refine MvPolynomial.funext fun x => ?_
  have hs := hV.span_eq_top_of_card_eq_finrank' (by simp)
  have hx : x ∈ LinearMap.range (Fintype.linearCombination ℝ V) := by rw [Fintype.range_linearCombination, hs]; trivial
  obtain ⟨y, rfl⟩ := hx
  rw [← eval_turn, hP]; simp

/-- What a space `U` of polynomials still hides after the derivatives `A` along the directions `V` at `x`. -/
noncomputable def hiddenV (U : Submodule ℝ (MvPolynomial (Fin d) ℝ)) (V : Fin d → Fin d → ℝ) (A : Finset (Fin d → ℕ)) (x : Fin d → ℝ) :
    Submodule ℝ (MvPolynomial (Fin d) ℝ) where
  carrier := {P | P ∈ U ∧ ∀ α ∈ A, MvPolynomial.eval x (listP ((times α).map V) P) = 0}
  add_mem' := by rintro P Q ⟨h1, h2⟩ ⟨h3, h4⟩; exact ⟨U.add_mem h1 h3, fun α hα => by rw [listP_add, map_add, h2 α hα, h4 α hα, add_zero]⟩
  zero_mem' := ⟨U.zero_mem, fun α _ => by have := (listPL ((times α).map V)).map_zero; simp only [listPL, LinearMap.coe_mk, AddHom.coe_mk] at this; rw [this, map_zero]⟩
  smul_mem' := by rintro c P ⟨h1, h2⟩; exact ⟨U.smul_mem c h1, fun α hα => by rw [listP_smul, MvPolynomial.smul_eval, h2 α hα, mul_zero]⟩

lemma hiddenV_le (U : Submodule ℝ (MvPolynomial (Fin d) ℝ)) (V : Fin d → Fin d → ℝ) (A : Finset (Fin d → ℕ)) (x : Fin d → ℝ) : hiddenV U V A x ≤ U :=
  fun _ hP => hP.1

/-- `never_wasted` along any independent directions. -/
theorem never_wasted_dir (hd : 0 < d) {p m : ℕ} (U : Submodule ℝ (MvPolynomial (Fin d) ℝ)) [FiniteDimensional ℝ U] (hU : ∀ P ∈ U, P.totalDegree ≤ m)
    {V : Fin d → Fin d → ℝ} (hV : LinearIndependent ℝ V) (A : Finset (Fin d → ℕ)) (hA : ∀ α ∈ A, ∑ i, α i ≤ p) (hbig : p * (m + 1) ^ (d - 1) < finrank ℝ U) :
    ∃ x : Fin d → ℝ, finrank ℝ (hiddenV U V A x) + A.card ≤ finrank ℝ U := by
  have hinj := turn_injective hV
  have hr : ∀ W : Submodule ℝ (MvPolynomial (Fin d) ℝ), finrank ℝ (W.map (turn V)) = finrank ℝ W := fun W =>
    (LinearEquiv.finrank_eq (Submodule.equivMapOfInjective _ hinj W)).symm
  have : FiniteDimensional ℝ (U.map (turn V)) := FiniteDimensional.of_injective (Submodule.equivMapOfInjective _ hinj U).symm.toLinearMap (LinearEquiv.injective _)
  obtain ⟨z, hz⟩ := never_wasted hd (U.map (turn V)) (by rintro _ ⟨P, hP, rfl⟩; exact (deg_turn V P).trans (hU P hP)) A hA (by rwa [hr])
  refine ⟨Fintype.linearCombination ℝ V z, ?_⟩
  rw [hr] at hz
  have hle : (hiddenV U V A (Fintype.linearCombination ℝ V z)).map (turn V) ≤ hiddenA (U.map (turn V)) A z := by
    rintro _ ⟨P, ⟨hPU, hP⟩, rfl⟩
    refine ⟨⟨P, hPU, rfl⟩, fun α hα => ?_⟩
    have h1 := congrFun (listDeriv_eval (turn V P) (times α)) z
    have h2 := congrFun (listDeriv_comp_linear (Fintype.linearCombination ℝ V) (fun y : Fin d → ℝ => MvPolynomial.eval y P) ((times α).map ax)) z
    have h3 := congrFun (listDeriv_listP ((times α).map V) P) (Fintype.linearCombination ℝ V z)
    have h4 : (fun y : Fin d → ℝ => MvPolynomial.eval y (turn V P)) = fun y => (fun y : Fin d → ℝ => MvPolynomial.eval y P) (Fintype.linearCombination ℝ V y) := by
      funext y; exact eval_turn V P y
    have h5 : ((times α).map (ax (d := d))).map (Fintype.linearCombination ℝ V) = (times α).map V := by
      rw [List.map_map]; refine List.map_congr_left fun i _ => ?_
      simp [ax, Fintype.linearCombination_apply_single]
    beta_reduce at h1 h2 h3
    rw [pD_apply, ← h1, h4, h2, h5, h3, hP α hα]
  have : FiniteDimensional ℝ (hiddenA (U.map (turn V)) A z) := Submodule.finiteDimensional_of_le (S₂ := U.map (turn V)) fun P hP => hP.1
  have h6 := Submodule.finrank_mono hle
  rw [hr] at h6
  omega

/-- What is still to be decided, with the last `R` polynomials counted `c + 1` times. -/
def pot (c R u : ℕ) : ℕ := u + c * min u R

/-- One more point, whatever derivatives of order at most `p` it observes besides its value. -/
lemma one_step (hd : 0 < d) {p m c : ℕ} (U : Submodule ℝ (MvPolynomial (Fin d) ℝ)) [FiniteDimensional ℝ U] (hU : ∀ P ∈ U, P.totalDegree ≤ m)
    {V : Fin d → Fin d → ℝ} (hV : LinearIndependent ℝ V) (A : Finset (Fin d → ℕ)) (h0 : 0 ∈ A) (hA : ∀ α ∈ A, ∑ i, α i ≤ p) (hc : A.card ≤ c + 1) :
    ∃ x : Fin d → ℝ, pot c (p * (m + 1) ^ (d - 1)) (finrank ℝ (hiddenV U V A x)) ≤ pot c (p * (m + 1) ^ (d - 1)) (finrank ℝ U) - A.card := by
  set R := p * (m + 1) ^ (d - 1) with hR
  rcases Nat.lt_or_ge R (finrank ℝ U) with h | h
  · obtain ⟨x, hx⟩ := never_wasted_dir hd U hU hV A hA h
    refine ⟨x, ?_⟩
    have h1 : c * min (finrank ℝ (hiddenV U V A x)) R ≤ c * min (finrank ℝ U) R := Nat.mul_le_mul_left _ (by omega)
    unfold pot; omega
  · rcases Nat.eq_zero_or_pos (finrank ℝ U) with hz | hpos
    · refine ⟨0, ?_⟩
      have := Submodule.finrank_mono (hiddenV_le U V A 0)
      have h2 : finrank ℝ (hiddenV U V A 0) = 0 := by omega
      rw [h2]; simp [pot]
    · obtain ⟨P, hPU, hP0⟩ := Submodule.exists_mem_ne_zero_of_ne_bot (p := U) (fun h => by rw [h, finrank_bot] at hpos; omega)
      obtain ⟨x, hx⟩ : ∃ x, MvPolynomial.eval x P ≠ 0 := by
        by_contra hcon; push Not at hcon
        exact hP0 (MvPolynomial.funext fun x => by simpa using hcon x)
      have ht : times (0 : Fin d → ℕ) = [] := by simp [times]
      have hlt : hiddenV U V A x < U := lt_of_le_of_ne (hiddenV_le _ _ _ _) fun h => hx (by
        have := (h.symm ▸ hPU : P ∈ hiddenV U V A x).2 0 h0
        simpa [ht, listP] using this)
      have h3 := Submodule.finrank_lt_finrank_of_lt hlt
      refine ⟨x, ?_⟩
      have h4 : c * (finrank ℝ (hiddenV U V A x) + 1) ≤ c * finrank ℝ U := Nat.mul_le_mul_left _ h3
      unfold pot
      rw [min_eq_left h, min_eq_left (by omega)]
      rw [Nat.mul_succ] at h4
      omega

/-- The numbers of a design: point `j` observes the derivatives `A j` along its own directions `V j`. -/
def numbers {n : ℕ} (V : Fin n → Fin d → Fin d → ℝ) (A : Fin n → Finset (Fin d → ℕ)) (q : Σ j, A j) : List (Fin d → ℝ) := (times q.2.1).map (V q.1)

lemma exists_design (hd : 0 < d) (p m c : ℕ) : ∀ {n : ℕ} (V : Fin n → Fin d → Fin d → ℝ) (A : Fin n → Finset (Fin d → ℕ)), (∀ j, LinearIndependent ℝ (V j)) →
    (∀ j, 0 ∈ A j) → (∀ j, ∀ α ∈ A j, ∑ i, α i ≤ p) → (∀ j, (A j).card ≤ c + 1) →
    ∃ (x : Fin n → Fin d → ℝ) (U : Submodule ℝ (MvPolynomial (Fin d) ℝ)), FiniteDimensional ℝ U ∧ (∀ P ∈ U, P.totalDegree ≤ m) ∧
      pot c (p * (m + 1) ^ (d - 1)) (finrank ℝ U) ≤ pot c (p * (m + 1) ^ (d - 1)) ((m + d).choose d) - ∑ j, (A j).card ∧
      ∀ P : MvPolynomial (Fin d) ℝ, P.totalDegree ≤ m → (∀ j, ∀ α ∈ A j, MvPolynomial.eval (x j) (listP ((times α).map (V j)) P) = 0) → P ∈ U := by
  classical
  intro n
  induction n with
  | zero =>
    intro V A _ _ _ _
    refine ⟨fun j => j.elim0, Submodule.span ℝ ((shapes d m).image fun α => MvPolynomial.monomial α (1:ℝ)), FiniteDimensional.span_finset ℝ _, ?_, ?_, fun P hP _ => ?_⟩
    · intro P hP
      refine Submodule.span_induction (p := fun P _ => P.totalDegree ≤ m) ?_ (by simp) (fun P Q _ _ h1 h2 => (MvPolynomial.totalDegree_add _ _).trans (max_le h1 h2))
        (fun c P _ h => (MvPolynomial.totalDegree_smul_le _ _).trans h) hP
      intro Q hQ
      obtain ⟨α, hα, rfl⟩ := Finset.mem_image.1 (Finset.mem_coe.1 hQ)
      refine (MvPolynomial.totalDegree_monomial_le _ _).trans ?_
      rw [Finsupp.sum_fintype _ _ (by simp)]; exact mem_shapes.1 hα
    · have h1 : finrank ℝ (Submodule.span ℝ (((shapes d m).image fun α => MvPolynomial.monomial α (1:ℝ) : Finset _) : Set (MvPolynomial (Fin d) ℝ))) ≤ (m + d).choose d := by
        rw [← card_shapes]; exact (finrank_span_finset_le_card _).trans Finset.card_image_le
      have h2 := Nat.mul_le_mul_left c (min_le_min_right (p * (m + 1) ^ (d - 1)) h1)
      simp only [Finset.univ_eq_empty, Finset.sum_empty, Nat.sub_zero, pot]; omega
    · rw [MvPolynomial.as_sum P]
      refine Submodule.sum_mem _ fun α hα => ?_
      have : MvPolynomial.monomial α (P.coeff α) = P.coeff α • MvPolynomial.monomial α (1:ℝ) := by rw [MvPolynomial.smul_monomial, smul_eq_mul, mul_one]
      rw [this]
      refine Submodule.smul_mem _ _ (Submodule.subset_span ?_)
      refine Finset.mem_coe.2 (Finset.mem_image_of_mem _ (mem_shapes.2 (le_trans ?_ hP)))
      have := MvPolynomial.le_totalDegree hα
      rwa [Finsupp.sum_fintype _ _ (by simp)] at this
  | succ n ih =>
    intro V A hV h0 hA hc
    obtain ⟨x, U, hfin, hdeg, hpot, hmem⟩ := ih (fun j => V j.castSucc) (fun j => A j.castSucc) (fun j => hV _) (fun j => h0 _) (fun j => hA _) fun j => hc _
    obtain ⟨x', hx'⟩ := one_step hd U hdeg (hV (Fin.last n)) (A (Fin.last n)) (h0 _) (hA _) (hc _)
    refine ⟨Fin.snoc x x', hiddenV U (V (Fin.last n)) (A (Fin.last n)) x', Submodule.finiteDimensional_of_le (hiddenV_le _ _ _ _), fun P hP => hdeg P hP.1, ?_, fun P hP h => ?_⟩
    · rw [Fin.sum_univ_castSucc]; omega
    · refine ⟨hmem P hP fun j α hα => ?_, fun α hα => ?_⟩
      · simpa using h j.castSucc α hα
      · simpa using h (Fin.last n) α hα

/-- **Some placement decides every polynomial of degree at most `m`**, once there are `C(m + d, d)` numbers and `c p (m + 1) ^ (d - 1)` more. -/
theorem exists_decides (hd : 0 < d) {p m c n : ℕ} (V : Fin n → Fin d → Fin d → ℝ) (A : Fin n → Finset (Fin d → ℕ)) (hV : ∀ j, LinearIndependent ℝ (V j))
    (h0 : ∀ j, 0 ∈ A j) (hA : ∀ j, ∀ α ∈ A j, ∑ i, α i ≤ p) (hc : ∀ j, (A j).card ≤ c + 1)
    (hN : (m + d).choose d + c * (p * (m + 1) ^ (d - 1)) ≤ ∑ j, (A j).card) : ∃ x : Fin n → Fin d → ℝ, Decides (numbers V A) m fun q => x q.1 := by
  obtain ⟨x, U, hfin, -, hpot, hmem⟩ := exists_design hd p m c V A hV h0 hA hc
  have h1 := Nat.mul_le_mul_left c (min_le_right ((m + d).choose d) (p * (m + 1) ^ (d - 1)))
  have h2 : finrank ℝ U = 0 := by unfold pot at hpot; omega
  have hU0 : U = ⊥ := Submodule.finrank_eq_zero.1 h2
  refine ⟨x, fun P hP h => ?_⟩
  have := hmem P hP fun j α hα => h ⟨j, α, hα⟩
  simpa [hU0] using this

/-- A point with derivatives up to order `p` observes at most `C(p + d, d)` numbers. -/
lemma card_le_choose {p : ℕ} {A : Finset (Fin d → ℕ)} (hA : ∀ α ∈ A, ∑ i, α i ≤ p) : A.card ≤ (p + d).choose d := by
  rw [← card_shapes]
  exact Finset.card_le_card_of_injOn (fun α => Finsupp.equivFunOnFinite.symm α) (fun α hα => Finset.mem_coe.2 (mem_shapes.2 (by simpa using hA α hα)))
    fun α _ β _ h => Finsupp.equivFunOnFinite.symm.injective h

/-! ### Counting -/

/-- For `N` large there is a degree `m` that `N` numbers are enough for, with more than `(1 - δ) N` polynomial shapes. -/
theorem count_ok (hd : 0 < d) (D : ℕ) {δ : ℝ} (hδ : 0 < δ) :
    ∃ N₀ : ℕ, ∀ N ≥ N₀, ∃ m : ℕ, (m + d).choose d + D * (m + 1) ^ (d - 1) ≤ N ∧ (1 - δ) * N < ((m + d).choose d : ℝ) := by
  set f : ℕ → ℕ := fun m => (m + d).choose d + D * (m + 1) ^ (d - 1) with hf
  have hmono : Monotone f := fun a b hab => Nat.add_le_add (Nat.choose_le_choose d (by omega)) (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (by omega) _))
  have hlow : ∀ k, k + 1 ≤ f k := fun k => (le_choose hd k).trans (Nat.le_add_right _ _)
  obtain ⟨M₁, hM₁⟩ := choose_ratio d 1 (δ / 2) (by positivity)
  obtain ⟨M₂, hM₂⟩ := exists_nat_gt (2 * (D * 2 ^ (d - 1) * d.factorial : ℝ) / δ)
  set M := max M₁ M₂ with hM
  refine ⟨f M, fun N hN => ?_⟩
  have hex : ∃ m, N < f (m + 1) := ⟨N, lt_of_lt_of_le (by omega) (hlow (N + 1))⟩
  classical
  obtain ⟨m, hm, hmin⟩ : ∃ m, N < f (m + 1) ∧ ∀ k < m, ¬ N < f (k + 1) := ⟨Nat.find hex, Nat.find_spec hex, fun k hk => Nat.find_min hex hk⟩
  have hMm : M ≤ m := by
    by_contra h
    have := hmono (show m + 1 ≤ M by omega); omega
  have hfm : f m ≤ N := by
    rcases Nat.eq_zero_or_pos m with h | h
    · exact (hmono (by omega)).trans hN
    · have := hmin (m - 1) (by omega); rw [show m - 1 + 1 = m by omega] at this; omega
  refine ⟨m, hfm, ?_⟩
  set C : ℝ := ((m + d).choose d : ℝ) with hC
  have hCpos : 0 < C := by rw [hC]; exact_mod_cast Nat.choose_pos (by omega)
  have h1 : ((m + 1 + d).choose d : ℝ) ≤ (1 + δ / 2) * C := hM₁ m ((le_max_left _ _).trans hMm)
  have h2 : (D * (m + 1 + 1) ^ (d - 1) : ℝ) ≤ δ / 2 * C := by
    have h3 : ((m : ℝ) + 1) ^ d ≤ d.factorial * C := by
      have := Nat.pow_succ_le_ascFactorial (m + 1) d
      rw [Nat.ascFactorial_eq_factorial_mul_choose] at this
      rw [hC]; exact_mod_cast this
    have h4 : ((m : ℝ) + 1 + 1) ^ (d - 1) ≤ 2 ^ (d - 1) * ((m : ℝ) + 1) ^ (d - 1) := by
      rw [← mul_pow]; exact pow_le_pow_left₀ (by positivity) (by linarith [(Nat.cast_nonneg m : (0:ℝ) ≤ m)]) _
    have h5 : ((m : ℝ) + 1) ^ d = ((m : ℝ) + 1) ^ (d - 1) * (m + 1) := by rw [← pow_succ]; congr 1; omega
    have h6 : 2 * (D * 2 ^ (d - 1) * d.factorial : ℝ) ≤ δ * (m + 1) := by
      have h7 : (M₂ : ℝ) ≤ m := by exact_mod_cast (le_max_right _ _).trans hMm
      rw [div_lt_iff₀ hδ] at hM₂; nlinarith
    have hpos : (0:ℝ) < m + 1 := by positivity
    refine le_of_mul_le_mul_right ?_ hpos
    calc (D * (m + 1 + 1) ^ (d - 1) : ℝ) * (m + 1) ≤ D * (2 ^ (d - 1) * ((m : ℝ) + 1) ^ (d - 1)) * (m + 1) := by gcongr
      _ = D * 2 ^ (d - 1) * ((m : ℝ) + 1) ^ d := by rw [h5]; ring
      _ ≤ D * 2 ^ (d - 1) * (d.factorial * C) := by gcongr
      _ = (D * 2 ^ (d - 1) * d.factorial : ℝ) * C := by ring
      _ ≤ (δ / 2 * (m + 1)) * C := mul_le_mul_of_nonneg_right (by linarith) hCpos.le
      _ = _ := by ring
  have h8 : (N : ℝ) < (1 + δ) * C := by
    have : (N : ℝ) < ((m + 1 + d).choose d : ℝ) + D * (m + 1 + 1) ^ (d - 1) := by
      have h9 : N < (m + 1 + d).choose d + D * (m + 1 + 1) ^ (d - 1) := hm
      exact_mod_cast h9
    linarith
  rcases le_or_gt 1 δ with h | h
  · have : (1 - δ) * (N : ℝ) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (by linarith) (Nat.cast_nonneg _)
    linarith
  · calc (1 - δ) * (N : ℝ) < (1 - δ) * ((1 + δ) * C) := mul_lt_mul_of_pos_left h8 (by linarith)
      _ = (1 - δ ^ 2) * C := by ring
      _ ≤ 1 * C := mul_le_mul_of_nonneg_right (by nlinarith) hCpos.le
      _ = C := one_mul _

end DerivativeWorth
