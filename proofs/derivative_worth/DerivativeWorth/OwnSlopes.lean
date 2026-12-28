import DerivativeWorth.Inside
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv

/-! One slope per point, each along its own direction: a number is never wasted, at any step, whatever was chosen before. -/

open Metric Filter Topology Set Module

namespace DerivativeWorth

variable {d n : ℕ}

/-- `v · ∇P (x)`. -/
noncomputable def slope (P : MvPolynomial (Fin d) ℝ) (x v : Fin d → ℝ) : ℝ := ∑ i, v i * MvPolynomial.eval x (MvPolynomial.pderiv i P)

/-- `P₁ ∂ᵢP₂ - P₂ ∂ᵢP₁`. -/
noncomputable def wron (P₁ P₂ : MvPolynomial (Fin d) ℝ) (i : Fin d) : MvPolynomial (Fin d) ℝ :=
  P₁ * MvPolynomial.pderiv i P₂ - P₂ * MvPolynomial.pderiv i P₁

/-- If every `P₁ ∂ᵢP₂ - P₂ ∂ᵢP₁` vanishes, `P₂` is a multiple of `P₁`. -/
lemma proportional_of_wron {P₁ P₂ : MvPolynomial (Fin d) ℝ} (h1 : P₁ ≠ 0) (h : ∀ i, wron P₁ P₂ i = 0) : ∃ c : ℝ, P₂ = MvPolynomial.C c * P₁ := by
  classical
  obtain ⟨x₀, hx₀⟩ : ∃ x, MvPolynomial.eval x P₁ ≠ 0 := by
    by_contra hcon; push Not at hcon
    exact h1 (MvPolynomial.funext fun x => by simpa using hcon x)
  have hc1 : Continuous fun y : Fin d → ℝ => MvPolynomial.eval y P₁ := MvPolynomial.continuous_eval _
  obtain ⟨ρ, hρ, hball⟩ := Metric.isOpen_iff.1 (isOpen_ne_fun hc1 continuous_const) x₀ hx₀
  set f : (Fin d → ℝ) → ℝ := fun y => MvPolynomial.eval y P₂ / MvPolynomial.eval y P₁ with hf
  have hd1 : Differentiable ℝ fun y : Fin d → ℝ => MvPolynomial.eval y P₁ := (contDiff_eval P₁).differentiable (by simp)
  have hd2 : Differentiable ℝ fun y : Fin d → ℝ => MvPolynomial.eval y P₂ := (contDiff_eval P₂).differentiable (by simp)
  have hax : ∀ (P : MvPolynomial (Fin d) ℝ) (y : Fin d → ℝ) i, fderiv ℝ (fun y : Fin d → ℝ => MvPolynomial.eval y P) y (ax i) = MvPolynomial.eval y (MvPolynomial.pderiv i P) := fun P y i => by
    rw [← (((contDiff_eval P).differentiable (by simp)) y).lineDeriv_eq_fderiv]; exact (hasLineDerivAt_eval P y i).lineDeriv
  have hzero : ∀ y ∈ ball x₀ ρ, HasFDerivAt f (0 : (Fin d → ℝ) →L[ℝ] ℝ) y := fun y hy => by
    have hne : MvPolynomial.eval y P₁ ≠ 0 := hball hy
    have hinv : HasFDerivAt (fun y : Fin d → ℝ => (MvPolynomial.eval y P₁)⁻¹)
        ((-(MvPolynomial.eval y P₁ ^ 2)⁻¹) • fderiv ℝ (fun y : Fin d → ℝ => MvPolynomial.eval y P₁) y) y :=
      (hasDerivAt_inv hne).comp_hasFDerivAt y (hd1 y).hasFDerivAt
    have := (hd2 y).hasFDerivAt.mul hinv
    simp only [hf, div_eq_mul_inv]
    convert this using 1
    refine (ContinuousLinearMap.ext fun v => ?_).symm
    have hlin : ∀ (T : (Fin d → ℝ) →L[ℝ] ℝ), T v = ∑ i, v i * T (ax i) := fun T => by
      have hv : v = ∑ i, v i • ax i := by funext j; simp [ax, Finset.sum_apply, Pi.single_apply]
      conv_lhs => rw [hv]
      simp only [map_sum, map_smul, smul_eq_mul]
    rw [hlin, ContinuousLinearMap.zero_apply]
    refine Finset.sum_eq_zero fun i _ => ?_
    have hw := congrArg (MvPolynomial.eval y) (h i)
    simp only [wron, map_sub, map_mul, map_zero] at hw
    simp only [ContinuousLinearMap.smul_apply, ContinuousLinearMap.add_apply, hax, smul_eq_mul]
    have : v i * (MvPolynomial.eval y P₂ * (-(MvPolynomial.eval y P₁ ^ 2)⁻¹ * MvPolynomial.eval y (MvPolynomial.pderiv i P₁)) +
        (MvPolynomial.eval y P₁)⁻¹ * MvPolynomial.eval y (MvPolynomial.pderiv i P₂)) =
        v i * (MvPolynomial.eval y P₁ ^ 2)⁻¹ * (MvPolynomial.eval y P₁ * MvPolynomial.eval y (MvPolynomial.pderiv i P₂) -
          MvPolynomial.eval y P₂ * MvPolynomial.eval y (MvPolynomial.pderiv i P₁)) := by field_simp; ring
    rw [this, hw, mul_zero]
  have hconst : ∀ y ∈ ball x₀ ρ, f y = f x₀ := fun y hy => by
    have := (convex_ball x₀ ρ).norm_image_sub_le_of_norm_hasFDerivWithin_le (f := f) (f' := fun _ => 0) (C := 0)
      (fun z hz => (hzero z hz).hasFDerivWithinAt) (fun _ _ => by simp) (mem_ball_self hρ) hy
    rw [zero_mul] at this
    exact sub_eq_zero.1 (norm_le_zero_iff.1 this)
  refine ⟨f x₀, MvPolynomial.funext_set (fun i => ball (x₀ i) ρ) (fun i => ?_) fun y hy => ?_⟩
  · rw [Real.ball_eq_Ioo]; exact Ioo_infinite (by linarith)
  · have hyb : y ∈ ball x₀ ρ := by rw [mem_ball, dist_pi_lt_iff hρ]; exact fun i => hy i (mem_univ i)
    have hne : MvPolynomial.eval y P₁ ≠ 0 := hball hyb
    have := hconst y hyb
    rw [hf, div_eq_iff hne] at this
    simpa using this

/-- What a space `U` of polynomials still hides after a value and a slope at `x` along `v`. -/
noncomputable def hidden (U : Submodule ℝ (MvPolynomial (Fin d) ℝ)) (x v : Fin d → ℝ) : Submodule ℝ (MvPolynomial (Fin d) ℝ) where
  carrier := {P | P ∈ U ∧ MvPolynomial.eval x P = 0 ∧ slope P x v = 0}
  add_mem' := by
    rintro P Q ⟨h1, h2, h3⟩ ⟨h4, h5, h6⟩
    refine ⟨U.add_mem h1 h4, by simp [h2, h5], ?_⟩
    unfold slope at *; simp only [map_add, mul_add, Finset.sum_add_distrib, h3, h6, add_zero]
  zero_mem' := ⟨U.zero_mem, by simp, by simp [slope]⟩
  smul_mem' := by
    rintro c P ⟨h1, h2, h3⟩
    refine ⟨U.smul_mem c h1, by simp [MvPolynomial.smul_eval, h2], ?_⟩
    unfold slope at *
    have : ∀ i, v i * MvPolynomial.eval x (MvPolynomial.pderiv i (c • P)) = c * (v i * MvPolynomial.eval x (MvPolynomial.pderiv i P)) := fun i => by
      rw [Derivation.map_smul, MvPolynomial.smul_eval]; ring
    simp only [this, ← Finset.mul_sum, h3, mul_zero]

/-- **A slope is never wasted.** Whatever polynomials `U` are still hidden, if there are at least two independent ones there is a nonzero polynomial
vector `W` such that a value and a slope at any `x`, along any `v` with `v · W(x) ≠ 0`, reveal two dimensions of `U`. -/
theorem slope_never_wasted (U : Submodule ℝ (MvPolynomial (Fin d) ℝ)) [FiniteDimensional ℝ U] (hU : 2 ≤ finrank ℝ U) :
    ∃ W : Fin d → MvPolynomial (Fin d) ℝ, W ≠ 0 ∧ ∀ x v : Fin d → ℝ, ∑ i, v i * MvPolynomial.eval x (W i) ≠ 0 →
      finrank ℝ (hidden U x v) + 2 ≤ finrank ℝ U := by
  classical
  obtain ⟨b, hb⟩ := exists_linearIndependent_of_le_finrank hU
  set P₁ := (b 0).1 with hP₁
  set P₂ := (b 1).1 with hP₂
  have hne1 : P₁ ≠ 0 := fun h => hb.ne_zero 0 (Subtype.ext h)
  refine ⟨wron P₁ P₂, fun hW => ?_, fun x v hv => ?_⟩
  · obtain ⟨c, hc⟩ := proportional_of_wron hne1 fun i => congrFun hW i
    have := LinearIndependent.pair_iff.1 (show LinearIndependent ℝ ![b 0, b 1] by
      convert hb using 1; funext i; fin_cases i <;> rfl) c (-1) (Subtype.ext (by
        have : c • P₁ + (-1 : ℝ) • P₂ = 0 := by rw [hc, MvPolynomial.smul_eq_C_mul]; simp
        simpa using this))
    norm_num at this
  · -- the two numbers, as a linear map on `U`
    let T : U →ₗ[ℝ] (Fin 2 → ℝ) :=
      { toFun := fun P => ![MvPolynomial.eval x P.1, slope P.1 x v]
        map_add' := fun P Q => by funext i; fin_cases i <;> simp [slope, mul_add, Finset.sum_add_distrib]
        map_smul' := fun c P => by
          funext i; fin_cases i
          · simp [MvPolynomial.smul_eval]
          · simp only [slope, Submodule.coe_smul, map_smul, MvPolynomial.smul_eval, RingHom.id_apply, Pi.smul_apply, smul_eq_mul]
            simp [Finset.mul_sum, mul_left_comm] }
    have hdet : MvPolynomial.eval x P₁ * slope P₂ x v - MvPolynomial.eval x P₂ * slope P₁ x v ≠ 0 := by
      convert hv using 1
      simp only [slope, wron, map_sub, map_mul, Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    have hind : LinearIndependent ℝ ![T (b 0), T (b 1)] := by
      rw [LinearIndependent.pair_iff]
      intro s t hst
      have e0 := congrFun hst 0
      have e1 := congrFun hst 1
      simp only [T, LinearMap.coe_mk, AddHom.coe_mk, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Matrix.cons_val_zero, Matrix.cons_val_one, Pi.zero_apply] at e0 e1
      constructor
      · have : s * (MvPolynomial.eval x P₁ * slope P₂ x v - MvPolynomial.eval x P₂ * slope P₁ x v) = 0 := by linear_combination slope P₂ x v * e0 - MvPolynomial.eval x P₂ * e1
        exact (mul_eq_zero.1 this).resolve_right hdet
      · have : t * (MvPolynomial.eval x P₁ * slope P₂ x v - MvPolynomial.eval x P₂ * slope P₁ x v) = 0 := by linear_combination MvPolynomial.eval x P₁ * e1 - slope P₁ x v * e0
        exact (mul_eq_zero.1 this).resolve_right hdet
    have hrange : 2 ≤ finrank ℝ (LinearMap.range T) := by
      have hr : LinearIndependent ℝ (fun i : Fin 2 => (⟨T (b i), LinearMap.mem_range_self _ _⟩ : LinearMap.range T)) := by
        refine LinearIndependent.of_comp (LinearMap.range T).subtype ?_
        convert hind using 1; funext i; fin_cases i <;> rfl
      simpa using hr.fintype_card_le_finrank
    have hker : finrank ℝ (LinearMap.ker T) = finrank ℝ (hidden U x v) := by
      refine LinearEquiv.finrank_eq ?_
      refine LinearEquiv.ofBijective (((U.subtype ∘ₗ (LinearMap.ker T).subtype)).codRestrict (hidden U x v) fun P => ?_) ⟨fun P Q h => ?_, fun P => ?_⟩
      · have h := P.2
        rw [LinearMap.mem_ker] at h
        exact ⟨P.1.2, congrFun h 0, congrFun h 1⟩
      · exact Subtype.ext (Subtype.ext (by have h2 := congrArg (fun z : hidden U x v => (z : MvPolynomial (Fin d) ℝ)) h; exact h2))
      · refine ⟨⟨⟨P.1, P.2.1⟩, ?_⟩, rfl⟩
        rw [LinearMap.mem_ker]; funext i; fin_cases i
        · exact P.2.2.1
        · exact P.2.2.2
    have := LinearMap.finrank_range_add_finrank_ker T
    omega

/-- `n` points, each with its own slope, that hide as little as counting allows. -/
lemma exists_own_design (m : ℕ) : ∀ n : ℕ, ∃ (x v : Fin n → Fin d → ℝ) (U : Submodule ℝ (MvPolynomial (Fin d) ℝ)), FiniteDimensional ℝ U ∧
    finrank ℝ U ≤ (m + d).choose d - 2 * n ∧ ∀ P : MvPolynomial (Fin d) ℝ, P.totalDegree ≤ m →
      (∀ j, MvPolynomial.eval (x j) P = 0) → (∀ j, slope P (x j) (v j) = 0) → P ∈ U := by
  classical
  intro n
  induction n with
  | zero =>
    refine ⟨fun j => j.elim0, fun j => j.elim0, Submodule.span ℝ ((shapes d m).image fun α => MvPolynomial.monomial α (1:ℝ)), FiniteDimensional.span_finset ℝ _, ?_, fun P hP _ _ => ?_⟩
    · rw [mul_zero, Nat.sub_zero, ← card_shapes]
      exact (finrank_span_finset_le_card _).trans Finset.card_image_le
    · rw [MvPolynomial.as_sum P]
      refine Submodule.sum_mem _ fun α hα => ?_
      have : MvPolynomial.monomial α (P.coeff α) = P.coeff α • MvPolynomial.monomial α (1:ℝ) := by rw [MvPolynomial.smul_monomial, smul_eq_mul, mul_one]
      rw [this]
      refine Submodule.smul_mem _ _ (Submodule.subset_span ?_)
      refine Finset.mem_coe.2 (Finset.mem_image_of_mem _ (mem_shapes.2 (le_trans ?_ hP)))
      have := MvPolynomial.le_totalDegree hα
      rwa [Finsupp.sum_fintype _ _ (by simp)] at this
  | succ n ih =>
    obtain ⟨x, v, U, hfin, hU, hmem⟩ := ih
    obtain ⟨x', v', h⟩ : ∃ x' v' : Fin d → ℝ, finrank ℝ (hidden U x' v') ≤ finrank ℝ U - 2 := by
      have hle : ∀ x' v', hidden U x' v' ≤ U := fun x' v' P hP => hP.1
      rcases Nat.lt_or_ge (finrank ℝ U) 2 with hlt | hge
      · rcases Nat.eq_zero_or_pos (finrank ℝ U) with h0 | hpos
        · exact ⟨0, 0, (Submodule.finrank_mono (hle 0 0)).trans (by omega)⟩
        · obtain ⟨P, hPU, hP0⟩ := Submodule.exists_mem_ne_zero_of_ne_bot (p := U) (fun h => by rw [h, finrank_bot] at hpos; omega)
          obtain ⟨x', hx'⟩ : ∃ x, MvPolynomial.eval x P ≠ 0 := by
            by_contra hcon; push Not at hcon
            exact hP0 (MvPolynomial.funext fun x => by simpa using hcon x)
          have : hidden U x' 0 < U := lt_of_le_of_ne (hle _ _) fun h => hx' (h.symm ▸ hPU : P ∈ hidden U x' 0).2.1
          have := Submodule.finrank_lt_finrank_of_lt this
          exact ⟨x', 0, by omega⟩
      · obtain ⟨W, hW, hstep⟩ := slope_never_wasted U hge
        obtain ⟨i, hi⟩ := Function.ne_iff.1 hW
        obtain ⟨x', hx'⟩ : ∃ x, MvPolynomial.eval x (W i) ≠ 0 := by
          by_contra hcon; push Not at hcon
          exact hi (MvPolynomial.funext fun x => by simpa using hcon x)
        have := hstep x' (ax i) (by simpa [ax, Pi.single_apply] using hx')
        exact ⟨x', ax i, by omega⟩
    refine ⟨Fin.snoc x x', Fin.snoc v v', hidden U x' v', ?_, ?_, fun P hP h0 h1 => ?_⟩
    · exact Submodule.finiteDimensional_of_le (fun P hP => hP.1)
    · omega
    · refine ⟨hmem P hP (fun j => ?_) (fun j => ?_), ?_, ?_⟩
      · simpa using h0 j.castSucc
      · simpa using h1 j.castSucc
      · simpa using h0 (Fin.last n)
      · simpa using h1 (Fin.last n)

section
variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- What `n` points observe: the value, and one slope along each point's own direction. -/
def dataOwn (φ : (Fin d → ℝ) → H) (y v : Fin n → Fin d → ℝ) : Set H :=
  {w | ∃ j, w = φ (y j)} ∪ {w | ∃ j, w = lineDeriv ℝ φ (y j) (v j)}

theorem own_error_le {m : ℕ} {φ : (Fin d → ℝ) → H} (hφ : ContDiff ℝ ((m + 1 : ℕ)) φ) {x v : Fin n → Fin d → ℝ}
    (hx : ∀ P : MvPolynomial (Fin d) ℝ, P.totalDegree ≤ m → (∀ j, MvPolynomial.eval (x j) P = 0) → (∀ j, slope P (x j) (v j) = 0) → P = 0)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K) : ∃ C t₀ : ℝ, 0 < t₀ ∧ ∀ t, 0 < t → t < t₀ → ∀ y ∈ K,
      infDist (φ (t • y)) (Submodule.span ℝ (dataOwn φ (fun j => t • x j) v) : Set H) ≤ C * t ^ (m + 1) := by
  classical
  -- weights that rebuild every polynomial of degree at most `m`
  let T : MvPolynomial.restrictTotalDegree (Fin d) ℝ m →ₗ[ℝ] (Fin n ⊕ Fin n → ℝ) :=
    { toFun := fun P => Sum.elim (fun j => MvPolynomial.eval (x j) P.1) (fun j => slope P.1 (x j) (v j))
      map_add' := by intro P Q; funext a; rcases a with j | j <;> simp [slope, mul_add, Finset.sum_add_distrib]
      map_smul' := by
        intro c P; funext a; rcases a with j | j
        · simp [MvPolynomial.smul_eval]
        · simp [slope, MvPolynomial.smul_eval, Finset.mul_sum, mul_left_comm] }
  have hT : LinearMap.ker T = ⊥ := by
    rw [LinearMap.ker_eq_bot']
    intro P hP
    exact Subtype.ext (hx P.1 ((MvPolynomial.mem_restrictTotalDegree _ _ _).1 P.2) (fun j => congrFun hP (Sum.inl j)) fun j => congrFun hP (Sum.inr j))
  obtain ⟨S, hS⟩ := LinearMap.exists_leftInverse_of_injective T hT
  set w : Fin n ⊕ Fin n → (Fin d → ℝ) → ℝ := fun a y => MvPolynomial.eval y (S fun b => if a = b then 1 else 0).1 with hwdef
  have hwc : ∀ a, Continuous (w a) := fun a => MvPolynomial.continuous_eval _
  have hw : ∀ P : MvPolynomial (Fin d) ℝ, P.totalDegree ≤ m → ∀ y, MvPolynomial.eval y P =
      ∑ j, MvPolynomial.eval (x j) P * w (Sum.inl j) y + ∑ j, slope P (x j) (v j) * w (Sum.inr j) y := by
    intro P hP y
    set P' : MvPolynomial.restrictTotalDegree (Fin d) ℝ m := ⟨P, (MvPolynomial.mem_restrictTotalDegree _ _ _).2 hP⟩ with hP'
    have h1 : S (T P') = P' := by simpa using congrArg (fun f => f P') hS
    have h2 := LinearMap.pi_apply_eq_sum_univ S (T P')
    rw [h1] at h2
    have h3 := congrArg (fun Q : MvPolynomial.restrictTotalDegree (Fin d) ℝ m => MvPolynomial.eval y Q.1) h2
    rw [Fintype.sum_sum_type] at h3
    push_cast at h3
    simp only [map_add, map_sum, MvPolynomial.smul_eval] at h3
    exact h3
  obtain ⟨C, ρ, hC, hρ, hval, hslope⟩ := remainder hφ
  obtain ⟨M0, hM0⟩ := hK.isBounded.exists_norm_le
  set M : ℝ := |M0| + ∑ j, ‖x j‖ + 1 with hM
  have hMpos : 0 < M := by positivity
  have hxM : ∀ j, ‖x j‖ ≤ M := fun j => by
    have := Finset.single_le_sum (f := fun j => ‖x j‖) (fun j _ => norm_nonneg _) (Finset.mem_univ j)
    linarith [abs_nonneg M0]
  have hyM : ∀ y ∈ K, ‖y‖ ≤ M := fun y hy => by
    have h0 : 0 ≤ ∑ j, ‖x j‖ := Finset.sum_nonneg fun j _ => norm_nonneg _
    linarith [hM0 y hy, le_abs_self M0]
  choose B hB using fun a => hK.exists_bound_of_continuousOn (hwc a).continuousOn
  set C' : ℝ := C * M ^ (m + 1) + (∑ j, |B (Sum.inl j)| * (C * M ^ (m + 1)) + ∑ j, |B (Sum.inr j)| * ((∑ i, |v j i|) * (C * M ^ m))) with hC'
  refine ⟨C', ρ / M, by positivity, fun t ht htρ y hy => ?_⟩
  have htM : t * M < ρ := (lt_div_iff₀ hMpos).1 htρ
  have hsm : ∀ z : Fin d → ℝ, ‖z‖ ≤ M → ‖t • z‖ ≤ t * M := fun z hz => by
    rw [norm_smul, Real.norm_of_nonneg ht.le]; exact mul_le_mul_of_nonneg_left hz ht.le
  have hv : ∀ z : Fin d → ℝ, ‖z‖ ≤ M → ‖φ (t • z) - tayPoly m φ (t • z)‖ ≤ C * M ^ (m + 1) * t ^ (m + 1) := fun z hz => by
    refine (hval _ ((hsm z hz).trans_lt htM)).trans ?_
    calc C * ‖t • z‖ ^ (m + 1) ≤ C * (t * M) ^ (m + 1) := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) (hsm z hz) _) hC
      _ = _ := by rw [mul_pow]; ring
  -- a slope is a combination of the slopes along the inputs
  have hlin : ∀ (f : (Fin d → ℝ) → H), Differentiable ℝ f → ∀ z u : Fin d → ℝ, lineDeriv ℝ f z u = ∑ i, u i • lineDeriv ℝ f z (ax i) := fun f hf z u => by
    have hu : u = ∑ i, u i • ax i := by funext j; simp [ax, Finset.sum_apply, Pi.single_apply]
    rw [(hf z).lineDeriv_eq_fderiv]
    conv_lhs => rw [hu]
    simp only [map_sum, map_smul]
    exact Finset.sum_congr rfl fun i _ => by rw [(hf z).lineDeriv_eq_fderiv]
  have hdφ : Differentiable ℝ φ := hφ.differentiable (by simp)
  have hdq : Differentiable ℝ (tayPoly m φ) := (contDiff_tayPoly (k := 1) m φ).differentiable (by simp)
  have hs : ∀ j, ‖t • (lineDeriv ℝ φ (t • x j) (v j) - lineDeriv ℝ (tayPoly m φ) (t • x j) (v j))‖ ≤ (∑ i, |v j i|) * (C * M ^ m) * t ^ (m + 1) := fun j => by
    rw [hlin φ hdφ, hlin _ hdq, ← Finset.sum_sub_distrib, norm_smul, Real.norm_of_nonneg ht.le]
    have h1 : ‖∑ i, (v j i • lineDeriv ℝ φ (t • x j) (ax i) - v j i • lineDeriv ℝ (tayPoly m φ) (t • x j) (ax i))‖ ≤ ∑ i, |v j i| * (C * (t * M) ^ m) := by
      refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun i _ => ?_)
      rw [← smul_sub, norm_smul, Real.norm_eq_abs]
      exact mul_le_mul_of_nonneg_left ((hslope _ ((hsm _ (hxM j)).trans_lt htM) i).trans
        (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) (hsm _ (hxM j)) _) hC)) (abs_nonneg _)
    calc t * _ ≤ t * ∑ i, |v j i| * (C * (t * M) ^ m) := mul_le_mul_of_nonneg_left h1 ht.le
      _ = _ := by rw [← Finset.sum_mul, mul_pow]; ring
  have hrep : tayPoly m φ (t • y) = ∑ j, w (Sum.inl j) y • tayPoly m φ (t • x j) + ∑ j, w (Sum.inr j) y • (t • lineDeriv ℝ (tayPoly m φ) (t • x j) (v j)) := by
    have hl : ∀ z u, lineDeriv ℝ (tayPoly m φ) z u = ∑ α ∈ shapes d m, slope (mono 1 α) z u • mixedDeriv ax α φ 0 := fun z u => by
      rw [hlin _ hdq]
      have h1 : ∀ i, lineDeriv ℝ (tayPoly m φ) z (ax i) = ∑ α ∈ shapes d m, MvPolynomial.eval z (MvPolynomial.pderiv i (mono 1 α)) • mixedDeriv ax α φ 0 := fun i => by
        have := congrFun (listDeriv_shapes (shapes d m) (fun α => mono 1 α) (fun α => mixedDeriv ax α φ 0) [i]) z
        exact this
      simp only [h1, Finset.smul_sum, smul_smul]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun α _ => by rw [← Finset.sum_smul]; rfl
    simp only [hl]
    unfold tayPoly
    simp only [Finset.smul_sum, smul_smul]
    rw [Finset.sum_comm, Finset.sum_comm (s := (Finset.univ : Finset (Fin n))) (t := shapes d m) (f := fun j α => (w (Sum.inr j) y * (t * slope (mono 1 α) (t • x j) (v j))) • mixedDeriv ax (⇑α) φ 0), ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun α hα => ?_
    rw [← Finset.sum_smul, ← Finset.sum_smul, ← add_smul]
    congr 1
    have := hw (mono t α) (totalDegree_mono t hα) y
    have hsl : ∀ j, slope (mono t α) (x j) (v j) = t * slope (mono 1 α) (t • x j) (v j) := fun j => by
      simp only [slope, eval_pderiv_mono t, Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
    simp only [eval_mono t, hsl] at this
    rw [this]
    congr 1 <;> exact Finset.sum_congr rfl fun j _ => mul_comm _ _
  set u : H := ∑ j, w (Sum.inl j) y • φ (t • x j) + ∑ j, w (Sum.inr j) y • (t • lineDeriv ℝ φ (t • x j) (v j)) with hudef
  have humem : u ∈ Submodule.span ℝ (dataOwn φ (fun j => t • x j) v) :=
    Submodule.add_mem _ (Submodule.sum_mem _ fun j _ => Submodule.smul_mem _ _ (Submodule.subset_span (Or.inl ⟨j, rfl⟩)))
      (Submodule.sum_mem _ fun j _ => Submodule.smul_mem _ _ (Submodule.smul_mem _ _ (Submodule.subset_span (Or.inr ⟨j, rfl⟩))))
  refine (infDist_le_dist_of_mem humem).trans ?_
  have e : φ (t • y) - u = (φ (t • y) - tayPoly m φ (t • y)) - (∑ j, w (Sum.inl j) y • (φ (t • x j) - tayPoly m φ (t • x j)) +
      ∑ j, w (Sum.inr j) y • (t • (lineDeriv ℝ φ (t • x j) (v j) - lineDeriv ℝ (tayPoly m φ) (t • x j) (v j)))) := by
    rw [hrep, hudef]; simp only [smul_sub, Finset.sum_sub_distrib]; abel
  rw [dist_eq_norm, e]
  have hBa : ∀ a, |w a y| ≤ |B a| := fun a => (hB a y hy).trans (le_abs_self _)
  calc _ ≤ C * M ^ (m + 1) * t ^ (m + 1) + (∑ j, |B (Sum.inl j)| * (C * M ^ (m + 1) * t ^ (m + 1)) + ∑ j, |B (Sum.inr j)| * ((∑ i, |v j i|) * (C * M ^ m) * t ^ (m + 1))) := by
        refine (norm_sub_le _ _).trans (add_le_add (hv y (hyM y hy)) ((norm_add_le _ _).trans (add_le_add ?_ ?_)))
        · refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun j _ => ?_)
          rw [norm_smul, Real.norm_eq_abs]; exact mul_le_mul (hBa _) (hv _ (hxM j)) (norm_nonneg _) (abs_nonneg _)
        · refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun j _ => ?_)
          rw [norm_smul, Real.norm_eq_abs]; exact mul_le_mul (hBa _) (hs j) (norm_nonneg _) (abs_nonneg _)
    _ = C' * t ^ (m + 1) := by
        rw [hC', add_mul, add_mul, Finset.sum_mul, Finset.sum_mul]; congr 2 <;> exact Finset.sum_congr rfl fun _ _ => by ring

/-- **One slope per point, own directions: for every `n`.** If `C(m + d, d) ≤ 2 n`, some `n` points with a value and one slope each, along
directions of their own, beat ANY fewer than `C(m + d, d)` numbers, for long length scales. -/
theorem own_direction_worth {m : ℕ} (hcount : (m + d).choose d ≤ 2 * n) {φ : (Fin d → ℝ) → H} (hφ : ContDiff ℝ ((m + 1 : ℕ)) φ)
    (hind : LinearIndependent ℝ fun α : shapes d m => mixedDeriv ax (α.1 : Fin d → ℕ) φ 0)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K) (hKi : (interior K).Nonempty) :
    ∃ x v : Fin n → Fin d → ℝ, (∀ j, x j ∈ interior K) ∧ ∃ t₀ : ℝ, 0 < t₀ ∧ ∀ t, 0 < t → t < t₀ → ∀ (V : Submodule ℝ H) [FiniteDimensional ℝ V],
      finrank ℝ V < (m + d).choose d → ∃ y ∈ K, ∀ z ∈ K,
        infDist (φ (t • z)) (Submodule.span ℝ (dataOwn φ (fun j => t • x j) v) : Set H) < infDist (φ (t • y)) (V : Set H) := by
  obtain ⟨x₀, v, U, hfin, hU, hmem⟩ := exists_own_design (d := d) m n
  have hU0 : U = ⊥ := Submodule.finrank_eq_zero.1 (by omega)
  obtain ⟨c, t1, hc, ht1, hlow⟩ := any_error_ge hφ hind hK hKi
  -- shift and rescale the design into the region
  obtain ⟨b, c', hc', hin⟩ := exists_shrink x₀ hKi
  set x : Fin n → Fin d → ℝ := fun j => b + c' • x₀ j with hxdef
  have hsees : ∀ P : MvPolynomial (Fin d) ℝ, P.totalDegree ≤ m → (∀ j, MvPolynomial.eval (x j) P = 0) → (∀ j, slope P (x j) (v j) = 0) → P = 0 := by
    intro P hP h0 h1
    have hQ : affP b c' P = 0 := by
      have := hmem (affP b c' P) ((deg_affP b c' P).trans hP) (fun j => by rw [eval_affP]; exact h0 j) fun j => by
        have e : slope (affP b c' P) (x₀ j) (v j) = c' * slope P (x j) (v j) := by
          simp only [slope, eval_pderiv_affP, Finset.mul_sum]
          exact Finset.sum_congr rfl fun i _ => by ring
        rw [e, h1 j, mul_zero]
      simpa [hU0] using this
    refine MvPolynomial.funext fun y => ?_
    have := eval_affP b c' P (c'⁻¹ • (y - b))
    rw [hQ, smul_smul, mul_inv_cancel₀ hc'.ne', one_smul, add_sub_cancel] at this
    rw [← this]; simp
  obtain ⟨C, t2, ht2, hup⟩ := own_error_le hφ (x := x) (v := v) hsees hK
  refine ⟨x, v, hin, min (min t1 t2) (c / (|C| + 1)), by positivity, fun t ht htt V _ hV => ?_⟩
  obtain ⟨y, hyK, hy⟩ := hlow t ht (htt.trans_le ((min_le_left _ _).trans (min_le_left _ _))) V (by rwa [card_shapes])
  refine ⟨y, hyK, fun z hz => ?_⟩
  have h1 := hup t ht (htt.trans_le ((min_le_left _ _).trans (min_le_right _ _))) z hz
  have h2 : t * (|C| + 1) < c := (lt_div_iff₀ (by positivity)).1 (htt.trans_le (min_le_right _ _))
  have h3 : 0 < t ^ m := by positivity
  calc _ ≤ C * t ^ (m + 1) := h1
    _ = (t * C) * t ^ m := by ring
    _ < c * t ^ m := mul_lt_mul_of_pos_right (by nlinarith [le_abs_self C]) h3
    _ ≤ _ := hy

end

end DerivativeWorth
