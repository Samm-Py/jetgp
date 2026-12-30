import DerivativeWorth.Loop

/-! The rule does not only allow values: a loop whose second number is a slope. -/

open Metric Filter Topology Set Module Matrix

namespace DerivativeWorth

variable {d : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] {B : Matrix (Fin d) (Fin d) ℝ} {φ : (Fin d → ℝ) → H}

lemma norm_gauss (hφ : IsGaussian B φ) (x : Fin d → ℝ) : ‖φ x‖ = 1 := by
  have h := hφ.kernel x x
  rw [real_inner_self_eq_norm_sq] at h
  simp only [sub_self, Matrix.mulVec_zero, dotProduct_zero, neg_zero, zero_div, Real.exp_zero] at h
  nlinarith [norm_nonneg (φ x), sq_nonneg (‖φ x‖ - 1)]

omit [NormedAddCommGroup H] [InnerProductSpace ℝ H] in
lemma earlier_zero {n : ℕ} (v : Fin (n + 1) → H) : earlier v 0 = ∅ := by
  unfold earlier
  rw [Set.image_eq_empty]
  ext i; simp

/-- A curve `g` with `⟪g t, g s⟫ = exp (-a (t - s)² / 2)`: its velocity at 0 is orthogonal to `g 0` and has squared length `a`. -/
lemma velocity {g : ℝ → H} {w : H} {a : ℝ} (hg : ∀ t s, inner ℝ (g t) (g s) = Real.exp (-(a * (t - s) ^ 2) / 2)) (hw : HasDerivAt g w 0) :
    inner ℝ (g 0) w = (0:ℝ) ∧ inner ℝ w w = a := by
  have hexp : ∀ t : ℝ, HasDerivAt (fun s : ℝ => Real.exp (-(a * (t - s) ^ 2) / 2)) (a * t * Real.exp (-(a * t ^ 2) / 2)) 0 := fun t => by
    have h1 : HasDerivAt (fun s : ℝ => t - s) (-1) 0 := by simpa using (hasDerivAt_id (0:ℝ)).const_sub t
    have h2 := (((h1.pow 2).const_mul a).neg.div_const 2).exp
    convert h2 using 1
    simp; ring
  have h1 : ∀ t : ℝ, inner ℝ (g t) w = a * t * Real.exp (-(a * t ^ 2) / 2) := fun t => by
    have h2 : HasDerivAt (fun s : ℝ => (inner ℝ (g t) (g s) : ℝ)) (inner ℝ (g t) w) 0 := by
      simpa using (hasDerivAt_const (0:ℝ) (g t)).inner ℝ hw
    simp only [hg] at h2
    exact h2.unique (hexp t)
  refine ⟨by rw [h1]; simp, ?_⟩
  have h3 : HasDerivAt (fun t : ℝ => (inner ℝ (g t) w : ℝ)) (inner ℝ w w) 0 := by
    simpa using hw.inner ℝ (hasDerivAt_const (0:ℝ) w)
  simp only [h1] at h3
  have h4 : HasDerivAt (fun t : ℝ => a * t * Real.exp (-(a * t ^ 2) / 2)) a 0 := by
    have h5 : HasDerivAt (fun t : ℝ => a * t) a 0 := by simpa using (hasDerivAt_id (0:ℝ)).const_mul a
    have h6 : HasDerivAt (fun t : ℝ => -(a * t ^ 2) / 2) 0 0 := by
      have := ((((hasDerivAt_id (0:ℝ)).pow 2).const_mul a).neg.div_const 2)
      simpa using this
    have := h5.fun_mul h6.exp
    simpa using this
  exact h3.unique h4

/-- **Loops with slopes follow the rule too.** The value at `x₀`, then the slope at `x₀` along `e`, then on to any length: at every length scale, as long as
`γ |B (y - x₀)| ≤ |B e|` for the check points `y`. (With one common length scale: no check point is farther from `x₀` than `|e| / γ`.) -/
theorem loop_with_slope_aux (hφ : IsGaussian B φ) {K G : Set (Fin d → ℝ)} (hG : IsCompact G) (hGn : G.Nonempty) (hGK : G ⊆ K) {x₀ e : Fin d → ℝ} (hx₀ : x₀ ∈ K) (he : ‖e‖ ≤ 1) {p : ℕ} (hp : 1 ≤ p)
    {γ : ℝ} (hγ : γ ≤ 1) (hGe : ∀ y ∈ G, γ ^ 2 * ((B *ᵥ (y - x₀)) ⬝ᵥ (B *ᵥ (y - x₀))) ≤ (B *ᵥ e) ⬝ᵥ (B *ᵥ e)) {ℓ : ℝ} (hℓ : 0 < ℓ) (n : ℕ) :
    ∃ v : Fin (n + 2) → H, (∀ j, v j ∈ Offer (stretch ℓ φ) K p) ∧ BuysUncertain γ (stretch ℓ φ) G v ∧ v 0 = stretch ℓ φ x₀ ∧ v 1 = listDeriv [e] (stretch ℓ φ) x₀ := by
  set ψ := stretch ℓ φ with hψ
  have hψs : ∀ k : ℕ, ContDiff ℝ k ψ := fun k => (hφ.smooth k).comp (contDiff_const_smul ℓ⁻¹)
  have hker : ∀ x y, inner ℝ (ψ x) (ψ y) = Real.exp (-(ℓ⁻¹ ^ 2 * ((B *ᵥ (x - y)) ⬝ᵥ (B *ᵥ (x - y)))) / 2) := fun x y => by
    simp only [hψ, stretch, hφ.kernel, ← smul_sub, Matrix.mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]
    congr 2; ring
  have hψ1 : ∀ x, ‖ψ x‖ = 1 := fun x => norm_gauss hφ _
  set w := listDeriv [e] ψ x₀ with hw
  have hd : HasDerivAt (fun t : ℝ => ψ (x₀ + t • e)) w 0 :=
    (((hψs 1).differentiable (by simp)) x₀).lineDifferentiableAt.hasLineDerivAt
  obtain ⟨h0, h1⟩ := velocity (a := ℓ⁻¹ ^ 2 * ((B *ᵥ e) ⬝ᵥ (B *ᵥ e))) (fun t s => by
    rw [hker]; congr 2
    rw [show x₀ + t • e - (x₀ + s • e) = (t - s) • e by module]
    simp only [Matrix.mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]; ring) hd
  simp only [zero_smul, add_zero] at h0
  -- the slope is untouched by the value
  have hslope : infDist w (Submodule.span ℝ {ψ x₀} : Set H) = ‖w‖ := by
    refine le_antisymm (by simpa using infDist_le_dist_of_mem (x := w) (Submodule.zero_mem (Submodule.span ℝ {ψ x₀}))) ?_
    refine (le_infDist (Submodule.nonempty _)).2 fun z hz => ?_
    obtain ⟨c, rfl⟩ := Submodule.mem_span_singleton.1 hz
    rw [dist_eq_norm]
    refine le_of_sq_le_sq ?_ (norm_nonneg _)
    rw [norm_sub_sq_real, real_inner_smul_right, real_inner_comm, h0]
    nlinarith [sq_nonneg ‖c • ψ x₀‖]
  -- the values are known better than that
  have hval : ∀ y ∈ G, γ * sd ψ {ψ x₀} y ≤ ‖w‖ := fun y hy => by
    set k : ℝ := inner ℝ (ψ y) (ψ x₀) with hk
    have h2 : sd ψ {ψ x₀} y ≤ ‖ψ y - k • ψ x₀‖ := by
      rw [← dist_eq_norm]; exact infDist_le_dist_of_mem (Submodule.smul_mem _ _ (Submodule.mem_span_singleton_self _))
    have h3 : ‖ψ y - k • ψ x₀‖ ^ 2 = 1 - k ^ 2 := by
      rw [norm_sub_sq_real, real_inner_smul_right, ← hk, norm_smul, hψ1, hψ1, Real.norm_eq_abs, mul_one, sq_abs]; ring
    have h4 : 1 - k ^ 2 ≤ ℓ⁻¹ ^ 2 * ((B *ᵥ (y - x₀)) ⬝ᵥ (B *ᵥ (y - x₀))) := by
      rw [hk, hker, ← Real.exp_nat_mul]
      have := Real.add_one_le_exp (((2:ℕ):ℝ) * (-(ℓ⁻¹ ^ 2 * ((B *ᵥ (y - x₀)) ⬝ᵥ (B *ᵥ (y - x₀)))) / 2))
      push_cast at this ⊢; linarith
    refine le_of_sq_le_sq ?_ (norm_nonneg _)
    rw [← real_inner_self_eq_norm_sq w, h1, mul_pow]
    have h5 : sd ψ {ψ x₀} y ^ 2 ≤ 1 - k ^ 2 := by rw [← h3]; exact pow_le_pow_left₀ infDist_nonneg h2 2
    calc γ ^ 2 * sd ψ {ψ x₀} y ^ 2 ≤ γ ^ 2 * (ℓ⁻¹ ^ 2 * ((B *ᵥ (y - x₀)) ⬝ᵥ (B *ᵥ (y - x₀)))) := mul_le_mul_of_nonneg_left (h5.trans h4) (by positivity)
      _ = ℓ⁻¹ ^ 2 * (γ ^ 2 * ((B *ᵥ (y - x₀)) ⬝ᵥ (B *ᵥ (y - x₀)))) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (hGe y hy) (by positivity)
  induction n with
  | zero =>
    refine ⟨![ψ x₀, w], fun j => ?_, fun j y hy => ?_, rfl, rfl⟩
    · fin_cases j
      · exact ⟨x₀, hx₀, [], by simp, by simp, rfl⟩
      · exact ⟨x₀, hx₀, [e], by simpa using hp, by simpa using he, rfl⟩
    · fin_cases j
      · have e0 : earlier ![ψ x₀, w] (0 : Fin 2) = ∅ := earlier_zero _
        change γ * sd ψ (earlier ![ψ x₀, w] (0 : Fin 2)) y ≤ infDist (ψ x₀) (Submodule.span ℝ (earlier ![ψ x₀, w] (0 : Fin 2)) : Set H)
        rw [e0]
        simp only [sd, Submodule.span_empty, Submodule.bot_coe, infDist_singleton, dist_zero_right, hψ1]; linarith
      · have e1 : earlier ![ψ x₀, w] (1 : Fin 2) = {ψ x₀} := by
          ext z; constructor
          · rintro ⟨i, hi, rfl⟩
            have : i = 0 := by
              have hi' : i.1 < 1 := hi
              exact Fin.ext (by simpa using hi')
            subst this; rfl
          · rintro rfl; exact ⟨0, by simp, rfl⟩
        change γ * sd ψ (earlier ![ψ x₀, w] (1 : Fin 2)) y ≤ infDist w (Submodule.span ℝ (earlier ![ψ x₀, w] (1 : Fin 2)) : Set H)
        rw [e1, hslope]; exact hval y hy
  | succ n ih =>
    obtain ⟨v, hv, hb, hv0, hv1⟩ := ih
    obtain ⟨z, hz, h⟩ := rule_continues_aux ((hψs 0).continuous) hG hGn hγ hb
    refine ⟨_, fun j => ?_, h, ?_, ?_⟩
    · refine Fin.lastCases ?_ (fun i => ?_) j
      · rw [Fin.snoc_last]; exact ⟨z, hGK hz, [], by simp, by simp, rfl⟩
      · rw [Fin.snoc_castSucc]; exact hv i
    · rw [← hv0]; exact Fin.snoc_castSucc (α := fun _ => H) (ψ z) v 0
    · rw [← hv1]; exact Fin.snoc_castSucc (α := fun _ => H) (ψ z) v 1

end DerivativeWorth
