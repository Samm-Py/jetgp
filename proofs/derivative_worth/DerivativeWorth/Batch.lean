import DerivativeWorth.Generic

/-! **Choices made in advance.** Every point observes its value and any derivatives of bounded order; for almost every placement, `N` numbers beat any `(1 - δ) N`, in the limit. -/

open Metric Set Module MeasureTheory

namespace DerivativeWorth

variable {d : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] {B : Matrix (Fin d) (Fin d) ℝ} {φ : (Fin d → ℝ) → H}

/-- A design that decides every polynomial of degree at most `m` beats every space of fewer than `C(m + d, d)` numbers of any kind. -/
lemma beats_of_decides {ι : Type*} [Fintype ι] {l : ι → List (Fin d → ℝ)} {m : ℕ} {x : ι → Fin d → ℝ} (hx : Decides l m x) (hφ : IsGaussian B φ) (hB : IsUnit B.det)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K) (hKi : (interior K).Nonempty) :
    ∃ t₀ : ℝ, 0 < t₀ ∧ ∀ t, 0 < t → t < t₀ → ∀ (W : Submodule ℝ H) [FiniteDimensional ℝ W], finrank ℝ W < (m + d).choose d →
      ∃ y ∈ K, ∀ z ∈ K, infDist (φ (t • z)) (Submodule.span ℝ (dataAny l φ fun q => t • x q) : Set H) < infDist (φ (t • y)) (W : Set H) := by
  obtain ⟨c, t1, hc, ht1, hlow⟩ := any_error_ge (m := m) (hφ.smooth _) (independent_of_matrix hφ.smooth hB hφ.kernel m) hK (pinsDown_of_interior m hKi)
  obtain ⟨C, t2, ht2, hup⟩ := error_any_le hφ.smooth hx hK
  refine ⟨min (min t1 t2) (c / (|C| + 1)), by positivity, fun t ht htt W _ hW => ?_⟩
  obtain ⟨y, hyK, hy⟩ := hlow t ht (htt.trans_le ((min_le_left _ _).trans (min_le_left _ _))) W (by rwa [card_shapes])
  refine ⟨y, hyK, fun z hz => ?_⟩
  have h1 := hup t ht (htt.trans_le ((min_le_left _ _).trans (min_le_right _ _))) z hz
  have h2 : t * (|C| + 1) < c := (lt_div_iff₀ (by positivity)).1 (htt.trans_le (min_le_right _ _))
  have h3 : 0 < t ^ m := by positivity
  calc _ ≤ C * t ^ (m + 1) := h1
    _ = (t * C) * t ^ m := by ring
    _ < c * t ^ m := mul_lt_mul_of_pos_right (by nlinarith [le_abs_self C]) h3
    _ ≤ _ := hy

lemma listDeriv_smul_list (c : ℝ) (l : List (Fin d → ℝ)) {f : (Fin d → ℝ) → H} (hf : ∀ k : ℕ, ContDiff ℝ k f) :
    listDeriv (l.map (c • ·)) f = fun x => c ^ l.length • listDeriv l f x := by
  induction l with
  | nil => simp [listDeriv]
  | cons v l ih =>
    have hd : Differentiable ℝ (listDeriv l f) := (listDeriv_contDiff (n := 1) l (hf _)).differentiable (by simp)
    funext x
    simp only [List.map_cons, listDeriv, List.length_cons]
    rw [ih]
    have h1 : HasLineDerivAt ℝ (fun x => c ^ l.length • listDeriv l f x) (c ^ l.length • (c • lineDeriv ℝ (listDeriv l f) x v)) x (c • v) := by
      have h0 := (hd x).lineDifferentiableAt (v := c • v) |>.hasLineDerivAt
      have e : lineDeriv ℝ (listDeriv l f) x (c • v) = c • lineDeriv ℝ (listDeriv l f) x v := by
        rw [(hd x).lineDeriv_eq_fderiv, (hd x).lineDeriv_eq_fderiv, map_smul]
      rw [e] at h0
      unfold HasLineDerivAt at h0 ⊢
      exact h0.const_smul _
    rw [h1.lineDeriv, pow_succ, mul_smul]

lemma listDeriv_scale (hφ : ∀ k : ℕ, ContDiff ℝ k φ) (ℓ : ℝ) (l : List (Fin d → ℝ)) (x : Fin d → ℝ) :
    listDeriv l (stretch ℓ φ) x = ℓ⁻¹ ^ l.length • listDeriv l φ (ℓ⁻¹ • x) := by
  have h1 := congrFun (listDeriv_comp_linear (ℓ⁻¹ • LinearMap.id) φ l) x
  have h2 := congrFun (listDeriv_smul_list ℓ⁻¹ l hφ) (ℓ⁻¹ • x)
  exact h1.trans h2

/-- The same, in the words of `Defs.lean`: with every length scale stretched by `ℓ`. -/
lemma beats_stretch {n m : ℕ} {V : Fin n → Fin d → Fin d → ℝ} {A : Fin n → Finset (Fin d → ℕ)} {x : Fin n → Fin d → ℝ}
    (hx : Decides (numbers V A) m fun q => x q.1) (hφ : IsGaussian B φ) (hB : IsUnit B.det) {K : Set (Fin d → ℝ)} (hK : IsCompact K) (hKi : (interior K).Nonempty)
    {a : ℝ} (ha : a < ((m + d).choose d : ℝ)) :
    ∃ ℓ₀ : ℝ, 0 < ℓ₀ ∧ ∀ ℓ > ℓ₀, ∀ (k : ℕ) (v : Fin k → H), (k : ℝ) ≤ a → Beats (stretch ℓ φ) K (derivsAt V A (stretch ℓ φ) x) (range v) := by
  classical
  obtain ⟨t₀, ht₀, h⟩ := beats_of_decides hx hφ hB hK hKi
  refine ⟨t₀⁻¹, inv_pos.2 ht₀, fun ℓ hℓ k v hk => ?_⟩
  have hℓ0 : 0 < ℓ := (inv_pos.2 ht₀).trans hℓ
  have : FiniteDimensional ℝ (Submodule.span ℝ (range v)) := FiniteDimensional.span_of_finite ℝ (finite_range v)
  obtain ⟨y, hy, hb⟩ := h ℓ⁻¹ (inv_pos.2 hℓ0) (inv_lt_of_inv_lt₀ ht₀ hℓ) (Submodule.span ℝ (range v)) (by
    have h1 : finrank ℝ (Submodule.span ℝ (range v)) ≤ k := (finrank_range_le_card v).trans (by simp)
    have h2 : (k : ℝ) < ((m + d).choose d : ℝ) := lt_of_le_of_lt hk ha
    exact lt_of_le_of_lt h1 (by exact_mod_cast h2))
  refine ⟨y, hy, fun z hz => ?_⟩
  have hs : Submodule.span ℝ (derivsAt V A (stretch ℓ φ) x) = Submodule.span ℝ (dataAny (numbers V A) φ fun q => ℓ⁻¹ • x q.1) := by
    refine le_antisymm (Submodule.span_le.2 ?_) (Submodule.span_le.2 ?_)
    · rintro _ ⟨j, α, hα, rfl⟩
      rw [listDeriv_scale hφ.smooth]
      exact Submodule.smul_mem _ _ (Submodule.subset_span ⟨⟨j, α, hα⟩, rfl⟩)
    · rintro _ ⟨⟨j, α, hα⟩, rfl⟩
      have := Submodule.smul_mem (Submodule.span ℝ (derivsAt V A (stretch ℓ φ) x)) (ℓ ^ ((times α).map (V j)).length) (Submodule.subset_span ⟨j, α, hα, rfl⟩)
      rw [listDeriv_scale hφ.smooth, smul_smul, ← mul_pow, mul_inv_cancel₀ hℓ0.ne', one_pow, one_smul] at this
      exact this
  unfold sd
  rw [hs]
  exact hb z hz

/-- **`N` numbers, derivatives included, beat any `(1 - δ) N` numbers, in the limit**, for almost every placement. (`worth_any` in `Challenge.lean`.) -/
theorem worth_any_aux.{u} (hd : 0 < d) (p : ℕ) {δ : ℝ} (hδ : 0 < δ) :
    ∃ N₀ : ℕ, ∀ {H : Type u} [NormedAddCommGroup H] [InnerProductSpace ℝ H] {B : Matrix (Fin d) (Fin d) ℝ} {φ : (Fin d → ℝ) → H}, IsGaussian B φ → IsUnit B.det →
      ∀ (n : ℕ) (V : Fin n → Fin d → Fin d → ℝ) (A : Fin n → Finset (Fin d → ℕ)), (∀ j, LinearIndependent ℝ (V j)) → (∀ j, 0 ∈ A j) →
      (∀ j, ∀ α ∈ A j, ∑ i, α i ≤ p) → N₀ ≤ ∑ j, (A j).card → ∀ K : Set (Fin d → ℝ), IsCompact K → (interior K).Nonempty →
      ∀ᵐ x : Fin n → Fin d → ℝ, ∃ ℓ₀ : ℝ, 0 < ℓ₀ ∧ ∀ ℓ > ℓ₀, ∀ (k : ℕ) (v : Fin k → H), (k : ℝ) ≤ (1 - δ) * ∑ j, (A j).card →
        Beats (stretch ℓ φ) K (derivsAt V A (stretch ℓ φ) x) (range v) := by
  classical
  set c := (p + d).choose d - 1 with hc
  obtain ⟨N₀, hN₀⟩ := count_ok hd (c * p) hδ
  refine ⟨N₀, fun hφ hB n V A hV h0 hA hN K hK hKi => ?_⟩
  obtain ⟨m, hm, hq⟩ := hN₀ _ hN
  have hex := exists_decides hd (m := m) (c := c) V A hV h0 hA (fun j => (card_le_choose (hA j)).trans (by omega)) (by rwa [← mul_assoc])
  filter_upwards [ae_decides (k := fun q : Σ j, A j => q.1) hex] with x hx
  exact beats_stretch hx hφ hB hK hKi (by exact_mod_cast hq)

end DerivativeWorth
