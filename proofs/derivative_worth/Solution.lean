import DerivativeWorth.Variance
import DerivativeWorth.FeatureMap
import DerivativeWorth.NextOrder
import DerivativeWorth.AtMost
import DerivativeWorth.Directions
import DerivativeWorth.OwnSlopes
import Mathlib.Algebra.Order.Antidiag.FinsuppEquiv
import Mathlib.Analysis.Calculus.IteratedDeriv.Defs
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

/-! The theorems of `Challenge.lean`, proved. This file only translates the results of the proof modules into the words of `Defs.lean`. -/

open Set Matrix Module Metric

namespace DerivativeWorth

theorem sd_sq {E H : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup H] [InnerProductSpace ℝ H] {ι : Type*} [Fintype ι]
    [DecidableEq ι] (ψ : E → H) (v : ι → H) (y : E) (hG : IsUnit (Matrix.of fun i j => (inner ℝ (v i) (v j) : ℝ)).det) :
    sd ψ (range v) y ^ 2 = inner ℝ (ψ y) (ψ y) -
      (fun i => (inner ℝ (v i) (ψ y) : ℝ)) ⬝ᵥ ((Matrix.of fun i j => (inner ℝ (v i) (v j) : ℝ))⁻¹ *ᵥ fun i => inner ℝ (v i) (ψ y)) :=
  infDist_sq_eq v (ψ y) hG

theorem listDeriv_one_dim {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H] (f : ℝ → H) (k : ℕ) :
    listDeriv (List.replicate k (1 : ℝ)) f = iteratedDeriv k f := by
  induction k with
  | zero => simp [listDeriv]
  | succ k ih =>
    rw [List.replicate_succ, iteratedDeriv_succ, ← ih]
    funext x
    simp only [listDeriv, lineDeriv, smul_eq_mul, mul_one]
    rw [deriv_comp_const_add]; simp

section Always
variable {E H : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup H] [NormedSpace ℝ H] {m n p : ℕ}

lemma mixedDeriv_eq (V : Fin m → E) (α : Fin m → ℕ) (φ : E → H) : mixedDeriv V α φ = listDeriv ((times α).map V) φ := rfl

theorem ceiling {φ : E → H} (hφ : ContDiff ℝ p φ) (V : Fin n → Fin m → E) (A : Fin n → Finset (Fin m → ℕ))
    (hA : ∀ j, IsLowerSet (A j : Set (Fin m → ℕ))) (hp : ∀ j, ∀ α ∈ A j, ∑ i, α i ≤ p) (x : Fin n → E) {K : Set E} (hK : IsCompact K)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ P : Finset E, P.card ≤ ∑ j, (A j).card ∧ ∀ y ∈ K, sd φ (values φ P) y ≤ sd φ (derivsAt V A φ x) y + ε := by

  obtain ⟨P, hP, h⟩ := ceiling_aux hφ V A hA hp x (hK.image hφ.continuous) hε
  exact ⟨P, hP, fun y hy => h _ (mem_image_of_mem φ hy)⟩

theorem next_order {φ : E → H} (hφ : ContDiff ℝ p φ) (V : Fin m → E) (x : Fin n → E) {K : Set E} (hK : IsCompact K) {ε : ℝ} (hε : 0 < ε) :
    ∃ P : Finset E, P.card ≤ n * (m + p - 1).choose p ∧ ∀ y ∈ K,
      sd φ (derivs V (fun α : {α : Fin m → ℕ // ∑ i, α i < p} => times α.1) φ x ∪ values φ P) y ≤
        sd φ (derivs V (fun α : {α : Fin m → ℕ // ∑ i, α i ≤ p} => times α.1) φ x) y + ε := by
  classical
  obtain ⟨P, hP, h⟩ := next_order_aux hφ V x (hK.image hφ.continuous) hε
  have e1 : derivs V (fun α : {α : Fin m → ℕ // ∑ i, α i < p} => times α.1) φ x = lower φ V p x := by
    ext w; constructor
    · rintro ⟨j, a, rfl⟩; exact ⟨j, a.1, a.2, rfl⟩
    · rintro ⟨j, α, hα, rfl⟩; exact ⟨j, ⟨α, hα⟩, rfl⟩
  have e2 : derivs V (fun α : {α : Fin m → ℕ // ∑ i, α i ≤ p} => times α.1) φ x = lower φ V p x ∪ new φ V p x := by
    ext w; constructor
    · rintro ⟨j, a, rfl⟩
      rcases lt_or_eq_of_le a.2 with hlt | heq
      · exact Or.inl ⟨j, a.1, hlt, rfl⟩
      · exact Or.inr ⟨j, a.1, heq, rfl⟩
    · rintro (⟨j, α, hα, rfl⟩ | ⟨j, α, hα, rfl⟩)
      · exact ⟨j, ⟨α, hα.le⟩, rfl⟩
      · exact ⟨j, ⟨α, hα.le⟩, rfl⟩
  have hcard : numNew m p = (m + p - 1).choose p := by
    unfold numNew
    have h1 : (Finset.piAntidiag (Finset.univ : Finset (Fin m)) p).card = ((Finset.univ : Finset (Fin m)).finsuppAntidiag p).card := by
      refine Finset.card_bij (fun α _ => Finsupp.equivFunOnFinite.symm α) (fun α hα => ?_) (fun α _ β _ h => Finsupp.equivFunOnFinite.symm.injective h) fun β hβ => ⟨β, ?_, by ext; simp⟩
      · simp only [Finset.mem_piAntidiag] at hα
        simp only [Finset.mem_finsuppAntidiag]
        exact ⟨by simpa using hα.1, Finset.subset_univ _⟩
      · simp only [Finset.mem_finsuppAntidiag] at hβ
        simp only [Finset.mem_piAntidiag]
        exact ⟨by simpa using hβ.1, fun _ _ => Finset.mem_univ _⟩
    rw [h1, Finset.card_finsuppAntidiag_nat_eq_choose, Finset.card_univ, Fintype.card_fin]
  rw [hcard] at hP
  exact ⟨P, hP, fun y hy => by rw [e1, e2]; exact h _ (mem_image_of_mem φ hy)⟩

end Always

section Limit
variable {d : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] {B : Matrix (Fin d) (Fin d) ℝ} {φ : (Fin d → ℝ) → H}
  {V : Fin d → Fin d → ℝ}

lemma listDeriv_smul_dirs (c : ℝ) (l : List (Fin d → ℝ)) {f : (Fin d → ℝ) → H} (hf : ∀ k : ℕ, ContDiff ℝ k f) :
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

/-- Stretching the length scales by `ℓ` and scaling the points by `1 / ℓ` observe the same things. -/
lemma span_derivs_stretch {κ : Type*} {n : ℕ} (V : Fin d → Fin d → ℝ) (L : κ → List (Fin d)) (hφ : ∀ k : ℕ, ContDiff ℝ k φ) {ℓ : ℝ} (hℓ : 0 < ℓ) (x : Fin n → Fin d → ℝ) :
    Submodule.span ℝ (derivs V L (stretch ℓ φ) x) = Submodule.span ℝ (dataV V L φ fun j => ℓ⁻¹ • x j) := by
  have key : ∀ j a, listDeriv ((L a).map V) (stretch ℓ φ) (x j) = (ℓ⁻¹) ^ (L a).length • listDeriv ((L a).map V) φ (ℓ⁻¹ • x j) := fun j a => by
    have h1 := congrFun (listDeriv_comp_linear (ℓ⁻¹ • LinearMap.id) φ ((L a).map V)) (x j)
    have h2 := congrFun (listDeriv_smul_dirs ℓ⁻¹ ((L a).map V) hφ) (ℓ⁻¹ • x j)
    rw [List.length_map] at h2
    rw [← h2]; exact h1
  have hne : ∀ k : ℕ, (ℓ⁻¹) ^ k ≠ 0 := fun k => pow_ne_zero _ (inv_ne_zero hℓ.ne')
  refine le_antisymm (Submodule.span_le.2 ?_) (Submodule.span_le.2 ?_)
  · rintro _ ⟨j, a, rfl⟩
    rw [key]; exact Submodule.smul_mem _ _ (Submodule.subset_span ⟨j, a, rfl⟩)
  · rintro _ ⟨j, a, rfl⟩
    have := Submodule.smul_mem _ ((ℓ⁻¹) ^ (L a).length)⁻¹ (Submodule.subset_span (s := derivs V L (stretch ℓ φ) x) ⟨j, a, rfl⟩)
    rwa [key, smul_smul, inv_mul_cancel₀ (hne _), one_smul] at this

lemma worth_of_deadEven {κ : Type*} {L : κ → List (Fin d)} {r : ℕ} (hφ : ∀ k : ℕ, ContDiff ℝ k φ) (h : DeadEven V L r φ) : WorthAtLeast V L r φ := by
  classical
  intro K hK hKi δ hδ
  obtain ⟨N, hN⟩ := h K hK hKi δ hδ
  refine ⟨N, fun n hn => ?_⟩
  obtain ⟨x, hxK, t₀, ht₀, hx⟩ := hN n hn
  refine ⟨x, hxK, t₀⁻¹, inv_pos.2 ht₀, fun ℓ hℓ P hP => ?_⟩
  have hℓ0 : 0 < ℓ := (inv_pos.2 ht₀).trans hℓ
  obtain ⟨y, hy, hb⟩ := hx ℓ⁻¹ (inv_pos.2 hℓ0) (inv_lt_of_inv_lt₀ ht₀ hℓ) (P.image (ℓ⁻¹ • ·)) (le_trans (by exact_mod_cast Finset.card_image_le) hP)
  refine ⟨y, hy, fun z hz => ?_⟩
  have e : values (stretch ℓ φ) P = φ '' ((P.image (ℓ⁻¹ • ·) : Finset (Fin d → ℝ)) : Set (Fin d → ℝ)) := by
    unfold values stretch; ext w; simp
  unfold sd
  rw [span_derivs_stretch V L hφ hℓ0, e]
  exact hb z hz

theorem exists_isGaussian {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ) :
    ∃ (H : Type) (_ : NormedAddCommGroup H) (_ : InnerProductSpace ℝ H) (φ : (Fin d → ℝ) → H), IsGaussian B φ :=
  let ⟨φ, h⟩ := exists_isGaussian_aux B
  ⟨Fock d, inferInstance, inferInstance, φ, h⟩

theorem worth_at_most (hd : 0 < d) (hφ : IsGaussian B φ) (hB : IsUnit B.det) {K : Set (Fin d → ℝ)} (hK : IsCompact K) (hKi : (interior K).Nonempty)
    {δ : ℝ} (hδ : 0 < δ) :
    ∃ N : ℕ, ∀ n ≥ N, ∃ P : Finset (Fin d → ℝ), (P.card : ℝ) ≤ (1 + δ) * n ∧ (∀ p ∈ P, p ∈ interior K) ∧ ∃ ℓ₀ : ℝ, 0 < ℓ₀ ∧ ∀ ℓ > ℓ₀, ∀ v : Fin n → H,
      Beats (stretch ℓ φ) K (values (stretch ℓ φ) P) (range v) := by
  classical
  obtain ⟨N₀, hN₀⟩ := plain_beats hd hφ hB hK hKi (δ := δ / (2 * (1 + δ))) (by positivity)
  refine ⟨max N₀ ⌈2 / δ⌉₊, fun n hn => ?_⟩
  have hn1 : 2 / δ ≤ n := (Nat.le_ceil _).trans (by exact_mod_cast (le_max_right _ _).trans hn)
  have hn2 : 2 ≤ δ * n := by rw [div_le_iff₀ hδ] at hn1; linarith
  -- the number of plain runs
  set q := ⌊(1 + δ) * n⌋₊ with hq
  have hq1 : (q : ℝ) ≤ (1 + δ) * n := Nat.floor_le (by positivity)
  have hq2 : (1 + δ) * n < q + 1 := Nat.lt_floor_add_one _
  have hnq : n ≤ q := Nat.le_floor (by nlinarith)
  obtain ⟨x, hxK, t₀, ht₀, hx⟩ := hN₀ q (((le_max_left _ _).trans hn).trans hnq)
  refine ⟨Finset.univ.image x, ?_, ?_, t₀⁻¹, inv_pos.2 ht₀, fun ℓ hℓ v => ?_⟩
  · refine le_trans ?_ hq1
    have := Finset.card_image_le (s := Finset.univ) (f := x)
    rw [Finset.card_univ, Fintype.card_fin] at this
    exact_mod_cast this
  · intro p hp
    obtain ⟨j, -, rfl⟩ := Finset.mem_image.1 hp
    exact hxK j
  have hℓ0 : 0 < ℓ := (inv_pos.2 ht₀).trans hℓ
  have : FiniteDimensional ℝ (Submodule.span ℝ (range v)) := FiniteDimensional.span_of_finite ℝ (finite_range v)
  have hdim : (finrank ℝ (Submodule.span ℝ (range v)) : ℝ) ≤ (1 - δ / (2 * (1 + δ))) * q := by
    have h1 : finrank ℝ (Submodule.span ℝ (range v)) ≤ n := (finrank_range_le_card v).trans (by simp)
    have h2 : (n : ℝ) ≤ (1 - δ / (2 * (1 + δ))) * q := by
      have e : 1 - δ / (2 * (1 + δ)) = (2 + δ) / (2 * (1 + δ)) := by field_simp; ring
      rw [e, div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
      nlinarith
    exact le_trans (by exact_mod_cast h1) h2
  obtain ⟨y, hy, hb⟩ := hx ℓ⁻¹ (inv_pos.2 hℓ0) (inv_lt_of_inv_lt₀ ht₀ hℓ) (Submodule.span ℝ (range v)) hdim
  refine ⟨y, hy, fun z hz => ?_⟩
  have e : values (stretch ℓ φ) (Finset.univ.image x) = dataL (slopes (∅ : Finset (Fin d))) φ fun j => ℓ⁻¹ • x j := by
    ext w; constructor
    · rintro ⟨p, hp, rfl⟩
      obtain ⟨j, -, rfl⟩ := Finset.mem_image.1 (Finset.mem_coe.1 hp)
      exact ⟨j, none, rfl⟩
    · rintro ⟨j, a, rfl⟩
      rcases a with _ | i
      · exact ⟨x j, by simp, rfl⟩
      · exact absurd i.2 (Finset.notMem_empty _)
  unfold sd
  rw [e]
  exact hb z hz

theorem worth_first (hd : 0 < d) (hφ : IsGaussian B φ) (hB : IsUnit B.det) (hV : LinearIndependent ℝ V) (J : Finset (Fin d)) :
    WorthAtLeast V (slopes J) (J.card + 1) φ :=
  worth_of_deadEven hφ.smooth (worth_first_aux hd hφ.smooth hB hφ.kernel hV J)

theorem worth_one (hφ : IsGaussian B φ) (hB : IsUnit B.det) (hV : LinearIndependent ℝ V) (p : ℕ) (i : Fin d) :
    WorthAtLeast V (alongOne p i) (p + 1) φ :=
  worth_of_deadEven hφ.smooth (worth_one_aux hφ.smooth hB hφ.kernel hV p i)

theorem worth_two (hφ : IsGaussian B φ) (hB : IsUnit B.det) (hV : LinearIndependent ℝ V) (p : ℕ) {i₀ i₁ : Fin d} (h : i₀ ≠ i₁) :
    WorthAtLeast V (alongTwo p i₀ i₁) ((p + 2).choose 2) φ :=
  worth_of_deadEven hφ.smooth (worth_two_aux hφ.smooth hB hφ.kernel hV p h)

theorem worth_own_slopes {n m : ℕ} (hcount : (m + d).choose d ≤ 2 * n) (hφ : IsGaussian B φ) (hB : IsUnit B.det) {K : Set (Fin d → ℝ)}
    (hK : IsCompact K) (hKi : (interior K).Nonempty) :
    ∃ x v : Fin n → Fin d → ℝ, (∀ j, x j ∈ interior K) ∧ ∃ ℓ₀ : ℝ, 0 < ℓ₀ ∧ ∀ ℓ > ℓ₀, ∀ P : Finset (Fin d → ℝ), P.card < (m + d).choose d →
      Beats (stretch ℓ φ) K (ownSlopes (stretch ℓ φ) x v) (values (stretch ℓ φ) P) := by
  classical
  obtain ⟨x, v, hin, t₀, ht₀, h⟩ := own_direction_worth hcount (hφ.smooth _) (independent_of_matrix hφ.smooth hB hφ.kernel m) hK hKi
  refine ⟨x, v, hin, t₀⁻¹, inv_pos.2 ht₀, fun ℓ hℓ P hP => ?_⟩
  have hℓ0 : 0 < ℓ := (inv_pos.2 ht₀).trans hℓ
  have e : values (stretch ℓ φ) P = (P.image (stretch ℓ φ) : Finset H) := by simp [values]
  have : FiniteDimensional ℝ (Submodule.span ℝ (values (stretch ℓ φ) P)) := by rw [e]; exact FiniteDimensional.span_finset ℝ _
  obtain ⟨y, hy, hb⟩ := h ℓ⁻¹ (inv_pos.2 hℓ0) (inv_lt_of_inv_lt₀ ht₀ hℓ) (Submodule.span ℝ (values (stretch ℓ φ) P))
    (lt_of_le_of_lt (by rw [e]; exact (finrank_span_finset_le_card _).trans Finset.card_image_le) hP)
  refine ⟨y, hy, fun z hz => ?_⟩
  have hs : Submodule.span ℝ (ownSlopes (stretch ℓ φ) x v) = Submodule.span ℝ (dataOwn φ (fun j => ℓ⁻¹ • x j) v) := by
    have key : ∀ j, lineDeriv ℝ (stretch ℓ φ) (x j) (v j) = ℓ⁻¹ • lineDeriv ℝ φ (ℓ⁻¹ • x j) (v j) := fun j => by
      have h1 := congrFun (listDeriv_comp_linear (ℓ⁻¹ • LinearMap.id) φ [v j]) (x j)
      have h2 := congrFun (listDeriv_smul_dirs ℓ⁻¹ [v j] hφ.smooth) (ℓ⁻¹ • x j)
      simp only [List.length_singleton, pow_one] at h2
      have h3 := h1.trans h2
      exact h3
    refine le_antisymm (Submodule.span_le.2 ?_) (Submodule.span_le.2 ?_)
    · rintro _ (⟨j, rfl⟩ | ⟨j, rfl⟩)
      · exact Submodule.subset_span (Or.inl ⟨j, rfl⟩)
      · rw [key]; exact Submodule.smul_mem _ _ (Submodule.subset_span (Or.inr ⟨j, rfl⟩))
    · rintro _ (⟨j, rfl⟩ | ⟨j, rfl⟩)
      · exact Submodule.subset_span (Or.inl ⟨j, rfl⟩)
      · have := Submodule.smul_mem _ ℓ (Submodule.subset_span (s := ownSlopes (stretch ℓ φ) x v) (Or.inr ⟨j, rfl⟩))
        rwa [key, smul_smul, mul_inv_cancel₀ hℓ0.ne', one_smul] at this
  unfold sd
  rw [hs]
  exact hb z hz

end Limit

end DerivativeWorth
