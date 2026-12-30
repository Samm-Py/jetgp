import DerivativeWorth
import Mathlib.Algebra.Order.Antidiag.FinsuppEquiv
import Mathlib.Analysis.Calculus.IteratedDeriv.Defs
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

/-! The theorems of `Challenge.lean`, proved. This file only translates the results of the proof modules into the words of `Defs.lean`.
Two of them, `pinsDown_grid` and `pinsDown_of_interior`, are proved in `DerivativeWorth/LowerBound.lean`. -/

open Set Matrix Module Metric MeasureTheory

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
variable {d : ℕ}
theorem exists_isGaussian {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ) :
    ∃ (H : Type) (_ : NormedAddCommGroup H) (_ : InnerProductSpace ℝ H) (φ : (Fin d → ℝ) → H), IsGaussian B φ :=
  let ⟨φ, h⟩ := exists_isGaussian_aux B
  ⟨Fock d, inferInstance, inferInstance, φ, h⟩

theorem worth_any.{u} (hd : 0 < d) (p : ℕ) {δ : ℝ} (hδ : 0 < δ) :
    ∃ N₀ : ℕ, ∀ {H : Type u} [NormedAddCommGroup H] [InnerProductSpace ℝ H] {B : Matrix (Fin d) (Fin d) ℝ} {φ : (Fin d → ℝ) → H}, IsGaussian B φ → IsUnit B.det →
      ∀ (n : ℕ) (V : Fin n → Fin d → Fin d → ℝ) (A : Fin n → Finset (Fin d → ℕ)), (∀ j, LinearIndependent ℝ (V j)) → (∀ j, 0 ∈ A j) →
      (∀ j, ∀ α ∈ A j, ∑ i, α i ≤ p) → N₀ ≤ ∑ j, (A j).card → ∀ K : Set (Fin d → ℝ), IsCompact K → (interior K).Nonempty →
      ∀ᵐ x : Fin n → Fin d → ℝ, ∃ ℓ₀ : ℝ, 0 < ℓ₀ ∧ ∀ ℓ > ℓ₀, ∀ (k : ℕ) (v : Fin k → H), (k : ℝ) ≤ (1 - δ) * ∑ j, (A j).card →
        Beats (stretch ℓ φ) K (derivsAt V A (stretch ℓ φ) x) (range v) := by
  exact worth_any_aux hd p hδ

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] {B : Matrix (Fin d) (Fin d) ℝ} {φ : (Fin d → ℝ) → H}

theorem worth_uncertain (hφ : IsGaussian B φ) (hB : IsUnit B.det) {K G : Set (Fin d → ℝ)} (hK : IsCompact K) (hG : IsCompact G) (hGK : G ⊆ K) (m p : ℕ)
    (hpin : PinsDown m G) {γ : ℝ} (hγ : 0 < γ) :
    ∃ ℓ₀ : ℝ, 0 < ℓ₀ ∧ ∀ ℓ > ℓ₀, ∀ (n : ℕ) (v : Fin n → H), (m + d).choose d ≤ n → (∀ j, v j ∈ Offer (stretch ℓ φ) K p) → BuysUncertain γ (stretch ℓ φ) G v →
      ∀ (k : ℕ) (u : Fin k → H), k < (m + d).choose d → Beats (stretch ℓ φ) K (range v) (range u) :=
  worth_uncertain_aux hφ hB hK hG hGK m p hpin hγ

theorem rule_continues {ψ : (Fin d → ℝ) → H} (hψ : Continuous ψ) {G : Set (Fin d → ℝ)} (hG : IsCompact G) (hGn : G.Nonempty) {γ : ℝ} (hγ : γ ≤ 1) {n : ℕ} {v : Fin n → H}
    (hv : BuysUncertain γ ψ G v) : ∃ z ∈ G, BuysUncertain γ ψ G (Fin.snoc v (ψ z) : Fin (n + 1) → H) :=
  rule_continues_aux hψ hG hGn hγ hv

theorem exists_loop {ψ : (Fin d → ℝ) → H} (hψ : Continuous ψ) {K G : Set (Fin d → ℝ)} (hG : IsCompact G) (hGn : G.Nonempty) (hGK : G ⊆ K) {γ : ℝ} (hγ : γ ≤ 1)
    (p n : ℕ) : ∃ v : Fin n → H, (∀ j, v j ∈ Offer ψ K p) ∧ BuysUncertain γ ψ G v :=
  exists_loop_aux hψ hG hGn hGK hγ p n

theorem loop_with_slope (hφ : IsGaussian B φ) {K G : Set (Fin d → ℝ)} (hG : IsCompact G) (hGn : G.Nonempty) (hGK : G ⊆ K) {x₀ e : Fin d → ℝ} (hx₀ : x₀ ∈ K) (he : ‖e‖ ≤ 1) {p : ℕ} (hp : 1 ≤ p)
    {γ : ℝ} (hγ : γ ≤ 1) (hGe : ∀ y ∈ G, γ ^ 2 * ((B *ᵥ (y - x₀)) ⬝ᵥ (B *ᵥ (y - x₀))) ≤ (B *ᵥ e) ⬝ᵥ (B *ᵥ e)) {ℓ : ℝ} (hℓ : 0 < ℓ) (n : ℕ) :
    ∃ v : Fin (n + 2) → H, (∀ j, v j ∈ Offer (stretch ℓ φ) K p) ∧ BuysUncertain γ (stretch ℓ φ) G v ∧ v 0 = stretch ℓ φ x₀ ∧ v 1 = listDeriv [e] (stretch ℓ φ) x₀ :=
  loop_with_slope_aux hφ hG hGn hGK hx₀ he hp hγ hGe hℓ n

end Limit

end DerivativeWorth
