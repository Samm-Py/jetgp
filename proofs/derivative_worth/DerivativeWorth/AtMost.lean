import DerivativeWorth.Directions

/-! In the limit, a few more than `n` plain runs beat any `n` numbers. -/

open Metric Set Module Matrix

namespace DerivativeWorth

variable {d : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] {B : Matrix (Fin d) (Fin d) ℝ} {φ : (Fin d → ℝ) → H}

/-- `n` well placed plain runs beat every space of at most `(1 - δ) n` numbers of ANY kind. -/
lemma plain_beats (hd : 0 < d) (hφ : IsGaussian B φ) (hB : IsUnit B.det) {K : Set (Fin d → ℝ)} (hK : IsCompact K)
    (hKi : (interior K).Nonempty) {δ : ℝ} (hδ : 0 < δ) :
    ∃ N₀ : ℕ, ∀ n ≥ N₀, ∃ x : Fin n → Fin d → ℝ, (∀ j, x j ∈ interior K) ∧ ∃ t₀ : ℝ, 0 < t₀ ∧ ∀ t, 0 < t → t < t₀ → ∀ (W : Submodule ℝ H) [FiniteDimensional ℝ W],
      (finrank ℝ W : ℝ) ≤ (1 - δ) * n → ∃ y ∈ K, ∀ z ∈ K,
        infDist (φ (t • z)) (Submodule.span ℝ (dataL (slopes (∅ : Finset (Fin d))) φ fun j => t • x j) : Set H) < infDist (φ (t • y)) (W : Set H) := by
  classical
  obtain ⟨N, hN, hcell⟩ := hasCell_first (∅ : Finset (Fin d))
  have hw : wtL (slopes (∅ : Finset (Fin d))) = wFirst ∅ := by
    funext a α
    rcases a with _ | i
    · simp [wtL, slopes, wFirst]
    · exact absurd i.2 (Finset.notMem_empty _)
  have hc : Fintype.card (Option (∅ : Finset (Fin d))) = 1 := by simp
  obtain ⟨N₀, hN₀⟩ := efficient hd (κ := Option (∅ : Finset (Fin d))) (L := slopes ∅) (Q := fun i => if i ∈ (∅ : Finset (Fin d)) then ((∅ : Finset (Fin d)).card + 1).factorial else 1)
    (fun i => by simp) (by rw [hc]; exact hN) (by rw [hw]; exact hcell) ⟨none, rfl⟩ hδ
  refine ⟨N₀, fun n hn => ?_⟩
  obtain ⟨m, ⟨x₀, hx₀⟩, hq⟩ := hN₀ n hn
  obtain ⟨x, hxK, hx⟩ := sees_in hx₀ hKi
  obtain ⟨c, t1, hc', ht1, hlow⟩ := any_error_ge (m := m) (hφ.smooth _) (independent_of_matrix hφ.smooth hB hφ.kernel m) hK hKi
  obtain ⟨C, t2, ht2, hup⟩ := data_error_le hφ.smooth hx hK
  refine ⟨x, hxK, min (min t1 t2) (c / (|C| + 1)), by positivity, fun t ht htt W _ hW => ?_⟩
  obtain ⟨y, hyK, hy⟩ := hlow t ht (htt.trans_le ((min_le_left _ _).trans (min_le_left _ _))) W (by
    rw [card_shapes]; exact hq _ (by rw [hc]; simpa using hW))
  refine ⟨y, hyK, fun z hz => ?_⟩
  have h1 := hup t ht (htt.trans_le ((min_le_left _ _).trans (min_le_right _ _))) z hz
  have h2 : t * (|C| + 1) < c := (lt_div_iff₀ (by positivity)).1 (htt.trans_le (min_le_right _ _))
  have h3 : 0 < t ^ m := by positivity
  calc _ ≤ C * t ^ (m + 1) := h1
    _ = (t * C) * t ^ m := by ring
    _ < c * t ^ m := mul_lt_mul_of_pos_right (by nlinarith [le_abs_self C]) h3
    _ ≤ _ := hy

end DerivativeWorth
