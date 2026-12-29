import DerivativeWorth.Cuts

/-! Cutting the exponents of degree at most `m` into cells: if every cell is covered without waste, the whole is covered with vanishing waste. -/

open Finset Filter Topology

namespace DerivativeWorth

variable {d : ℕ} {κ : Type*} [Fintype κ] {F : κ → (Fin d →₀ ℕ) → ℝ}

/-- `M` is covered within the budget `∑ α ∈ M, ω α`. -/
def CovW (F : κ → (Fin d →₀ ℕ) → ℝ) (ω : (Fin d →₀ ℕ) → ℝ) (M : Finset (Fin d →₀ ℕ)) : Prop :=
  ∃ n : ℕ, Cov F M n ∧ (n : ℝ) ≤ ∑ α ∈ M, ω α

lemma covW_slices {ω : (Fin d →₀ ℕ) → ℝ} (i : Fin d) {q : ℕ} (hq : 0 < q) (M : Finset (Fin d →₀ ℕ))
    (h : ∀ v, CovW F ω (M.filter fun α => α i / q = v)) : CovW F ω M := by
  classical
  choose f hf hω using h
  obtain ⟨N, hN⟩ : ∃ N, ∀ α ∈ M, α i / q < N :=
    ⟨M.sup (fun α => α i / q) + 1, fun α hα => Nat.lt_succ_of_le (le_sup (f := fun α : Fin d →₀ ℕ => α i / q) hα)⟩
  have h1 := cov_slices (F := F) i hq f N M fun v _ => hf v
  rw [filter_true_of_mem hN] at h1
  refine ⟨_, h1, ?_⟩
  push_cast
  calc ∑ v ∈ range N, (f v : ℝ) ≤ ∑ v ∈ range N, ∑ α ∈ M.filter (fun α => α i / q = v), ω α := sum_le_sum fun v _ => hω v
    _ = ∑ α ∈ M, ω α := sum_fiberwise_of_maps_to (fun α hα => mem_range.2 (hN α hα)) _

/-- Covering every cell of a grid within budget covers everything within budget. -/
lemma covW_grid {ω : (Fin d →₀ ℕ) → ℝ} {Q : Fin d → ℕ} (hQ : ∀ i, 0 < Q i) (T : Finset (Fin d)) : ∀ M : Finset (Fin d →₀ ℕ),
    (∀ b : Fin d → ℕ, CovW F ω (M.filter fun α => ∀ i ∈ T, α i / Q i = b i)) → CovW F ω M := by
  classical
  induction T using Finset.induction_on with
  | empty => intro M h; simpa using h fun _ => 0
  | insert i T hi ih =>
    intro M h
    refine covW_slices i (hQ i) M fun v => ih _ fun b => ?_
    have := h (Function.update b i v)
    convert this using 1
    ext α
    simp only [mem_filter, mem_insert, forall_eq_or_imp, Function.update_self, and_assoc]
    refine and_congr_right fun _ => and_congr_right fun _ => forall₂_congr fun j hj => ?_
    rw [Function.update_of_ne (by rintro rfl; exact hi hj)]

/-- One point per exponent always works, if the value is observed. -/
lemma covW_ones (hone : ∃ a, ∀ α, F a α = 1) (M : Finset (Fin d →₀ ℕ)) : CovW F (fun _ => 1) M := by
  classical
  refine covW_grid (Q := fun _ => 1) (fun _ => one_pos) univ M fun b => ?_
  obtain ⟨a₀, ha₀⟩ := hone
  set E := M.filter fun α => ∀ i ∈ univ, α i / 1 = b i with hE
  have hsub : ∀ α ∈ E, ∀ β ∈ E, α = β := fun α hα β hβ => Finsupp.ext fun i => by
    have h1 := (mem_filter.1 hα).2 i (mem_univ i)
    have h2 := (mem_filter.1 hβ).2 i (mem_univ i)
    rw [Nat.div_one] at h1 h2; rw [h1, h2]
  rcases E.eq_empty_or_nonempty with h0 | ⟨α₀, h0⟩
  · rw [h0]; exact ⟨0, cov_empty, by simp⟩
  · refine ⟨1, cov_group fun μ => ⟨fun a => if a = a₀ then μ α₀ else 0, fun α hα => ?_⟩, ?_⟩
    · simp [ha₀, hsub α hα α₀ h0]
    · have : 1 ≤ E.card := card_pos.2 ⟨α₀, h0⟩
      simpa using (by exact_mod_cast this : (1:ℝ) ≤ E.card)

/-- Every cell of the grid with sides `Q` is covered by `N` points. -/
def HasCell (F : κ → (Fin d →₀ ℕ) → ℝ) (Q : Fin d → ℕ) (N : ℕ) : Prop :=
  ∀ E : Finset (Fin d →₀ ℕ), ∀ b : Fin d → ℕ, (∀ α, α ∈ E ↔ ∀ i, α i / Q i = b i) → Cov F E N

lemma card_cell {Q : Fin d → ℕ} (hQ : ∀ i, 0 < Q i) {E : Finset (Fin d →₀ ℕ)} {b : Fin d → ℕ} (hE : ∀ α, α ∈ E ↔ ∀ i, α i / Q i = b i) :
    E.card = ∏ i, Q i := by
  classical
  have : E.map (Finsupp.equivFunOnFinite (α := Fin d) (M := ℕ)).toEmbedding = Fintype.piFinset fun i => Ico (b i * Q i) ((b i + 1) * Q i) := by
    ext f
    simp only [mem_map_equiv, hE, Fintype.mem_piFinset, mem_Ico]
    refine forall_congr' fun i => ?_
    show f i / Q i = b i ↔ _
    constructor
    · intro h
      rw [← h]
      exact ⟨Nat.div_mul_le_self _ _, by rw [add_mul, one_mul]; exact Nat.lt_div_mul_add (hQ i)⟩
    · rintro ⟨h1, h2⟩; exact Nat.div_eq_of_lt_le h1 h2
  rw [← card_map (Finsupp.equivFunOnFinite (α := Fin d) (M := ℕ)).toEmbedding, this, Fintype.card_piFinset]
  exact prod_congr rfl fun i _ => by rw [Nat.card_Ico, add_mul, one_mul, Nat.add_sub_cancel_left]

/-- **Vanishing waste.** With `r` numbers per point and cells covered without waste (`N r = ∏ Q`), the shapes of degree at most `m` are covered by at most
`C(m + d, d) / r` points plus one for each exponent near the boundary. -/
theorem cov_shapes {Q : Fin d → ℕ} (hQ : ∀ i, 0 < Q i) {N r : ℕ} (hr : 0 < r) (hN : N * r = ∏ i, Q i) (hcell : HasCell F Q N)
    (hone : ∃ a, ∀ α, F a α = 1) (m : ℕ) :
    ∃ n : ℕ, Cov F (shapes d (m + ∑ i, Q i)) n ∧
      (n : ℝ) ≤ ((m + ∑ i, Q i + d).choose d : ℝ) / r + (((m + ∑ i, Q i + d).choose d : ℝ) - ((m + d).choose d : ℝ)) := by
  classical
  set D := ∑ i, Q i with hD
  set S := shapes d (m + D) with hS
  -- `α` is interior if its whole cell has degree at most `m + D`
  set inside : (Fin d →₀ ℕ) → Prop := fun α => ∀ β : Fin d →₀ ℕ, (∀ i, β i / Q i = α i / Q i) → β ∈ S with hin
  set ω : (Fin d →₀ ℕ) → ℝ := fun α => if inside α then (r:ℝ)⁻¹ else 1 with hω
  have hrpos : (0:ℝ) < r := by exact_mod_cast hr
  have hcov : CovW F ω S := by
    refine covW_grid hQ univ S fun b => ?_
    set E := S.filter fun α => ∀ i ∈ univ, α i / Q i = b i with hE
    have hEb : ∀ α ∈ E, ∀ i, α i / Q i = b i := fun α hα i => (mem_filter.1 hα).2 i (mem_univ i)
    by_cases hall : ∃ α ∈ E, inside α
    · obtain ⟨α, hα, hαin⟩ := hall
      have hmem : ∀ β : Fin d →₀ ℕ, β ∈ E ↔ ∀ i, β i / Q i = b i := fun β =>
        ⟨fun h => hEb β h, fun h => mem_filter.2 ⟨hαin β fun i => by rw [h i, hEb α hα i], fun i _ => h i⟩⟩
      refine ⟨N, hcell E b hmem, ?_⟩
      have h1 : ∀ β ∈ E, ω β = (r:ℝ)⁻¹ := fun β hβ => if_pos fun γ hγ => hαin γ fun i => by rw [hγ i, hEb β hβ i, hEb α hα i]
      rw [sum_congr rfl h1, sum_const, card_cell hQ hmem, ← hN, nsmul_eq_mul]
      push_cast
      rw [mul_assoc, mul_inv_cancel₀ hrpos.ne', mul_one]
    · push Not at hall
      obtain ⟨n, hn, hle⟩ := covW_ones hone E
      exact ⟨n, hn, hle.trans (sum_le_sum fun β hβ => by simp [hω, hall β hβ])⟩
  obtain ⟨n, hn, hle⟩ := hcov
  refine ⟨n, hn, hle.trans ?_⟩
  have hsub : shapes d m ⊆ S := fun α hα => mem_shapes.2 ((mem_shapes.1 hα).trans (Nat.le_add_right _ _))
  have hbd : ∀ α ∈ S, ω α ≤ (r:ℝ)⁻¹ + if α ∈ shapes d m then 0 else 1 := fun α _ => by
    by_cases h : α ∈ shapes d m
    · have : inside α := fun β hβ => by
        rw [hS, mem_shapes]
        have h1 : ∀ i, β i ≤ α i + Q i := fun i => by
          have h2 := Nat.lt_div_mul_add (a := β i) (hQ i)
          have h3 := Nat.div_mul_le_self (α i) (Q i)
          rw [hβ i] at h2; omega
        calc ∑ i, β i ≤ ∑ i, (α i + Q i) := sum_le_sum fun i _ => h1 i
          _ = ∑ i, α i + D := by rw [sum_add_distrib]
          _ ≤ m + D := Nat.add_le_add_right (mem_shapes.1 h) _
      simp [hω, this, h]
    · simp only [hω, h, if_false]
      split_ifs
      · linarith
      · have : (0:ℝ) ≤ (r:ℝ)⁻¹ := by positivity
        linarith
  refine (sum_le_sum hbd).trans (le_of_eq ?_)
  rw [sum_add_distrib, sum_const, nsmul_eq_mul, hS, card_shapes, ← div_eq_mul_inv]
  congr 1
  rw [← sum_sdiff hsub, sum_congr rfl (g := fun _ => (1:ℝ)) (fun α hα => if_neg (mem_sdiff.1 hα).2),
    sum_congr rfl (g := fun _ => (0:ℝ)) (fun α hα => if_pos hα), sum_const, sum_const_zero, add_zero, nsmul_eq_mul, mul_one,
    card_sdiff_of_subset hsub, Nat.cast_sub (card_le_card hsub), hS, card_shapes, card_shapes]

end DerivativeWorth
