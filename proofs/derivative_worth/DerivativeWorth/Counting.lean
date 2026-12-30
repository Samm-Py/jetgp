import DerivativeWorth.LowerBound
import Mathlib.Algebra.Order.Antidiag.FinsuppEquiv

/-! How many polynomial shapes there are. -/

open Set Module

namespace DerivativeWorth

/-- There are `C(m + d, d)` shapes of degree at most `m` in `d` inputs. -/
lemma card_shapes (d m : ℕ) : (shapes d m).card = (m + d).choose d := by
  classical
  have h1 : (shapes d m).card = ∑ k ∈ Finset.range (m + 1), Nat.multichoose d k := by
    unfold shapes
    rw [Finset.card_biUnion]
    · exact Finset.sum_congr rfl fun k _ => by
        rw [Finset.card_finsuppAntidiag_nat_eq_multichoose, Finset.card_univ, Fintype.card_fin]
    · intro a _ b _ hab
      refine Finset.disjoint_left.2 fun α ha hb => ?_
      rw [Finset.mem_finsuppAntidiag] at ha hb
      exact hab (ha.1.symm.trans hb.1)
  have h2 : ∀ m, ∑ k ∈ Finset.range (m + 1), Nat.multichoose d k = Nat.multichoose (d + 1) m := by
    intro m
    induction m with
    | zero => simp
    | succ m ih => rw [Finset.sum_range_succ, ih, Nat.multichoose_succ_succ, add_comm]
  rw [h1, h2, Nat.multichoose_eq, show d + 1 + m - 1 = m + d by omega]
  exact Nat.choose_symm_add

/-- The number of shapes grows at least linearly with the degree. -/
lemma le_choose {d : ℕ} (hd : 0 < d) (k : ℕ) : k + 1 ≤ (k + d).choose d := by
  obtain ⟨q, rfl⟩ : ∃ q, d = q + 1 := ⟨d - 1, by omega⟩
  induction k with
  | zero => simp
  | succ k ih =>
    have h1 : (k + 1 + (q + 1)).choose (q + 1) = (k + (q + 1)).choose q + (k + (q + 1)).choose (q + 1) := by
      rw [show k + 1 + (q + 1) = (k + (q + 1)) + 1 by ring]; exact Nat.choose_succ_succ _ _
    have h2 : 0 < (k + (q + 1)).choose q := Nat.choose_pos (by omega)
    omega

/-- `C(m + c + d, d) / C(m + d, d) → 1`. -/
lemma choose_ratio (d c : ℕ) : ∀ η : ℝ, 0 < η → ∃ M : ℕ, ∀ m ≥ M, ((m + c + d).choose d : ℝ) ≤ (1 + η) * ((m + d).choose d : ℝ) := by
  induction c with
  | zero => intro η hη; exact ⟨0, fun m _ => by rw [add_zero]; nlinarith [(Nat.cast_nonneg ((m + d).choose d) : (0:ℝ) ≤ _)]⟩
  | succ c ih =>
    intro η hη
    set ε := min η 1 / 3 with hε
    have hε0 : 0 < ε := by positivity
    have hε1 : ε ≤ 1 := by have := min_le_right η 1; linarith
    have hεη : 3 * ε ≤ η := by have := min_le_left η 1; linarith
    obtain ⟨M, hM⟩ := ih ε hε0
    obtain ⟨M', hM'⟩ := exists_nat_gt ((d : ℝ) / ε)
    refine ⟨max M M', fun m hm => ?_⟩
    have h1 := hM m ((le_max_left _ _).trans hm)
    have hm' : (M' : ℝ) ≤ m := by exact_mod_cast (le_max_right _ _).trans hm
    have e : ((m + (c + 1) + d).choose d : ℝ) * (m + c + 1) = ((m + c + d).choose d : ℝ) * (m + c + 1 + d) := by
      have := Nat.choose_mul_succ_eq (m + c + d) d
      rw [show m + c + d + 1 - d = m + c + 1 by omega, show m + c + d + 1 = m + (c + 1) + d by omega] at this
      have h' := congrArg (Nat.cast (R := ℝ)) this
      push_cast at h'; linarith
    have hd : (d : ℝ) ≤ ε * (m + c + 1) := by
      have : (d : ℝ) < ε * M' := by rwa [div_lt_iff₀' hε0] at hM'
      nlinarith [(Nat.cast_nonneg c : (0:ℝ) ≤ c)]
    have hpos : (0:ℝ) < m + c + 1 := by positivity
    have h2 : ((m + (c + 1) + d).choose d : ℝ) ≤ (1 + ε) * ((m + c + d).choose d : ℝ) := by
      refine le_of_mul_le_mul_right ?_ hpos
      rw [e]
      nlinarith [(Nat.cast_nonneg ((m + c + d).choose d) : (0:ℝ) ≤ _)]
    have h0 : (0:ℝ) ≤ ((m + d).choose d : ℝ) := Nat.cast_nonneg _
    calc _ ≤ (1 + ε) * ((1 + ε) * ((m + d).choose d : ℝ)) := h2.trans (mul_le_mul_of_nonneg_left h1 (by positivity))
      _ = ((1 + ε) * (1 + ε)) * ((m + d).choose d : ℝ) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right (by nlinarith) h0

end DerivativeWorth
