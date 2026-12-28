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

end DerivativeWorth
