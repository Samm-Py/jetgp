import DerivativeWorth.Inside
import DerivativeWorth.CellsFirst
import DerivativeWorth.CellsHigh

/-! Every number is worth one plain point, for long length scales and many points: slopes along any set of inputs, and derivatives of any order along
one or two inputs. -/

open Metric Set Module

namespace DerivativeWorth

variable {d : ℕ} {κ : Type*} [Fintype κ]

/-- The weight of the derivative along the list `r` on the exponent `α`. -/
def wtL (L : κ → List (Fin d)) (a : κ) (α : Fin d →₀ ℕ) : ℝ := ∏ i, ((α i).descFactorial ((L a).count i) : ℝ)

/-- Covering the shapes of degree at most `m` is seeing the polynomials of degree at most `m`. -/
lemma seesL_of_cov {L : κ → List (Fin d)} {m n : ℕ} (h : Cov (wtL L) (shapes d m) n) : ∃ x : Fin n → Fin d → ℝ, SeesL L m x := by
  classical
  obtain ⟨X, hX, H⟩ := h
  refine ⟨X, fun P hP h0 => ?_⟩
  have hsupp : ∀ α, α ∉ shapes d m → P.coeff α = 0 := fun α hα => by
    by_contra hne
    refine hα (mem_shapes.2 (le_trans ?_ hP))
    have := MvPolynomial.le_totalDegree (MvPolynomial.mem_support_iff.2 hne)
    rwa [Finsupp.sum_fintype _ _ (by simp)] at this
  have hP' : P = ∑ α ∈ shapes d m, MvPolynomial.monomial α (P.coeff α) := by
    conv_lhs => rw [MvPolynomial.as_sum P]
    exact Finset.sum_subset (fun α hα => by
      by_contra hne; exact MvPolynomial.mem_support_iff.1 hα (hsupp α hne)) fun α _ hα => by
        rw [MvPolynomial.notMem_support_iff.1 hα, map_zero]
  have hc := H (fun α => P.coeff α) fun j a => by
    obtain ⟨T, hT⟩ := foldr_linear (L a)
    have h1 := h0 j a
    rw [listDeriv_eval] at h1
    simp only at h1
    rw [← hT, hP', map_sum, map_sum] at h1
    have h2 := congrArg (fun r => r * ∏ i, X j i ^ (L a).count i) h1
    simp only [zero_mul, Finset.sum_mul] at h2
    rw [← h2]
    refine Finset.sum_congr rfl fun α _ => ?_
    rw [hT, foldr_pderiv, MvPolynomial.eval_monomial, Finsupp.prod_fintype _ _ (by simp)]
    simp only [wtL, mon]
    by_cases hle : ∀ i, (L a).count i ≤ α i
    · have : ∏ i, X j i ^ α i = (∏ i, X j i ^ (α - cnt (L a)) i) * ∏ i, X j i ^ (L a).count i := by
        rw [← Finset.prod_mul_distrib]
        refine Finset.prod_congr rfl fun i _ => ?_
        rw [← pow_add]; congr 1
        have := hle i
        simp only [Finsupp.tsub_apply, cnt, Finsupp.equivFunOnFinite_symm_apply_apply]; omega
      rw [this]; ring
    · push Not at hle
      obtain ⟨i, hi⟩ := hle
      have : ∏ i, ((α i).descFactorial ((L a).count i) : ℝ) = 0 :=
        Finset.prod_eq_zero (Finset.mem_univ i) (by exact_mod_cast Nat.descFactorial_of_lt hi)
      rw [this]; simp
  rw [hP']
  exact Finset.sum_eq_zero fun α hα => by rw [hc α hα, map_zero]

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

/-- For every `n` large enough there is a degree `m` that `n` points see, with `C(m + d, d)` more than `(1 - δ)` times the numbers they carry. -/
lemma efficient (hd : 0 < d) [Nonempty κ] {L : κ → List (Fin d)} {Q : Fin d → ℕ} (hQ : ∀ i, 0 < Q i) {N : ℕ} (hN : N * Fintype.card κ = ∏ i, Q i)
    (hcell : HasCell (wtL L) Q N) (hone : ∃ a, L a = []) {δ : ℝ} (hδ : 0 < δ) :
    ∃ N₀ : ℕ, ∀ n ≥ N₀, ∃ m, (∃ x : Fin n → Fin d → ℝ, SeesL L m x) ∧
      ∀ q : ℕ, (q : ℝ) ≤ (1 - δ) * (n * Fintype.card κ) → q < (m + d).choose d := by
  classical
  set r := Fintype.card κ with hr
  have hr0 : 0 < r := Fintype.card_pos
  have hrR : (0:ℝ) < r := by exact_mod_cast hr0
  set D := ∑ i, Q i with hD
  have hone' : ∃ a, ∀ α, wtL L a α = 1 := by
    obtain ⟨a, ha⟩ := hone; exact ⟨a, fun α => by simp [wtL, ha]⟩
  set u : ℕ → ℝ := fun m => ((m + D + d).choose d : ℝ) / r + (((m + D + d).choose d : ℝ) - ((m + d).choose d : ℝ)) with hu
  obtain ⟨M, hM⟩ := choose_ratio d (D + 1) (δ / (1 + r)) (by positivity)
  obtain ⟨N₀, hN₀⟩ := exists_nat_ge (∑ m ∈ Finset.range (M + 2), |u m|)
  refine ⟨N₀, fun n hn => ?_⟩
  have hex : ∃ m, (n : ℝ) < u (m + 1) := by
    refine ⟨n * r, ?_⟩
    have h1 : n * r + 1 + D + 1 ≤ (n * r + 1 + D + d).choose d := le_choose hd _
    have h2 : ((n * r + 1 + d).choose d : ℝ) ≤ ((n * r + 1 + D + d).choose d : ℝ) := by exact_mod_cast Nat.choose_le_choose d (by omega)
    have h3 : (n : ℝ) < ((n * r + 1 + D + d).choose d : ℝ) / r := by
      rw [lt_div_iff₀ hrR]; exact_mod_cast (by omega : n * r < _)
    simp only [hu]; push_cast at h2 h3 ⊢; linarith
  set m := Nat.find hex with hm
  have hm1 : (n : ℝ) < u (m + 1) := Nat.find_spec hex
  have hmM : M + 1 ≤ m := by
    by_contra hlt
    have h1 : |u (m + 1)| ≤ ∑ m ∈ Finset.range (M + 2), |u m| :=
      Finset.single_le_sum (f := fun m => |u m|) (fun _ _ => abs_nonneg _) (Finset.mem_range.2 (by omega))
    have h2 : (N₀ : ℝ) ≤ n := by exact_mod_cast hn
    linarith [le_abs_self (u (m + 1))]
  have hm0 : u m ≤ n := by
    have := Nat.find_min hex (m := m - 1) (by omega)
    rw [show m - 1 + 1 = m by omega] at this
    exact not_lt.1 this
  obtain ⟨n', hcov, hn'⟩ := cov_shapes hQ hr0 hN hcell hone' m
  refine ⟨m + D, seesL_of_cov (cov_mono_points hcov (by exact_mod_cast hn'.trans hm0)), fun q hq => ?_⟩
  set G : ℝ := ((m + d).choose d : ℝ) with hG
  have hGpos : 0 < G := by rw [hG]; exact_mod_cast Nat.choose_pos (by omega)
  have hGD : G ≤ ((m + D + d).choose d : ℝ) := by rw [hG]; exact_mod_cast Nat.choose_le_choose d (by omega)
  have hup : ((m + 1 + D + d).choose d : ℝ) ≤ (1 + δ / (1 + r)) * G := by
    have := hM m (by omega)
    rwa [show m + (D + 1) + d = m + 1 + D + d by omega] at this
  have hlow : G ≤ ((m + 1 + d).choose d : ℝ) := by rw [hG]; exact_mod_cast Nat.choose_le_choose d (by omega)
  have hbig : (n : ℝ) * r < (1 + δ) * G := by
    have h1 : u (m + 1) * r ≤ (1 + δ) * G := by
      have e : u (m + 1) * r = (1 + r) * ((m + 1 + D + d).choose d : ℝ) - r * ((m + 1 + d).choose d : ℝ) := by
        simp only [hu]; field_simp; ring
      rw [e]
      have h2 : (1 + (r:ℝ)) * ((m + 1 + D + d).choose d : ℝ) ≤ (1 + r) * ((1 + δ / (1 + r)) * G) := mul_le_mul_of_nonneg_left hup (by positivity)
      have h3 : (1 + (r:ℝ)) * ((1 + δ / (1 + r)) * G) = (1 + r + δ) * G := by field_simp
      nlinarith
    exact (mul_lt_mul_of_pos_right hm1 hrR).trans_le h1
  have : (q : ℝ) < ((m + D + d).choose d : ℝ) := by
    refine lt_of_lt_of_le ?_ hGD
    rcases le_or_gt (1 - δ) 0 with h | h
    · have : (0:ℝ) ≤ n * r := by positivity
      nlinarith
    · calc (q : ℝ) ≤ (1 - δ) * (n * r) := hq
        _ < (1 - δ) * ((1 + δ) * G) := mul_lt_mul_of_pos_left hbig h
        _ = (1 - δ ^ 2) * G := by ring
        _ ≤ G := by nlinarith [sq_nonneg δ]
  exact_mod_cast this

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- The worst error over `K` of `n` points with the derivatives `L` is below that of the plain design `P`. -/
def BeatsL {n : ℕ} (L : κ → List (Fin d)) (φ : (Fin d → ℝ) → H) (K : Set (Fin d → ℝ)) (t : ℝ) (x : Fin n → Fin d → ℝ) (P : Finset (Fin d → ℝ)) : Prop :=
  ∃ y ∈ K, ∀ z ∈ K, infDist (φ (t • z)) (Submodule.span ℝ (dataL L φ fun j => t • x j) : Set H) <
    infDist (φ (t • y)) (Submodule.span ℝ (φ '' (P : Set (Fin d → ℝ))) : Set H)

/-- **Every number is worth one plain point**, for any set `L` of derivatives whose cells are covered without waste. -/
theorem dead_even_cells (hd : 0 < d) [Nonempty κ] {L : κ → List (Fin d)} {Q : Fin d → ℕ} (hQ : ∀ i, 0 < Q i) {N : ℕ} (hN : N * Fintype.card κ = ∏ i, Q i)
    (hcell : HasCell (wtL L) Q N) (hone : ∃ a, L a = []) {φ : (Fin d → ℝ) → H} (hφ : ∀ k : ℕ, ContDiff ℝ k φ)
    (hind : ∀ m, LinearIndependent ℝ fun α : shapes d m => mixedDeriv ax (α.1 : Fin d → ℕ) φ 0)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K) (hKi : (interior K).Nonempty) {δ : ℝ} (hδ : 0 < δ) :
    ∃ N₀ : ℕ, ∀ n ≥ N₀, ∃ x : Fin n → Fin d → ℝ, (∀ j, x j ∈ interior K) ∧ ∃ t₀ : ℝ, 0 < t₀ ∧ ∀ t, 0 < t → t < t₀ → ∀ P : Finset (Fin d → ℝ),
      (P.card : ℝ) ≤ (1 - δ) * (n * Fintype.card κ) → BeatsL L φ K t x P := by
  classical
  obtain ⟨N₀, hN₀⟩ := efficient hd hQ hN hcell hone hδ
  refine ⟨N₀, fun n hn => ?_⟩
  obtain ⟨m, ⟨x₀, hx₀⟩, hq⟩ := hN₀ n hn
  obtain ⟨x, hxK, hx⟩ := sees_in hx₀ hKi
  obtain ⟨c, t1, hc, ht1, hlow⟩ := any_error_ge (m := m) (hφ _) (hind m) hK hKi
  obtain ⟨C, t2, ht2, hup⟩ := data_error_le hφ hx hK
  refine ⟨x, hxK, min (min t1 t2) (c / (|C| + 1)), by positivity, fun t ht htt P hP => ?_⟩
  have e : φ '' (P : Set (Fin d → ℝ)) = (P.image φ : Finset H) := by simp
  have : FiniteDimensional ℝ (Submodule.span ℝ (φ '' (P : Set (Fin d → ℝ)))) := by
    rw [e]; exact FiniteDimensional.span_finset ℝ _
  obtain ⟨y, hyK, hy⟩ := hlow t ht (htt.trans_le ((min_le_left _ _).trans (min_le_left _ _))) (Submodule.span ℝ (φ '' (P : Set (Fin d → ℝ)))) (by
    rw [card_shapes]
    refine lt_of_le_of_lt ?_ (hq P.card hP)
    rw [e]; exact (finrank_span_finset_le_card _).trans Finset.card_image_le)
  refine ⟨y, hyK, fun z hz => ?_⟩
  have h1 := hup t ht (htt.trans_le ((min_le_left _ _).trans (min_le_right _ _))) z hz
  have h2 : t * (|C| + 1) < c := (lt_div_iff₀ (by positivity)).1 (htt.trans_le (min_le_right _ _))
  have h3 : 0 < t ^ m := by positivity
  calc _ ≤ C * t ^ (m + 1) := h1
    _ = (t * C) * t ^ m := by ring
    _ < c * t ^ m := mul_lt_mul_of_pos_right (by nlinarith [le_abs_self C]) h3
    _ ≤ _ := hy

/-- **First order:** the value and the slopes along any set `J` of the inputs, `|J| + 1` numbers per point. `J = univ` is the full gradient. -/
theorem dead_even_first (hd : 0 < d) (J : Finset (Fin d)) {φ : (Fin d → ℝ) → H} (hφ : ∀ k : ℕ, ContDiff ℝ k φ)
    (hind : ∀ m, LinearIndependent ℝ fun α : shapes d m => mixedDeriv ax (α.1 : Fin d → ℕ) φ 0)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K) (hKi : (interior K).Nonempty) {δ : ℝ} (hδ : 0 < δ) :
    ∃ N₀ : ℕ, ∀ n ≥ N₀, ∃ x : Fin n → Fin d → ℝ, (∀ j, x j ∈ interior K) ∧ ∃ t₀ : ℝ, 0 < t₀ ∧ ∀ t, 0 < t → t < t₀ → ∀ P : Finset (Fin d → ℝ),
      (P.card : ℝ) ≤ (1 - δ) * (n * (J.card + 1)) → BeatsL (slopes J) φ K t x P := by
  classical
  obtain ⟨N, hN, hcell⟩ := hasCell_first J
  have hw : wtL (slopes J) = wFirst J := by
    funext a α
    rcases a with _ | i
    · simp [wtL, slopes, wFirst]
    · simp only [wtL, slopes, wFirst]
      rw [Finset.prod_eq_single i.1 (fun j _ hj => by simp [List.count_singleton, Ne.symm hj]) (by simp)]
      simp
  have hc : Fintype.card (Option J) = J.card + 1 := by simp
  have := dead_even_cells hd (κ := Option J) (L := slopes J) (Q := fun i => if i ∈ J then (J.card + 1).factorial else 1)
    (fun i => by split_ifs; exacts [Nat.factorial_pos _, one_pos])
    (by rw [hc]; exact hN) (by rw [hw]; exact hcell) ⟨none, rfl⟩ hφ hind hK hKi hδ
  rw [hc] at this
  simpa using this

/-- **One input, any order:** the derivatives of order `0, ..., p` along input `i₀`, `p + 1` numbers per point. -/
theorem dead_even_one (p : ℕ) (i₀ : Fin d) {φ : (Fin d → ℝ) → H} (hφ : ∀ k : ℕ, ContDiff ℝ k φ)
    (hind : ∀ m, LinearIndependent ℝ fun α : shapes d m => mixedDeriv ax (α.1 : Fin d → ℕ) φ 0)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K) (hKi : (interior K).Nonempty) {δ : ℝ} (hδ : 0 < δ) :
    ∃ N₀ : ℕ, ∀ n ≥ N₀, ∃ x : Fin n → Fin d → ℝ, (∀ j, x j ∈ interior K) ∧ ∃ t₀ : ℝ, 0 < t₀ ∧ ∀ t, 0 < t → t < t₀ → ∀ P : Finset (Fin d → ℝ),
      (P.card : ℝ) ≤ (1 - δ) * (n * (p + 1)) → BeatsL (fun a : Fin (p + 1) => List.replicate a.1 i₀) φ K t x P := by
  classical
  have hw : wtL (fun a : Fin (p + 1) => List.replicate a.1 i₀) = wOne p i₀ := by
    funext a α
    simp only [wtL, wOne, ff]
    rw [Finset.prod_eq_single i₀ (fun j _ hj => by simp [List.count_replicate, Ne.symm hj]) (by simp)]
    simp
  have := dead_even_cells (Fin.pos i₀) (κ := Fin (p + 1)) (L := fun a => List.replicate a.1 i₀) (Q := fun i => if i = i₀ then p + 1 else 1) (N := 1)
    (fun i => by split_ifs <;> omega) (by simp) (by rw [hw]; exact hasCell_one p i₀) ⟨0, rfl⟩ hφ hind hK hKi hδ
  simpa using this

/-- **Two inputs, any order:** all derivatives of total order at most `p` along inputs `i₀` and `i₁`, `C(p + 2, 2)` numbers per point. -/
theorem dead_even_two (p : ℕ) {i₀ i₁ : Fin d} (h01 : i₀ ≠ i₁) {φ : (Fin d → ℝ) → H} (hφ : ∀ k : ℕ, ContDiff ℝ k φ)
    (hind : ∀ m, LinearIndependent ℝ fun α : shapes d m => mixedDeriv ax (α.1 : Fin d → ℕ) φ 0)
    {K : Set (Fin d → ℝ)} (hK : IsCompact K) (hKi : (interior K).Nonempty) {δ : ℝ} (hδ : 0 < δ) :
    ∃ N₀ : ℕ, ∀ n ≥ N₀, ∃ x : Fin n → Fin d → ℝ, (∀ j, x j ∈ interior K) ∧ ∃ t₀ : ℝ, 0 < t₀ ∧ ∀ t, 0 < t → t < t₀ → ∀ P : Finset (Fin d → ℝ),
      (P.card : ℝ) ≤ (1 - δ) * (n * ((p + 2).choose 2 : ℕ)) →
        BeatsL (fun a : Pairs p => List.replicate a.1.1 i₀ ++ List.replicate a.1.2 i₁) φ K t x P := by
  classical
  have hw : wtL (fun a : Pairs p => List.replicate a.1.1 i₀ ++ List.replicate a.1.2 i₁) = wTwo p i₀ i₁ := by
    funext a α
    simp only [wtL, wTwo, ff]
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ i₀), ← Finset.mul_prod_erase _ _ (Finset.mem_erase.2 ⟨h01.symm, Finset.mem_univ i₁⟩),
      Finset.prod_eq_one]
    · simp [List.count_replicate, h01, h01.symm]
    · intro j hj
      simp only [Finset.mem_erase] at hj
      simp [List.count_replicate, Ne.symm hj.1, Ne.symm hj.2.1]
  have hcard2 : 2 * Fintype.card (Pairs p) = (p + 2) * (p + 1) := by
    rw [Fintype.card_coe]
    have h1 : ((Finset.range (p + 1) ×ˢ Finset.range (p + 1)).filter fun a => a.1 + a.2 ≤ p).card = ∑ i ∈ Finset.range (p + 1), (p + 1 - i) := by
      rw [Finset.card_eq_sum_card_fiberwise (f := Prod.fst) (t := Finset.range (p + 1)) fun a ha => (Finset.mem_product.1 (Finset.mem_filter.1 ha).1).1]
      refine Finset.sum_congr rfl fun i hi => ?_
      rw [← Finset.card_range (p + 1 - i)]
      refine Finset.card_bij (fun a _ => a.2) (fun a ha => ?_) (fun a ha b hb h => ?_) fun j hj => ⟨(i, j), ?_, rfl⟩
      · simp only [Finset.mem_filter, Finset.mem_product, Finset.mem_range] at ha ⊢; omega
      · simp only [Finset.mem_filter] at ha hb; exact Prod.ext (ha.2.trans hb.2.symm) h
      · have hi' := Finset.mem_range.1 hi
        have hj' := Finset.mem_range.1 hj
        have h : i + j ≤ p := by omega
        exact Finset.mem_filter.2 ⟨Finset.mem_filter.2 ⟨Finset.mem_product.2 ⟨Finset.mem_range.2 hi', Finset.mem_range.2 (show j < p + 1 by omega)⟩, h⟩, rfl⟩
    have h2 : ∑ i ∈ Finset.range (p + 1), (p + 1 - i) = ∑ i ∈ Finset.range (p + 1), (i + 1) := by
      rw [← Finset.sum_range_reflect (fun i => i + 1)]
      exact Finset.sum_congr rfl fun i hi => by have := Finset.mem_range.1 hi; omega
    have h3 := Finset.sum_range_id_mul_two (p + 2)
    rw [h1, h2, mul_comm]
    rw [Finset.sum_range_succ'] at h3
    simpa using h3
  have hcard : Fintype.card (Pairs p) = (p + 2).choose 2 := by
    rw [Nat.choose_two_right, show p + 2 - 1 = p + 1 by omega, ← hcard2, Nat.mul_div_cancel_left _ (by norm_num)]
  have : Nonempty (Pairs p) := ⟨⟨(0, 0), by simp⟩⟩
  have := dead_even_cells (Fin.pos i₀) (κ := Pairs p) (L := fun a => List.replicate a.1.1 i₀ ++ List.replicate a.1.2 i₁)
    (Q := fun i => if i = i₀ then p + 2 else if i = i₁ then p + 1 else 1) (N := 2) (fun i => by split_ifs <;> omega) (by
      rw [hcard2, ← Finset.mul_prod_erase _ _ (Finset.mem_univ i₀), ← Finset.mul_prod_erase _ _ (Finset.mem_erase.2 ⟨h01.symm, Finset.mem_univ i₁⟩),
        Finset.prod_eq_one]
      · simp [h01.symm]
      · intro j hj; simp only [Finset.mem_erase] at hj; simp [hj.1, hj.2.1])
    (by rw [hw]; exact hasCell_two p h01) ⟨⟨(0, 0), by simp⟩, rfl⟩ hφ hind hK hKi hδ
  rwa [hcard] at this

end DerivativeWorth
