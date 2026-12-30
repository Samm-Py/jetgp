import DerivativeWorth.Volume
import DerivativeWorth.Uniform

/-! **A loop that buys what it is uncertain about wastes nothing each time a layer is complete, in the limit** (Samuel Roberts's question). -/

open Metric Filter Topology Set Module

namespace DerivativeWorth

variable {d : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] {B : Matrix (Fin d) (Fin d) ℝ} {φ : (Fin d → ℝ) → H}

/-- The lower bound for all degrees up to `m` at once. -/
lemma low_all (hφ : IsGaussian B φ) (hB : IsUnit B.det) {G : Set (Fin d → ℝ)} (hG : IsCompact G) (m : ℕ) (hpin : PinsDown m G) :
    ∃ c t₀ : ℝ, 0 < c ∧ 0 < t₀ ∧ ∀ k ≤ m, ∀ t, 0 < t → t < t₀ → ∀ (V : Submodule ℝ H) [FiniteDimensional ℝ V], finrank ℝ V < (k + d).choose d →
      ∃ y ∈ G, c * t ^ k ≤ infDist (φ (t • y)) (V : Set H) := by
  have h : ∀ k : ℕ, PinsDown k G → ∃ c t₀ : ℝ, 0 < c ∧ 0 < t₀ ∧ ∀ t, 0 < t → t < t₀ → ∀ (V : Submodule ℝ H) [FiniteDimensional ℝ V], finrank ℝ V < (k + d).choose d →
      ∃ y ∈ G, c * t ^ k ≤ infDist (φ (t • y)) (V : Set H) := fun k hk => by
    obtain ⟨c, t₀, hc, ht, h⟩ := any_error_ge (m := k) (hφ.smooth _) (independent_of_matrix hφ.smooth hB hφ.kernel k) hG hk
    exact ⟨c, t₀, hc, ht, fun t h0 h1 V _ hV => h t h0 h1 V (by rwa [card_shapes])⟩
  replace h : ∀ k ≤ m, _ := fun k hk => h k (hpin.mono hk)
  clear hpin
  induction m with
  | zero =>
    obtain ⟨c, t₀, hc, ht, h⟩ := h 0 le_rfl
    exact ⟨c, t₀, hc, ht, fun k hk => by obtain rfl := Nat.le_zero.1 hk; exact h⟩
  | succ m ih =>
    obtain ⟨c, t₀, hc, ht, h1⟩ := h (m + 1) le_rfl
    obtain ⟨c', t₀', hc', ht', h2⟩ := ih fun k hk => h k (by omega)
    refine ⟨min c c', min t₀ t₀', by positivity, by positivity, fun k hk t h0 hlt V _ hV => ?_⟩
    rcases Nat.lt_or_ge k (m + 1) with hk' | hk'
    · obtain ⟨y, hy, hyc⟩ := h2 k (by omega) t h0 (hlt.trans_le (min_le_right _ _)) V hV
      exact ⟨y, hy, (mul_le_mul_of_nonneg_right (min_le_right _ _) (by positivity)).trans hyc⟩
    · obtain rfl : k = m + 1 := by omega
      obtain ⟨y, hy, hyc⟩ := h1 t h0 (hlt.trans_le (min_le_left _ _)) V hV
      exact ⟨y, hy, (mul_le_mul_of_nonneg_right (min_le_left _ _) (by positivity)).trans hyc⟩

omit [NormedAddCommGroup H] [InnerProductSpace ℝ H] in
lemma earlier_snoc_castSucc {n : ℕ} (v : Fin n → H) (z : H) (j : Fin n) : earlier (Fin.snoc v z : Fin (n + 1) → H) j.castSucc = earlier v j := by
  ext w; constructor
  · rintro ⟨i, hi, rfl⟩
    have hi' : i.1 < j.1 := hi
    refine ⟨⟨i.1, hi'.trans j.2⟩, hi', ?_⟩
    exact (Fin.snoc_castSucc (α := fun _ => H) z v ⟨i.1, hi'.trans j.2⟩).symm
  · rintro ⟨i, hi, rfl⟩
    exact ⟨i.castSucc, hi, Fin.snoc_castSucc (α := fun _ => H) z v i⟩

omit [NormedAddCommGroup H] [InnerProductSpace ℝ H] in
lemma earlier_snoc_last {n : ℕ} (v : Fin n → H) (z : H) : earlier (Fin.snoc v z : Fin (n + 1) → H) (Fin.last n) = range v := by
  ext w; constructor
  · rintro ⟨i, hi, rfl⟩
    have hi' : i.1 < n := hi
    exact ⟨⟨i.1, hi'⟩, (Fin.snoc_castSucc (α := fun _ => H) z v ⟨i.1, hi'⟩).symm⟩
  · rintro ⟨i, rfl⟩
    exact ⟨i.castSucc, Fin.castSucc_lt_last i, Fin.snoc_castSucc (α := fun _ => H) z v i⟩

/-- After exactly `C(m + d, d)` numbers bought by the rule, every value in `K` is known to order `t ^ (m + 1)`. -/
theorem greedy_error (hφ : IsGaussian B φ) (hB : IsUnit B.det) {G K : Set (Fin d → ℝ)} (hG : IsCompact G) (hK : IsCompact K) (m p : ℕ) (hpin : PinsDown m G) {γ : ℝ} (hγ : 0 < γ) :
    ∃ C t₀ : ℝ, 0 < C ∧ 0 < t₀ ∧ ∀ t, 0 < t → t < t₀ → ∀ v : Fin ((m + d).choose d) → H, (∀ j, v j ∈ Offer (fun y => φ (t • y)) K p) →
      BuysUncertain γ (fun y => φ (t • y)) G v → ∀ z ∈ K, sd (fun y => φ (t • y)) (range v) z ≤ C * t ^ (m + 1) := by
  classical
  obtain ⟨c, t1, hc, ht1, hlow⟩ := low_all hφ hB hG m hpin
  obtain ⟨R, hR, hu, htay⟩ := uniform_taylor hφ.smooth m p hK
  obtain ⟨e, he, hsum⟩ := exists_degrees d m
  obtain ⟨C, hC, hvol⟩ := prod_infDist_le (H := H) (β := shapes d m) (fun b => ∑ i, b.1 i) (m := m) (n := (m + d).choose d + 1)
    (fun b => mem_shapes.1 b.2) (by rw [Fintype.card_coe, card_shapes]) hR
  have hRi : R⁻¹ ≤ 1 := inv_le_one_of_one_le₀ hR
  refine ⟨C / (γ * c) ^ ((m + d).choose d), min t1 R⁻¹, by positivity, lt_min ht1 (inv_pos.2 (by linarith)), fun t ht htt v hv hbuy z hz => ?_⟩
  have htR : t < R⁻¹ := htt.trans_le (min_le_right _ _)
  set v' : Fin ((m + d).choose d + 1) → H := Fin.snoc v (φ (t • z)) with hv'
  have hoff : ∀ i, v' i ∈ Offer (fun y => φ (t • y)) K p := fun i => by
    refine Fin.lastCases ?_ (fun j => ?_) i
    · rw [hv', Fin.snoc_last]; exact ⟨z, hz, [], by simp, by simp, rfl⟩
    · rw [hv', Fin.snoc_castSucc]; exact hv j
  have hcoef : ∀ i, ∃ a : shapes d m → ℝ, (∀ b, |a b| ≤ R) ∧
      ‖v' i - ∑ b : shapes d m, (t ^ (∑ i, b.1 i) * a b) • mixedDeriv ax (b.1 : Fin d → ℕ) φ 0‖ ≤ R * t ^ (m + 1) := fun i => by
    obtain ⟨x, hx, l, hl, hl1, h⟩ := hoff i
    rw [h]; exact htay t ht htR x hx l hl hl1
  choose a ha1 ha2 using hcoef
  have h1 := hvol _ hu t ht (htR.le.trans hRi) v' a ha1 ha2
  rw [Fin.prod_univ_castSucc, earlier_snoc_last] at h1
  simp only [hv', earlier_snoc_castSucc, Fin.snoc_castSucc, Fin.snoc_last] at h1
  -- every number bought used up its axis
  have h2 : ∀ j, γ * c * t ^ e j ≤ infDist (v j) (Submodule.span ℝ (earlier v j) : Set H) := fun j => by
    have hfr : finrank ℝ (Submodule.span ℝ (earlier v j)) < (e j + d).choose d := by
      refine lt_of_le_of_lt ?_ (he j).2
      have h3 : earlier v j = ((Finset.univ.filter fun i => i < j).image v : Finset H) := by ext w; simp [earlier]
      rw [h3]
      refine (finrank_span_finset_le_card _).trans (Finset.card_image_le.trans (le_of_eq ?_))
      rw [show (Finset.univ.filter fun i : Fin ((m + d).choose d) => i < j) = Finset.Iio j by ext; simp, Fin.card_Iio]
    obtain ⟨y, hy, hyc⟩ := hlow (e j) (he j).1 t ht (htt.trans_le (min_le_left _ _)) _ hfr
    calc γ * c * t ^ e j = γ * (c * t ^ e j) := by ring
      _ ≤ γ * sd (fun y => φ (t • y)) (earlier v j) y := mul_le_mul_of_nonneg_left hyc hγ.le
      _ ≤ _ := hbuy j y hy
  have h3 : (γ * c) ^ ((m + d).choose d) * t ^ (∑ b : shapes d m, ∑ i, b.1 i) ≤ ∏ j, infDist (v j) (Submodule.span ℝ (earlier v j) : Set H) := by
    calc _ = ∏ j, γ * c * t ^ e j := by rw [← hsum, Finset.prod_mul_distrib, Finset.prod_pow_eq_pow_sum]; simp
      _ ≤ _ := by gcongr with j; exact h2 j
  have h4 : (γ * c) ^ ((m + d).choose d) * t ^ (∑ b : shapes d m, ∑ i, b.1 i) * sd (fun y => φ (t • y)) (range v) z ≤ C * (t ^ (∑ b : shapes d m, ∑ i, b.1 i) * t ^ (m + 1)) := by
    rw [← pow_add]
    exact (mul_le_mul_of_nonneg_right h3 infDist_nonneg).trans h1
  rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
  have h5 : 0 < t ^ (∑ b : shapes d m, ∑ i, b.1 i) := by positivity
  refine le_of_mul_le_mul_left ?_ h5
  calc _ = (γ * c) ^ ((m + d).choose d) * t ^ (∑ b : shapes d m, ∑ i, b.1 i) * sd (fun y => φ (t • y)) (range v) z := by ring
    _ ≤ _ := h4
    _ = _ := by ring

/-- **A loop that buys what it is uncertain about, in the limit.** Fix a compact region `K`, a degree `m`, a highest order `p`, a fraction `γ > 0` (useful for `γ ≤ 1`) and
check points `G` in `K` that pin down the polynomials of degree at most `m`, for instance a finite grid. Multiply all length scales by one factor. For every large enough factor,
EVERY sequence of at least `C(m + d, d)` numbers (values and derivatives of order at most `p`, at any places in `K`, new or old, along any unit directions, chosen for any reason) that
follows the rule `BuysUncertain γ`, checked at `G`, beats ANY fewer than `C(m + d, d)` numbers of any kind, over all of `K`. How large the factor must be depends on the kernel,
`K`, `G`, `m`, `p` and `γ`, but not on the sequence, which may itself depend on the factor. Between two counts `C(m + d, d)` only the lower one is promised. -/
theorem worth_uncertain_aux (hφ : IsGaussian B φ) (hB : IsUnit B.det) {K G : Set (Fin d → ℝ)} (hK : IsCompact K) (hG : IsCompact G) (hGK : G ⊆ K) (m p : ℕ)
    (hpin : PinsDown m G) {γ : ℝ} (hγ : 0 < γ) :
    ∃ ℓ₀ : ℝ, 0 < ℓ₀ ∧ ∀ ℓ > ℓ₀, ∀ (n : ℕ) (v : Fin n → H), (m + d).choose d ≤ n → (∀ j, v j ∈ Offer (stretch ℓ φ) K p) → BuysUncertain γ (stretch ℓ φ) G v →
      ∀ (k : ℕ) (u : Fin k → H), k < (m + d).choose d → Beats (stretch ℓ φ) K (range v) (range u) := by
  obtain ⟨c, t1, hc, ht1, hlow⟩ := low_all hφ hB hG m hpin
  obtain ⟨C, t2, hC, ht2, hup⟩ := greedy_error hφ hB hG hK m p hpin hγ
  set t₀ := min (min t1 t2) (c / C) with ht₀
  have h0 : 0 < t₀ := by positivity
  refine ⟨t₀⁻¹, inv_pos.2 h0, fun ℓ hℓ n v hn hv hbuy k u hk => ?_⟩
  have hℓ0 : 0 < ℓ := (inv_pos.2 h0).trans hℓ
  have ht : 0 < ℓ⁻¹ := inv_pos.2 hℓ0
  have htt : ℓ⁻¹ < t₀ := inv_lt_of_inv_lt₀ h0 hℓ
  have : FiniteDimensional ℝ (Submodule.span ℝ (range u)) := FiniteDimensional.span_of_finite ℝ (finite_range u)
  obtain ⟨y, hy, hyc⟩ := hlow m le_rfl ℓ⁻¹ ht (htt.trans_le ((min_le_left _ _).trans (min_le_left _ _))) (Submodule.span ℝ (range u))
    (((finrank_range_le_card u).trans (by simp)).trans_lt hk)
  refine ⟨y, hGK hy, fun z hz => ?_⟩
  -- the first `C(m + d, d)` numbers do it
  set w : Fin ((m + d).choose d) → H := fun j => v (Fin.castLE hn j) with hw
  have hew : ∀ j, earlier w j = earlier v (Fin.castLE hn j) := fun j => by
    ext x; constructor
    · rintro ⟨i, hi, rfl⟩; exact ⟨Fin.castLE hn i, hi, rfl⟩
    · rintro ⟨i, hi, rfl⟩
      have hi' : i.1 < j.1 := hi
      exact ⟨⟨i.1, hi'.trans j.2⟩, hi', rfl⟩
  have h1 := hup ℓ⁻¹ ht (htt.trans_le ((min_le_left _ _).trans (min_le_right _ _))) w (fun j => hv _) (fun j x hx => by
    rw [hew]; exact hbuy (Fin.castLE hn j) x hx) z hz
  have h2 : sd (stretch ℓ φ) (range v) z ≤ sd (fun y => φ (ℓ⁻¹ • y)) (range w) z :=
    infDist_le_infDist_of_subset (Submodule.span_mono (by rintro _ ⟨j, rfl⟩; exact ⟨_, rfl⟩)) (Submodule.nonempty _)
  have h3 : ℓ⁻¹ * C < c := (lt_div_iff₀ hC).1 (htt.trans_le (min_le_right _ _))
  have h4 : 0 < ℓ⁻¹ ^ m := by positivity
  calc _ ≤ C * ℓ⁻¹ ^ (m + 1) := h2.trans h1
    _ = (ℓ⁻¹ * C) * ℓ⁻¹ ^ m := by ring
    _ < c * ℓ⁻¹ ^ m := mul_lt_mul_of_pos_right h3 h4
    _ ≤ _ := hyc

/-- **The rule can always be followed.** Whatever was bought so far, the value at the most uncertain place may come next (`γ ≤ 1`). -/
theorem rule_continues_aux {ψ : (Fin d → ℝ) → H} (hψ : Continuous ψ) {G : Set (Fin d → ℝ)} (hG : IsCompact G) (hGn : G.Nonempty) {γ : ℝ} (hγ : γ ≤ 1) {n : ℕ} {v : Fin n → H}
    (hv : BuysUncertain γ ψ G v) : ∃ z ∈ G, BuysUncertain γ ψ G (Fin.snoc v (ψ z) : Fin (n + 1) → H) := by
  obtain ⟨z, hz, hmax⟩ := hG.exists_isMaxOn hGn (f := fun y => sd ψ (range v) y) ((continuous_infDist_pt _).comp hψ).continuousOn
  refine ⟨z, hz, fun j => ?_⟩
  refine Fin.lastCases (fun y hy => ?_) (fun i y hy => ?_) j
  · rw [earlier_snoc_last, Fin.snoc_last]
    have h1 : sd ψ (range v) y ≤ sd ψ (range v) z := hmax hy
    have h2 : 0 ≤ sd ψ (range v) y := infDist_nonneg
    exact (mul_le_of_le_one_left h2 hγ).trans h1
  · rw [earlier_snoc_castSucc, Fin.snoc_castSucc]; exact hv i y hy

/-- So loops of every length that follow the rule exist, for instance with values only. -/
theorem exists_loop_aux {ψ : (Fin d → ℝ) → H} (hψ : Continuous ψ) {K G : Set (Fin d → ℝ)} (hG : IsCompact G) (hGn : G.Nonempty) (hGK : G ⊆ K) {γ : ℝ} (hγ : γ ≤ 1)
    (p n : ℕ) : ∃ v : Fin n → H, (∀ j, v j ∈ Offer ψ K p) ∧ BuysUncertain γ ψ G v := by
  induction n with
  | zero => exact ⟨Fin.elim0, fun j => j.elim0, fun j => j.elim0⟩
  | succ n ih =>
    obtain ⟨v, hv, hb⟩ := ih
    obtain ⟨z, hz, h⟩ := rule_continues_aux hψ hG hGn hγ hb
    refine ⟨_, fun j => ?_, h⟩
    refine Fin.lastCases ?_ (fun i => ?_) j
    · rw [Fin.snoc_last]; exact ⟨z, hGK hz, [], by simp, by simp, rfl⟩
    · rw [Fin.snoc_castSucc]; exact hv i


end DerivativeWorth
