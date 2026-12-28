import DerivativeWorth.Grid

/-! Cells for the value and the slopes along any set `J` of the inputs: blocks of side `q`, `(|J| + 1)! ∣ q`, are cut into groups of `|J| + 1`
affinely independent exponents, without waste. -/

open Finset

namespace DerivativeWorth

variable {d : ℕ}

/-- Affine functions of the coordinates in `J` take any values on `E`. -/
def Indep (J : Finset (Fin d)) (E : Finset (Fin d →₀ ℕ)) : Prop :=
  ∀ μ : (Fin d →₀ ℕ) → ℝ, ∃ (g₀ : ℝ) (g : Fin d → ℝ), ∀ α ∈ E, g₀ + ∑ i ∈ J, g i * α i = μ α

/-- `M` is cut by successive hyperplanes into `n` groups of `|J| + 1` independent exponents. -/
inductive Tiled [DecidableEq (Fin d →₀ ℕ)] (J : Finset (Fin d)) : Finset (Fin d →₀ ℕ) → ℕ → Prop
  | empty : Tiled J ∅ 0
  | group (E : Finset (Fin d →₀ ℕ)) (hc : E.card = J.card + 1) (hE : Indep J E) : Tiled J E 1
  | cut (M₁ M₂ : Finset (Fin d →₀ ℕ)) (n₁ n₂ : ℕ) (lam : Fin d → ℝ) (c₀ : ℝ) (h₁ : Tiled J M₁ n₁) (h₂ : Tiled J M₂ n₂)
      (hl : ∀ α ∈ M₁, dotE lam α < c₀) (hr : ∀ α ∈ M₂, c₀ < dotE lam α) : Tiled J (M₁ ∪ M₂) (n₁ + n₂)

/-- Weights of the value and the slopes along `J`. -/
def wFirst (J : Finset (Fin d)) : Option J → (Fin d →₀ ℕ) → ℝ
  | none, _ => 1
  | some i, α => α i.1

variable [DecidableEq (Fin d →₀ ℕ)]

lemma Tiled.cov {J : Finset (Fin d)} {M : Finset (Fin d →₀ ℕ)} {n : ℕ} (h : Tiled J M n) : Cov (wFirst J) M n := by
  induction h with
  | empty => exact cov_empty
  | group E _ hE =>
    refine cov_group fun μ => ?_
    obtain ⟨g₀, g, hg⟩ := hE μ
    refine ⟨fun a => a.elim g₀ fun i => g i.1, fun α hα => ?_⟩
    rw [Fintype.sum_option, ← hg α hα, ← sum_coe_sort J]
    simp [wFirst]
  | cut M₁ M₂ n₁ n₂ lam c₀ _ _ hl hr ih₁ ih₂ => exact cov_cut ih₁ ih₂ lam c₀ hl hr

/-- Remove coordinate `i`. -/
noncomputable def base (i : Fin d) (β : Fin d →₀ ℕ) : Fin d →₀ ℕ := β.update i 0

lemma base_self (i : Fin d) (β : Fin d →₀ ℕ) : base i β i = 0 := by simp [base]
lemma base_ne {i j : Fin d} (h : j ≠ i) (β : Fin d →₀ ℕ) : base i β j = β j := by simp [base, Function.update_of_ne h]

/-- `M × [a, a + w)`: exponents whose base is in `M` and whose coordinate `i` is in `[a, a + w)`. -/
noncomputable def up (i : Fin d) (M : Finset (Fin d →₀ ℕ)) (a w : ℕ) : Finset (Fin d →₀ ℕ) :=
  (M ×ˢ Ico a (a + w)).image fun q => q.1.update i q.2

lemma mem_up {i : Fin d} {M : Finset (Fin d →₀ ℕ)} (hM : ∀ α ∈ M, α i = 0) {a w : ℕ} {β : Fin d →₀ ℕ} :
    β ∈ up i M a w ↔ base i β ∈ M ∧ a ≤ β i ∧ β i < a + w := by
  simp only [up, mem_image, mem_product, mem_Ico, Prod.exists]
  constructor
  · rintro ⟨α, x, ⟨hα, hx⟩, rfl⟩
    have : base i (α.update i x) = α := by
      ext j; by_cases h : j = i
      · subst h; rw [base_self, hM α hα]
      · rw [base_ne h]; simp [Function.update_of_ne h]
    rw [this]; simpa using ⟨hα, hx⟩
  · rintro ⟨h1, h2⟩
    refine ⟨base i β, β i, ⟨h1, h2⟩, ?_⟩
    ext j; by_cases h : j = i
    · subst h; simp
    · simp [base, Function.update_of_ne h]

lemma sum_base {i : Fin d} {J : Finset (Fin d)} (hi : i ∉ J) (g : Fin d → ℝ) (β : Fin d →₀ ℕ) :
    ∑ j ∈ J, g j * (base i β j : ℝ) = ∑ j ∈ J, g j * (β j : ℝ) :=
  sum_congr rfl fun j hj => by rw [base_ne (by rintro rfl; exact hi hj)]

lemma dotE_J (i : Fin d) {J : Finset (Fin d)} (hi : i ∉ J) (g : Fin d → ℝ) (β : Fin d →₀ ℕ) :
    dotE (fun j => if j = i then 1 else if j ∈ J then -g j else 0) β = β i - ∑ j ∈ J, g j * (β j : ℝ) := by
  classical
  unfold dotE
  rw [← add_sum_erase _ _ (mem_univ i)]
  simp only [if_true, one_mul]
  rw [sub_eq_add_neg, ← sum_neg_distrib]
  congr 1
  symm
  refine sum_subset_zero_on_sdiff (fun j hj => mem_erase.2 ⟨fun h => hi (h ▸ hj), mem_univ _⟩) (fun j hj => ?_) fun j hj => ?_
  · obtain ⟨h1, h2⟩ := mem_sdiff.1 hj
    simp [(mem_erase.1 h1).1, h2]
  · have : j ≠ i := fun h => hi (h ▸ hj)
    simp [this, hj]

/-- One block: `k + 1` rows in general position, `k + 2` long, are `k + 1` groups of `k + 2`. -/
lemma tiled_block {i : Fin d} {J : Finset (Fin d)} (hi : i ∉ J) {E : Finset (Fin d →₀ ℕ)} (hE0 : ∀ α ∈ E, α i = 0)
    (hc : E.card = J.card + 1) (hE : Indep J E) (a : ℕ) : Tiled (insert i J) (up i E a (J.card + 2)) (J.card + 1) := by
  classical
  set k := J.card with hk
  -- number the rows
  obtain ⟨pos, hinj, himg⟩ : ∃ pos : (Fin d →₀ ℕ) → ℕ, Set.InjOn pos E ∧ E.image pos = range (k + 1) := by
    refine ⟨fun α => if h : α ∈ E then (E.equivFin ⟨α, h⟩).1 else 0, fun α hα β hβ h => ?_, ?_⟩
    · have hα' : α ∈ E := hα
      have hβ' : β ∈ E := hβ
      simp only [hα', hβ', dif_pos] at h
      exact congrArg Subtype.val (E.equivFin.injective (Fin.ext h))
    · ext t
      simp only [mem_image, mem_range]
      constructor
      · rintro ⟨α, hα, rfl⟩; rw [dif_pos hα, ← hc]; exact (E.equivFin ⟨α, hα⟩).2
      · intro ht
        refine ⟨(E.equivFin.symm ⟨t, by rw [hc]; exact ht⟩).1, (E.equivFin.symm ⟨t, by rw [hc]; exact ht⟩).2, ?_⟩
        simp
  have hposlt : ∀ α ∈ E, pos α < k + 1 := fun α hα => mem_range.1 (himg ▸ mem_image_of_mem pos hα)
  set U := up i E a (k + 2) with hU
  have hUm : ∀ β, β ∈ U ↔ base i β ∈ E ∧ a ≤ β i ∧ β i < a + (k + 2) := fun β => mem_up hE0
  set c : (Fin d →₀ ℕ) → ℕ → ℕ := fun α t => t + if pos α < t then 1 else 0 with hcdef
  have key : ∀ t ≤ k + 1, Tiled (insert i J) (U.filter fun β => β i < a + c (base i β) t) t := by
    intro t
    induction t with
    | zero =>
      intro _
      have : (U.filter fun β => β i < a + c (base i β) 0) = ∅ := filter_eq_empty_iff.2 fun β hβ => by
        have := (hUm β).1 hβ; simp [hcdef]; omega
      rw [this]; exact Tiled.empty
    | succ t ih =>
      intro ht
      set T := U.filter fun β => a + c (base i β) t ≤ β i ∧ β i < a + c (base i β) (t + 1) with hT
      have hTm : ∀ β, β ∈ T ↔ base i β ∈ E ∧ a + c (base i β) t ≤ β i ∧ β i < a + c (base i β) (t + 1) := fun β => by
        rw [hT, mem_filter, hUm]
        constructor
        · rintro ⟨⟨h1, _⟩, h2⟩; exact ⟨h1, h2⟩
        · rintro ⟨h1, h2, h3⟩
          refine ⟨⟨h1, by omega, ?_⟩, h2, h3⟩
          have : c (base i β) (t + 1) ≤ k + 2 := by simp only [hcdef]; split_ifs <;> omega
          omega
      obtain ⟨g₀, g, hg⟩ := hE fun α => (a + c α t : ℕ) - 1 / 2
      have hT1 : Tiled (insert i J) T 1 := by
        refine Tiled.group T ?_ ?_
        · rw [card_insert_of_notMem hi, card_eq_sum_card_fiberwise (f := base i) (t := E) fun β hβ => ((hTm β).1 hβ).1]
          have hfib : ∀ α ∈ E, (T.filter fun β => base i β = α).card = 1 + if pos α = t then 1 else 0 := by
            intro α hα
            have : (T.filter fun β => base i β = α) = (Ico (a + c α t) (a + c α (t + 1))).image fun x => α.update i x := by
              ext β
              simp only [mem_filter, hTm, mem_image, mem_Ico]
              constructor
              · rintro ⟨⟨_, h2⟩, rfl⟩
                refine ⟨β i, h2, ?_⟩
                ext j; by_cases h : j = i
                · subst h; simp
                · simp [base, Function.update_of_ne h]
              · rintro ⟨x, hx, rfl⟩
                have e : base i (α.update i x) = α := by
                  ext j; by_cases h : j = i
                  · subst h; rw [base_self, hE0 α hα]
                  · rw [base_ne h]; simp [Function.update_of_ne h]
                rw [e]; exact ⟨⟨hα, by simpa using hx⟩, rfl⟩
            rw [this, card_image_of_injective _ fun x y h => by simpa using congrArg (fun f : Fin d →₀ ℕ => f i) h, Nat.card_Ico]
            simp only [hcdef]; split_ifs <;> omega
          rw [sum_congr rfl hfib, sum_add_distrib, sum_const, smul_eq_mul, mul_one, hc]
          congr 1
          obtain ⟨α₀, hα₀, hp⟩ : ∃ α ∈ E, pos α = t := mem_image.1 (himg ▸ mem_range.2 (by omega))
          rw [sum_eq_single α₀ (fun β hβ hne => if_neg fun h => hne (hinj hβ hα₀ (h.trans hp.symm))) fun h => absurd hα₀ h, if_pos hp]
        · intro μ
          obtain ⟨α₀, hα₀, hp⟩ : ∃ α ∈ E, pos α = t := mem_image.1 (himg ▸ mem_range.2 (by omega))
          -- the slope along `i` comes from the row with two exponents
          set gi : ℝ := μ (α₀.update i (a + t + 1)) - μ (α₀.update i (a + t)) with hgi
          obtain ⟨h₀, h, hh⟩ := hE fun α => μ (α.update i (a + c α t)) - gi * (a + c α t : ℕ)
          refine ⟨h₀, Function.update h i gi, fun β hβ => ?_⟩
          obtain ⟨hb, h1, h2⟩ := (hTm β).1 hβ
          have h3 := hh _ hb
          rw [sum_base hi] at h3
          have hupd : ∀ x, x = β i → (base i β).update i x = β := fun x hx => by
            ext j; by_cases h : j = i
            · subst h; simp [hx]
            · simp [base, Function.update_of_ne h]
          have hs : ∑ j ∈ insert i J, Function.update h i gi j * (β j : ℝ) = gi * β i + ∑ j ∈ J, h j * (β j : ℝ) := by
            rw [sum_insert hi, Function.update_self]
            congr 1
            exact sum_congr rfl fun j hj => by rw [Function.update_of_ne (by rintro rfl; exact hi hj)]
          rw [hs]
          rcases Nat.eq_or_lt_of_le h1 with heq | hlt
          · rw [hupd _ heq, heq] at h3; linarith
          · -- the second exponent of the row numbered `t`
            have hpt : pos (base i β) = t := by
              simp only [hcdef] at h2 hlt; split_ifs at h2 hlt <;> omega
            have hbα : base i β = α₀ := hinj hb hα₀ (hpt.trans hp.symm)
            have hct : c α₀ t = t := by simp [hcdef, hp]
            have hβi : β i = a + t + 1 := by
              rw [hbα] at h2 hlt; simp only [hcdef, hp] at h2 hlt; split_ifs at h2 hlt <;> omega
            have hβ' : α₀.update i (a + t + 1) = β := by rw [← hbα]; exact hupd _ hβi.symm
            rw [hbα, hct] at h3
            rw [hβ'] at hgi
            rw [hβi]
            push_cast at h3 ⊢
            linarith
      have hcut := Tiled.cut _ _ _ _ (fun j => if j = i then 1 else if j ∈ J then -g j else 0) g₀ (ih (by omega)) hT1 (fun β hβ => ?_) fun β hβ => ?_
      · convert hcut using 1
        ext β
        simp only [mem_union, mem_filter, hTm, hUm]
        have hmono : c (base i β) t ≤ c (base i β) (t + 1) := by simp only [hcdef]; split_ifs <;> omega
        have hle : c (base i β) (t + 1) ≤ k + 2 := by simp only [hcdef]; split_ifs <;> omega
        constructor
        · rintro ⟨⟨h1, h2, h3⟩, h4⟩
          by_cases h : β i < a + c (base i β) t
          · exact Or.inl ⟨⟨h1, h2, h3⟩, h⟩
          · exact Or.inr ⟨h1, not_lt.1 h, h4⟩
        · rintro (⟨⟨h1, h2, h3⟩, h4⟩ | ⟨h1, h2, h3⟩)
          · exact ⟨⟨h1, h2, h3⟩, by omega⟩
          · exact ⟨⟨h1, by omega, by omega⟩, h3⟩
      · obtain ⟨hβU, hlt⟩ := mem_filter.1 hβ
        have h1 := hg _ ((hUm β).1 hβU).1
        rw [sum_base hi] at h1
        rw [dotE_J i hi]
        have : ((β i : ℕ) : ℝ) + 1 ≤ (a + c (base i β) t : ℕ) := by exact_mod_cast hlt
        linarith
      · obtain ⟨hb, hge, _⟩ := (hTm β).1 hβ
        have h1 := hg _ hb
        rw [sum_base hi] at h1
        rw [dotE_J i hi]
        have : ((a + c (base i β) t : ℕ) : ℝ) ≤ β i := by exact_mod_cast hge
        linarith
  have := key (k + 1) le_rfl
  rwa [filter_true_of_mem fun β hβ => by
    have h1 := (hUm β).1 hβ
    have h2 := hposlt _ h1.1
    simp only [hcdef, h2, if_true]; omega] at this

/-- Rows can be made as long as needed, in steps of `|J| + 2`. -/
lemma Tiled.up {i : Fin d} {J : Finset (Fin d)} (hi : i ∉ J) {M : Finset (Fin d →₀ ℕ)} {n : ℕ} (h : Tiled J M n) (hM : ∀ α ∈ M, α i = 0) (a l : ℕ) :
    Tiled (insert i J) (DerivativeWorth.up i M a ((J.card + 2) * l)) (n * (J.card + 1) * l) := by
  classical
  induction h with
  | empty => simpa [DerivativeWorth.up] using Tiled.empty
  | group E hc hE =>
    induction l with
    | zero => simpa [DerivativeWorth.up] using Tiled.empty
    | succ l ih =>
      have hb := tiled_block hi hM hc hE (a + (J.card + 2) * l)
      have hdot : ∀ α : Fin d →₀ ℕ, dotE (Pi.single i (1:ℝ)) α = α i := fun α => by simp [dotE, Pi.single_apply]
      have := Tiled.cut _ _ _ _ (Pi.single i 1) ((a + (J.card + 2) * l : ℕ) - 1 / 2 : ℝ) ih hb (fun β hβ => ?_) fun β hβ => ?_
      · convert this using 1
        · ext β; simp only [mem_union, mem_up hM, Nat.mul_succ]
          generalize (J.card + 2) * l = w
          constructor
          · rintro ⟨h1, h2, h3⟩
            by_cases h : β i < a + w
            · exact Or.inl ⟨h1, h2, h⟩
            · exact Or.inr ⟨h1, by omega, by omega⟩
          · rintro (⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩)
            · exact ⟨h1, by omega, by omega⟩
            · exact ⟨h1, by omega, by omega⟩
        · ring
      · rw [hdot]
        have : ((β i : ℕ) : ℝ) + 1 ≤ (a + (J.card + 2) * l : ℕ) := by exact_mod_cast ((mem_up hM).1 hβ).2.2
        linarith
      · rw [hdot]
        have : ((a + (J.card + 2) * l : ℕ) : ℝ) ≤ β i := by exact_mod_cast ((mem_up hM).1 hβ).2.1
        linarith
  | cut M₁ M₂ n₁ n₂ lam c₀ _ _ hl hr ih₁ ih₂ =>
    have hM₁ : ∀ α ∈ M₁, α i = 0 := fun α hα => hM α (mem_union_left _ hα)
    have hM₂ : ∀ α ∈ M₂, α i = 0 := fun α hα => hM α (mem_union_right _ hα)
    have hdot : ∀ β : Fin d →₀ ℕ, dotE (Function.update lam i 0) β = dotE lam (base i β) := fun β => by
      unfold dotE
      refine sum_congr rfl fun j _ => ?_
      by_cases h : j = i
      · subst h; simp [base_self]
      · rw [Function.update_of_ne h, base_ne h]
    have := Tiled.cut _ _ _ _ (Function.update lam i 0) c₀ (ih₁ hM₁) (ih₂ hM₂) (fun β hβ => ?_) fun β hβ => ?_
    · convert this using 1
      · ext β; simp only [mem_union, mem_up hM, mem_up hM₁, mem_up hM₂]; tauto
      · ring
    · rw [hdot]; exact hl _ ((mem_up hM₁).1 hβ).1
    · rw [hdot]; exact hr _ ((mem_up hM₂).1 hβ).1

/-- Blocks of side `q` in the directions `J`. -/
theorem tiled_box {q : ℕ} (hq : 0 < q) (J : Finset (Fin d)) : (J.card + 1).factorial ∣ q → ∃ N, N * (J.card + 1) = q ^ J.card ∧
    ∀ (b : Fin d → ℕ) (E : Finset (Fin d →₀ ℕ)), (∀ α, α ∈ E ↔ ∀ i, α i / (if i ∈ J then q else 1) = b i) → Tiled J E N := by
  classical
  induction J using Finset.induction_on with
  | empty =>
    intro _
    refine ⟨1, by simp, fun b E hE => ?_⟩
    have : E = {Finsupp.equivFunOnFinite.symm b} := by
      ext α; rw [hE, mem_singleton]
      constructor
      · intro h; ext i; simpa using h i
      · rintro rfl i; simp
    rw [this]
    exact Tiled.group _ (by simp) fun μ => ⟨μ (Finsupp.equivFunOnFinite.symm b), 0, by simp⟩
  | insert i J hi ih =>
    intro hdvd
    rw [card_insert_of_notMem hi] at hdvd ⊢
    obtain ⟨N, hN, hT⟩ := ih ((Nat.factorial_dvd_factorial (Nat.le_succ _)).trans hdvd)
    obtain ⟨l, hl⟩ : J.card + 2 ∣ q := (Nat.dvd_factorial (by omega) le_rfl).trans hdvd
    refine ⟨N * (J.card + 1) * l, by rw [pow_succ, ← hN, hl]; ring, fun b E hE => ?_⟩
    -- the face where coordinate `i` is zero
    set M := (E.image (base i)) with hMdef
    have hEi : ∀ α ∈ E, b i * q ≤ α i ∧ α i < b i * q + q := fun α hα => by
      have := (hE α).1 hα i
      rw [if_pos (mem_insert_self i J)] at this
      rw [← this]; exact ⟨Nat.div_mul_le_self _ _, Nat.lt_div_mul_add hq⟩
    have hMm : ∀ α, α ∈ M ↔ ∀ j, α j / (if j ∈ J then q else 1) = Function.update b i 0 j := by
      intro α
      constructor
      · intro hα j
        obtain ⟨β, hβ, rfl⟩ := mem_image.1 hα
        by_cases h : j = i
        · subst h; simp [base_self]
        · rw [base_ne h, Function.update_of_ne h, ← (hE β).1 hβ j]; simp [mem_insert, h]
      · intro h
        have h0 : α i = 0 := by simpa [hi] using h i
        refine mem_image.2 ⟨α.update i (b i * q), (hE _).2 fun j => ?_, ?_⟩
        · by_cases hj : j = i
          · subst hj; simp [Nat.mul_div_cancel _ hq]
          · have := h j
            rw [Function.update_of_ne hj] at this
            simpa [mem_insert, hj, Function.update_of_ne hj] using this
        · ext j; by_cases hj : j = i
          · subst hj; rw [base_self, h0]
          · rw [base_ne hj]; simp [Function.update_of_ne hj]
    have hM0 : ∀ α ∈ M, α i = 0 := fun α hα => by obtain ⟨β, _, rfl⟩ := mem_image.1 hα; exact base_self i β
    have := (hT _ M hMm).up hi hM0 (b i * q) l
    rw [← hl] at this
    convert this using 1
    ext β
    rw [mem_up hM0]
    constructor
    · intro h; exact ⟨mem_image_of_mem _ h, hEi β h⟩
    · rintro ⟨h1, h2, h3⟩
      refine (hE β).2 fun j => ?_
      by_cases hj : j = i
      · subst hj; rw [if_pos (mem_insert_self _ _)]
        exact Nat.div_eq_of_lt_le h2 (by rw [add_mul, one_mul]; exact h3)
      · have := (hMm _).1 h1 j
        rw [base_ne hj, Function.update_of_ne hj] at this
        simpa [mem_insert, hj] using this

theorem hasCell_first (J : Finset (Fin d)) : ∃ N, N * (J.card + 1) = ∏ i, (if i ∈ J then (J.card + 1).factorial else 1) ∧
    HasCell (wFirst J) (fun i => if i ∈ J then (J.card + 1).factorial else 1) N := by
  obtain ⟨N, hN, h⟩ := tiled_box (Nat.factorial_pos (J.card + 1)) J dvd_rfl
  refine ⟨N, ?_, fun E b hE => (h b E hE).cov⟩
  rw [hN, prod_ite_mem, univ_inter, prod_const]

end DerivativeWorth
