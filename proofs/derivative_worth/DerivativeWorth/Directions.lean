import DerivativeWorth.Limit
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Topology.Algebra.Module.FiniteDimension

/-! Any directions, and a length scale (or a full matrix of them) for the inputs, by a change of coordinates. -/

open Metric Filter Topology Set Module Matrix

namespace DerivativeWorth

variable {d : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- `exp (-ε² s(z) / 2 + z · y)`. -/
noncomputable def bumpS (s : (Fin d → ℝ) → ℝ) (y : Fin d → ℝ) (q : ℝ × (Fin d → ℝ)) : ℝ :=
  Real.exp (-(q.1 ^ 2 * s q.2) / 2 + ∑ i, q.2 i * y i)

lemma contDiff_bumpS {s : (Fin d → ℝ) → ℝ} (hs : ∀ k : ℕ, ContDiff ℝ k s) (y : Fin d → ℝ) (k : ℕ) : ContDiff ℝ k (bumpS s y) := by
  have hc : ∀ i : Fin d, ContDiff ℝ k fun q : ℝ × (Fin d → ℝ) => q.2 i := fun i =>
    (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin d => ℝ) i).contDiff.comp contDiff_snd
  unfold bumpS
  exact Real.contDiff_exp.comp ((((contDiff_fst.pow 2).mul ((hs k).comp contDiff_snd)).neg.div_const 2).add
    (ContDiff.sum fun i _ => (hc i).mul contDiff_const))

/-- Independence for every kernel that is, up to a factor in `y`, `exp (-s(x) / 2 + x · y)` with `s` quadratic. -/
theorem independent_of_quadratic {φ : (Fin d → ℝ) → H} (hφ : ∀ k : ℕ, ContDiff ℝ k φ) {s : (Fin d → ℝ) → ℝ} (hs : ∀ k : ℕ, ContDiff ℝ k s)
    (hhom : ∀ (c : ℝ) x, s (c • x) = c ^ 2 * s x) {σ : (Fin d → ℝ) → (Fin d → ℝ)} {e : (Fin d → ℝ) → ℝ} (he : ∀ y, e y ≠ 0)
    (hker : ∀ x y, inner ℝ (φ x) (φ (σ y)) = e y * Real.exp (-(s x) / 2 + ∑ i, x i * y i)) (m : ℕ) :
    LinearIndependent ℝ fun α : shapes d m => mixedDeriv ax (α.1 : Fin d → ℕ) φ 0 := by
  classical
  rw [Fintype.linearIndependent_iff]
  intro c hc
  -- strong downward induction on the degree
  suffices hdeg : ∀ j k, k + j = m + 1 → ∀ α : shapes d m, k ≤ ∑ i, α.1 i → c α = 0 from
    fun α => hdeg (m + 1) 0 (by omega) α (Nat.zero_le _)
  intro j
  induction j with
  | zero => intro k hk α hα; have := mem_shapes.1 α.2; omega
  | succ j ih =>
    intro k hk
    have hhigh := ih (k + 1) (by omega)
    -- the top-degree polynomial vanishes everywhere
    let lst : (Fin d →₀ ℕ) → List (Fin d) := fun α => (List.finRange d).flatMap fun i => List.replicate (α i) i
    have hlst : ∀ α : Fin d →₀ ℕ, dirs (ax (d := d)) (α : Fin d → ℕ) = (lst α).map ax := fun α => rfl
    have hlen : ∀ α : Fin d →₀ ℕ, (lst α).length = ∑ i, α i := fun α => by
      have := length_dirs (ax (d := d)) (α : Fin d → ℕ)
      rwa [hlst, List.length_map] at this
    have hprod : ∀ (α : Fin d →₀ ℕ) (y : Fin d → ℝ), ((lst α).map y).prod = ∏ i, y i ^ α i := fun α y => by
      rw [Finset.prod_list_map_count]
      rw [Finset.prod_subset (Finset.subset_univ _) (fun i _ hi => by rw [List.count_eq_zero.2 (by simpa using hi), pow_zero])]
      exact Finset.prod_congr rfl fun i _ => by rw [count_idx (fun i => α i) i]
    have hzero : ∀ y : Fin d → ℝ, ∑ α : shapes d m, (if ∑ i, α.1 i = k then c α else 0) * ∏ i, y i ^ α.1 i = 0 := by
      intro y
      set G : (Fin d →₀ ℕ) → ℝ → ℝ := fun α ε => listDeriv (((lst α).map ax).map fun v => ((0:ℝ), v)) (bumpS s y) (ε, 0) with hG
      have hGcont : ∀ α, Continuous (G α) := fun α =>
        (listDeriv_contDiff (n := 0) _ (contDiff_bumpS hs y _)).continuous.comp (continuous_id.prodMk continuous_const)
      have hG0 : ∀ α, G α 0 = ∏ i, y i ^ α i := fun α => by
        have h1 := congrFun (listDeriv_slice (F := bumpS s y) 0 ((lst α).map ax)) 0
        have h2 : (fun z : Fin d → ℝ => bumpS s y (0, z)) = fun x => Real.exp (∑ i, x i * y i) := by funext z; simp [bumpS]
        rw [h2, listDeriv_exp] at h1
        rw [hG]; simp only [← h1, hprod]; simp
      -- the relation at scale `ε`
      have hrel : ∀ ε : ℝ, 0 < ε → ∑ α : shapes d m, c α * ((ε⁻¹) ^ (∑ i, α.1 i) * G α.1 ε) = 0 := by
        intro ε hε
        have h0 : (inner ℝ (∑ α : shapes d m, c α • mixedDeriv ax (α.1 : Fin d → ℕ) φ 0) (φ (σ (ε⁻¹ • y))) : ℝ) = 0 := by rw [hc, inner_zero_left]
        rw [sum_inner] at h0
        set a : ℝ := e (ε⁻¹ • y) with ha
        have hterm : ∀ α : shapes d m, (inner ℝ (c α • mixedDeriv ax (α.1 : Fin d → ℕ) φ 0) (φ (σ (ε⁻¹ • y))) : ℝ) =
            a * (c α * ((ε⁻¹) ^ (∑ i, α.1 i) * G α.1 ε)) := by
          intro α
          have h1 := congrFun (listDeriv_inner (dirs ax (α.1 : Fin d → ℕ)) (hφ _) (φ (σ (ε⁻¹ • y)))) 0
          have h2 : (fun x => (inner ℝ (φ x) (φ (σ (ε⁻¹ • y))) : ℝ)) = fun x => a * bumpS s y (ε, ε⁻¹ • x) := by
            funext x
            rw [hker, ha, bumpS]
            congr 3
            · simp only [hhom]
              rw [← mul_assoc, ← mul_pow, mul_inv_cancel₀ hε.ne', one_pow, one_mul]
            · exact Finset.sum_congr rfl fun i _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring
          have hsm : ContDiff ℝ (dirs ax (α.1 : Fin d → ℕ)).length (fun z : Fin d → ℝ => bumpS s y (ε, z)) :=
            (contDiff_bumpS hs y _).comp (contDiff_const.prodMk contDiff_id)
          rw [h2, listDeriv_const_mul a _ (fun x => bumpS s y (ε, ε⁻¹ • x)) (hsm.comp (contDiff_id.const_smul ε⁻¹)),
            listDeriv_comp_smul ε⁻¹ _ (fun z => bumpS s y (ε, z)) hsm, listDeriv_slice] at h1
          rw [real_inner_smul_left]
          unfold mixedDeriv
          rw [← h1, length_dirs]
          simp only [hG, hlst, smul_zero]; ring
        simp only [hterm, ← Finset.mul_sum] at h0
        exact (mul_eq_zero.1 h0).resolve_left (he _)
      have hlim : Tendsto (fun ε : ℝ => ∑ α : shapes d m, c α * (ε ^ k * (ε⁻¹) ^ (∑ i, α.1 i) * G α.1 ε)) (𝓝[>] 0)
          (𝓝 (∑ α : shapes d m, (if ∑ i, α.1 i = k then c α else 0) * ∏ i, y i ^ α.1 i)) := by
        refine tendsto_finsetSum _ fun α _ => ?_
        have hGl : Tendsto (G α.1) (𝓝[>] 0) (𝓝 (∏ i, y i ^ α.1 i)) := by
          rw [← hG0]; exact ((hGcont α.1).tendsto 0).mono_left nhdsWithin_le_nhds
        rcases lt_trichotomy (∑ i, α.1 i) k with hlt | heq | hgt
        · rw [if_neg hlt.ne, zero_mul]
          have hp : Tendsto (fun ε : ℝ => ε ^ (k - ∑ i, α.1 i)) (𝓝[>] 0) (𝓝 0) := by
            have := (continuous_pow (M := ℝ) (k - ∑ i, α.1 i)).tendsto 0
            rw [zero_pow (by omega)] at this
            exact this.mono_left nhdsWithin_le_nhds
          have := (hp.mul hGl).const_mul (c α)
          simp only [zero_mul, mul_zero] at this
          refine this.congr' ?_
          filter_upwards [self_mem_nhdsWithin] with ε hε
          have hε' : ε ≠ 0 := ne_of_gt hε
          congr 2
          rw [inv_pow, ← div_eq_mul_inv, eq_div_iff (pow_ne_zero _ hε'), ← pow_add]; congr 1; omega
        · rw [if_pos heq]
          refine (hGl.const_mul (c α)).congr' ?_
          filter_upwards [self_mem_nhdsWithin] with ε hε
          have hε' : ε ≠ 0 := ne_of_gt hε
          rw [heq, ← mul_pow, mul_inv_cancel₀ hε', one_pow, one_mul]
        · rw [hhigh α hgt, if_neg hgt.ne']; simp
      refine tendsto_nhds_unique hlim (tendsto_const_nhds.congr' ?_)
      filter_upwards [self_mem_nhdsWithin] with ε hε
      have := congrArg (fun r => ε ^ k * r) (hrel ε hε)
      simp only [mul_zero, Finset.mul_sum] at this
      rw [← this]
      exact Finset.sum_congr rfl fun α _ => by ring
    -- so its coefficients vanish
    set P : MvPolynomial (Fin d) ℝ := ∑ α : shapes d m, MvPolynomial.monomial α.1 (if ∑ i, α.1 i = k then c α else 0) with hP
    have hP0 : P = 0 := MvPolynomial.funext fun y => by
      rw [hP, map_sum, map_zero]
      refine (Finset.sum_congr rfl fun α _ => ?_).trans (hzero y)
      rw [MvPolynomial.eval_monomial, Finsupp.prod_fintype _ _ (by simp)]
    intro α hα
    rcases Nat.eq_or_lt_of_le hα with heq | hlt
    · have h1 := congrArg (MvPolynomial.lcoeff (R := ℝ) α.1) hP0
      simp only [hP, map_sum, map_zero, MvPolynomial.lcoeff_apply, MvPolynomial.coeff_monomial] at h1
      rw [Finset.sum_eq_single α (fun β _ hβ => if_neg fun h => hβ (Subtype.ext h)) (by simp)] at h1
      simpa [heq.symm] using h1
    · exact hhigh α hlt


lemma dot_mulVec_self (B : Matrix (Fin d) (Fin d) ℝ) (x y : Fin d → ℝ) : (B *ᵥ x) ⬝ᵥ (B *ᵥ y) = x ⬝ᵥ ((Bᵀ * B) *ᵥ y) := by
  rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec x, Matrix.vecMul_transpose]

/-- Kernels `exp (-|B (x - y)|² / 2)` with `B` invertible: one length scale per input is `B` diagonal. -/
theorem independent_of_matrix {φ : (Fin d → ℝ) → H} (hφ : ∀ k : ℕ, ContDiff ℝ k φ) {B : Matrix (Fin d) (Fin d) ℝ} (hB : IsUnit B.det)
    (hker : ∀ x y, inner ℝ (φ x) (φ y) = Real.exp (-((B *ᵥ (x - y)) ⬝ᵥ (B *ᵥ (x - y))) / 2)) (m : ℕ) :
    LinearIndependent ℝ fun α : shapes d m => mixedDeriv ax (α.1 : Fin d → ℕ) φ 0 := by
  have hdet : IsUnit (Bᵀ * B).det := by rw [Matrix.det_mul, Matrix.det_transpose]; exact hB.mul hB
  have hlin : ∀ k : ℕ, ContDiff ℝ k fun x : Fin d → ℝ => (B *ᵥ x) ⬝ᵥ (B *ᵥ x) := fun k => by
    have h : ∀ i, ContDiff ℝ k fun x : Fin d → ℝ => (B *ᵥ x) i := fun i => by
      simp only [Matrix.mulVec, dotProduct]
      exact ContDiff.sum fun j _ => contDiff_const.mul (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin d => ℝ) j).contDiff
    simp only [dotProduct]
    exact ContDiff.sum fun i _ => (h i).mul (h i)
  refine independent_of_quadratic hφ (s := fun x => (B *ᵥ x) ⬝ᵥ (B *ᵥ x)) hlin (fun c x => ?_) (σ := fun y => (Bᵀ * B)⁻¹ *ᵥ y)
    (e := fun y => Real.exp (-((B *ᵥ ((Bᵀ * B)⁻¹ *ᵥ y)) ⬝ᵥ (B *ᵥ ((Bᵀ * B)⁻¹ *ᵥ y))) / 2)) (fun y => (Real.exp_pos _).ne') (fun x y => ?_) m
  · simp only [Matrix.mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]; ring
  · rw [hker, ← Real.exp_add]
    congr 1
    set z := (Bᵀ * B)⁻¹ *ᵥ y with hz
    have hxz : (B *ᵥ x) ⬝ᵥ (B *ᵥ z) = ∑ i, x i * y i := by
      rw [dot_mulVec_self, hz, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hdet, Matrix.one_mulVec]; rfl
    have hzx : (B *ᵥ z) ⬝ᵥ (B *ᵥ x) = ∑ i, x i * y i := by rw [dotProduct_comm]; exact hxz
    rw [Matrix.mulVec_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub, hxz, hzx]; ring

/-- A change of coordinates keeps the kernel in the same family. -/
lemma comp_kernel {φ : (Fin d → ℝ) → H} (hφ : ∀ k : ℕ, ContDiff ℝ k φ) {B : Matrix (Fin d) (Fin d) ℝ} (hB : IsUnit B.det)
    (hker : ∀ x y, inner ℝ (φ x) (φ y) = Real.exp (-((B *ᵥ (x - y)) ⬝ᵥ (B *ᵥ (x - y))) / 2)) (A : (Fin d → ℝ) ≃ₗ[ℝ] (Fin d → ℝ)) :
    (∀ k : ℕ, ContDiff ℝ k fun x => φ (A x)) ∧
      ∀ m, LinearIndependent ℝ fun α : shapes d m => mixedDeriv ax (α.1 : Fin d → ℕ) (fun x => φ (A x)) 0 := by
  have h1 : ∀ k : ℕ, ContDiff ℝ k fun x => φ (A x) := fun k => (hφ k).comp A.toContinuousLinearEquiv.contDiff
  refine ⟨h1, independent_of_matrix h1 (B := B * LinearMap.toMatrix' A.toLinearMap) ?_ fun x y => ?_⟩
  · rw [Matrix.det_mul]
    refine hB.mul ?_
    rw [LinearMap.det_toMatrix']; exact LinearEquiv.isUnit_det' A
  · rw [hker, ← map_sub, ← Matrix.mulVec_mulVec]
    have : LinearMap.toMatrix' A.toLinearMap *ᵥ (x - y) = A (x - y) := by
      rw [← Matrix.toLin'_apply, Matrix.toLin'_toMatrix']; rfl
    rw [this]

lemma listDeriv_comp_linear (A : (Fin d → ℝ) →ₗ[ℝ] (Fin d → ℝ)) (φ : (Fin d → ℝ) → H) (l : List (Fin d → ℝ)) :
    listDeriv l (fun x => φ (A x)) = fun x => listDeriv (l.map A) φ (A x) := by
  induction l with
  | nil => rfl
  | cons v l ih => funext x; simp only [listDeriv, List.map_cons, ih, lineDeriv, map_add, map_smul]

/-- What the design observes: derivatives along lists of the directions `V`. -/
def dataV {κ : Type*} {n : ℕ} (V : Fin d → Fin d → ℝ) (L : κ → List (Fin d)) (φ : (Fin d → ℝ) → H) (y : Fin n → Fin d → ℝ) : Set H :=
  {w | ∃ j a, w = listDeriv ((L a).map V) φ (y j)}

/-- The worst error over `K` of `n` points with the derivatives `L` along `V` is below that of the plain design `P`. -/
def BeatsV {κ : Type*} {n : ℕ} (V : Fin d → Fin d → ℝ) (L : κ → List (Fin d)) (φ : (Fin d → ℝ) → H) (K : Set (Fin d → ℝ)) (t : ℝ)
    (x : Fin n → Fin d → ℝ) (P : Finset (Fin d → ℝ)) : Prop :=
  ∃ y ∈ K, ∀ z ∈ K, infDist (φ (t • z)) (Submodule.span ℝ (dataV V L φ fun j => t • x j) : Set H) <
    infDist (φ (t • y)) (Submodule.span ℝ (φ '' (P : Set (Fin d → ℝ))) : Set H)

/-- `L` carries `r` numbers per point, and each is worth one plain point in the limit: for long length scales and `n` large, `n` well-placed points with
the derivatives `L` along `V` beat every design of at most `(1 - δ) n r` plain points. -/
def DeadEven {κ : Type*} (V : Fin d → Fin d → ℝ) (L : κ → List (Fin d)) (r : ℕ) (φ : (Fin d → ℝ) → H) : Prop :=
  ∀ K : Set (Fin d → ℝ), IsCompact K → (interior K).Nonempty → ∀ δ : ℝ, 0 < δ →
    ∃ N₀ : ℕ, ∀ n ≥ N₀, ∃ x : Fin n → Fin d → ℝ, (∀ j, x j ∈ interior K) ∧ ∃ t₀ : ℝ, 0 < t₀ ∧ ∀ t, 0 < t → t < t₀ → ∀ P : Finset (Fin d → ℝ),
      (P.card : ℝ) ≤ (1 - δ) * (n * r) → BeatsV V L φ K t x P

/-- Change of coordinates: from the inputs to any `d` independent directions. -/
lemma deadEven_directions {κ : Type*} {V : Fin d → Fin d → ℝ} (hV : LinearIndependent ℝ V) {L : κ → List (Fin d)} {r : ℕ} {φ : (Fin d → ℝ) → H}
    (h : ∀ A : (Fin d → ℝ) ≃ₗ[ℝ] (Fin d → ℝ), (∀ i, A (ax i) = V i) → DeadEven ax L r fun x => φ (A x)) : DeadEven V L r φ := by
  classical
  let b : Basis (Fin d) ℝ (Fin d → ℝ) := basisOfLinearIndependentOfCardEqFinrank' V hV (by simp)
  have hb : ∀ i, b i = V i := fun i => by simp [b]
  let A : (Fin d → ℝ) ≃ₗ[ℝ] (Fin d → ℝ) := b.equivFun.symm
  have hA : ∀ i, A (ax i) = V i := fun i => by
    rw [← hb]; simp [A, Basis.equivFun_symm_apply, ax, Pi.single_apply]
  let Ac := A.toContinuousLinearEquiv
  intro K hK hKi δ hδ
  have hK' : IsCompact (Ac ⁻¹' K) := Ac.toHomeomorph.isCompact_preimage.2 hK
  have hKi' : (interior (Ac ⁻¹' K)).Nonempty := by
    obtain ⟨y, hy⟩ := hKi
    exact ⟨Ac.symm y, by
      have : Ac.toHomeomorph ⁻¹' interior K ⊆ interior (Ac ⁻¹' K) := preimage_interior_subset_interior_preimage Ac.continuous
      exact this (by simpa using hy)⟩
  obtain ⟨N₀, hN₀⟩ := h A hA _ hK' hKi' δ hδ
  refine ⟨N₀, fun n hn => ?_⟩
  obtain ⟨x, hxK, t₀, ht₀, hx⟩ := hN₀ n hn
  have hin : ∀ j, A (x j) ∈ interior K := fun j => by
    have h1 : x j ∈ interior (Ac.toHomeomorph ⁻¹' K) := hxK j
    rw [← Ac.toHomeomorph.preimage_interior] at h1
    exact h1
  refine ⟨fun j => A (x j), hin, t₀, ht₀, fun t ht htt P hP => ?_⟩
  obtain ⟨y, hy, hb'⟩ := hx t ht htt (P.image A.symm) (le_trans (by exact_mod_cast Finset.card_image_le) hP)
  refine ⟨A y, hy, fun z hz => ?_⟩
  have h1 := hb' (A.symm z) (by show A (A.symm z) ∈ K; simpa using hz)
  have e1 : dataV ax L (fun x => φ (A x)) (fun j => t • x j) = dataV V L φ fun j => t • A (x j) := by
    ext w; unfold dataV
    simp only [mem_setOf_eq]
    refine exists_congr fun j => exists_congr fun a => ?_
    have h2 := congrFun (listDeriv_comp_linear A.toLinearMap φ ((L a).map ax)) (t • x j)
    simp only [LinearEquiv.coe_coe, List.map_map, map_smul] at h2
    rw [h2]
    have h3 : (⇑A ∘ ax) = V := funext hA
    rw [h3]
  have e2 : (fun x => φ (A x)) '' ((P.image A.symm : Finset (Fin d → ℝ)) : Set (Fin d → ℝ)) = φ '' (P : Set (Fin d → ℝ)) := by
    ext w; simp
  rw [e1, e2] at h1
  simpa only [map_smul, LinearEquiv.apply_symm_apply] using h1

/-- **The general theorem, first order.** Kernel `exp (-|B (x - y)|² / 2)`, `B` invertible (any length scales). Each point observes the value and the slopes
along `|J|` of the independent directions `V`: `|J| + 1` numbers. -/
theorem worth_first_aux (hd : 0 < d) {φ : (Fin d → ℝ) → H} (hφ : ∀ k : ℕ, ContDiff ℝ k φ) {B : Matrix (Fin d) (Fin d) ℝ} (hB : IsUnit B.det)
    (hker : ∀ x y, inner ℝ (φ x) (φ y) = Real.exp (-((B *ᵥ (x - y)) ⬝ᵥ (B *ᵥ (x - y))) / 2)) {V : Fin d → Fin d → ℝ} (hV : LinearIndependent ℝ V)
    (J : Finset (Fin d)) : DeadEven V (slopes J) (J.card + 1) φ := by
  refine deadEven_directions hV fun A _ K hK hKi δ hδ => ?_
  obtain ⟨h1, h2⟩ := comp_kernel hφ hB hker A
  have := dead_even_first hd J h1 h2 hK hKi hδ
  simpa [BeatsV, BeatsL, dataV, dataL] using this

/-- **One direction, any order:** the derivatives of order `0, ..., p` along `V i₀`: `p + 1` numbers. -/
theorem worth_one_aux {φ : (Fin d → ℝ) → H} (hφ : ∀ k : ℕ, ContDiff ℝ k φ) {B : Matrix (Fin d) (Fin d) ℝ} (hB : IsUnit B.det)
    (hker : ∀ x y, inner ℝ (φ x) (φ y) = Real.exp (-((B *ᵥ (x - y)) ⬝ᵥ (B *ᵥ (x - y))) / 2)) {V : Fin d → Fin d → ℝ} (hV : LinearIndependent ℝ V)
    (p : ℕ) (i₀ : Fin d) : DeadEven V (fun a : Fin (p + 1) => List.replicate a.1 i₀) (p + 1) φ := by
  refine deadEven_directions hV fun A _ K hK hKi δ hδ => ?_
  obtain ⟨h1, h2⟩ := comp_kernel hφ hB hker A
  have := dead_even_one p i₀ h1 h2 hK hKi hδ
  simpa [BeatsV, BeatsL, dataV, dataL] using this

/-- **Two directions, any order:** all derivatives of total order at most `p` along `V i₀` and `V i₁`: `C(p + 2, 2)` numbers. -/
theorem worth_two_aux {φ : (Fin d → ℝ) → H} (hφ : ∀ k : ℕ, ContDiff ℝ k φ) {B : Matrix (Fin d) (Fin d) ℝ} (hB : IsUnit B.det)
    (hker : ∀ x y, inner ℝ (φ x) (φ y) = Real.exp (-((B *ᵥ (x - y)) ⬝ᵥ (B *ᵥ (x - y))) / 2)) {V : Fin d → Fin d → ℝ} (hV : LinearIndependent ℝ V)
    (p : ℕ) {i₀ i₁ : Fin d} (h01 : i₀ ≠ i₁) :
    DeadEven V (fun a : Pairs p => List.replicate a.1.1 i₀ ++ List.replicate a.1.2 i₁) ((p + 2).choose 2) φ := by
  refine deadEven_directions hV fun A _ K hK hKi δ hδ => ?_
  obtain ⟨h1, h2⟩ := comp_kernel hφ hB hker A
  exact dead_even_two p h01 h1 h2 hK hKi hδ

end DerivativeWorth
