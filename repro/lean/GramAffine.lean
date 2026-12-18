/-
GramAffine.lean · pure Lean 4 core (no Mathlib, no sorry, no native_decide).

The combinatorial core of the arbitrary-H affine screening bound (Section 3, Theorem 1), in exact integer arithmetic.

(1) `quad_le_modular`: for any integer matrix G and any 0/1 indicator s,
      sum_i sum_j [s_i][s_j] G_ij  ≤  sum_i [s_i] d_i,   where d_i = sum_j max(0, G_ij).
    With G = X Xᵀ (a Gram matrix) the left side is ‖sᵀX‖², so the squared subset support is bounded by a modular
    (per-head additive) function. Neither symmetry, positive semidefiniteness nor submodularity is assumed.
(2) `coupled_le_affine`: if a per-subset quantity N_s (e.g. r·‖q_S‖ + b·‖E_S‖) satisfies N_s ≤ t + sum_{i∈S} a_i
    for every subset, then for every subset S and centres C,
      sum_{i∈S} C_i + N_S ≤ t + sum_i max(0, C_i + a_i).
    The coupled subset maximum is therefore ≤ the per-head affine bound. That bound costs O(H) per key and has no
    2^H enumeration.
The scalar tangent step sqrt(y) ≤ (λ + y/λ)/2 (λ > 0), which turns (1) into an affine bound on ‖sᵀX‖, is the
AM–GM inequality (√y − λ)² ≥ 0. It is not formalised here.
-/
namespace GramAffine

/-- Sum of f over Fin n, by recursion on n. -/
def sumFin : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumFin n (fun i => f i.castSucc) + f (Fin.last n)

theorem sumFin_mono : ∀ (n : Nat) (f g : Fin n → Int), (∀ i, f i ≤ g i) → sumFin n f ≤ sumFin n g := by
  intro n
  induction n with
  | zero => intro f g _; exact Int.le_refl 0
  | succ n ih =>
    intro f g h
    show sumFin n (fun i => f i.castSucc) + f (Fin.last n) ≤ sumFin n (fun i => g i.castSucc) + g (Fin.last n)
    exact Int.add_le_add (ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc)) (h (Fin.last n))

theorem sumFin_add : ∀ (n : Nat) (f g : Fin n → Int),
    sumFin n (fun i => f i + g i) = sumFin n f + sumFin n g := by
  intro n
  induction n with
  | zero => intro f g; show (0 : Int) = 0 + 0; omega
  | succ n ih =>
    intro f g
    have h : sumFin n (fun i => f i.castSucc + g i.castSucc)
        = sumFin n (fun i => f i.castSucc) + sumFin n (fun i => g i.castSucc) :=
      ih (fun i => f i.castSucc) (fun i => g i.castSucc)
    show sumFin n (fun i => f i.castSucc + g i.castSucc) + (f (Fin.last n) + g (Fin.last n))
      = (sumFin n (fun i => f i.castSucc) + f (Fin.last n)) + (sumFin n (fun i => g i.castSucc) + g (Fin.last n))
    rw [h]
    omega

/-- Positive part. -/
def pos (x : Int) : Int := if 0 ≤ x then x else 0

theorem le_pos (x : Int) : x ≤ pos x := by unfold pos; split <;> omega
theorem pos_nonneg (x : Int) : 0 ≤ pos x := by unfold pos; split <;> omega

theorem sel_le_pos (b : Bool) (x : Int) : cond b x 0 ≤ pos x := by
  cases b
  · exact pos_nonneg x
  · exact le_pos x

/-- Positive row sums of G. -/
def drow (n : Nat) (G : Fin n → Fin n → Int) (i : Fin n) : Int := sumFin n (fun j => pos (G i j))

/-- (1) Squared subset support ≤ modular bound. -/
theorem quad_le_modular (n : Nat) (G : Fin n → Fin n → Int) (s : Fin n → Bool) :
    sumFin n (fun i => cond (s i) (sumFin n (fun j => cond (s j) (G i j) 0)) 0)
      ≤ sumFin n (fun i => cond (s i) (drow n G i) 0) := by
  apply sumFin_mono
  intro i
  cases s i
  · exact Int.le_refl 0
  · exact sumFin_mono n _ _ (fun j => sel_le_pos (s j) (G i j))

/-- Selecting a subset of terms never exceeds the sum of positive parts. -/
theorem sel_sum_le_pos_sum (n : Nat) (x : Fin n → Int) (s : Fin n → Bool) :
    sumFin n (fun i => cond (s i) (x i) 0) ≤ sumFin n (fun i => pos (x i)) :=
  sumFin_mono n _ _ (fun i => sel_le_pos (s i) (x i))

theorem cond_add (b : Bool) (x y : Int) : cond b (x + y) 0 = cond b x 0 + cond b y 0 := by
  cases b
  · show (0 : Int) = 0 + 0; omega
  · rfl

/-- (2) Coupled subset maximum ≤ per-head affine bound. -/
theorem coupled_le_affine (n : Nat) (C a : Fin n → Int) (t N : Int) (s : Fin n → Bool)
    (hmaj : N ≤ t + sumFin n (fun i => cond (s i) (a i) 0)) :
    sumFin n (fun i => cond (s i) (C i) 0) + N ≤ t + sumFin n (fun i => pos (C i + a i)) := by
  have hsplit : sumFin n (fun i => cond (s i) (C i + a i) 0)
      = sumFin n (fun i => cond (s i) (C i) 0) + sumFin n (fun i => cond (s i) (a i) 0) := by
    have e : (fun i => cond (s i) (C i + a i) 0) = (fun i => cond (s i) (C i) 0 + cond (s i) (a i) 0) := by
      funext i
      exact cond_add (s i) (C i) (a i)
    rw [e]
    exact sumFin_add n (fun i => cond (s i) (C i) 0) (fun i => cond (s i) (a i) 0)
  have hsel : sumFin n (fun i => cond (s i) (C i + a i) 0) ≤ sumFin n (fun i => pos (C i + a i)) :=
    sel_sum_le_pos_sum n (fun i => C i + a i) s
  omega

end GramAffine

#print axioms GramAffine.quad_le_modular
#print axioms GramAffine.coupled_le_affine
#print axioms GramAffine.sumFin_add
