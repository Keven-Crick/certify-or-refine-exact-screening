/-
CertifyOrRefine.lean · pure Lean 4 (core only; no Mathlib, no sorry, no native_decide).

Arithmetic half of the certify-or-refine law (Section 4).

Model. Every scaled E2M1×E2M1 product is an integer number of quanta q = 2^(e_min-2). A floating-point
accumulator is modelled by an arbitrary rounding function `rnd : Int → Int` (in units of q) that is the identity
on every integer of magnitude ≤ B. For IEEE-754 binary32 with a 24-bit significand, B = 2^24, provided q is at
least the binary32 subnormal quantum and 2^24·q does not overflow. That premise is a modelling assumption stated
in the paper; it is not proved here.

Theorem `fl_exact`. For EVERY summation tree (every order and every bracketing) whose leaves have total
magnitude ≤ B, the rounded evaluation equals the exact sum.

Corollaries:
- `e2m1_prod_bound`: |(2w)(2x)| ≤ 144 for all E2M1 codes.
- `budget_K1024`: the worst-case budget 144·K·2^Δe ≤ 2^24 holds at K = 1024 for Δe = 6 and fails for Δe = 7.
-/
namespace CertifyOrRefine

inductive Tree where
  | leaf : Int → Tree
  | node : Tree → Tree → Tree

/-- Exact (infinitely precise) sum of the leaves. -/
def Tree.exact : Tree → Int
  | .leaf x => x
  | .node l r => Tree.exact l + Tree.exact r

/-- Sum of leaf magnitudes. -/
def Tree.absSum : Tree → Nat
  | .leaf x => x.natAbs
  | .node l r => Tree.absSum l + Tree.absSum r

/-- Evaluation with a rounding step after every addition. -/
def Tree.fl (rnd : Int → Int) : Tree → Int
  | .leaf x => x
  | .node l r => rnd (Tree.fl rnd l + Tree.fl rnd r)

theorem natAbs_exact_le : ∀ t : Tree, (Tree.exact t).natAbs ≤ Tree.absSum t := by
  intro t
  induction t with
  | leaf x => exact Nat.le_refl _
  | node l r ihl ihr =>
    show (Tree.exact l + Tree.exact r).natAbs ≤ Tree.absSum l + Tree.absSum r
    exact Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add ihl ihr)

/-- Main theorem: under a magnitude budget, every rounded summation order is exact. -/
theorem fl_exact (rnd : Int → Int) (B : Nat)
    (hrnd : ∀ x : Int, x.natAbs ≤ B → rnd x = x) :
    ∀ t : Tree, Tree.absSum t ≤ B → Tree.fl rnd t = Tree.exact t := by
  intro t
  induction t with
  | leaf x => intro _; rfl
  | node l r ihl ihr =>
    intro h
    have h' : Tree.absSum l + Tree.absSum r ≤ B := h
    have hl : Tree.absSum l ≤ B := Nat.le_trans (Nat.le_add_right _ _) h'
    have hr : Tree.absSum r ≤ B := Nat.le_trans (Nat.le_add_left _ _) h'
    show rnd (Tree.fl rnd l + Tree.fl rnd r) = Tree.exact l + Tree.exact r
    rw [ihl hl, ihr hr]
    apply hrnd
    exact Nat.le_trans (natAbs_exact_le (Tree.node l r)) h

/-- binary32 instance (B = 2^24). Any two summation trees with the same exact sum and budget ≤ 2^24 agree. -/
theorem binary32_order_independent (rnd : Int → Int)
    (hrnd : ∀ x : Int, x.natAbs ≤ 2 ^ 24 → rnd x = x)
    (t u : Tree) (ht : Tree.absSum t ≤ 2 ^ 24) (hu : Tree.absSum u ≤ 2 ^ 24)
    (hsame : Tree.exact t = Tree.exact u) :
    Tree.fl rnd t = Tree.fl rnd u := by
  rw [fl_exact rnd (2 ^ 24) hrnd t ht, fl_exact rnd (2 ^ 24) hrnd u hu, hsame]

/-- 2·E2M1 codes (signed). -/
def e2m1x2 : List Int := [0, 1, 2, 3, 4, 6, 8, 12, -1, -2, -3, -4, -6, -8, -12]

theorem e2m1_prod_bound : ∀ a ∈ e2m1x2, ∀ b ∈ e2m1x2, (a * b).natAbs ≤ 144 := by decide

/-- Worst-case budget at K = 1024: Δe = 6 fits, Δe = 7 does not. -/
theorem budget_K1024 : 144 * 1024 * 2 ^ 6 ≤ 2 ^ 24 ∧ ¬ (144 * 1024 * 2 ^ 7 ≤ 2 ^ 24) := by decide

/-- Worst-case budget at K = 128 (one QSA head dot over four 32-element blocks): Δe ≤ 9 fits, 10 does not. -/
theorem budget_K128 : 144 * 128 * 2 ^ 9 ≤ 2 ^ 24 ∧ ¬ (144 * 128 * 2 ^ 10 ≤ 2 ^ 24) := by decide

end CertifyOrRefine

#print axioms CertifyOrRefine.fl_exact
#print axioms CertifyOrRefine.binary32_order_independent
#print axioms CertifyOrRefine.e2m1_prod_bound
#print axioms CertifyOrRefine.budget_K1024
#print axioms CertifyOrRefine.budget_K128
