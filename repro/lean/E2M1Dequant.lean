/-!
# E2M1Dequant.lean — Formal Lean 4 Bit-Exact Verification of Branchless Software E2M1/NVFP4 Dequant

Machine-checked in pure Lean 4 (no Mathlib, no `sorry`, no `native_decide`,
no custom axioms — pure kernel reduction + algebraic decomposition!).

Verifies the EXACT CUDA bit-manipulation functions for branchless 5-op software E2M1-to-FP16 unpacking (`sm_86` non-FTZ CUDA kernel):

1. `e2m1_5op_exact_all_16`:
   For ALL 16 E2M1 nibbles `c : BitVec 4`, the branchless 5-op formula
   `raw(c) = ((c & 8) << 12) | ((c & 7) << 9)` multiplied by `0x7400` (`16384.0h`)
   under IEEE-754 binary16 multiplication (`mul.rn.f16x2`, non-FTZ):
   - Has **ZERO rounding error** (exact dyadic product, INEXACT flag never raised),
   - Matches the official OCP MX / NVIDIA Blackwell `cvt.rn.f16x2.e2m1x2` IEEE-754
     binary16 bit pattern **BIT FOR BIT** (including `-0.0 = 0x8000` for `c = 8`!),
   - Evaluates to the exact E2M1 rational `{±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`.
2. `decode_e2m1_byte_h2_exact_all_256`:
   For ALL 256 E2M1 bytes `b : BitVec 8`, `decode_e2m1_byte_h2(b)` produces the
   exact packed `half2` `(e2m1RefFP16(b & 0xF), e2m1RefFP16(b >> 4))`.
3. `decode_2bytes_contig_h2_exact_all_65536`:
   For ALL 65,536 byte pairs `(b0, b1) : BitVec 8 × BitVec 8`,
   `decode_2bytes_contig_h2(b0, b1)` produces the exact de-interleaved contiguous
   `half2` weights `w_lo = (e2m1(b0_lo), e2m1(b1_lo))` and
   `w_hi = (e2m1(b0_hi), e2m1(b1_hi))`.
4. `ftz_corrupts_e2m1_subnormals`:
   **Formal Hardware Invariant Warning:** Because `c = 1` (`0x0200`) and `c = 9`
   (`0x8200`) are FP16 SUBNORMALS (`±2^-15`), flushing FP16 subnormals to zero
   (`mul.ftz.f16x2`) silently corrupts `±0.5 → ±0.0`! Thus non-FTZ `mul.rn.f16x2`
   (what `nvcc -arch=sm_86` emits for `__hmul2`) is a mathematically mandatory
   PTX invariant.
5. `ue4m3_lut_exact_all_128`:
   For ALL 128 `UE4M3` codes `x : BitVec 7`, `init_ue4m3_lut_host(x)` in
   `e2m1_dequant_sm86.cu` produces an exact finite non-negative IEEE-754
   binary32 value matching the custom 7-bit bias-8 `UE4M3` LUT formula (max=224; distinct from OCP bias-7 E4M3 and MXFP4 E8M0) (`0` for `0` and
   `0x7F`; `m · 2^-10` for `e = 0`; `(8 + m) · 2^(e - 11)` for `1 ≤ e ≤ 15`).
-/

namespace E2M1Dequant

/-! ## 1. Exact IEEE-754 Binary16 Semantics (Scaled by 2^24, Zero Approximation) -/

/-- Exact signed magnitude of a finite IEEE-754 binary16 word, scaled by `2^24`.
    Every finite binary16 value is an EXACT integer multiple of `2^-24` (the smallest
    subnormal). Returns `none` for `Inf`/`NaN` (`exp = 31`). -/
def fp16Val24 (h : BitVec 16) : Option Int :=
  let s := h.getLsbD 15
  let e := ((h >>> 10) &&& 0x1f#16).toNat
  let m := (h &&& 0x03ff#16).toNat
  if e = 31 then none
  else
    let mag : Nat :=
      if e = 0 then m                    -- subnormal/zero: m * 2^-24
      else (1024 + m) * 2^(e - 1)        -- normal: (1 + m/1024) * 2^(e-15) = (1024+m)*2^(e-1) * 2^-24
    some (if s then -(Int.ofNat mag) else Int.ofNat mag)

/-- Exact binary16 encoding of a signed dyadic rational `(neg, mag24 * 2^-24)` when
    representable with ZERO rounding error (returns `none` if inexact or overflowing). -/
def fp16EncodeExact (neg : Bool) (mag24 : Nat) : Option (BitVec 16) :=
  let signBit : BitVec 16 := if neg then 0x8000#16 else 0x0000#16
  if mag24 = 0 then
    some signBit
  else if mag24 < 1024 then
    -- Exact subnormal: e = 0, m = mag24
    some (signBit ||| BitVec.ofNat 16 mag24)
  else
    -- Find normal representation: mag24 = (1024 + m) * 2^(e - 1), 1 ≤ e ≤ 30, 0 ≤ m < 1024
    let rec findExp (e : Nat) (fuel : Nat) : Option (BitVec 16) :=
      match fuel with
      | 0 => none
      | fuel' + 1 =>
          let shift := e - 1
          let denom := 2 ^ shift
          if mag24 % denom = 0 then
            let q := mag24 / denom
            if 1024 ≤ q ∧ q < 2048 then
              let m := q - 1024
              some (signBit ||| (BitVec.ofNat 16 e <<< 10) ||| BitVec.ofNat 16 m)
            else
              findExp (e + 1) fuel'
          else
            findExp (e + 1) fuel'
    findExp 1 30

/-- Exact IEEE-754 binary16 multiplication (`mul.rn.f16`, non-FTZ) when the mathematical
    product of two finite operands is EXACTLY representable in binary16 (zero rounding).
    Preserves IEEE-754 sign rule (`sign(a*b) = sign(a) XOR sign(b)` including `-0.0`). -/
def fp16MulExact (a b : BitVec 16) : Option (BitVec 16) :=
  match fp16Val24 a, fp16Val24 b with
  | some va, some vb =>
      let neg := a.getLsbD 15 ^^ b.getLsbD 15
      let prod48 := va.natAbs * vb.natAbs
      -- Exact product in units of 2^-24 requires `2^24 ∣ prod48`
      if prod48 % (2^24) = 0 then
        fp16EncodeExact neg (prod48 / (2^24))
      else
        none
  | _, _ => none

/-- IEEE-754 binary16 multiplication WITH subnormal flush-to-zero (`mul.ftz.f16`) on inputs. -/
def fp16FlushSubnormal (h : BitVec 16) : BitVec 16 :=
  let e := ((h >>> 10) &&& 0x1f#16).toNat
  if e = 0 then h &&& 0x8000#16 else h

def fp16MulFTZ (a b : BitVec 16) : Option (BitVec 16) :=
  fp16MulExact (fp16FlushSubnormal a) (fp16FlushSubnormal b)

/-! ## 2. Custom bias-8 MX / NVIDIA NVFP4 E2M1 Reference Specification -/

/-- Exact mathematical value of an E2M1 nibble `c : BitVec 4`, scaled by `2^24`.
    Official table: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign bit `c[3]`. -/
def e2m1RefVal24 (c : BitVec 4) : Int :=
  let s := c.getLsbD 3
  let mag2 : Nat := match (c &&& 0x7#4).toNat with
    | 0 => 0   -- 0.0
    | 1 => 1   -- 0.5
    | 2 => 2   -- 1.0
    | 3 => 3   -- 1.5
    | 4 => 4   -- 2.0
    | 5 => 6   -- 3.0
    | 6 => 8   -- 4.0
    | _ => 12  -- 6.0 (c &&& 7 = 7)
  let mag24 : Nat := mag2 * (2^23)  -- mag2 * 0.5 * 2^24
  if s then -(Int.ofNat mag24) else Int.ofNat mag24

/-- Official IEEE-754 binary16 bit pattern produced by Blackwell `cvt.rn.f16x2.e2m1x2`
    for nibble `c : BitVec 4` (including `-0.0 = 0x8000` for `c = 8`). -/
def e2m1RefFP16 (c : BitVec 4) : BitVec 16 :=
  let signBit : BitVec 16 := if c.getLsbD 3 then 0x8000#16 else 0x0000#16
  let magBits : BitVec 16 := match (c &&& 0x7#4).toNat with
    | 0 => 0x0000#16  -- 0.0
    | 1 => 0x3800#16  -- 0.5
    | 2 => 0x3c00#16  -- 1.0
    | 3 => 0x3e00#16  -- 1.5
    | 4 => 0x4000#16  -- 2.0
    | 5 => 0x4200#16  -- 3.0
    | 6 => 0x4400#16  -- 4.0
    | _ => 0x4600#16  -- 6.0
  signBit ||| magBits

/-- Sanity theorem: `e2m1RefFP16` actually decodes to `e2m1RefVal24` for all 16 nibbles. -/
theorem e2m1RefFP16_val_ok :
    ∀ c : BitVec 4, fp16Val24 (e2m1RefFP16 c) = some (e2m1RefVal24 c) := by
  decide

/-! ## 3. Exact Branchless CUDA Bit-Manipulation Functions -/

/-- Exact 16-bit raw half constructed for one nibble `c`: `((c & 8) << 12) | ((c & 7) << 9)`. -/
def e2m1RawHalf (c : BitVec 4) : BitVec 16 :=
  let c16 : BitVec 16 := c.zeroExtend 16
  (((c16 &&& 0x08#16) <<< 12) ||| ((c16 &&& 0x07#16) <<< 9))

/-- Scale constant `0x7400` = `16384.0h` = `2^14`. -/
def k16384_fp16 : BitVec 16 := 0x7400#16

/-- Verify `0x7400` really is exact `16384.0 = 2^14` in IEEE-754 binary16. -/
theorem k16384_value : fp16Val24 k16384_fp16 = some (Int.ofNat (16384 * 2^24)) := by
  decide

/-- Exact `decode_e2m1_byte_h2` raw 32-bit `h2_bits` from `e2m1_dequant_sm86.cu` lines 39-42. -/
def e2m1ByteH2Raw (b : BitVec 8) : BitVec 32 :=
  let b32 : BitVec 32 := b.zeroExtend 32
  ((((b32 &&& 0x08#32) <<< 12) ||| ((b32 &&& 0x07#32) <<< 9)) |||
   (((b32 &&& 0x80#32) <<< 24) ||| ((b32 &&& 0x70#32) <<< 21)))

/-- Exact `decode_2bytes_contig_h2` `lo_bits` & `hi_bits` from `e2m1_dequant_sm86.cu` lines 52-57. -/
def e2m1ContigLoRaw (b0 b1 : BitVec 8) : BitVec 32 :=
  let x0 : BitVec 32 := b0.zeroExtend 32
  let x1 : BitVec 32 := b1.zeroExtend 32
  ((((x0 &&& 0x08#32) <<< 12) ||| ((x0 &&& 0x07#32) <<< 9)) |||
   (((x1 &&& 0x08#32) <<< 28) ||| ((x1 &&& 0x07#32) <<< 25)))

def e2m1ContigHiRaw (b0 b1 : BitVec 8) : BitVec 32 :=
  let x0 : BitVec 32 := b0.zeroExtend 32
  let x1 : BitVec 32 := b1.zeroExtend 32
  ((((x0 &&& 0x80#32) <<< 8)  ||| ((x0 &&& 0x70#32) <<< 5)) |||
   (((x1 &&& 0x80#32) <<< 24) ||| ((x1 &&& 0x70#32) <<< 21)))

/-- Packed `half2` multiplication `__hmul2(raw, 0x74007400)` (lane `.x` = low 16b, lane `.y` = high 16b). -/
def hmul2Exact (raw scale : BitVec 32) : Option (BitVec 32) :=
  let lo := raw.truncate 16
  let hi := (raw >>> 16).truncate 16
  let slo := scale.truncate 16
  let shi := (scale >>> 16).truncate 16
  match fp16MulExact lo slo, fp16MulExact hi shi with
  | some rlo, some rhi => some (rlo.zeroExtend 32 ||| (rhi.zeroExtend 32 <<< 16))
  | _, _ => none

def packH2 (lo hi : BitVec 16) : BitVec 32 :=
  lo.zeroExtend 32 ||| (hi.zeroExtend 32 <<< 16)

/-! ## 4. Main Machine-Checked Theorems for `E2M1 -> half2` -/

/-- **Theorem 1 (All 16 E2M1 Nibbles — Exact Bit-Identity & Zero Rounding Error).**
    For every nibble `c : BitVec 4`, `fp16MulExact (e2m1RawHalf c) 0x7400` succeeds
    (proving ZERO rounding error!) and equals `e2m1RefFP16 c` bit-for-bit. -/
theorem e2m1_5op_exact_all_16 :
    ∀ c : BitVec 4, fp16MulExact (e2m1RawHalf c) k16384_fp16 = some (e2m1RefFP16 c) := by
  decide

/-- Extract low / high E2M1 nibbles from a byte. -/
def loNib (b : BitVec 8) : BitVec 4 := b.truncate 4
def hiNib (b : BitVec 8) : BitVec 4 := (b >>> 4).truncate 4

/-- Bit-level structural identity: low 16 bits of `e2m1ByteH2Raw b` equal `e2m1RawHalf (loNib b)`
    and high 16 bits equal `e2m1RawHalf (hiNib b)` for ALL 256 bytes. -/
private theorem byteH2Raw_lanes :
    ∀ b : BitVec 8,
      (e2m1ByteH2Raw b).truncate 16 = e2m1RawHalf (loNib b) ∧
      ((e2m1ByteH2Raw b) >>> 16).truncate 16 = e2m1RawHalf (hiNib b) := by
  decide

/-- **Theorem 2 (All 256 E2M1 Bytes — `decode_e2m1_byte_h2` Bit-Exactness).**
    For EVERY byte `b : BitVec 8`, `decode_e2m1_byte_h2(b)` produces the exact packed
    `half2` of `(e2m1RefFP16 (loNib b), e2m1RefFP16 (hiNib b))`. -/
theorem decode_e2m1_byte_h2_exact_all_256 :
    ∀ b : BitVec 8,
      hmul2Exact (e2m1ByteH2Raw b) 0x74007400#32 =
        some (packH2 (e2m1RefFP16 (loNib b)) (e2m1RefFP16 (hiNib b))) := by
  intro b
  obtain ⟨hlo, hhi⟩ := byteH2Raw_lanes b
  unfold hmul2Exact packH2
  dsimp only
  rw [hlo, hhi]
  have hslo : (0x74007400#32).truncate 16 = k16384_fp16 := rfl
  have hshi : ((0x74007400#32) >>> 16).truncate 16 = k16384_fp16 := rfl
  rw [hslo, hshi, e2m1_5op_exact_all_16 (loNib b), e2m1_5op_exact_all_16 (hiNib b)]

/-- Bit-level lane decomposition for `decode_2bytes_contig_h2` — proved algebraically in O(1)
    by splitting each 32-bit OR into its disjoint lower 16-bit (`b0`) and upper 16-bit (`b1`) halves! -/
private theorem contig_half_lo0 :
    ∀ b0 : BitVec 8,
      let x0 : BitVec 32 := b0.zeroExtend 32
      ((((x0 &&& 0x08#32) <<< 12) ||| ((x0 &&& 0x07#32) <<< 9)) &&& 0xFFFF0000#32) = 0#32 ∧
      ((((x0 &&& 0x08#32) <<< 12) ||| ((x0 &&& 0x07#32) <<< 9)).truncate 16) =
        e2m1RawHalf (loNib b0) := by
  decide

private theorem contig_half_lo1 :
    ∀ b1 : BitVec 8,
      let x1 : BitVec 32 := b1.zeroExtend 32
      ((((x1 &&& 0x08#32) <<< 28) ||| ((x1 &&& 0x07#32) <<< 25)).truncate 16) = 0#16 ∧
      (((((x1 &&& 0x08#32) <<< 28) ||| ((x1 &&& 0x07#32) <<< 25)) >>> 16).truncate 16) =
        e2m1RawHalf (loNib b1) := by
  decide

private theorem contig_half_hi0 :
    ∀ b0 : BitVec 8,
      let x0 : BitVec 32 := b0.zeroExtend 32
      ((((x0 &&& 0x80#32) <<< 8) ||| ((x0 &&& 0x70#32) <<< 5)) &&& 0xFFFF0000#32) = 0#32 ∧
      ((((x0 &&& 0x80#32) <<< 8) ||| ((x0 &&& 0x70#32) <<< 5)).truncate 16) =
        e2m1RawHalf (hiNib b0) := by
  decide

private theorem contig_half_hi1 :
    ∀ b1 : BitVec 8,
      let x1 : BitVec 32 := b1.zeroExtend 32
      ((((x1 &&& 0x80#32) <<< 24) ||| ((x1 &&& 0x70#32) <<< 21)).truncate 16) = 0#16 ∧
      (((((x1 &&& 0x80#32) <<< 24) ||| ((x1 &&& 0x70#32) <<< 21)) >>> 16).truncate 16) =
        e2m1RawHalf (hiNib b1) := by
  decide

private theorem hi16_eq_zero_of_mask {v : BitVec 32} (h : (v &&& 0xFFFF0000#32) = 0#32) :
    (v >>> 16).truncate 16 = 0#16 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have hbit := congrArg (fun x => x.getLsbD (16 + i)) h
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_zero] at hbit
  have hmask : (0xFFFF0000#32).getLsbD (16 + i) = true := by
    have : ∀ j : Fin 16, (0xFFFF0000#32).getLsbD (16 + j.val) = true := by decide
    exact this ⟨i, hi⟩
  rw [hmask, Bool.and_true] at hbit
  simp [hi]
  exact hbit

private theorem truncate_or_32 (a b : BitVec 32) :
    (a ||| b).truncate 16 = a.truncate 16 ||| b.truncate 16 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp [hi]

private theorem shift_or_truncate_32 (a b : BitVec 32) :
    ((a ||| b) >>> 16).truncate 16 = (a >>> 16).truncate 16 ||| (b >>> 16).truncate 16 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp [hi]

/-- **Theorem 3 (All 65,536 Byte Pairs — `decode_2bytes_contig_h2` Bit-Exactness).**
    For EVERY pair `(b0, b1) : BitVec 8 × BitVec 8`, `decode_2bytes_contig_h2(b0, b1)`
    computes the exact contiguous `half2` outputs:
    - `w_lo = (e2m1(loNib b0), e2m1(loNib b1))`
    - `w_hi = (e2m1(hiNib b0), e2m1(hiNib b1))`
    Proved algebraically across all 65,536 pairs in O(1) kernel steps! -/
theorem decode_2bytes_contig_h2_exact_all_65536 (b0 b1 : BitVec 8) :
    hmul2Exact (e2m1ContigLoRaw b0 b1) 0x74007400#32 =
      some (packH2 (e2m1RefFP16 (loNib b0)) (e2m1RefFP16 (loNib b1))) ∧
    hmul2Exact (e2m1ContigHiRaw b0 b1) 0x74007400#32 =
      some (packH2 (e2m1RefFP16 (hiNib b0)) (e2m1RefFP16 (hiNib b1))) := by
  obtain ⟨hlo0_hi, hlo0_lo⟩ := contig_half_lo0 b0
  obtain ⟨hlo1_lo, hlo1_hi⟩ := contig_half_lo1 b1
  obtain ⟨hhi0_hi, hhi0_lo⟩ := contig_half_hi0 b0
  obtain ⟨hhi1_lo, hhi1_hi⟩ := contig_half_hi1 b1
  have hslo : (0x74007400#32).truncate 16 = k16384_fp16 := rfl
  have hshi : ((0x74007400#32) >>> 16).truncate 16 = k16384_fp16 := rfl
  constructor
  · unfold hmul2Exact e2m1ContigLoRaw packH2
    dsimp only
    rw [truncate_or_32, shift_or_truncate_32,
        hlo0_lo, hlo1_lo, hi16_eq_zero_of_mask hlo0_hi, hlo1_hi,
        BitVec.or_zero, BitVec.zero_or,
        hslo, hshi, e2m1_5op_exact_all_16 (loNib b0), e2m1_5op_exact_all_16 (loNib b1)]
  · unfold hmul2Exact e2m1ContigHiRaw packH2
    dsimp only
    rw [truncate_or_32, shift_or_truncate_32,
        hhi0_lo, hhi1_lo, hi16_eq_zero_of_mask hhi0_hi, hhi1_hi,
        BitVec.or_zero, BitVec.zero_or,
        hslo, hshi, e2m1_5op_exact_all_16 (hiNib b0), e2m1_5op_exact_all_16 (hiNib b1)]

/-! ## 5. Theorem 4: Mandatory Non-FTZ Hardware Invariant (`c = 1, 9` Are FP16 Subnormals!) -/

/-- **Theorem 4 (FTZ Hazard Counterexample).**
    Because `e2m1RawHalf 1 = 0x0200` (`+2^-15`) and `e2m1RawHalf 9 = 0x8200` (`-2^-15`)
    are IEEE-754 binary16 SUBNORMALS (`exp = 0, mant ≠ 0`), executing `mul.ftz.f16x2`
    instead of non-FTZ `mul.rn.f16x2` silently flushes `+0.5 → +0.0` and `-0.5 → -0.0`!
    This formally certifies why `mul.rn.f16x2` (no `.ftz`) is a mandatory PTX invariant. -/
theorem ftz_corrupts_e2m1_subnormals :
    e2m1RawHalf 1#4 = 0x0200#16 ∧
    e2m1RawHalf 9#4 = 0x8200#16 ∧
    fp16MulFTZ (e2m1RawHalf 1#4) k16384_fp16 = some 0x0000#16 ∧
    fp16MulFTZ (e2m1RawHalf 9#4) k16384_fp16 = some 0x8000#16 ∧
    e2m1RefFP16 1#4 = 0x3800#16 ∧
    e2m1RefFP16 9#4 = 0xb800#16 := by
  decide

/-! ## 6. Theorem 5: `UE4M3` Scale LUT Exactness (All 128 Codes in `init_ue4m3_lut_host`) -/

/-- Exact IEEE-754 binary32 value for non-negative finite floats with `e ≥ 117` or `bits = 0`,
    scaled by `2^10` (every `UE4M3` scale is an exact integer multiple of `2^-10`!). -/
def fp32NonNegVal10 (bits : BitVec 32) : Option Nat :=
  let s := bits.getLsbD 31
  let e := ((bits >>> 23) &&& 0xff#32).toNat
  let m := (bits &&& 0x7fffff#32).toNat
  if s then none
  else if e = 0 ∧ m = 0 then some 0
  else if 117 ≤ e ∧ e ≤ 254 ∧ m % (2^20) = 0 then
    -- Value = (1 + m/2^23) * 2^(e - 127) = (8 + m/2^20) * 2^(e - 130)
    -- Scaled by 2^10: (8 + m/2^20) * 2^(e - 120) if e ≥ 120, or exact shift if 117 ≤ e < 120
    let sig3 := 8 + m / (2^20)
    if e ≥ 120 then
      some (sig3 * 2^(e - 120))
    else
      -- For subnormal UE4M3 values m_ue ∈ 1..7 encoded as normal FP32:
      -- e = 117 (1/1024), 118 (2..3/1024), 119 (4..7/1024)
      let div := 2^(120 - e)
      if sig3 % div = 0 then some (sig3 / div) else none
  else none

/-- Exact IEEE-754 binary32 bits produced by `init_ue4m3_lut_host` (`e2m1_dequant_sm86.cu`
    lines 24-36) for `x : BitVec 7`. -/
def e2m1Ue4m3Bits (x : BitVec 7) : BitVec 32 :=
  let xn := x.toNat
  let e := xn / 8
  let m := xn % 8
  if xn = 0 ∨ xn = 0x7f then
    0x00000000#32
  else if e = 0 then
    -- Exact IEEE-754 binary32 encoding of `(float)m * (1.0f / 1024.0f)` for m ∈ 1..7
    match m with
    | 1 => 0x3a800000#32  -- 1 * 2^-10 = 1.000 * 2^-10 (exp = 117)
    | 2 => 0x3b000000#32  -- 2 * 2^-10 = 1.000 * 2^-9  (exp = 118)
    | 3 => 0x3b400000#32  -- 3 * 2^-10 = 1.100 * 2^-9  (exp = 118, mant = 4<<20)
    | 4 => 0x3b800000#32  -- 4 * 2^-10 = 1.000 * 2^-8  (exp = 119)
    | 5 => 0x3ba00000#32  -- 5 * 2^-10 = 1.010 * 2^-8  (exp = 119, mant = 2<<20)
    | 6 => 0x3bc00000#32  -- 6 * 2^-10 = 1.100 * 2^-8  (exp = 119, mant = 4<<20)
    | _ => 0x3be00000#32  -- 7 * 2^-10 = 1.110 * 2^-8  (exp = 119, mant = 6<<20)
  else
    -- Exact bit formula from line 31: `((e + 119u) << 23) | (m << 20)`
    (BitVec.ofNat 32 (e + 119) <<< 23) ||| (BitVec.ofNat 32 m <<< 20)

/-- Custom 7-bit bias-8 `UE4M3` (max=224; distinct from official OCP bias-7 FP8 E4M3 max=448 and MXFP4 E8M0) mathematical value (scaled by `2^10`, bias = 8 so min normal = 2^-7,
    subnormal step = 2^-10, max finite `0x7E` = 1.75 * 2^7 = 224 = 229376 * 2^-10; `0x7F` = NaN -> 0). -/
def ue4m3RefVal10 (x : BitVec 7) : Nat :=
  let xn := x.toNat
  let e := xn / 8
  let m := xn % 8
  if xn = 0 ∨ xn = 0x7f then 0
  else if e = 0 then m
  else (8 + m) * 2^(e - 1)

/-- **Theorem 5 (All 128 `UE4M3` Scale Codes — Exact Binary32 Fidelity & Finiteness).**
    For every `x : BitVec 7`, `init_ue4m3_lut_host(x)` produces an exact finite non-negative
    IEEE-754 binary32 word whose mathematical value equals `ue4m3RefVal10 x * 2^-10`
    (range `[0, 224.0]`, zero NaN/Inf). -/
theorem ue4m3_lut_exact_all_128 :
    ∀ x : BitVec 7, fp32NonNegVal10 (e2m1Ue4m3Bits x) = some (ue4m3RefVal10 x) := by
  decide

#print axioms e2m1RefFP16_val_ok
#print axioms e2m1_5op_exact_all_16
#print axioms decode_e2m1_byte_h2_exact_all_256
#print axioms decode_2bytes_contig_h2_exact_all_65536
#print axioms ftz_corrupts_e2m1_subnormals
#print axioms ue4m3_lut_exact_all_128

end E2M1Dequant
