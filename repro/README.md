# Reproduction & Formal Verification Archive (`repro/`)

Run `python3 -IB verify_all.py` from this directory (Python 3 standard library only; zero external dependencies) to independently audit:
1. All sanitized primary receipts across every positive and negative regime in Table 4.
2. All five pure-core Lean 4 modules (`CertifyOrRefine.lean`, `ExactLeader.lean`, `GramAffine.lean`, `PilotQuorum.lean`, `E2M1Dequant.lean`) and their verified `#print axioms` logs (`lean_verify_all.log`, `lean_verify_all.json`, `exact_leader_verify.log`).
3. Constructive numerical failure witnesses (IEEE-754 binary32 warp-vs-scalar order flips, MXFP4 0/8/16-ULP boundary, odd-cycle Gram frustration $\sqrt{2} < \sqrt{3} < \sqrt{6} < 3\sqrt{2}$, monotone non-existence counterexample).
4. Theorem 1's polynomial $O(H)$ Gram affine majorant across $H \in \{4, 8, 32, 64\}$ with $b > 0$ (`21.9–22.8%` excess slack reduction vs. $U_{\mathrm{pG}}$).
5. Cryptographic integrity of all files via `repro/SHA256SUMS`.

To regenerate all 6 vector PDF figures strictly from `receipts/` into an output directory:
```bash
python3 -IB scripts/generate_figures.py /tmp/figs_out
```
