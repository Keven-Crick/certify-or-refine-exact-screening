# Certify or Refine: A Predictive Law for When Cheap Representations Make Exact Computation Faster

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25370386.svg)](https://doi.org/10.5281/zenodo.25370386) · **Zenodo (PDF + archive):** [10.5281/zenodo.25370386](https://zenodo.org/records/25370386) (Concept DOI: [10.5281/zenodo.25369714](https://doi.org/10.5281/zenodo.25369714)) · **Writeup:** [kevencrick.com/p/certify-or-refine-exact-screening/](https://kevencrick.com/p/certify-or-refine-exact-screening/)

**Author:** Keven Crick  
**Status:** Preprint --- December 2026  
**Verification Tiers:** `V2` denotes independent internal clean-room rebuild, second-host, or separate-harness verification within the same independent research group (not external third-party laboratory replication); `V1` denotes single-harness records, desk-reviewed audits of archived raw logs without live re-execution, or peer-reported internal runs without local re-execution; `U1` denotes pre-registered negative laws; `Sim` denotes CPU binary32 simulation only. Note: the original Dec-13 LM-head state array was not retained; results were independently re-measured on a fresh, archived 128-state real Qwen4 BF16 capture under [`Keven-Crick/exact-4bit-lm-head` `v1.0.1`](https://github.com/Keven-Crick/exact-4bit-lm-head/releases/tag/v1.0.1) (`repro/capture_fixture/`) (2.83x default / 2.81x fixed signed summed at M=K=1, 1.96x / 3.23x summed at K=10, 0/17,424 mismatches, 0/254,279,680 bound violations; default encoder byte-identical to v1.0.0).

## Package Structure

- `latex/main.pdf` — Publication-ready 20-page manuscript PDF (zero Type-3 bitmap fonts, zero LaTeX warnings or overfull boxes, embedded PDF metadata, visually inspected page-by-page).
- `latex/main.tex`, `latex/references.bib`, `latex/main.bbl`, `latex/figures/*.pdf` — Complete LaTeX source, 45 live primary-source-verified bibliography entries, and 6 vector PDF figures.
- `repro/` — Self-contained reproduction and formal-verification archive:
  - `repro/lean/` — Five pure-core Lean 4 modules (`CertifyOrRefine.lean`, `ExactLeader.lean`, `GramAffine.lean`, `PilotQuorum.lean`, `E2M1Dequant.lean`; zero Mathlib, zero `sorry`, zero `native_decide`, standard kernel axioms only) plus complete compiler and `#print axioms` logs (`lean_verify_all.log`, `lean_verify_all.json`, `exact_leader_verify.log`).
  - `repro/receipts/` — Sanitized primary JSON, CSV, TSV, and log receipts covering every regime in Table 4, plus prospective 256K/512K QSA falsifications, held-out 1/32 pilot tail-law validation, clean-room ablations, and MXFP4 binary32 simulations (`K=128, 896, 1024`).
  - `repro/scripts/generate_figures.py` — Self-contained script regenerating all 6 vector PDF figures exclusively from `repro/receipts/`.
  - `repro/verify_all.py` — Standard-library Python 3 verification suite checking every receipt, analytical theorem/counterexample, Lean 4 module, and `repro/SHA256SUMS`.
  - `repro/SHA256SUMS` — Cryptographic SHA-256 manifest of all files inside `repro/`.
- `SHA256SUMS` — Full-package SHA-256 manifest covering every file in the release directory.

## Additional Related Work

- **D. P. Le** ([`doi:10.5281/zenodo.24912384`](https://doi.org/10.5281/zenodo.24912384), latest [`24912385`](https://doi.org/10.5281/zenodo.24912385), Dec 2026) is the closest prior treatment of deterministic low-bit exact screening of LM output heads: under a single exactness contract it reports int8 (per-row) and int4 (group-64) deterministic baselines that read `0.27–0.51` of the scan, compared against a noisy analog pre-filter.
- **X. Cao & W. Xiao** ([`doi:10.5281/zenodo.24198965`](https://doi.org/10.5281/zenodo.24198965), latest [`24263064`](https://doi.org/10.5281/zenodo.24263064), Nov 2026) price ordered versus unordered top-`k` certification on SSD (`+27.46%` modeled physical I/O tax); adjacent certification-I/O context for the refine step.

Priority is unassessed.

## Quick Verification

```bash
# 1. Verify full-package integrity
sha256sum -c SHA256SUMS

# 2. Run the standard-library Python verification suite (checks all receipts, Lean logs, proofs, and repro/SHA256SUMS)
python3 -IB repro/verify_all.py

# 3. Regenerate all 6 vector PDF figures from bundled receipts (requires numpy, matplotlib)
python3 -IB repro/scripts/generate_figures.py /tmp/repro_figures_check

# 4. Recompile the manuscript PDF (requires pdflatex, bibtex)
cd latex && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
