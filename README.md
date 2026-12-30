# CCSRA / CORENO v5.2.5 Audit Release

**Release Tag:** `v5.2.5-audit-release`  
**Repository:** https://github.com/osskosc-lab/CCSRA-CORENO-v5.2.5-Audit-Release  
**DOI:** Pending Zenodo deposit (to be minted upon release tag `v5.2.5-audit-release`)  
**Author:** Keiichi Sato (CORENO Research Group)  
**Manuscript Date:** 2026-11-29 (JST)

---

## Scope & Epistemic Claim Firewall (L0–L4 Only)

This archive packages the immutable Table 6 audit evidence (20 frozen files), the 4 unaltered figures, the finalized manuscript (`ccsra_coreno_v5_2_5.tex` / `ccsra_coreno_v5_2_5.pdf`), and SHA-256 verification manifests for the audited re-evaluation of the **CCSRA / CORENO v5.2** model family (`v5.2.2-frozen` and Stage 1 inference calibration `v5.2.3 -> v5.2.4 -> v5.2.5`).

- **Operational Scope (L0–L4):** All claims are constrained by the typed structural Claim Firewall (`TypedClaim`), restricting outputs to operational dynamical and statistical observables. No claims are made regarding subjective experience, qualia, or ontological continuity (L5–L6 permanently blocked via `QualiaTypeError` / Silent Abort).
- **Independent Modules:** Module A (`CORENO-COLLAPSE`, 7-state ODE) and Module B (`CCSRA`, 1D colored-noise dSNLS PDE, $O(N)$-equivariant spherical-saturation receptor B, and Stage 1/2 waiting-time inference) are independent; ODE$\times$PDE physical coupling was formally retracted in v5.2.
- **Provenance & Post-Hoc Disclosure:**
  - `v5.2.2-frozen` is a **post-hoc redesigned and frozen** release (not a preregistered study). Of 17 passing harness gates, independent reclassification assigns 4 to model/implementation support, 12 to existing/constitutive theory, 1 to undecidable, and 0 to refuted.
  - Pre-execution SHA-256 digests and UTC/JST timestamps from `v5.2.3` onward were **locally self-recorded** (not registered on OSF or another third-party registry).
  - The `v5.2.5` FIXED_W run (`F1` size `22/500 = 0.044`, KS `D = 0.030`; `F2` power `300/300 = 1.000`; `W2` power `202/300 = 0.673`; non-recursive out-of-grid `eval_s = 0.345 s`, `fb = 0`) is a **conditional confirmation on a post-hoc widened 2D grid** ($\lambda / W_{\mathrm{obs}} \in [0.02, 4.0]$). While data seeds (`525021`, `525022`, `525032`) and 2D surface seeds (`5252001`) are fresh, the bootstrap seeds (`20261201..20261700`) overlap the earlier `v5.2.3`/`v5.2.4` integer streams.
  - Under the **F6 ascertainment-hold rule**, all `BOUNDARY`-path rejections without an independently known observation window map exclusively to `EPISTEMIC_HOLD_ASCERTAINMENT_UNCONTROLLED`.
- **Excluded Unformatted Draft:** `論文ドラフト記述.pdf` (unformatted 25-page draft with unconverted equations and conversational text) is intentionally excluded from this release archive.

---

## Archive Structure

```text
.
├── README.md
├── VERIFY.md
├── SHA256SUMS_v525_table6.txt          # Exact 20/20 Table 6 frozen artifact manifest
├── SHA256SUMS_RELEASE.txt              # Full release manifest (all archived files)
├── ccsra_coreno_v5_2_5.tex             # Final patched manuscript source (LuaLaTeX)
├── ccsra_coreno_v5_2_5.pdf             # Compiled 3-pass PDF (zero warnings/unresolved refs)
├── figs/                               # 4 unaltered publication figures
│   ├── module_a_coreno_v5_2.png
│   ├── module_b_ccsra_v5_2.png
│   ├── fig_audit_v52.png
│   └── fig_stage1_v525_complete_OC.png
├── ccsra-v52/                          # Frozen v5.2.2 audit results & report PDF
├── ccsra-v523/                         # Frozen v5.2.3 sources, results, manifest
├── ccsra-v524/                         # Frozen v5.2.4 deviation run, audits, manifest
├── ccsra-v525/                         # Frozen v5.2.5 prereg, OC results, audits, manifest
└── docx/                               # Frozen audit report PDFs (v5.2.3, v5.2.4, v5.2.5)
```

---

## Quick Verification

Verify the 20 immutable Table 6 files and the complete release manifest:

```bash
sha256sum -c SHA256SUMS_v525_table6.txt
sha256sum -c SHA256SUMS_RELEASE.txt
```

For full Gate 5 read-only JSON cross-verification and LuaLaTeX rebuild instructions, see [VERIFY.md](VERIFY.md).

---

## Original Execution Environment

The frozen simulation and audit JSON artifacts in Table 6 were produced on CPU/Linux under:

- **Python:** 3.13.5 (`PYTHONDONTWRITEBYTECODE=1`)
- **NumPy:** 2.5.5
- **SciPy:** 1.18.1
- **Matplotlib:** 3.11.2
