# Verification Guide (Gate 0, Gate 5, and Manuscript Build)

All verification commands below must be executed from the repository root (`release_v5_2_5/`) without modifying any frozen file. Always set `PYTHONDONTWRITEBYTECODE=1` when inspecting Python modules or JSON files so `__pycache__/` is never created inside frozen directories.

---

## 1. Gate 0: SHA-256 Integrity Verification

Verify that all 20 frozen Table 6 artifacts match Appendix A byte-for-byte, and that every file in the release matches the full release manifest:

```bash
sha256sum -c SHA256SUMS_v525_table6.txt
sha256sum -c SHA256SUMS_RELEASE.txt
```

Expected result:
- `SHA256SUMS_v525_table6.txt`: **20/20 OK**
- `SHA256SUMS_RELEASE.txt`: **all entries OK**

---

## 2. Gate 5: Read-Only JSON Cross-Verification (Tables 1–3)

Run the following read-only script to independently verify the key empirical figures reported in Tables 1, 2, and 3 directly from the frozen JSON files:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 - << 'EOF'
import json

def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

r2 = load("ccsra-v52/runs/r2_v5_2_2/v5_2_2_audit_results.json")
r3 = load("ccsra-v523/runs/r3_v5_2_3/v5_2_3_audit_results.json")
oc4 = load("ccsra-v524/results/stage1_v524_OC_deviation_run.json")
oc5 = load("ccsra-v525/stage1_v525_OC.json")
as5 = load("ccsra-v525/audit/audit_summary.json")
ar5 = load("ccsra-v525/audit/audit_ranges.json")

# Table 1: 17/17 PASS and leaf-level identity between v5.2.2 and v5.2.3
assert len(r2["gates"]) == 17
assert all(v["pass"] for v in r2["gates"].values())
assert r2["gates"] == r3["gates"]

# Table 2: v5.2.4 Z_cox & DB1
expected_v524 = {
    "S1": (48, 1000), "S2": (47, 1000), "S3": (19, 500), "F1": (18, 500),
    "P1": (300, 300), "P2": (300, 300), "P3": (300, 300),
    "W1": (205, 300), "W2": (199, 300),
}
for k, (n, r) in expected_v524.items():
    reg = oc4["cox_regimes"][k]
    assert (reg["Z_cox"]["n_reject"], reg["R"]) == (n, r), f"Mismatch in v5.2.4 {k}"

db1 = oc4["double_bootstrap_crosscheck"]["DB1"]
assert (db1["double_bootstrap"]["n_reject"], db1["R"]) == (12, 150)

# Table 2 & 3: v5.2.5 F1, F2, W2, fallback safety, zero fallbacks
expected_v525 = {"F1": (22, 500), "F2": (300, 300), "W2": (202, 300)}
for k, (n, r) in expected_v525.items():
    reg = oc5["fixed_w_regimes"][k]
    assert (reg["Z_cox"]["n_reject"], reg["R"]) == (n, r), f"Mismatch in v5.2.5 {k}"
    assert reg["surface_fallback_total"] == 0, f"Non-zero fallback in {k}"

assert round(oc5["fixed_w_regimes"]["F1"]["Z_cox"]["KS_vs_U01"]["D"], 3) == 0.030
fb = oc5["self_audit"]["fallback_2d_non_recursive_check"]
assert fb["eval_s_s"] == 0.345 and fb["pass_lt_5s"] is True
assert all(v == "PASS" for v in oc5["criteria_verdicts"].values())

# Grid coverage 100% across F1, F2, W2
for k in ("F1", "F2", "W2"):
    assert ar5[k]["data_frac_inside_grid"] == 1.0
    assert ar5[k]["boot_frac_inside_grid"] == 1.0

print("GATE 5 READ-ONLY JSON VERIFICATION: ALL CHECKS PASSED")
EOF
```

---

## 3. Manuscript Rebuild (LuaLaTeX 3-Pass Verification)

Requires `lualatex` (TeX Live) with `Noto Sans` and `Noto Sans CJK JP` installed:

```bash
lualatex -interaction=nonstopmode ccsra_coreno_v5_2_5.tex
lualatex -interaction=nonstopmode ccsra_coreno_v5_2_5.tex
lualatex -interaction=nonstopmode ccsra_coreno_v5_2_5.tex

! grep -E "(Reference .* undefined|Citation .* undefined|LaTeX Warning: There were undefined references|\?\?)" ccsra_coreno_v5_2_5.log
pdfimages -list ccsra_coreno_v5_2_5.pdf
```

Clean temporary build files afterward so the working tree remains clean:

```bash
rm -f ccsra_coreno_v5_2_5.aux ccsra_coreno_v5_2_5.log ccsra_coreno_v5_2_5.out
```

---

## 4. Provenance Discrepancy Note (Preserved Verbatim)

As documented in Appendix A of `ccsra_coreno_v5_2_5.pdf` and `ccsra-v525/audit/audit_summary.json`, `ccsra-v525/prereg_v5_2_5_stage1_oc.json` refers to `"frozen v5.2.4 manifest (a45b63eb...)"`. Actual SHA-256 measurements confirm that:
- `a45b63eb6e4d9392cc2c2d6f365d58da1371ebd9bc8b0b62ca7bd3fc53b0fe1a` is `ccsra-v524/results/stage1_v524_OC_deviation_run.json`
- `25b91a5fbe6d8d91ec09a6b14ce9389857962583d49a87d037a68895ee0c1588` is `ccsra-v524/manifest/FREEZE_MANIFEST.json`

Both files are preserved unmodified in this archive and verified by `SHA256SUMS_v525_table6.txt`.
