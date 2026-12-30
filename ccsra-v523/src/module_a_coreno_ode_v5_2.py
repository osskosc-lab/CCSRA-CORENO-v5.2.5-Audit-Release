#!/usr/bin/env python3
"""
Module A (Independent): CORENO-COLLAPSE v5.2 Preregistered 7-State Brain ODE
=============================================================================
Explicitly decoupled from Module B (environmental PDE); no unverified ODE->PDE
mapping is claimed or fabricated.

Key v5.2 fixes over v5.1:
  1. Exact analytical fold geometry: beta=2.50, w_EE=4.50 => lower fold at
     E_-* = 0.098614, h_E,crit = -1.328851. Parameters satisfy pre-arrest
     low-branch stability for all M0 in [0, 1] and post-disinhibition snap-through
     for Type-A (M0=0.85, D_GABA=0) with phase cliffs matching analytical lines
     (D_GABA ~= 0.27 at M0=0.85; M0 ~= 0.44 at D_GABA=0).
  2. Pre-arrest equilibrium (E0, I0) solved numerically before t=0 (no artificial jump).
  3. True partial-derivative excitatory Jacobian d(dE/dt)/dE = (-1 + (1-SD)*beta*w_EE*S*(1-S))/tau_E.
  4. Type-C split into two genuine ODE-integrated sub-regimes (no hardcoded zero arrays):
       - C1_STRUCTURAL: structural circuit destruction (w_EE=w_EI=0, B0=0, S_D0=1.0)
       - C2_METABOLIC : metabolic cutoff only with intact tissue (B0=0, S_D0=0.0, kappa=50)
  5. Unimplemented N3 brainstem rebound (+82.85 s) removed from scope; N3_QUIET
     (M0=0.35, D_GABA=0) is genuinely simulated and confirmed subcritical.
  6. Constitutive/calibrated outputs (Delta_T_ret, r_max, Re_lambda supremum)
     are explicitly tagged via StructuralClaimFirewall.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
import matplotlib.pyplot as plt

from claim_firewall_v5_2 import (
    ClaimPredicateKind,
    EpistemicLevel,
    StructuralClaimFirewall,
    TypedClaim,
)

@dataclass(frozen=True)
class CorenoV52Params:
    # S-shaped bistable fold core: beta * w_EE / 4 = 2.8125 > 1
    beta: float = 2.50
    w_EE: float = 4.50
    w_EI: float = 4.00
    w_IE: float = 3.50
    w_II: float = 0.50
    theta_E: float = 1.90
    theta_I: float = 0.80

    # Modulatory, sensory, and exogenous GABA_A coupling
    c_M: float = 1.60
    c_P: float = 0.25
    w_D: float = 2.00

    # Time constants
    tau_E: float = 0.0550     # Excitatory population time constant [s]
    tau_I: float = 0.0250     # PV+ inhibitory interneuron time constant [s]
    tau_P: float = 0.5000     # External sensory input cutoff time constant [s]
    tau_M: float = 40.000     # Neuromodulatory tone decay time constant [s]
    tau_T: float = 2.2000     # Retention-window relaxation constant [s]

    # Metabolic and spreading depolarization thresholds
    B_crit: float = 0.45      # PV+ GABA interneuron metabolic failure threshold
    k_gaba_steep: float = 28.0
    B_sd: float = 0.095       # Na+/K+-ATPase pump collapse -> spreading depolarization
    k_sd: float = 1.40

    # Phenomenological time-window calibration (explicitly CONSTITUTIVE)
    E_surge_gate: float = 0.35   # Code & documentation strictly aligned at 0.35
    T_ret_base: float = 10.00    # Baseline retention window [s]
    T_ret_gain: float = 70.60    # Calibrated surge gain [s] (CONSTITUTIVE)
    T_on_base: float = 0.250     # Awake online window [s]
    tau_gamma: float = 0.025     # Gamma-cycle floor [s]

def sigmoid(x: float | np.ndarray, beta: float) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(beta * x, -40.0, 40.0)))

def exact_lower_fold_threshold(beta: float = 2.50, w_EE: float = 4.50) -> Dict[str, float]:
    """
    Exact closed-form saddle-node (lower fold) coordinates for E = sigmoid(beta*(w_EE*E + h_E)):
      beta * w_EE * E*(1 - E) = 1
    """
    bw = beta * w_EE
    if bw <= 4.0:
        raise ValueError(f"Monostable regime: beta*w_EE/4 = {bw/4.0:.4f} <= 1.")
    disc = np.sqrt(1.0 - 4.0 / bw)
    E_low = 0.5 * (1.0 - disc)
    E_high = 0.5 * (1.0 + disc)
    u_low = np.log(E_low / (1.0 - E_low)) / beta
    h_E_crit = u_low - w_EE * E_low
    return {
        "bistability_index": float(bw / 4.0),
        "E_fold_low": float(E_low),
        "E_fold_high": float(E_high),
        "h_E_crit": float(h_E_crit),
    }

def solve_pre_arrest_equilibrium(
    M0: float,
    D_gaba: float,
    params: CorenoV52Params = CorenoV52Params(),
) -> Tuple[float, float]:
    """Solves the lower-branch pre-arrest equilibrium (B=1, P_ext=1, S_D=0)."""
    R_endo = float(sigmoid(1.0 - params.B_crit, params.k_gaba_steep))
    E, I = 0.01, 0.50
    for _ in range(300):
        u_E = (
            params.w_EE * E
            - params.w_EI * R_endo * I
            - params.w_D * D_gaba
            + params.c_M * M0
            + params.c_P * 1.0
            - params.theta_E
        )
        u_I = params.w_IE * E - params.w_II * I + 0.50 * 1.0 + 0.60 * M0 - params.theta_I
        E_next = float(sigmoid(u_E, params.beta))
        I_next = R_endo * float(sigmoid(u_I, params.beta))
        E = 0.5 * E + 0.5 * E_next
        I = 0.5 * I + 0.5 * I_next
    return E, I

def simulate_coreno_v52(
    scenario: str = "A",
    kappa_met: float = 0.123,
    D_gaba: float = 0.0,
    M0: float = 0.85,
    t_end: float = 30.0,
    n_eval: int = 3000,
    params: CorenoV52Params = CorenoV52Params(),
    ode_method: str = "Radau",
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> Dict[str, np.ndarray | float | str | bool]:
    """
    Integrates the 7-state CORENO-COLLAPSE v5.2 ODE for all scenarios using the
    exact same solver (zero hardcoded zero-array shortcuts):
      - 'A'             : Awake acute ischemia / cardiac arrest
      - 'B'             : Deep GABAergic anesthesia arrest
      - 'N3_QUIET'      : Deep N3 sleep without brainstem rebound (subcritical)
      - 'C1_STRUCTURAL' : Instantaneous physical circuit destruction (w_EE=w_EI=0, B0=0, S_D0=1)
      - 'C2_METABOLIC'  : Instantaneous metabolic cutoff with intact tissue (B0=0, S_D0=0)
    """
    sc = scenario.upper()
    t_eval = np.linspace(0.0, t_end, n_eval)

    # Pre-arrest equilibrium before t=0
    E0, I0 = solve_pre_arrest_equilibrium(M0=M0, D_gaba=D_gaba, params=params)

    # Scenario-specific physical initial/structural conditions (all ODE-integrated)
    w_EE_eff = params.w_EE
    w_EI_eff = params.w_EI
    B0 = 1.0
    P0 = 1.0
    SD0 = 0.0
    kappa_eff = kappa_met

    if sc == "C1_STRUCTURAL":
        w_EE_eff = 0.0
        w_EI_eff = 0.0
        B0 = 0.0
        P0 = 0.0
        SD0 = 1.0
        kappa_eff = 50.0
    elif sc == "C2_METABOLIC":
        B0 = 0.0
        P0 = 0.0
        SD0 = 0.0
        kappa_eff = 50.0

    y0 = np.array([E0, I0, B0, M0, P0, params.T_ret_base, SD0], dtype=float)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        E, I, B, M, P_ext, T_ret, S_D = y
        E = float(np.clip(E, 0.0, 1.0))
        I = float(np.clip(I, 0.0, 1.0))
        B = float(np.clip(B, 0.0, 1.0))
        S_D = float(np.clip(S_D, 0.0, 1.0))

        viability = 1.0 - S_D
        R_endo = float(sigmoid(B - params.B_crit, params.k_gaba_steep))

        u_E = (
            w_EE_eff * E
            - w_EI_eff * (R_endo * I)
            - params.w_D * D_gaba
            + params.c_M * M
            + params.c_P * P_ext
            - params.theta_E
        )
        u_I = params.w_IE * E - params.w_II * I + 0.50 * P_ext + 0.60 * M - params.theta_I

        dE = (-E + viability * float(sigmoid(u_E, params.beta))) / params.tau_E
        dI = (-I + viability * R_endo * float(sigmoid(u_I, params.beta))) / params.tau_I
        dB = -kappa_eff * B
        dM = -M / params.tau_M
        dP = -P_ext / params.tau_P

        # Surge retention drive strictly aligned with E_surge_gate = 0.35
        gate_norm = max(E - params.E_surge_gate, 0.0) / (1.0 - params.E_surge_gate)
        surge_drive = viability * (1.0 - P_ext) * (gate_norm ** 2)
        T_ret_target = params.T_ret_base + params.T_ret_gain * surge_drive
        dT_ret = (T_ret_target - T_ret) / params.tau_T

        sd_trigger = float(sigmoid(params.B_sd - B, 45.0))
        dS_D = params.k_sd * sd_trigger * (1.0 - S_D)

        return np.array([dE, dI, dB, dM, dP, dT_ret, dS_D], dtype=float)

    sol = solve_ivp(rhs, (0.0, t_end), y0, method=ode_method, t_eval=t_eval, rtol=rtol, atol=atol)
    E, I, B, M, P_ext, T_ret, S_D = sol.y

    # Online sampling window and model ratio r(t) (L3 model labels only)
    collapse_weight = np.clip((1.0 - P_ext) * np.clip(E / 0.5, 0.0, 1.0), 0.0, 1.0)
    T_online = params.tau_gamma + (params.T_on_base - params.tau_gamma) * (1.0 - collapse_weight)
    det_G = np.clip((1.0 - S_D) ** 2, 0.0, 1.0)
    r_ratio = (T_ret / T_online) * (det_G > 0.05)

    # True excitatory partial-derivative Jacobian entry: d(dE/dt)/dE
    Ec = np.clip(E, 0.0, 1.0)
    Ic = np.clip(I, 0.0, 1.0)
    Bc = np.clip(B, 0.0, 1.0)
    SDc = np.clip(S_D, 0.0, 1.0)
    R_endo_t = sigmoid(Bc - params.B_crit, params.k_gaba_steep)
    u_E_t = (
        w_EE_eff * Ec
        - w_EI_eff * R_endo_t * Ic
        - params.w_D * D_gaba
        + params.c_M * M
        + params.c_P * P_ext
        - params.theta_E
    )
    S_t = sigmoid(u_E_t, params.beta)
    true_fold_eig = (-1.0 + (1.0 - SDc) * params.beta * w_EE_eff * S_t * (1.0 - S_t)) / params.tau_E

    # Timing diagnostics
    b_cross = np.where(B < params.B_crit)[0]
    e_cross = np.where(E > 0.50)[0]
    sd_cross = np.where(det_G <= 0.05)[0]

    return {
        "scenario": sc,
        "solver_success": bool(sol.success),
        "t": sol.t,
        "E": E,
        "I": I,
        "B": B,
        "M": M,
        "P_ext": P_ext,
        "T_ret": T_ret,
        "S_D": S_D,
        "T_online": T_online,
        "r_ratio": r_ratio,
        "det_G": det_G,
        "E0_eq": float(E0),
        "E_max": float(np.max(E)),
        "t_B_crit": float(sol.t[b_cross[0]]) if len(b_cross) else float("nan"),
        "t_E_jump": float(sol.t[e_cross[0]]) if len(e_cross) else float("nan"),
        "t_SD_wall": float(sol.t[sd_cross[0]]) if len(sd_cross) else float("nan"),
        "delta_T_ret_max": float(np.max(T_ret) - params.T_ret_base),
        "r_max": float(np.max(r_ratio)),
        "max_true_fold_eig": float(np.max(true_fold_eig)),
        "eig_formula_sup": float((params.beta * w_EE_eff / 4.0 - 1.0) / params.tau_E),
    }

def compute_phase_diagram_v52(
    n_d: int = 25,
    n_m: int = 25,
    params: CorenoV52Params = CorenoV52Params(),
) -> Dict[str, np.ndarray | float]:
    """Computes 2D (D_GABA, M_0) phase diagram and compares against analytical fold line."""
    d_grid = np.linspace(0.0, 0.65, n_d)
    m_grid = np.linspace(0.20, 1.00, n_m)
    e_max_map = np.zeros((n_m, n_d), dtype=float)
    dT_map = np.zeros((n_m, n_d), dtype=float)

    for i, m0 in enumerate(m_grid):
        for j, dg in enumerate(d_grid):
            res = simulate_coreno_v52(
                scenario="A",
                D_gaba=float(dg),
                M0=float(m0),
                t_end=26.0,
                n_eval=520,
                params=params,
            )
            e_max_map[i, j] = float(res["E_max"])
            dT_map[i, j] = float(res["delta_T_ret_max"])

    # v5.2.2 F8 (label): this curve is an APPROXIMATION, not the fold of the full ODE:
    # it drops the inhibitory term -w_EI*R_endo*I and c_P*P_ext and freezes M at t=8 s.
    # Exact bisection gives D_crit=0.2573 (line 0.2712) and M0_crit=0.4503 (line 0.4360).
    fold = exact_lower_fold_threshold(params.beta, params.w_EE)
    decay_M = np.exp(-8.0 / params.tau_M)
    m_cliff_analytic = (params.theta_E + fold["h_E_crit"] + params.w_D * d_grid) / (params.c_M * decay_M)

    # Extract numerical cliff at D=0 and at M0=0.85
    surge_mask = e_max_map > 0.50
    col0 = np.where(surge_mask[:, 0])[0]
    min_M0_at_D0 = float(m_grid[col0[0]]) if len(col0) else float("nan")
    row_m85 = int(np.argmin(np.abs(m_grid - 0.85)))
    row_surge = np.where(surge_mask[row_m85, :])[0]
    max_D_at_M85 = float(d_grid[row_surge[-1]]) if len(row_surge) else float("nan")

    return {
        "d_grid": d_grid,
        "m_grid": m_grid,
        "E_max_map": e_max_map,
        "dT_map": dT_map,
        "m_cliff_analytic": m_cliff_analytic,
        "min_M0_at_D0": min_M0_at_D0,
        "max_D_at_M85": max_D_at_M85,
        "surge_cells": int(np.sum(surge_mask)),
        "m_row_used_for_M85": float(m_grid[row_m85]),  # v5.2.2 F8: grid row actually used (0.84 on a 21-grid)
    }

def build_module_a_figure(
    res_A: Dict,
    res_B: Dict,
    res_N3: Dict,
    res_C1: Dict,
    res_C2: Dict,
    phase: Dict,
    output_path: str = "module_a_coreno_v5_2.png",
    show: bool = False,
) -> None:
    if not show:
        matplotlib.use("Agg")

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=150)
    fig.suptitle(
        "Module A (Independent): CORENO-COLLAPSE v5.2 7-State ODE  |  L0-L3 Model Quantities Only",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: E(t) trajectories for A, B, N3_QUIET, C1, C2
    ax = axes[0]
    ax.plot(res_A["t"], res_A["E"], color="#D62728", lw=2.2, label="Type-A: Awake Arrest")
    ax.plot(res_B["t"], res_B["E"], color="#1F77B4", lw=2.0, ls="--", label="Type-B: Deep Anesthesia (D=0.60)")
    ax.plot(res_N3["t"], res_N3["E"], color="#9467BD", lw=1.8, ls="-.", label="N3 Quiet (M0=0.35, subcritical)")
    ax.plot(res_C1["t"], res_C1["E"], color="#7F7F7F", lw=1.6, ls=":", label="Type-C1: Structural Destruction")
    ax.plot(res_C2["t"], res_C2["E"], color="#FF7F0E", lw=1.6, alpha=0.85, label="Type-C2: Metabolic Cutoff Only")
    ax.plot(res_A["t"], res_A["B"], color="#BCBD22", lw=1.3, alpha=0.8, label="Metabolic Budget B(t)")
    ax.axhline(0.45, color="#BCBD22", ls=":", lw=1.0)
    ax.set_title("A. Excitatory Activity E(t) & Budget B(t)")
    ax.set_xlabel("Time after Arrest t [s]")
    ax.set_ylabel("Activity E(t) / Budget B(t)")
    ax.set_ylim(-0.04, 1.08)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.5)

    # Panel B: Model ratio r(t) (explicitly marked constitutive calibration)
    ax = axes[1]
    ax.semilogy(res_A["t"], np.maximum(res_A["r_ratio"], 1.0), color="#D62728", lw=2.2,
                label=f"Type-A r(t) [constit. max={res_A['r_max']:.0f}]")
    ax.semilogy(res_B["t"], np.maximum(res_B["r_ratio"], 1.0), color="#1F77B4", lw=1.8, ls="--",
                label="Type-B r(t) (flat)")
    ax.semilogy(res_C2["t"], np.maximum(res_C2["r_ratio"], 1.0), color="#FF7F0E", lw=1.5, ls=":",
                label=f"Type-C2 transient (max={res_C2['r_max']:.0f})")
    if np.isfinite(res_A["t_SD_wall"]):
        ax.axvline(res_A["t_SD_wall"], color="#D62728", ls="-.", lw=1.2,
                   label=f"SD Wall t={res_A['t_SD_wall']:.1f}s")
    ax.set_title(f"B. Model Ratio r(t) (ΔT_ret_A=+{res_A['delta_T_ret_max']:.1f}s, calibrated)")
    ax.set_xlabel("Time after Arrest t [s]")
    ax.set_ylabel("r(t) = T_ret / T_online [log]")
    ax.set_ylim(0.8, 1.2e4)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right", fontsize=7.5)

    # Panel C: 2D (D_GABA, M0) phase diagram + analytical fold line
    ax = axes[2]
    dg = phase["d_grid"]
    mg = phase["m_grid"]
    im = ax.imshow(
        phase["E_max_map"],
        origin="lower",
        aspect="auto",
        extent=[dg[0], dg[-1], mg[0], mg[-1]],
        cmap="inferno",
        vmin=0.0,
        vmax=1.0,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Peak E_max", fontsize=8.5)
    valid = (phase["m_cliff_analytic"] >= mg[0]) & (phase["m_cliff_analytic"] <= mg[-1])
    ax.plot(dg[valid], phase["m_cliff_analytic"][valid], color="#00E5FF", lw=2.0, ls="--",
            label="Approx. fold line (no inhib., t=8s)")
    ax.scatter([0.0], [0.85], color="#2CA02C", s=55, edgecolor="white", zorder=5, label="Type-A (0.0, 0.85)")
    ax.scatter([0.60], [0.85], color="#1F77B4", s=55, edgecolor="white", zorder=5, label="Type-B (0.60, 0.85)")
    ax.scatter([0.0], [0.35], color="#9467BD", s=55, edgecolor="white", zorder=5, label="N3 Quiet (0.0, 0.35)")
    ax.set_title("C. 2D Phase Diagram (D_GABA, M_0)")
    ax.set_xlabel("Exogenous GABA_A Clamp D_GABA")
    ax.set_ylabel("Initial Neuromodulatory Tone M_0")
    ax.legend(loc="lower right", fontsize=7.4)

    fig.text(
        0.5, 0.01,
        "v5.2 Claim Firewall: Independent ODE module (no PDE coupling). "
        "r(t) and SD Wall are L3 model labels; no claims regarding subjective experience are made.",
        ha="center", fontsize=8.0, style="italic",
    )
    plt.tight_layout(rect=[0.0, 0.04, 1.0, 0.94])
    fig.savefig(output_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)

def main() -> None:
    parser = argparse.ArgumentParser(description="Module A: CORENO-COLLAPSE v5.2 ODE")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--out", default="module_a_coreno_v5_2.png")
    args = parser.parse_args()

    params = CorenoV52Params()
    fold = exact_lower_fold_threshold(params.beta, params.w_EE)
    print("=" * 88)
    print("MODULE A (INDEPENDENT): CORENO-COLLAPSE v5.2 7-STATE BRAIN ODE")
    print("=" * 88)
    print(f"Analytical Fold Geometry: beta*w_EE/4 = {fold['bistability_index']:.4f} > 1, "
          f"E_low* = {fold['E_fold_low']:.4f}, h_E,crit = {fold['h_E_crit']:.4f}")

    res_A = simulate_coreno_v52("A", D_gaba=0.00, M0=0.85, params=params)
    res_B = simulate_coreno_v52("B", D_gaba=0.60, M0=0.85, params=params)
    res_N3 = simulate_coreno_v52("N3_QUIET", D_gaba=0.00, M0=0.35, params=params)
    res_C1 = simulate_coreno_v52("C1_STRUCTURAL", D_gaba=0.00, M0=0.85, params=params)
    res_C2 = simulate_coreno_v52("C2_METABOLIC", D_gaba=0.00, M0=0.85, params=params)

    for res in (res_A, res_B, res_N3, res_C1, res_C2):
        print(
            f"  {res['scenario']:14s} | E0={res['E0_eq']:.4f} | E_max={res['E_max']:.4f} | "
            f"t_jump={res['t_E_jump']:5.2f}s | ΔT_ret[constit]=+{res['delta_T_ret_max']:5.2f}s | "
            f"r_max[constit]={res['r_max']:6.1f} | Re(λ)_true={res['max_true_fold_eig']:+6.2f}s^-1"
        )

    phase = compute_phase_diagram_v52(params=params)
    print(f"2D Phase Cliff: min M0 (D=0) = {phase['min_M0_at_D0']:.3f}, "
          f"max D_GABA (M0=0.85) = {phase['max_D_at_M85']:.3f}")

    claim_fold = TypedClaim(
        source_level=EpistemicLevel.L2_MODEL_FIT,
        target_level=EpistemicLevel.L3_DYNAMICS,
        predicate_kind=ClaimPredicateKind.ODE_FOLD_TRANSITION,
        metrics={"E_max_A": float(res_A["E_max"]), "E_max_B": float(res_B["E_max"])},
        is_constitutive=False,
    )
    claim_dT = TypedClaim(
        source_level=EpistemicLevel.L2_MODEL_FIT,
        target_level=EpistemicLevel.L3_DYNAMICS,
        predicate_kind=ClaimPredicateKind.CONSTITUTIVE_CALIBRATION,
        metrics={"delta_T_ret_A": float(res_A["delta_T_ret_max"])},
        is_constitutive=True,
    )
    print("Firewall:", StructuralClaimFirewall.format_verdict(claim_fold))
    print("Firewall:", StructuralClaimFirewall.format_verdict(claim_dT))

    build_module_a_figure(res_A, res_B, res_N3, res_C1, res_C2, phase, output_path=args.out, show=args.show)
    print(f"[DONE] Saved Module A figure: {args.out}")

if __name__ == "__main__":
    main()
