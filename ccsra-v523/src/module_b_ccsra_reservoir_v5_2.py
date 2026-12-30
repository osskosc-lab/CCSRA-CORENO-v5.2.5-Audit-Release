#!/usr/bin/env python3
"""
Module B (Independent): CCSRA v5.2 Reservoir PDE, Receptor B, & Statistical Audit
=================================================================================
Explicitly decoupled from Module A (no fabricated ODE->PDE transfer map).

Key v5.2 redesigns over v5.1:
  1. 1D dSNLS uses spatially COLORED noise with fixed correlation length ell_c > 0
     and exact Fourier Parseval normalization, eliminating UV grid divergence at
     Nx=4096 (E_floor is grid-independent for all Nx >= 128).
  2. Nonlinear substep uses adaptive-dt RK4 (zero overflow/NaN even at I0=16, omega=4).
  3. Conservative NLS Zakharov-Shabat area pi/(2*sqrt(kappa)) is explicitly
     demoted to integrable-limit reference; empirical 2D dissipative threshold
     curve (omega, I0_crit) is measured directly from dSNLS.
  4. Receptor B uses O(N)-equivariant radial spherical saturation phi(u) = u / sqrt(1 + ||u||^2)
     (W2 compliance), closed-form fixed point a*(rho) = sqrt(rho^2 - 1)/rho,
     relaxation-adequate horizon T = 200*tau_s, and noise-floor-derived capture gate
     (arbitrary '*sqrt(4)' scaling removed).
  5. Stage 1 uses genuine COMPOSITE MLE parametric bootstrap (profile Weibull MLE
     vs truncated-exponential MLE) and classical MLE Vuong Z.
  6. Delta-BIC > 6 gate enforces ascertainment_window_known precondition;
     4-regime operating characteristics explicitly report FPR ~= 0.95 without W_obs.
  7. Ricci curvature explicitly distinguishes weak-gain numerator extremum (eta=sqrt(2))
     from true finite-kappa minimum (eta*=1.6110, R=-162.42).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from scipy import integrate, optimize, special
import matplotlib
import matplotlib.pyplot as plt

from claim_firewall_v5_2 import (
    ClaimPredicateKind,
    EpistemicLevel,
    FirewallDecision,
    StructuralClaimFirewall,
    TypedClaim,
)

# =============================================================================
# 1. Reduced Bistable Energy ODE & (W, Lambda) Waiting-Time Statistics
# =============================================================================

@dataclass(frozen=True)
class SolitonODEParams:
    gamma_min: float = 0.25
    kappa: float = 1.00
    gain_G: float = 0.715
    beta: float = 0.30
    d_floor: float = 0.005

    @property
    def g_critical_zero_noise(self) -> float:
        """Exact saddle-node threshold G_c = sqrt(24 * beta * gamma_min / 5) at d_floor=0."""
        return float(np.sqrt(24.0 * self.beta * self.gamma_min / 5.0))

    def dE_dt(self, E: float | np.ndarray) -> float | np.ndarray:
        a = (self.gain_G * self.kappa) / 3.0
        b = (self.beta * (self.kappa ** 2)) / 15.0
        return -2.0 * self.gamma_min * E + a * (E ** 3) - b * (E ** 5) + self.d_floor

def analyze_soliton_landscape(params: SolitonODEParams = SolitonODEParams()) -> Dict[str, float]:
    grid = np.linspace(0.0, 6.0, 6000)
    vals = params.dE_dt(grid)
    idx = np.where(np.diff(np.sign(vals)) != 0)[0]
    roots = [float(optimize.brentq(params.dE_dt, grid[i], grid[i + 1])) for i in idx]
    if len(roots) != 3:
        raise RuntimeError(f"Expected 3 fixed points, got {roots}")
    e0, e_th, e_sol = roots
    delta_u_escape, _ = integrate.quad(params.dE_dt, e_th, e_sol)
    delta_u_capture = -integrate.quad(params.dE_dt, e0, e_th)[0]
    return {
        "G_c_zero_noise": params.g_critical_zero_noise,
        "E0_star": e0,
        "E_th_star": e_th,
        "E_sol_star": e_sol,
        "Delta_U_escape": float(delta_u_escape),
        "Delta_U_capture": float(delta_u_capture),
    }

def conditional_waiting_time_stats(lam: float, W: float) -> Tuple[float, float]:
    """Truncated-exponential conditional mean & median (constitutive calibration when inverse-solved)."""
    if lam * W < 1e-6:
        return W / 2.0, W / 2.0
    mean_t = (1.0 / lam) - (W / np.expm1(lam * W))
    median_t = -(1.0 / lam) * np.log(0.5 * (1.0 + np.exp(-lam * W)))
    return float(mean_t), float(median_t)

# =============================================================================
# 2. 1D dSNLS PDE with Spatially Colored Noise & Adaptive-Substep RK4 SSF
# =============================================================================

@dataclass(frozen=True)
class DSNLSColoredParams:
    L: float = 30.0
    Nx: int = 256
    dt: float = 0.01
    t_max: float = 25.0
    kappa: float = 1.00
    gamma_min: float = 0.25
    gain_G: float = 0.85
    beta: float = 0.30
    sigma_E: float = 0.04     # Spatially colored noise amplitude
    ell_c: float = 0.50       # Fixed physical spatial correlation length (> 0)
    alpha_cap: float = 0.20   # Hazard coupling [1 / reservoir time unit]
    p_cap: float = 1.0

def zakharov_shabat_conservative_limit(I0: float, omega: float, kappa: float = 1.0) -> Dict[str, float | bool]:
    """
    Integrable conservative NLS limit (gamma_min = G = beta = 0) ONLY.
    Retracted in v5.2 as a predictor for dissipative dSNLS excitation thresholds.
    """
    area = float(np.pi * abs(I0) / omega)
    thresh = float(np.pi / (2.0 * np.sqrt(kappa)))
    return {
        "L1_area": area,
        "conservative_NLS_threshold": thresh,
        "exceeds_conservative_limit": bool(area >= thresh),
    }

def solve_1d_dsnls_colored_ssf(
    I0: float,
    omega: float = 1.0,
    params: DSNLSColoredParams = DSNLSColoredParams(),
    seed: int = 20261026,
    n_snapshots: int = 250,
) -> Dict[str, np.ndarray | float | bool]:
    """
    2nd-order Strang Split-Step Fourier solver for 1D dSNLS with:
      - Spatially colored Gaussian noise of fixed correlation length ell_c
        (grid-independent E_floor across Nx = 128..4096).
      - Adaptive RK4 nonlinear substepping (zero overflow even for I0=16, omega=4).
    """
    rng = np.random.default_rng(seed)

    dx = params.L / params.Nx
    x = np.linspace(-params.L / 2.0, params.L / 2.0, params.Nx, endpoint=False)
    k = 2.0 * np.pi * np.fft.fftfreq(params.Nx, d=dx)

    # Exact linear half-step propagator
    L_half = np.exp((-0.5j * (k ** 2) - params.gamma_min) * (0.5 * params.dt))

    # Colored-noise spectral filter F(k) = exp(-0.5 * ell_c^2 * k^2)
    noise_filter = np.exp(-0.5 * (params.ell_c * k) ** 2)
    # Exact grid-independent stationary noise floor under linear damping
    e_floor = float((params.sigma_E ** 2) * np.sum(noise_filter ** 2) / (2.0 * params.gamma_min))
    noise_prefactor = params.Nx * params.sigma_E * np.sqrt(params.dt / params.L)

    psi = (I0 / np.cosh(np.clip(omega * x, -50.0, 50.0))).astype(np.complex128)

    n_steps = int(round(params.t_max / params.dt))
    snap_stride = max(1, n_steps // n_snapshots)

    t_snaps: List[float] = []
    intensity_snaps: List[np.ndarray] = []
    energy_trace: List[float] = []
    hazard_trace: List[float] = []

    def nl_rhs(u: np.ndarray) -> np.ndarray:
        abs2 = (u.real ** 2) + (u.imag ** 2)
        return (1j * params.kappa * abs2 + params.gain_G * abs2 - params.beta * (abs2 ** 2)) * u

    for step in range(n_steps + 1):
        if step % snap_stride == 0:
            abs2 = (psi.real ** 2) + (psi.imag ** 2)
            E_t = float(np.sum(abs2) * dx)
            t_snaps.append(step * params.dt)
            intensity_snaps.append(abs2.copy())
            energy_trace.append(E_t)
            hazard_trace.append(params.alpha_cap * (E_t ** params.p_cap))

        if step == n_steps:
            break

        # 1. Half linear step (Fourier)
        psi = np.fft.ifft(np.fft.fft(psi) * L_half)

        # 2. Adaptive RK4 nonlinear step (prevents overflow at arbitrary initial I0)
        t_rem = params.dt
        while t_rem > 1e-15:
            abs2 = (psi.real ** 2) + (psi.imag ** 2)
            max_rate = float(np.max(params.beta * (abs2 ** 2) + (params.kappa + params.gain_G) * abs2))
            h = min(t_rem, 0.40 / max(max_rate, 1e-12))
            k1 = nl_rhs(psi)
            k2 = nl_rhs(psi + 0.5 * h * k1)
            k3 = nl_rhs(psi + 0.5 * h * k2)
            k4 = nl_rhs(psi + h * k3)
            psi = psi + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t_rem -= h

        # 3. Half linear step (Fourier)
        psi = np.fft.ifft(np.fft.fft(psi) * L_half)

        # 4. Spatially colored complex noise (Parseval-exact, grid-independent)
        if params.sigma_E > 0.0:
            z = (rng.standard_normal(params.Nx) + 1j * rng.standard_normal(params.Nx)) / np.sqrt(2.0)
            psi = psi + np.fft.ifft(noise_prefactor * noise_filter * z)

    e_final = float(energy_trace[-1])
    e_coh = float(e_final - e_floor)
    return {
        "x": x,
        "t": np.array(t_snaps),
        "intensity": np.array(intensity_snaps),
        "E_res": np.array(energy_trace),
        "lambda_t": np.array(hazard_trace),
        "E_noise_floor": e_floor,
        "E_final": e_final,
        "E_coherent_final": e_coh,
        "lambda_final": float(hazard_trace[-1]),
        "soliton_locked": bool(e_coh > 0.50),
        "all_finite": bool(np.all(np.isfinite(psi))),
    }

def measure_dsnls_excitation_boundary(
    omegas: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    params: DSNLSColoredParams = DSNLSColoredParams(sigma_E=0.0, t_max=20.0),
) -> List[Dict[str, float | bool]]:
    """Directly measures the empirical 2D dissipative excitation threshold (omega, I0_crit)."""
    rows: List[Dict[str, float | bool]] = []
    for om in omegas:
        lo, hi = 0.05, 4.0 * om
        # Verify upper bracket locks; if not, report lower bound honestly
        hi_res = solve_1d_dsnls_colored_ssf(hi, omega=om, params=params, n_snapshots=20)
        if not hi_res["soliton_locked"]:
            rows.append({
                "omega": om,
                "I0_crit": hi,
                "area_crit": float(np.pi * hi / om),
                "bracketed": False,
                "all_finite": bool(hi_res["all_finite"]),
            })
            continue
        finite_all = bool(hi_res["all_finite"])
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            r = solve_1d_dsnls_colored_ssf(mid, omega=om, params=params, n_snapshots=20)
            finite_all = finite_all and bool(r["all_finite"])
            if r["soliton_locked"]:
                hi = mid
            else:
                lo = mid
        rows.append({
            "omega": om,
            "I0_crit": float(hi),
            "area_crit": float(np.pi * hi / om),
            "bracketed": True,
            "all_finite": finite_all,  # v5.2.1 F5: measured over all bisection runs (was hardcoded True)
        })
    return rows

# =============================================================================
# 3. Redesigned Receptor B: O(N)-Equivariant Radial Spherical Saturation (W2)
# =============================================================================

def receptor_b_closed_form_fixed_point(rho_eff: float) -> float:
    """
    Exact nonzero fixed point a*(rho) for ds/dt = -s + phi(rho * v v^T s),
    where phi(u) = u / sqrt(1 + ||u||_2^2) is O(N)-equivariant spherical saturation:
      a*(rho) = sqrt(rho^2 - 1) / rho  for rho > 1, else 0.
    """
    if rho_eff <= 1.0:
        return 0.0
    return float(np.sqrt(rho_eff ** 2 - 1.0) / rho_eff)

def simulate_receptor_b_v52(
    gammas: Tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0),
    n_neurons: int = 64,
    n_seeds: int = 30,
    sigma_B: float = 0.04,
    T_sim: float = 200.0,
    dt: float = 0.10,
    noise_std: float = 0.005,
    seed: int = 20261026,
) -> List[Dict[str, float]]:
    """
    Post-Sever Gate 2 & State Washout autonomous dynamics under O(N)-equivariant
    spherical saturation phi(u) = u / sqrt(1 + ||u||_2^2).

    Preregistered capture criterion (noise-calibrated, zero arbitrary scaling):
      - Mode amplitude |v^T s(T)| >= 10 * sigma_OU (where sigma_OU = noise_std / sqrt(2))
      - AND (when rho_eff > 1) |v^T s(T)| >= 0.5 * a*(rho_eff).
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(-1.0, 1.0, n_neurons)
    dx = x[1] - x[0]

    soliton_intensity = (1.0 / np.cosh(x / 0.12)) ** 2
    diff = x[:, None] - x[None, :]
    kernel = np.exp(-0.5 * (diff / sigma_B) ** 2) / (np.sqrt(2.0 * np.pi) * sigma_B)
    delta_m = (kernel @ soliton_intensity) * dx
    v_target = delta_m / np.linalg.norm(delta_m)

    rho_max = 1.14
    eta_hebb = 0.38
    n_steps = int(round(T_sim / dt))
    sigma_ou = noise_std / np.sqrt(2.0)
    noise_gate = 10.0 * sigma_ou  # ~= 0.0354

    results: List[Dict[str, float]] = []
    for gamma in gammas:
        rho_eff = float(rho_max * np.tanh(eta_hebb * gamma))
        a_star = receptor_b_closed_form_fixed_point(rho_eff)
        eff_thresh = max(noise_gate, 0.5 * a_star) if rho_eff > 1.0 else noise_gate

        mode_amps = []
        raw_norms = []
        overlaps = []
        captured = 0

        for _ in range(n_seeds):
            # Post-washout isotropic probe
            s = rng.normal(0.0, 0.02, size=n_neurons)
            for _ in range(n_steps):
                proj = float(np.dot(v_target, s))
                u = (rho_eff * proj) * v_target
                u_norm2 = (rho_eff * proj) ** 2
                phi_u = u / np.sqrt(1.0 + u_norm2)
                noise = rng.normal(0.0, noise_std * np.sqrt(dt), size=n_neurons)
                s = s + (-s + phi_u) * dt + noise

            amp = float(abs(np.dot(v_target, s)))
            norm_s = float(np.linalg.norm(s))
            overlap = float(amp / (norm_s + 1e-12))

            mode_amps.append(amp)
            raw_norms.append(norm_s)
            overlaps.append(overlap)
            if amp >= eff_thresh:
                captured += 1

        results.append({
            "Gamma": gamma,
            "rho_eff": rho_eff,
            "a_star_theory": a_star,
            "mean_mode_amp": float(np.mean(mode_amps)),
            "mean_raw_norm": float(np.mean(raw_norms)),
            "capture_rate_pct": 100.0 * captured / n_seeds,
            "mean_overlap": float(np.mean(overlaps)),
        })

    return results

# =============================================================================
# 4. Stage 1 Composite MLE Bootstrap & Delta-BIC Operating Characteristics
# =============================================================================

def solve_weibull_m0_params(target_median: float = 1.00, target_mean: float = 4.50) -> Tuple[float, float]:
    ratio = target_mean / target_median

    def obj(k: float) -> float:
        return special.gamma(1.0 + 1.0 / k) / (np.log(2.0) ** (1.0 / k)) - ratio

    k0 = float(optimize.brentq(obj, 0.2, 2.0))
    lam0 = float(target_median / (np.log(2.0) ** (1.0 / k0)))
    return k0, lam0

def logpdf_weibull(t: np.ndarray, k: float, lam: float) -> np.ndarray:
    t_safe = np.maximum(np.asarray(t, dtype=float), 1e-12)
    return np.log(k) - k * np.log(lam) + (k - 1.0) * np.log(t_safe) - (t_safe / lam) ** k

def logpdf_trunc_exp(t: np.ndarray, rate: float, W: float) -> np.ndarray:
    t_arr = np.asarray(t, dtype=float)
    denom = -np.expm1(-rate * W)
    out = np.log(rate) - rate * t_arr - np.log(max(denom, 1e-15))
    return np.where(t_arr > W, -np.inf, out)

def sample_trunc_exp(rng: np.random.Generator, rate: float, W: float, size: int) -> np.ndarray:
    u = rng.uniform(0.0, 1.0, size=size)
    return -(1.0 / rate) * np.log(1.0 - u * (-np.expm1(-rate * W)))

def sample_weibull(rng: np.random.Generator, k: float, lam: float, size: int) -> np.ndarray:
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=size)
    return lam * (-np.log(1.0 - u)) ** (1.0 / k)

def fit_weibull_mle(t: np.ndarray) -> Tuple[float, float, float]:
    """Exact 1D profile-likelihood MLE for Weibull(k, lam) (globally unimodal in log k)."""
    t_safe = np.maximum(np.asarray(t, dtype=float), 1e-12)
    n = len(t_safe)
    log_t = np.log(t_safe)

    def neg_profile_ll(log_k: float) -> float:
        k = float(np.exp(log_k))
        lam = float(np.mean(t_safe ** k) ** (1.0 / k))
        ll = n * (np.log(k) - k * np.log(lam) - 1.0) + (k - 1.0) * float(np.sum(log_t))
        return -ll

    res = optimize.minimize_scalar(neg_profile_ll, bounds=(-2.5, 2.5), method="bounded")
    k_hat = float(np.exp(res.x))
    lam_hat = float(np.mean(t_safe ** k_hat) ** (1.0 / k_hat))
    return k_hat, lam_hat, -float(res.fun)

def fit_trunc_exp_mle(t: np.ndarray, W_fixed: float | None = None) -> Tuple[float, float, float]:
    t_arr = np.asarray(t, dtype=float)
    W_hat = float(np.max(t_arr) * (1.0 + 1e-6)) if W_fixed is None else float(W_fixed)

    def nll(log_rate: float) -> float:
        rate = float(np.exp(log_rate))
        vals = logpdf_trunc_exp(t_arr, rate, W_hat)
        if not np.all(np.isfinite(vals)):
            return 1e12
        return -float(np.sum(vals))

    res = optimize.minimize_scalar(nll, bounds=(-8.0, 4.0), method="bounded")
    rate_hat = float(np.exp(res.x))
    return rate_hat, W_hat, -float(res.fun)

def evaluate_empirical_dataset_delta_bic(
    t_trauma: np.ndarray,
    t_peaceful: np.ndarray,
    W_obs_trauma: float | None = None,
    ascertainment_window_known: bool = False,
) -> Dict[str, float | str]:
    """
    Composite MLE Delta-BIC & classical Vuong Z comparison between:
      M0      : Single cause-independent Weibull (optionally right-truncation-adjusted)
      M1_phys : Cause-stratified truncated-exponential capture model

    Claim Firewall Precondition:
      When `ascertainment_window_known=False`, Delta-BIC > 6.0 returns
      `EPISTEMIC_HOLD_ASCERTAINMENT_UNCONTROLLED` because unadjusted right-truncation
      produces FPR ~= 0.95.
    """
    t_tr = np.asarray(t_trauma, dtype=float)
    t_pc = np.asarray(t_peaceful, dtype=float)
    t_all = np.concatenate([t_tr, t_pc])
    n_total = len(t_all)

    # Fit M0 (MLE)
    if W_obs_trauma is None:
        k0_hat, lam0_hat, ll_m0 = fit_weibull_mle(t_all)
        ll0_vec = np.concatenate([logpdf_weibull(t_tr, k0_hat, lam0_hat),
                                  logpdf_weibull(t_pc, k0_hat, lam0_hat)])
    else:
        def nll_m0_trunc(theta: np.ndarray) -> float:
            k, lam = float(np.exp(theta[0])), float(np.exp(theta[1]))
            ll_pc_v = np.sum(logpdf_weibull(t_pc, k, lam))
            F_W = -np.expm1(-((W_obs_trauma / lam) ** k))
            ll_tr_v = np.sum(logpdf_weibull(t_tr, k, lam) - np.log(max(F_W, 1e-15)))
            return -float(ll_pc_v + ll_tr_v)

        res = optimize.minimize(nll_m0_trunc, x0=np.log([0.7, 3.0]), method="Nelder-Mead")
        k0_hat, lam0_hat = float(np.exp(res.x[0])), float(np.exp(res.x[1]))
        ll_m0 = -float(res.fun)
        F_W = -np.expm1(-((W_obs_trauma / lam0_hat) ** k0_hat))
        ll0_vec = np.concatenate([
            logpdf_weibull(t_tr, k0_hat, lam0_hat) - np.log(max(F_W, 1e-15)),
            logpdf_weibull(t_pc, k0_hat, lam0_hat),
        ])

    bic_m0 = 2.0 * np.log(n_total) - 2.0 * ll_m0

    # Fit M1_phys (MLE)
    lam_tr_hat, W_tr_hat, ll_tr = fit_trunc_exp_mle(t_tr, W_fixed=W_obs_trauma)
    lam_pc_hat, W_pc_hat, ll_pc = fit_trunc_exp_mle(t_pc, W_fixed=None)
    k_m1 = 3 if W_obs_trauma is not None else 4
    bic_m1 = k_m1 * np.log(n_total) - 2.0 * (ll_tr + ll_pc)
    ll1_vec = np.concatenate([
        logpdf_trunc_exp(t_tr, lam_tr_hat, W_tr_hat),
        logpdf_trunc_exp(t_pc, lam_pc_hat, W_pc_hat),
    ])

    delta_bic = float(bic_m0 - bic_m1)

    # Genuine classical Vuong (1989) Z evaluated at MLEs with BIC correction
    d_vec = ll1_vec - ll0_vec
    omega = float(np.std(d_vec, ddof=1))
    vuong_z_mle = float((np.sum(d_vec) - 0.5 * (k_m1 - 2) * np.log(n_total)) / (np.sqrt(n_total) * omega)) if omega > 1e-12 else 0.0

    claim = TypedClaim(
        source_level=EpistemicLevel.L1_STATISTIC,
        target_level=EpistemicLevel.L2_MODEL_FIT,
        predicate_kind=ClaimPredicateKind.BIC_MODEL_COMPARISON,
        metrics={"Delta_BIC": delta_bic, "Vuong_Z_MLE": vuong_z_mle},
        # v5.2.1 F6: control must be evidenced by a supplied window, not a bare self-declared flag
        ascertainment_controlled=bool(ascertainment_window_known and W_obs_trauma is not None),
    )
    fw_decision = StructuralClaimFirewall.evaluate(claim)

    # v5.2.3 P1: Delta-BIC>6 and Vuong Z are NOT an official verdict any more.
    # W_hat = max(t) is a boundary (non-regular) MLE, so chi-square / BIC / Vuong
    # asymptotics do not hold. They are reported as reference quantities only;
    # the official verdict comes from stage1_bootstrap_lr_test().
    verdict = "REFERENCE_ONLY_USE_stage1_bootstrap_lr_test"

    return {
        "N_total": n_total,
        "Delta_BIC": delta_bic,                       # asymptotic, non-official
        "Vuong_Z_MLE": vuong_z_mle,                   # asymptotic, non-official
        "LR_T": float(2.0 * ((ll_tr + ll_pc) - ll_m0)),  # v5.2.3: T = 2(ll_M1 - ll_M0)
        "M0_k_hat": float(k0_hat),
        "M0_lam_hat": float(lam0_hat),
        "Firewall_Decision": fw_decision.value,
        "Audit_Verdict": verdict,
    }

def _sample_weibull_right_trunc(rng: np.random.Generator, k: float, lam: float, W: float, size: int) -> np.ndarray:
    """Exact inverse-CDF sampler for Weibull(k, lam) truncated to (0, W]."""
    F_W = -np.expm1(-((W / lam) ** k))
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=size) * F_W
    return lam * (-np.log1p(-u)) ** (1.0 / k)

def stage1_bootstrap_lr_test(
    t_trauma: np.ndarray,
    t_peaceful: np.ndarray,
    W_obs_trauma: float | None = None,
    ascertainment_window_known: bool = False,
    B: int = 999,
    alpha: float = 0.05,
    seed: int = 20261129,
) -> Dict[str, float | str]:
    """
    v5.2.3 OFFICIAL Stage 1 test: parametric-bootstrap LR test of M0 vs M1_phys.

      T_obs = 2 (ll_M1 - ll_M0) on the observed data (M1 uses W_hat = max(t) per group,
              or the externally fixed W_obs for the trauma group).
      Under the FITTED null M0 (single Weibull; truncated at W_obs when W_obs is fixed),
      B replicates are simulated with the observed group sizes, BOTH models are refitted
      on every replicate (including W_hat = max(t)), and
              p = (1 + #{T* >= T_obs}) / (1 + B).

    Path 'BOUNDARY_W_HAT' (W_obs_trauma=None): primary path; the bootstrap accounts
    for the non-regular boundary MLE. Path 'FIXED_W_OBS' (W_obs_trauma given): the
    alternative path in which the trauma window is fixed externally (regular in W).
    Delta-BIC and Vuong Z are returned as 'asymptotic, non-official' references.
    """
    t_tr = np.asarray(t_trauma, dtype=float)
    t_pc = np.asarray(t_peaceful, dtype=float)
    obs = evaluate_empirical_dataset_delta_bic(t_tr, t_pc, W_obs_trauma, ascertainment_window_known)
    k_h, lam_h = obs["M0_k_hat"], obs["M0_lam_hat"]
    rng = np.random.default_rng(seed)
    t_star = np.empty(B)
    for b in range(B):
        if W_obs_trauma is None:
            s_tr = sample_weibull(rng, k_h, lam_h, len(t_tr))
        else:
            s_tr = _sample_weibull_right_trunc(rng, k_h, lam_h, float(W_obs_trauma), len(t_tr))
        s_pc = sample_weibull(rng, k_h, lam_h, len(t_pc))
        t_star[b] = evaluate_empirical_dataset_delta_bic(s_tr, s_pc, W_obs_trauma, ascertainment_window_known)["LR_T"]
    p_val = float((1.0 + np.sum(t_star >= obs["LR_T"])) / (1.0 + B))
    controlled = obs["Firewall_Decision"] != FirewallDecision.EPISTEMIC_HOLD.value
    if p_val >= alpha:
        verdict = "EXISTING_THEORY_SUFFICIENT"
    elif not controlled:
        verdict = "EPISTEMIC_HOLD_ASCERTAINMENT_UNCONTROLLED"
    else:
        verdict = "M1_PHYSICAL_PHASE_SUPPORTED_CONDITIONAL"
    return {
        "path": "BOUNDARY_W_HAT" if W_obs_trauma is None else "FIXED_W_OBS",
        "B": int(B),
        "alpha": float(alpha),
        "T_obs": float(obs["LR_T"]),
        "p_bootstrap": p_val,
        "official_verdict": verdict,
        "reference_asymptotic_non_official": {
            "Delta_BIC": float(obs["Delta_BIC"]),
            "Vuong_Z_MLE": float(obs["Vuong_Z_MLE"]),
        },
    }

def run_stage1_mle_power_audit(
    sample_sizes: Tuple[int, ...] = (50, 100, 200),
    trauma_frac: float = 0.70,
    n_boot: int = 150,
    alpha: float = 0.01,
    seed: int = 20261026,
) -> List[Dict[str, float]]:
    """
    Genuine COMPOSITE MLE parametric bootstrap (replaces v5.1 simple-vs-simple fixed test).
    Both M0 and M1 are fitted by MLE on every bootstrap draw; no out-of-support -inf artifacts.
    """
    rng = np.random.default_rng(seed)
    k0, lam0 = solve_weibull_m0_params(1.00, 4.50)
    lam_tr, W_tr = np.log(2.0), 20.0
    lam_pc, W_pc = 0.05, 9.80
    z_crit = float(special.ndtri(1.0 - alpha))

    rows: List[Dict[str, float]] = []
    for N in sample_sizes:
        n_tr = int(round(N * trauma_frac))
        n_pc = N - n_tr

        dbic_null = np.empty(n_boot)
        z_null = np.empty(n_boot)
        for b in range(n_boot):
            res = evaluate_empirical_dataset_delta_bic(
                sample_weibull(rng, k0, lam0, n_tr),
                sample_weibull(rng, k0, lam0, n_pc),
                W_obs_trauma=None,
                ascertainment_window_known=True,
            )
            dbic_null[b] = float(res["Delta_BIC"])
            z_null[b] = float(res["Vuong_Z_MLE"])

        crit_dbic = float(np.quantile(dbic_null, 1.0 - alpha, method="higher"))

        dbic_alt = np.empty(n_boot)
        z_alt = np.empty(n_boot)
        for b in range(n_boot):
            res = evaluate_empirical_dataset_delta_bic(
                sample_trunc_exp(rng, lam_tr, W_tr, n_tr),
                sample_trunc_exp(rng, lam_pc, W_pc, n_pc),
                W_obs_trauma=None,
                ascertainment_window_known=True,
            )
            dbic_alt[b] = float(res["Delta_BIC"])
            z_alt[b] = float(res["Vuong_Z_MLE"])

        rows.append({
            "N": N,
            "crit_dBIC_99": crit_dbic,
            "median_dBIC_M1": float(np.median(dbic_alt)),
            "Power_dBIC_gt6": float(np.mean(dbic_alt > 6.0)),
            "FPR_M0_dBIC_gt6": float(np.mean(dbic_null > 6.0)),
            "Power_Vuong_MLE": float(np.mean(z_alt > z_crit)),
        })
    return rows

def run_dbic_operating_characteristics(
    N: int = 200,
    n_reps: int = 100,
    seed: int = 777,
) -> Dict[str, Dict[str, float]]:
    """Explicit 4-regime operating characteristic audit of the Delta-BIC > 6.0 gate."""
    rng = np.random.default_rng(seed)
    n_tr, n_pc = int(0.7 * N), int(0.3 * N)
    k0, lam0 = solve_weibull_m0_params(1.00, 4.50)

    k_rt = 0.70
    lam_rt = 4.50 / special.gamma(1.0 + 1.0 / k_rt)
    W_rt = 4.196494660361628  # Exact W_obs compressing k=0.70 median to 12.0 mo

    def sample_m0_right_trunc() -> Tuple[np.ndarray, np.ndarray]:
        acc: List[float] = []
        while len(acc) < n_tr:
            cand = sample_weibull(rng, k_rt, lam_rt, n_tr * 2)
            acc.extend(cand[cand <= W_rt].tolist())
        return np.array(acc[:n_tr]), sample_weibull(rng, k_rt, lam_rt, n_pc)

    regimes = {
        "M0_untrunc_FPR": (lambda: (sample_weibull(rng, k0, lam0, n_tr), sample_weibull(rng, k0, lam0, n_pc)), None),
        "M1_phys_Power": (lambda: (sample_trunc_exp(rng, np.log(2.0), 20.0, n_tr), sample_trunc_exp(rng, 0.05, 9.8, n_pc)), None),
        "M0_right_trunc_UNADJUSTED_FPR": (sample_m0_right_trunc, None),
        "M0_right_trunc_ADJUSTED_FPR": (sample_m0_right_trunc, W_rt),
    }

    out: Dict[str, Dict[str, float]] = {}
    for name, (gen, w_adj) in regimes.items():
        vals = []
        for _ in range(n_reps):
            t_tr, t_pc = gen()
            res = evaluate_empirical_dataset_delta_bic(
                t_tr, t_pc, W_obs_trauma=w_adj, ascertainment_window_known=(w_adj is not None)
            )
            vals.append(float(res["Delta_BIC"]))
        arr = np.array(vals)
        out[name] = {
            "rate_dBIC_gt6": float(np.mean(arr > 6.0)),
            "median_dBIC": float(np.median(arr)),
        }
    return out

# =============================================================================
# 5. Stage 2 Exact Right-Truncation Horizon Table
# =============================================================================

def run_stage2_right_truncation_table(
    shapes: Tuple[float, ...] | None = None,
    uncond_mean: float = 4.50,
    target_obs_median: float = 1.00,
) -> List[Dict[str, float]]:
    if shapes is None:
        k0_exact, _ = solve_weibull_m0_params(target_obs_median, uncond_mean)
        shapes = (k0_exact, 0.5500, 0.6500, 0.7000, 0.8000, 0.9000)

    rows: List[Dict[str, float]] = []
    for k in shapes:
        lam = uncond_mean / special.gamma(1.0 + 1.0 / k)
        uncond_med = lam * (np.log(2.0) ** (1.0 / k))
        if uncond_med <= target_obs_median + 1e-6:
            w_obs = float("inf")
            trunc_mean = uncond_mean
        else:
            def resid(w: float) -> float:
                cdf_w = -np.expm1(-((w / lam) ** k))
                m_obs = lam * (-np.log(1.0 - 0.5 * cdf_w)) ** (1.0 / k)
                return float(m_obs - target_obs_median)

            w_obs = float(optimize.brentq(resid, 1e-6, 1e4))
            x_w = (w_obs / lam) ** k
            cdf_w = -np.expm1(-x_w)
            trunc_mean = float(uncond_mean * special.gammainc(1.0 + 1.0 / k, x_w) / cdf_w)

        rows.append({
            "k": float(k),
            "uncond_median_yr": float(uncond_med),
            "required_W_obs_yr": w_obs,
            "truncated_mean_yr": float(trunc_mean),
        })
    return rows

# =============================================================================
# 6. Receptor Kernel Ricci Curvature (Corrected True Minimum)
# =============================================================================

def ricci_curvature_B(eta: np.ndarray, sigma_B: float = 0.04, kappa: float = 1.50) -> np.ndarray:
    """Analytical curvature ansatz (derivation imported; arithmetic audited)."""
    exp_term = np.exp(-(eta ** 2))
    num = 2.0 * (kappa ** 2) * (1.0 - eta ** 2) * exp_term
    den = (sigma_B ** 2) * ((1.0 + (kappa ** 2) * (eta ** 2) * exp_term) ** 2)
    return num / den

def ricci_true_minimum(sigma_B: float = 0.04, kappa: float = 1.50) -> Tuple[float, float]:
    r = optimize.minimize_scalar(
        lambda e: float(ricci_curvature_B(np.array([e]), sigma_B, kappa)[0]),
        bounds=(1.0, 4.0),
        method="bounded",
        options={"xatol": 1e-10},
    )
    return float(r.x), float(r.fun)

# =============================================================================
# 7. Module B Independent 3-Panel Audit Visualization
# =============================================================================

def build_module_b_figure(
    pde_super: Dict,
    pde_sub: Dict,
    rb_rows: List[Dict[str, float]],
    output_path: str = "module_b_ccsra_v5_2.png",
    show: bool = False,
) -> None:
    if not show:
        matplotlib.use("Agg")

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=150)
    fig.suptitle(
        "Module B (Independent): CCSRA v5.2 Colored-Noise 1D dSNLS, O(N) Receptor B, & Ricci Geometry",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: 1D dSNLS Spatiotemporal Soliton Heatmap
    ax = axes[0]
    x_g = pde_super["x"]
    t_g = pde_super["t"]
    im = ax.imshow(
        pde_super["intensity"],
        origin="lower",
        aspect="auto",
        extent=[x_g[0], x_g[-1], t_g[0], t_g[-1]],
        cmap="magma",
        vmin=0.0,
        vmax=float(np.percentile(pde_super["intensity"], 99.5)),
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("|ψ(x, t)|^2", fontsize=8.5)
    ax.set_title(f"A. Colored-Noise 1D dSNLS (E_coh={pde_super['E_coherent_final']:.2f}, floor={pde_super['E_noise_floor']:.3f})")
    ax.set_xlabel("Reservoir Coordinate x")
    ax.set_ylabel("Reservoir Time t")
    ax.set_xlim(-10.0, 10.0)

    # Panel B: Receptor B Pitchfork Condensation (Mode Amplitude vs Theory + Capture%)
    ax = axes[1]
    gammas = [r["Gamma"] for r in rb_rows]
    amps = [r["mean_mode_amp"] for r in rb_rows]
    a_th = [r["a_star_theory"] for r in rb_rows]
    caps = [r["capture_rate_pct"] for r in rb_rows]
    ax.plot(gammas, amps, "o-", color="#D62728", lw=2.0, label="Simulated |v^T s(T)|")
    ax.plot(gammas, a_th, "s--", color="#2CA02C", lw=1.6, label="Closed-form a*(ρ_eff)")
    ax.set_title("B. Receptor B: O(N) Spherical Saturation Condensation")
    ax.set_xlabel("Imprinting Strength Γ")
    ax.set_ylabel("Mode Amplitude |v^T s|", color="#D62728")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.8)
    ax_r = ax.twinx()
    ax_r.bar(gammas, caps, width=0.35, alpha=0.22, color="#1F77B4", label="Capture %")
    ax_r.set_ylabel("Capture Rate [%]", color="#1F77B4")
    ax_r.set_ylim(0, 110)

    # Panel C: Ricci Curvature with True Minimum (eta*=1.6110) vs Weak-Gain Numerator (sqrt(2))
    ax = axes[2]
    eta = np.linspace(0.5, 3.0, 500)
    R0 = ricci_curvature_B(eta, sigma_B=0.04, kappa=1.50)
    e_min, r_min = ricci_true_minimum(0.04, 1.50)
    r_s2 = float(ricci_curvature_B(np.array([np.sqrt(2.0)]), 0.04, 1.50)[0])
    ax.plot(eta, R0, color="#9467BD", lw=2.2, label="R_0^(B)(η) (σ_B=0.04, κ=1.50)")
    ax.axhline(0.0, color="#7F7F7F", ls="--", lw=1.0)
    ax.axvline(1.0, color="#BCBD22", ls=":", lw=1.2)
    ax.scatter([np.sqrt(2.0)], [r_s2], color="#FF7F0E", s=45, zorder=5,
               label=f"Weak-gain num. extremum η=√2 ({r_s2:.1f})")
    ax.scatter([e_min], [r_min], color="#D62728", s=60, marker="*", zorder=6,
               label=f"True min η*={e_min:.3f} ({r_min:.1f})")
    ax.set_title("C. Receptor Kernel Ricci Curvature (True Minimum Corrected)")
    ax.set_xlabel("Misalignment η = ||Δx|| / σ_B")
    ax.set_ylabel("R_0^(B)(η)")
    ax.set_ylim(-200, 320)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.4)

    fig.text(
        0.5, 0.01,
        "v5.2 Claim Firewall: Independent reservoir & statistical module (no ODE coupling). "
        "All quantities strictly L0-L3.",
        ha="center", fontsize=8.0, style="italic",
    )
    plt.tight_layout(rect=[0.0, 0.04, 1.0, 0.94])
    fig.savefig(output_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)

def main() -> None:
    parser = argparse.ArgumentParser(description="Module B: CCSRA v5.2 Reservoir & Statistical Suite")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--out", default="module_b_ccsra_v5_2.png")
    args = parser.parse_args()

    print("=" * 88)
    print("MODULE B (INDEPENDENT): CCSRA v5.2 COLORED-NOISE dSNLS, RECEPTOR B & MLE AUDIT")
    print("=" * 88)

    land = analyze_soliton_landscape()
    print(f"\n[1] Bistable Reduced ODE: G_c(d=0)={land['G_c_zero_noise']:.3f}, "
          f"E*={land['E0_star']:.4f}/{land['E_th_star']:.4f}/{land['E_sol_star']:.4f}, "
          f"ΔU_esc={land['Delta_U_escape']:.4f}, ΔU_cap={land['Delta_U_capture']:.4f}")

    pde_sup = solve_1d_dsnls_colored_ssf(I0=1.60, omega=1.0)
    pde_sub = solve_1d_dsnls_colored_ssf(I0=0.42, omega=1.0)
    print(f"[2] Colored-Noise 1D dSNLS (ell_c=0.50, Nx=256):")
    print(f"    Supercritical: E_final={pde_sup['E_final']:.3f}, floor={pde_sup['E_noise_floor']:.4f}, "
          f"coh={pde_sup['E_coherent_final']:.3f}, locked={pde_sup['soliton_locked']}")
    print(f"    Subcritical  : E_final={pde_sub['E_final']:.3f}, floor={pde_sub['E_noise_floor']:.4f}, "
          f"coh={pde_sub['E_coherent_final']:.3f}, locked={pde_sub['soliton_locked']}")

    print("\n[3] Receptor B O(N) Spherical Saturation Condensation (30 Seeds, T=200):")
    rb_rows = simulate_receptor_b_v52()
    print(f"    {'Gamma':>5s} | {'rho_eff':>7s} | {'a*_th':>7s} | {'|v^Ts|':>7s} | {'Capture%':>8s} | {'Overlap':>7s}")
    for r in rb_rows:
        print(f"    {r['Gamma']:5.1f} | {r['rho_eff']:7.3f} | {r['a_star_theory']:7.4f} | "
              f"{r['mean_mode_amp']:7.4f} | {r['capture_rate_pct']:7.1f}% | {r['mean_overlap']:7.3f}")

    print("\n[4] Stage 1 Composite MLE Parametric Bootstrap (alpha=0.01):")
    for r in run_stage1_mle_power_audit():
        print(f"    N={r['N']:3d} | crit_dBIC99={r['crit_dBIC_99']:6.2f} | med_dBIC(M1)={r['median_dBIC_M1']:6.2f} | "
              f"Power(dBIC>6)={r['Power_dBIC_gt6']:.3f} | FPR(M0)={r['FPR_M0_dBIC_gt6']:.3f} | "
              f"Power(Vuong_MLE)={r['Power_Vuong_MLE']:.3f}")

    print("\n[5] Stage 2 Exact Right-Truncation Table (Uncond Mean=4.50yr -> Median=12.0mo):")
    for r in run_stage2_right_truncation_table():
        w_s = "inf" if np.isinf(r["required_W_obs_yr"]) else f"{r['required_W_obs_yr']:.2f} yr"
        print(f"    k={r['k']:.6f} | UncondMed={r['uncond_median_yr']:.3f}yr | Req W_obs={w_s:>8s} | "
              f"TruncMean={r['truncated_mean_yr']:.3f}yr")

    e_min, r_min = ricci_true_minimum()
    r_s2 = float(ricci_curvature_B(np.array([np.sqrt(2.0)]))[0])
    print(f"\n[6] Ricci Curvature: R(1)=0.00, weak-gain R(sqrt(2))={r_s2:.2f}, "
          f"true minimum η*={e_min:.4f} -> R={r_min:.2f}")

    build_module_b_figure(pde_sup, pde_sub, rb_rows, output_path=args.out, show=args.show)
    print(f"\n[DONE] Saved Module B figure: {args.out}")

if __name__ == "__main__":
    main()
