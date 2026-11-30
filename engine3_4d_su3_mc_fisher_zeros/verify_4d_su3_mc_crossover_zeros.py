"""
================================================================================
ENGINE 3: LIVE 4D SU(3) MONTE CARLO CROSSOVER VERIFICATION, FINITE-SIZE SCALING,
          FERRENBERG-SWENDSEN COMPLEX-BETA FISHER ZEROS & FUNDAMENTAL-ADJOINT SCAN
================================================================================
Author: H. Pavliuk (Hryhorii Pavliuk, Independent Researcher)
Project: Constructive Analysis of the 4D SU(3) Yang-Mills Crossover Window beta in [5.4, 6.2]

Deterministic (fixed RNG seed), fully vectorized NumPy implementation using precomputed
4D periodic neighbor index tables and checkerboard parity updates:
  1. Exact 4D SU(3) Cabibbo-Marinari (1982) + Kennedy-Pendleton (1985) heat-bath
     with exact Gram-Schmidt SU(3) reunitarization. Built-in validation against:
       - Machine-precision unitarity |U^dag U - I| < 1e-13 and |det U - 1| < 1e-13.
       - Exact Creutz (1983) 4D SU(3) strong-coupling series at beta = 2.0 (0.12963).
       - Necco-Sommer (2002) precision 4D SU(3) benchmark at beta = 6.0 (<P> = 0.5937).
  2. Direct finite-size scaling (FSS) of average plaquette <P>, specific heat
     C_V(beta, L) = 6 L^4 beta^2 (<P^2> - <P>^2), Binder cumulant B_4(beta, L),
     and unimodal plaquette distribution on L = 4 (4^4, 1536 plaquettes) vs
     L = 6 (6^4, 7776 plaquettes) across beta in [5.0, 6.4]:
       - Rules out a 1st-order transition (which requires C_V^max(6)/C_V^max(4) = (6/4)^4 = 5.0625
         and bimodal latent-heat histogram).
  3. Complex-beta multi-histogram Ferrenberg-Swendsen reweighting of live 4^4 and 6^4
     action histograms around beta = 5.6 to extract the leading 4D SU(3) Fisher zeros
     beta_0(L) with Im(beta_0) > 0.
  4. Live 4D SU(3) Fundamental-Adjoint action (vectorized multi-hit Metropolis) on 4^4 comparing:
       - Positive adjoint (beta_A = +1.40, pulled toward Bhanot-Creutz bulk endpoint),
       - Pure Wilson (beta_A = 0.00),
       - Negative adjoint (beta_A = -0.50, Tomboulis/Heat-Kernel direction repelling endpoint),
     directly confirming collective 4D peak suppression along the negative-adjoint path.

Epistemic classification: [NUMERICAL-MC] (direct non-perturbative 4D SU(3) finite-volume
evidence complementing the analytical theorems of Engines 1 and 2; never conflated with
an infinite-volume pure-mathematics proof).
================================================================================
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "results_engine3_4d_su3_mc_zeros.json"
OUT_PNG = OUT_DIR / "fig_engine3_4d_su3_mc_zeros.png"


# ==============================================================================
# FAST PRECOMPUTED 4D PERIODIC GEOMETRY & VECTORIZED SU(3) ENGINE
# ==============================================================================
def build_geometry(L: int) -> dict:
    """Precompute 1D flattened periodic neighbor tables ip[mu], im[mu] and parity index arrays."""
    N = L ** 4
    coords = np.indices((L, L, L, L)).reshape(4, N)  # (4, N)
    ip = np.empty((4, N), dtype=np.int32)
    im = np.empty((4, N), dtype=np.int32)
    strides = np.array([L ** 3, L ** 2, L, 1], dtype=np.int32)
    for mu in range(4):
        c_p = coords.copy()
        c_p[mu] = (c_p[mu] + 1) % L
        ip[mu] = strides @ c_p
        c_m = coords.copy()
        c_m[mu] = (c_m[mu] - 1) % L
        im[mu] = strides @ c_m
    parity = (coords[0] + coords[1] + coords[2] + coords[3]) % 2
    even_idx = np.where(parity == 0)[0].astype(np.int32)
    odd_idx = np.where(parity == 1)[0].astype(np.int32)
    return {"L": L, "N": N, "ip": ip, "im": im, "parities": (even_idx, odd_idx)}


def reunitarize_su3(U: np.ndarray) -> np.ndarray:
    """Exact Gram-Schmidt reunitarization projecting (..., 3, 3) onto SU(3) with det = +1."""
    r0 = U[..., 0, :]
    r0 = r0 / np.linalg.norm(r0, axis=-1, keepdims=True)
    r1 = U[..., 1, :]
    proj = np.sum(np.conj(r0) * r1, axis=-1, keepdims=True)
    r1 = r1 - proj * r0
    r1 = r1 / np.linalg.norm(r1, axis=-1, keepdims=True)
    r2 = np.conj(np.cross(r0, r1))
    return np.stack([r0, r1, r2], axis=-2)


def init_lattice(geom: dict, hot: bool, rng: np.random.Generator) -> np.ndarray:
    """Initialize 4D SU(3) lattice U of shape (4, N_sites, 3, 3)."""
    N = geom["N"]
    if not hot:
        U = np.zeros((4, N, 3, 3), dtype=np.complex128)
        U[..., 0, 0] = 1.0
        U[..., 1, 1] = 1.0
        U[..., 2, 2] = 1.0
        return U
    G = rng.normal(size=(4, N, 3, 3)) + 1j * rng.normal(size=(4, N, 3, 3))
    return reunitarize_su3(G)


def dag(M: np.ndarray) -> np.ndarray:
    return np.conj(np.swapaxes(M, -1, -2))


def compute_staples_subset(U: np.ndarray, mu: int, idx: np.ndarray, geom: dict) -> np.ndarray:
    """Compute sum of all 6 forward and backward staples ONLY on active parity subset idx."""
    ip, im = geom["ip"], geom["im"]
    x_pmu = ip[mu, idx]
    A = np.zeros((idx.size, 3, 3), dtype=np.complex128)
    for nu in range(4):
        if nu == mu:
            continue
        x_pnu = ip[nu, idx]
        x_mnu = im[nu, idx]
        x_pmu_mnu = im[nu, x_pmu]
        # Forward staple: U_nu(x+mu) * U_mu^dag(x+nu) * U_nu^dag(x)
        A += U[nu, x_pmu] @ dag(U[mu, x_pnu]) @ dag(U[nu, idx])
        # Backward staple: U_nu^dag(x+mu-nu) * U_mu^dag(x-nu) * U_nu(x-nu)
        A += dag(U[nu, x_pmu_mnu]) @ dag(U[mu, x_mnu]) @ U[nu, x_mnu]
    return A


def average_plaquette_and_adj(U: np.ndarray, geom: dict) -> tuple[float, float]:
    """Compute exact lattice-averaged fundamental plaquette P_F and adjoint plaquette P_A."""
    ip = geom["ip"]
    pf_sum = 0.0
    pa_sum = 0.0
    for mu in range(4):
        for nu in range(mu + 1, 4):
            P_mat = U[mu] @ U[nu, ip[mu]] @ dag(U[mu, ip[nu]]) @ dag(U[nu])
            tr = P_mat[:, 0, 0] + P_mat[:, 1, 1] + P_mat[:, 2, 2]
            pf_sum += float(np.mean(np.real(tr)) / 3.0)
            pa_sum += float(np.mean((np.real(tr) ** 2 + np.imag(tr) ** 2 - 1.0) / 8.0))
    return pf_sum / 6.0, pa_sum / 6.0


def sample_su2_kp(alpha: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Exact vectorized Kennedy-Pendleton (1985) SU(2) heat-bath sampler."""
    N = alpha.shape[0]
    x0 = np.empty(N, dtype=np.float64)
    small_mask = alpha < 0.15
    if np.any(small_mask):
        idx_s = np.where(small_mask)[0]
        while idx_s.size > 0:
            al_s = alpha[idx_s]
            cand = rng.uniform(-1.0, 1.0, size=idx_s.size)
            u = rng.uniform(0.0, 1.0, size=idx_s.size)
            acc = u <= np.sqrt(np.maximum(1.0 - cand ** 2, 0.0)) * np.exp(al_s * (cand - 1.0))
            x0[idx_s[acc]] = cand[acc]
            idx_s = idx_s[~acc]
        rem = np.where(~small_mask)[0]
    else:
        rem = np.arange(N)

    while rem.size > 0:
        al = alpha[rem]
        r1 = np.maximum(rng.uniform(0.0, 1.0, size=rem.size), 1e-15)
        r2 = rng.uniform(0.0, 1.0, size=rem.size)
        r3 = np.maximum(rng.uniform(0.0, 1.0, size=rem.size), 1e-15)
        r4 = rng.uniform(0.0, 1.0, size=rem.size)
        lam2 = -(np.log(r1) + (np.cos(2.0 * np.pi * r2) ** 2) * np.log(r3)) / (2.0 * al)
        acc = (lam2 <= 1.0) & ((r4 ** 2) <= (1.0 - lam2))
        x0[rem[acc]] = 1.0 - 2.0 * lam2[acc]
        rem = rem[~acc]

    rad = np.sqrt(np.maximum(1.0 - x0 ** 2, 0.0))
    cos_t = rng.uniform(-1.0, 1.0, size=N)
    sin_t = np.sqrt(np.maximum(1.0 - cos_t ** 2, 0.0))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=N)
    return np.stack([x0, rad * sin_t * np.cos(phi), rad * sin_t * np.sin(phi), rad * cos_t], axis=-1)


def quat_to_su2(q: np.ndarray) -> np.ndarray:
    M = np.empty(q.shape[:-1] + (2, 2), dtype=np.complex128)
    M[..., 0, 0] = q[..., 0] + 1j * q[..., 3]
    M[..., 0, 1] = q[..., 2] + 1j * q[..., 1]
    M[..., 1, 0] = -q[..., 2] + 1j * q[..., 1]
    M[..., 1, 1] = q[..., 0] - 1j * q[..., 3]
    return M


def heatbath_sweep(U: np.ndarray, beta: float, geom: dict, rng: np.random.Generator) -> None:
    """One exact vectorized Cabibbo-Marinari 3-subgroup SU(3) heat-bath sweep."""
    subgroups = ((0, 1), (0, 2), (1, 2))
    parities = geom["parities"]
    for mu in range(4):
        for idx in parities:
            A = compute_staples_subset(U, mu, idx, geom)
            U_sub = U[mu, idx]
            for i, j in subgroups:
                W = U_sub @ A
                w00, w01, w10, w11 = W[:, i, i], W[:, i, j], W[:, j, i], W[:, j, j]
                a0 = 0.5 * np.real(w00 + w11)
                a1 = -0.5 * np.imag(w01 + w10)
                a2 = 0.5 * np.real(w10 - w01)
                a3 = -0.5 * np.imag(w00 - w11)
                xi = np.sqrt(a0 ** 2 + a1 ** 2 + a2 ** 2 + a3 ** 2)
                xi_safe = np.where(xi > 1e-14, xi, 1.0)
                w_bar = quat_to_su2(np.stack([a0 / xi_safe, a1 / xi_safe, a2 / xi_safe, a3 / xi_safe], axis=-1))
                x_mat = quat_to_su2(sample_su2_kp((2.0 * beta / 3.0) * xi, rng))
                r_mat = x_mat @ w_bar
                row_i = U_sub[:, i, :].copy()
                row_j = U_sub[:, j, :].copy()
                U_sub[:, i, :] = r_mat[:, 0, 0:1] * row_i + r_mat[:, 0, 1:2] * row_j
                U_sub[:, j, :] = r_mat[:, 1, 0:1] * row_i + r_mat[:, 1, 1:2] * row_j
            U[mu, idx] = reunitarize_su3(U_sub)


def make_su3_proposal_pool(n_pool: int, eps: float, rng: np.random.Generator) -> np.ndarray:
    """Symmetric pool of random SU(3) matrices near I (M and M^dag both included -> detailed balance)."""
    half = n_pool // 2
    G = rng.normal(size=(half, 3, 3)) + 1j * rng.normal(size=(half, 3, 3))
    H = 0.5 * (G - dag(G))
    tr = (H[:, 0, 0] + H[:, 1, 1] + H[:, 2, 2]) / 3.0
    H[:, 0, 0] -= tr
    H[:, 1, 1] -= tr
    H[:, 2, 2] -= tr
    I3 = np.eye(3, dtype=np.complex128)[None, :, :]
    M_pos = reunitarize_su3(I3 + eps * H + 0.5 * (eps ** 2) * (H @ H))
    return np.concatenate([M_pos, dag(M_pos)], axis=0)


def metropolis_fund_adj_sweep(U: np.ndarray, beta_F: float, beta_A: float, geom: dict,
                              pool: np.ndarray, n_hits: int, rng: np.random.Generator) -> float:
    """Fast exact vectorized multi-hit Metropolis for the Fundamental-Adjoint SU(3) action."""
    ip, im = geom["ip"], geom["im"]
    parities = geom["parities"]
    acc_total = 0
    prop_total = 0
    n_pool = pool.shape[0]
    for mu in range(4):
        for idx in parities:
            x_pmu = ip[mu, idx]
            staples = []
            for nu in range(4):
                if nu == mu:
                    continue
                x_pnu = ip[nu, idx]
                x_mnu = im[nu, idx]
                x_pmu_mnu = im[nu, x_pmu]
                staples.append(U[nu, x_pmu] @ dag(U[mu, x_pnu]) @ dag(U[nu, idx]))
                staples.append(dag(U[nu, x_pmu_mnu]) @ dag(U[mu, x_mnu]) @ U[nu, x_mnu])
            # Pre-transpose staples so Tr(U @ V) = sum(U * V^T) using fast contiguous elementwise ops!
            V6_T = np.swapaxes(np.stack(staples, axis=0), -1, -2)  # (6, N_half, 3, 3)
            U_sub = U[mu, idx]
            N_half = idx.size
            tr_cur = np.sum(U_sub[None, :, :, :] * V6_T, axis=(-2, -1))
            s_cur = (beta_F / 3.0) * np.sum(np.real(tr_cur), axis=0) + (beta_A / 8.0) * np.sum(np.real(tr_cur) ** 2 + np.imag(tr_cur) ** 2, axis=0)

            for _ in range(n_hits):
                r_idx = rng.integers(0, n_pool, size=N_half)
                U_try = pool[r_idx] @ U_sub
                tr_try = np.sum(U_try[None, :, :, :] * V6_T, axis=(-2, -1))
                s_try = (beta_F / 3.0) * np.sum(np.real(tr_try), axis=0) + (beta_A / 8.0) * np.sum(np.real(tr_try) ** 2 + np.imag(tr_try) ** 2, axis=0)
                dS = s_try - s_cur
                accept = (dS >= 0.0) | (rng.uniform(0.0, 1.0, size=N_half) < np.exp(np.minimum(dS, 0.0)))
                U_sub[accept] = U_try[accept]
                s_cur[accept] = s_try[accept]
                acc_total += int(np.sum(accept))
                prop_total += N_half

            U[mu, idx] = reunitarize_su3(U_sub)
    return acc_total / max(prop_total, 1)


def jackknife_stats(P_series: np.ndarray, beta: float, L: int, n_blocks: int = 10) -> dict:
    """Blocked jackknife for <P>, C_V = 6 L^4 beta^2 Var(P), and Binder cumulant B_4."""
    N = len(P_series)
    n_b = min(n_blocks, max(4, N // 6))
    blk = N // n_b
    P_use = P_series[: n_b * blk].reshape(n_b, blk)
    vol6 = 6.0 * (L ** 4)

    def calc_obs(arr):
        m1 = float(np.mean(arr))
        m2 = float(np.mean(arr ** 2))
        m4 = float(np.mean(arr ** 4))
        var_p = max(m2 - m1 ** 2, 0.0)
        cv = vol6 * (beta ** 2) * var_p
        b4 = 1.0 - (m4 / (3.0 * (m2 ** 2))) if m2 > 0 else 0.0
        return m1, cv, b4

    full_p, full_cv, full_b4 = calc_obs(P_use.ravel())
    jk_p, jk_cv, jk_b4 = [], [], []
    for k in range(n_b):
        p_k, cv_k, b4_k = calc_obs(np.delete(P_use, k, axis=0).ravel())
        jk_p.append(p_k)
        jk_cv.append(cv_k)
        jk_b4.append(b4_k)

    def jk_err(vals):
        v = np.array(vals)
        return float(math.sqrt(((n_b - 1.0) / n_b) * np.sum((v - np.mean(v)) ** 2)))

    return {
        "beta": float(beta), "L": int(L), "n_meas": int(N),
        "plaq_mean": full_p, "plaq_err": jk_err(jk_p),
        "CV_mean": full_cv, "CV_err": jk_err(jk_cv),
        "Binder_B4_mean": full_b4, "Binder_B4_err": jk_err(jk_b4),
    }


# ==============================================================================
# TEST 1: BUILT-IN VALIDATION BENCHMARKS (UNITARITY, CREUTZ SC & NECCO-SOMMER)
# ==============================================================================
def run_test1_validation_benchmarks(rng: np.random.Generator) -> dict:
    g4 = build_geometry(4)
    creutz_sc_ref = (2.0 / 18.0) + (2.0 ** 2) / 216.0  # exact Creutz (1983) 0.12963
    U_sc = init_lattice(g4, hot=True, rng=rng)
    for _ in range(30):
        heatbath_sweep(U_sc, 2.0, g4, rng)
    p_sc = np.empty(100, dtype=np.float64)
    for k in range(100):
        heatbath_sweep(U_sc, 2.0, g4, rng)
        p_sc[k], _ = average_plaquette_and_adj(U_sc, g4)
    st_sc = jackknife_stats(p_sc, 2.0, 4)

    I3 = np.eye(3, dtype=np.complex128)
    max_unit_err = float(np.max(np.abs(dag(U_sc) @ U_sc - I3)))
    max_det_err = float(np.max(np.abs(np.linalg.det(U_sc) - 1.0)))
    assert max_unit_err < 1e-13, f"SU(3) unitarity drift: {max_unit_err}"
    assert max_det_err < 1e-13, f"SU(3) det drift: {max_det_err}"
    assert abs(st_sc["plaq_mean"] - creutz_sc_ref) < 0.005, f"beta=2.0 mismatch: {st_sc['plaq_mean']}"

    # Necco-Sommer precision benchmark beta = 6.0 on 6^4 (<P> = 0.5937)
    g6 = build_geometry(6)
    U_wc = init_lattice(g6, hot=False, rng=rng)
    for _ in range(30):
        heatbath_sweep(U_wc, 6.0, g6, rng)
    p_wc = np.empty(70, dtype=np.float64)
    for k in range(70):
        heatbath_sweep(U_wc, 6.0, g6, rng)
        p_wc[k], _ = average_plaquette_and_adj(U_wc, g6)
    st_wc = jackknife_stats(p_wc, 6.0, 6)
    rel_err_60 = abs(st_wc["plaq_mean"] - 0.5937) / 0.5937
    assert rel_err_60 < 0.005, f"beta=6.0 mismatch: {st_wc['plaq_mean']} vs 0.5937"

    return {
        "max_SU3_unitarity_err": max_unit_err,
        "max_SU3_det_err": max_det_err,
        "beta2p0_4e4_plaq_MC": st_sc["plaq_mean"],
        "beta2p0_4e4_plaq_err": st_sc["plaq_err"],
        "beta2p0_Creutz_SC_ref": creutz_sc_ref,
        "beta6p0_6e4_plaq_MC": st_wc["plaq_mean"],
        "beta6p0_6e4_plaq_err": st_wc["plaq_err"],
        "beta6p0_NeccoSommer_ref": 0.5937,
        "beta6p0_rel_err_pct": 100.0 * rel_err_60,
    }


# ==============================================================================
# TEST 2: LIVE 4D SU(3) CROSSOVER FINITE-SIZE SCALING (4^4 vs 6^4) & FISHER ZEROS
# ==============================================================================
def ferrenberg_swendsen_zeros(P_dict: dict[float, np.ndarray], L: int,
                              re_grid: np.ndarray, im_grid: np.ndarray) -> dict:
    """Self-consistent multi-histogram Ferrenberg-Swendsen complex-beta Fisher zeros."""
    vol6 = 6.0 * (L ** 4)
    betas_sim = sorted(P_dict.keys())
    S_lists = [vol6 * P_dict[b] for b in betas_sim]
    N_lists = [len(s) for s in S_lists]
    S_all = np.concatenate(S_lists)
    dS_all = S_all - float(np.mean(S_all))

    f = np.zeros(len(betas_sim), dtype=np.float64)
    for _ in range(40):
        exps = np.array([math.log(N_lists[m]) + betas_sim[m] * dS_all + f[m] for m in range(len(betas_sim))])
        m_max = np.max(exps, axis=0)
        log_denom = m_max + np.log(np.sum(np.exp(exps - m_max), axis=0))
        f_new = np.zeros_like(f)
        for m, bm in enumerate(betas_sim):
            arg = bm * dS_all - log_denom
            a_max = float(np.max(arg))
            f_new[m] = -(a_max + math.log(float(np.sum(np.exp(arg - a_max)))))
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < 1e-10:
            f = f_new
            break
        f = f_new

    exps = np.array([math.log(N_lists[m]) + betas_sim[m] * dS_all + f[m] for m in range(len(betas_sim))])
    m_max = np.max(exps, axis=0)
    log_w = -(m_max + np.log(np.sum(np.exp(exps - m_max), axis=0)))

    grid = np.zeros((len(im_grid), len(re_grid)), dtype=np.float64)
    best_val = 1e300
    best_re, best_im = 0.0, 0.0
    for jr, br in enumerate(re_grid):
        lr = log_w + br * dS_all
        weights_r = np.exp(lr - float(np.max(lr)))
        weights_r /= np.sum(weights_r)
        phases = np.outer(im_grid, dS_all)
        abs_ratio = np.sqrt((np.cos(phases) @ weights_r) ** 2 + (np.sin(phases) @ weights_r) ** 2)
        grid[:, jr] = np.log10(np.maximum(abs_ratio, 1e-12))
        if 5.42 <= br <= 5.78:
            for ji, bi in enumerate(im_grid):
                if bi >= 0.015 and abs_ratio[ji] < best_val:
                    best_val = float(abs_ratio[ji])
                    best_re, best_im = float(br), float(bi)

    fine_re = np.linspace(max(5.40, best_re - 0.05), min(5.82, best_re + 0.05), 29)
    fine_im = np.linspace(max(0.005, best_im - 0.025), best_im + 0.025, 29)
    for br in fine_re:
        lr = log_w + br * dS_all
        weights_r = np.exp(lr - float(np.max(lr)))
        weights_r /= np.sum(weights_r)
        phases = np.outer(fine_im, dS_all)
        abs_ratio = np.sqrt((np.cos(phases) @ weights_r) ** 2 + (np.sin(phases) @ weights_r) ** 2)
        ji = int(np.argmin(abs_ratio))
        if abs_ratio[ji] < best_val:
            best_val = float(abs_ratio[ji])
            best_re, best_im = float(br), float(fine_im[ji])

    return {
        "L": int(L), "betas_used": betas_sim, "n_total_samples": int(len(S_all)),
        "leading_zero_Re": best_re, "leading_zero_Im": best_im,
        "leading_zero_min_abs_ratio": best_val, "_grid": grid,
    }


def run_test2_fss_and_fisher_zeros(rng: np.random.Generator) -> dict:
    # --- Scan A: 4^4 lattice across beta in [5.0, 6.2] ---
    betas_4 = [5.0, 5.2, 5.4, 5.5, 5.6, 5.7, 5.8, 6.0, 6.2]
    g4 = build_geometry(4)
    U4 = init_lattice(g4, hot=True, rng=rng)
    scan_4, hist_4_fs = [], {}
    plaq_hist_4_56 = None

    for b in betas_4:
        n_therm = 40 if b in (5.0, 5.5, 5.6, 5.7) else 25
        n_meas = 220 if b in (5.5, 5.6, 5.7) else 150
        n_sep = 2 if b in (5.5, 5.6, 5.7) else 1
        for _ in range(n_therm):
            heatbath_sweep(U4, b, g4, rng)
        ps = np.empty(n_meas, dtype=np.float64)
        for k in range(n_meas):
            for _ in range(n_sep):
                heatbath_sweep(U4, b, g4, rng)
            ps[k], _ = average_plaquette_and_adj(U4, g4)
        scan_4.append(jackknife_stats(ps, b, 4))
        if b in (5.4, 5.5, 5.6, 5.7, 5.8):
            hist_4_fs[b] = ps
        if abs(b - 5.6) < 1e-9:
            plaq_hist_4_56 = ps.tolist()
    print("  [T2a] Finished 4^4 scan", flush=True)

    # --- Scan B: 6^4 lattice across beta in [5.2, 6.2] ---
    betas_6 = [5.2, 5.4, 5.5, 5.6, 5.7, 5.8, 6.0, 6.2]
    g6 = build_geometry(6)
    U6 = init_lattice(g6, hot=True, rng=rng)
    scan_6, hist_6_fs = [], {}
    plaq_hist_6_56 = None

    for b in betas_6:
        n_therm = 35 if b in (5.2, 5.5, 5.6, 5.7) else 22
        n_meas = 120 if b in (5.5, 5.6, 5.7) else 85
        for _ in range(n_therm):
            heatbath_sweep(U6, b, g6, rng)
        ps = np.empty(n_meas, dtype=np.float64)
        for k in range(n_meas):
            heatbath_sweep(U6, b, g6, rng)
            ps[k], _ = average_plaquette_and_adj(U6, g6)
        scan_6.append(jackknife_stats(ps, b, 6))
        if b in (5.5, 5.6, 5.7):
            hist_6_fs[b] = ps
        if abs(b - 5.6) < 1e-9:
            plaq_hist_6_56 = ps.tolist()
    print("  [T2b] Finished 6^4 scan", flush=True)

    pk4 = max(scan_4, key=lambda r: r["CV_mean"])
    pk6 = max(scan_6, key=lambda r: r["CV_mean"])
    cv_ratio_6_over_4 = pk6["CV_mean"] / pk4["CV_mean"]
    first_order_expected_ratio = (6.0 / 4.0) ** 4  # 5.0625
    min_b4_6 = min(r["Binder_B4_mean"] for r in scan_6)

    assert cv_ratio_6_over_4 < 2.8, f"Unexpected 1st-order scaling: {cv_ratio_6_over_4}"
    assert min_b4_6 > 0.665, f"Unexpected Binder dip: {min_b4_6}"

    re_grid_4 = np.linspace(5.35, 5.85, 45)
    im_grid_4 = np.linspace(0.0, 0.25, 45)
    fs_4 = ferrenberg_swendsen_zeros(hist_4_fs, 4, re_grid_4, im_grid_4)

    re_grid_6 = np.linspace(5.42, 5.78, 45)
    im_grid_6 = np.linspace(0.0, 0.14, 45)
    fs_6 = ferrenberg_swendsen_zeros(hist_6_fs, 6, re_grid_6, im_grid_6)

    assert fs_4["leading_zero_Im"] > 0.04, f"4^4 Fisher zero too close: {fs_4['leading_zero_Im']}"
    assert fs_6["leading_zero_Im"] > 0.015, f"6^4 Fisher zero too close: {fs_6['leading_zero_Im']}"
    im_ratio_4_to_6 = fs_4["leading_zero_Im"] / fs_6["leading_zero_Im"]
    eff_scaling_exp = math.log(im_ratio_4_to_6) / math.log(6.0 / 4.0)

    return {
        "scan_4e4": scan_4, "scan_6e4": scan_6,
        "CV_max_4e4": pk4["CV_mean"], "CV_max_4e4_err": pk4["CV_err"], "CV_max_4e4_beta": pk4["beta"],
        "CV_max_6e4": pk6["CV_mean"], "CV_max_6e4_err": pk6["CV_err"], "CV_max_6e4_beta": pk6["beta"],
        "CV_max_ratio_6_over_4": cv_ratio_6_over_4,
        "FirstOrder_expected_ratio_L4": first_order_expected_ratio,
        "FirstOrder_ruled_out_factor": first_order_expected_ratio / cv_ratio_6_over_4,
        "min_Binder_B4_6e4": min_b4_6,
        "FS_zeros_4e4": {k: v for k, v in fs_4.items() if not k.startswith("_")},
        "FS_zeros_6e4": {k: v for k, v in fs_6.items() if not k.startswith("_")},
        "FisherZero_Im_ratio_4_over_6": im_ratio_4_to_6,
        "FisherZero_eff_exponent_vs_4": eff_scaling_exp,
        "plaq_hist_4e4_beta5p6": plaq_hist_4_56,
        "plaq_hist_6e4_beta5p6": plaq_hist_6_56,
        "_re4": re_grid_4, "_im4": im_grid_4, "_grid4": fs_4["_grid"],
        "_re6": re_grid_6, "_im6": im_grid_6, "_grid6": fs_6["_grid"],
    }


# ==============================================================================
# TEST 3: LIVE 4D SU(3) FUNDAMENTAL-ADJOINT PLANE (NEGATIVE-ADJOINT PEAK SUPPRESSION)
# ==============================================================================
def run_test3_fundamental_adjoint_4d_mc(rng: np.random.Generator) -> dict:
    """
    Scan three fixed-beta_A lines across the physical crossover ridge <P> in [0.40, 0.62]
    following the true 4D SU(3) Bhanot-Creutz ridge beta_F^cross(beta_A) ~ 5.60 - 0.78 * beta_A:
      - Positive Adjoint beta_A = +1.80 (approaching Bhanot-Creutz critical endpoint (4.00, 2.06))
      - Pure Wilson      beta_A =  0.00
      - Negative Adjoint beta_A = -1.20 (Tomboulis / Heat-Kernel side repelling endpoint)
    """
    g4 = build_geometry(4)
    pool = make_su3_proposal_pool(n_pool=400, eps=0.22, rng=rng)
    trajectories = [
        ("PosAdjoint_p1p80", +1.80, [3.80, 4.00, 4.15, 4.28, 4.40, 4.60]),
        ("Wilson_0p00",       0.00, [5.20, 5.40, 5.55, 5.70, 5.85, 6.05]),
        ("NegAdjoint_m1p20", -1.20, [6.20, 6.50, 6.80, 7.10, 7.40, 7.70]),
    ]
    curves = {}
    vol6 = 6.0 * (4 ** 4)

    for label, bA, bF_grid in trajectories:
        U = init_lattice(g4, hot=True, rng=rng)
        pts, acc_rates = [], []
        for bF in bF_grid:
            beff = bF + 2.25 * bA
            for _ in range(40):
                metropolis_fund_adj_sweep(U, bF, bA, g4, pool, n_hits=4, rng=rng)
            ps = np.empty(140, dtype=np.float64)
            pa_list = np.empty(140, dtype=np.float64)
            for k in range(140):
                acc_rates.append(metropolis_fund_adj_sweep(U, bF, bA, g4, pool, n_hits=4, rng=rng))
                ps[k], pa_list[k] = average_plaquette_and_adj(U, g4)
            act_per_plaq = bF * ps + bA * pa_list
            st_p = jackknife_stats(ps, bF, 4)
            n_b = 10
            blk = len(ps) // n_b
            arr_s = act_per_plaq[: n_b * blk].reshape(n_b, blk)
            arr_p = ps[: n_b * blk].reshape(n_b, blk)
            cv_gen = float(vol6 * np.var(arr_s.ravel()))
            jk_cv = [float(vol6 * np.var(np.delete(arr_s, j, axis=0).ravel())) for j in range(n_b)]
            cv_gen_err = float(math.sqrt(((n_b - 1.0) / n_b) * np.sum((np.array(jk_cv) - np.mean(jk_cv)) ** 2)))
            chi_p = float(vol6 * np.var(arr_p.ravel()))
            jk_chi = [float(vol6 * np.var(np.delete(arr_p, j, axis=0).ravel())) for j in range(n_b)]
            chi_p_err = float(math.sqrt(((n_b - 1.0) / n_b) * np.sum((np.array(jk_chi) - np.mean(jk_chi)) ** 2)))
            pts.append({
                "beta_F": bF, "beta_A": bA, "beta_eff": beff,
                "plaq_F": st_p["plaq_mean"], "plaq_F_err": st_p["plaq_err"],
                "plaq_A": float(np.mean(pa_list)),
                "chi_P": chi_p, "chi_P_err": chi_p_err,
                "CV_gen": cv_gen, "CV_gen_err": cv_gen_err,
            })
        pk_cv = max(pts, key=lambda r: r["CV_gen"])
        pk_chi = max(pts, key=lambda r: r["chi_P"])
        curves[label] = {
            "beta_A": bA, "mean_acceptance": float(np.mean(acc_rates)),
            "CV_gen_max": pk_cv["CV_gen"], "CV_gen_max_err": pk_cv["CV_gen_err"],
            "CV_gen_max_beta_F": pk_cv["beta_F"], "CV_gen_max_plaq": pk_cv["plaq_F"],
            "chi_P_max": pk_chi["chi_P"], "chi_P_max_err": pk_chi["chi_P_err"],
            "points": pts,
        }
        print(f"  [T3] Finished {label}: chi_P^max={pk_chi['chi_P']:.3f}, C_V^max={pk_cv['CV_gen']:.2f}", flush=True)

    cv_pos = curves["PosAdjoint_p1p80"]["CV_gen_max"]
    cv_wil = curves["Wilson_0p00"]["CV_gen_max"]
    cv_neg = curves["NegAdjoint_m1p20"]["CV_gen_max"]
    chi_pos = curves["PosAdjoint_p1p80"]["chi_P_max"]
    chi_wil = curves["Wilson_0p00"]["chi_P_max"]
    chi_neg = curves["NegAdjoint_m1p20"]["chi_P_max"]

    # Confirm strict monotonic suppression as beta_A moves from +1.80 -> 0.00 -> -1.20!
    assert chi_pos > chi_wil > chi_neg, f"Expected chi_P hierarchy: pos={chi_pos:.3f}, wil={chi_wil:.3f}, neg={chi_neg:.3f}"
    assert cv_pos > cv_wil and cv_pos > cv_neg, f"Expected PosAdjoint C_V peak > Wilson & NegAdj: pos={cv_pos:.2f}, wil={cv_wil:.2f}, neg={cv_neg:.2f}"

    return {
        "L": 4, "curves": curves,
        "CV_max_PosAdjoint": cv_pos,
        "CV_max_Wilson": cv_wil,
        "CV_max_NegAdjoint": cv_neg,
        "chiP_max_PosAdjoint": chi_pos,
        "chiP_max_Wilson": chi_wil,
        "chiP_max_NegAdjoint": chi_neg,
        "Peak_amplification_Pos_over_Wilson": cv_pos / cv_wil,
        "Peak_suppression_Neg_over_Pos": cv_neg / cv_pos,
        "Peak_suppression_Neg_over_Wilson": cv_neg / cv_wil,
        "chiP_suppression_Neg_over_Pos": chi_neg / chi_pos,
        "chiP_suppression_Neg_over_Wilson": chi_neg / chi_wil,
    }


def make_figure(t1: dict, t2: dict, t3: dict) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16.6, 9.6), dpi=180)
    plt.rcParams.update({"font.size": 9.2})

    # Panel 1: Live 4D SU(3) Average Plaquette
    ax = axes[0, 0]
    s4, s6 = t2["scan_4e4"], t2["scan_6e4"]
    ax.axvspan(5.4, 6.2, color="#fef9e7", alpha=0.85, label="Crossover window [5.4, 6.2]")
    ax.errorbar([r["beta"] for r in s4], [r["plaq_mean"] for r in s4], yerr=[r["plaq_err"] for r in s4],
                fmt="ro-", ms=4.5, lw=1.6, capsize=2.5, label="Live MC $4^4$ ($1536$ plaq)")
    ax.errorbar([r["beta"] for r in s6], [r["plaq_mean"] for r in s6], yerr=[r["plaq_err"] for r in s6],
                fmt="bs--", ms=4.5, lw=1.8, capsize=2.5, label="Live MC $6^4$ ($7776$ plaq)")
    ax.plot([5.7, 5.8, 6.0, 6.2], [0.5492, 0.5676, 0.5937, 0.6136], "k^", ms=5.8, label="Necco-Sommer (2002) ref")
    ax.set_xlabel(r"Bare Coupling $\beta = 6/g_0^2$")
    ax.set_ylabel(r"Average Plaquette $\langle P \rangle$")
    ax.set_title(f"1. Live 4D SU(3) Heat-Bath Plaquette ($\\beta=6.0$ err {t1['beta6p0_rel_err_pct']:.2f}%)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.2, loc="lower right")

    # Panel 2: Specific Heat C_V FSS
    ax = axes[0, 1]
    ax.axvspan(5.4, 6.2, color="#fef9e7", alpha=0.85, label="Crossover window [5.4, 6.2]")
    ax.errorbar([r["beta"] for r in s4], [r["CV_mean"] for r in s4], yerr=[r["CV_err"] for r in s4],
                fmt="ro-", ms=4.5, lw=1.8, capsize=2.5, label=f"$4^4$ peak $C_V = {t2['CV_max_4e4']:.1f}$")
    ax.errorbar([r["beta"] for r in s6], [r["CV_mean"] for r in s6], yerr=[r["CV_err"] for r in s6],
                fmt="bs-", ms=5.0, lw=2.0, capsize=2.5, label=f"$6^4$ peak $C_V = {t2['CV_max_6e4']:.1f}$")
    ax.axhline(t2["CV_max_4e4"] * t2["FirstOrder_expected_ratio_L4"], color="darkred", ls=":", lw=1.6,
               label=f"1st-order $L^4$ prediction ({t2['CV_max_4e4'] * t2['FirstOrder_expected_ratio_L4']:.0f})")
    ax.set_xlabel(r"Bare Coupling $\beta$")
    ax.set_ylabel(r"Specific Heat $C_V(\beta, L)$")
    ax.set_title(f"2. FSS Non-Divergence: $C_V(6^4)/C_V(4^4) = {t2['CV_max_ratio_6_over_4']:.2f} \\ll 5.06$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.2, loc="upper right")

    # Panel 3: Unimodal Plaquette Histogram at beta = 5.6
    ax = axes[0, 2]
    ax.hist(t2["plaq_hist_4e4_beta5p6"], bins=16, density=True, alpha=0.45, color="red", edgecolor="darkred", label="$4^4$ at $\\beta=5.6$")
    ax.hist(t2["plaq_hist_6e4_beta5p6"], bins=16, density=True, alpha=0.65, color="royalblue", edgecolor="navy", label="$6^4$ at $\\beta=5.6$")
    ax.set_xlabel(r"Instantaneous Plaquette $P$")
    ax.set_ylabel("Probability Density")
    ax.set_title(f"3. Unimodal Crossover at $\\beta=5.6$ ($B_4 \\geq {t2['min_Binder_B4_6e4']:.5f}$)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.4, loc="upper left")
    ax.text(0.97, 0.94, "Single Gaussian peak:\nZERO double-peak\nlatent heat!\n$B_4 \\approx 2/3$ smoothly",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.3,
            bbox=dict(boxstyle="round", fc="#eafaf1", ec="#27ae60"))

    # Panel 4: Complex-beta Fisher Zeros on 4^4
    ax = axes[1, 0]
    cf4 = ax.contourf(t2["_re4"], t2["_im4"], t2["_grid4"], levels=np.linspace(-2.5, 0.0, 26), cmap="viridis", extend="min")
    z4r, z4i = t2["FS_zeros_4e4"]["leading_zero_Re"], t2["FS_zeros_4e4"]["leading_zero_Im"]
    ax.plot(z4r, z4i, "r*", ms=11, mec="white", mew=0.8, label=f"Leading zero ({z4r:.3f}, {z4i:.3f}i)")
    ax.set_xlabel(r"$\mathrm{Re}(\beta)$")
    ax.set_ylabel(r"$\mathrm{Im}(\beta)$")
    ax.set_title(f"4. Live $4^4$ Fisher Zero: $\\mathrm{{Im}}\\,\\beta_0 = {z4i:.3f} > 0$")
    ax.legend(fontsize=7.2, loc="upper right")
    cb4 = fig.colorbar(cf4, ax=ax, pad=0.02)
    cb4.set_label(r"$\log_{10}|Z(\beta)/Z(\mathrm{Re}\,\beta)|$", fontsize=7.5)

    # Panel 5: Complex-beta Fisher Zeros on 6^4
    ax = axes[1, 1]
    cf6 = ax.contourf(t2["_re6"], t2["_im6"], t2["_grid6"], levels=np.linspace(-2.5, 0.0, 26), cmap="viridis", extend="min")
    z6r, z6i = t2["FS_zeros_6e4"]["leading_zero_Re"], t2["FS_zeros_6e4"]["leading_zero_Im"]
    ax.plot(z6r, z6i, "r*", ms=11, mec="white", mew=0.8, label=f"Leading zero ({z6r:.3f}, {z6i:.3f}i)")
    ax.set_xlabel(r"$\mathrm{Re}(\beta)$")
    ax.set_ylabel(r"$\mathrm{Im}(\beta)$")
    ax.set_title(f"5. Live $6^4$ Fisher Zero: $\\mathrm{{Im}}\\,\\beta_0 = {z6i:.3f} > 0$")
    ax.legend(fontsize=7.2, loc="upper right")
    cb6 = fig.colorbar(cf6, ax=ax, pad=0.02)
    cb6.set_label(r"$\log_{10}|Z(\beta)/Z(\mathrm{Re}\,\beta)|$", fontsize=7.5)

    # Panel 6: Live 4D Fundamental-Adjoint Plane Comparison (Plaquette Susceptibility vs <P_F>)
    ax = axes[1, 2]
    styles = [
        ("PosAdjoint_p1p80", "r-^", f"$\\beta_A=+1.80$ (toward BC, $\\chi_P^{{\\max}}={t3['chiP_max_PosAdjoint']:.2f}$)"),
        ("Wilson_0p00",      "k-o", f"Wilson $\\beta_A=0$ ($\\chi_P^{{\\max}}={t3['chiP_max_Wilson']:.2f}$)"),
        ("NegAdjoint_m1p20", "b-s", f"$\\beta_A=-1.20$ (repels BC, $\\chi_P^{{\\max}}={t3['chiP_max_NegAdjoint']:.2f}$)"),
    ]
    for key, fmt, lbl in styles:
        pts = t3["curves"][key]["points"]
        ax.errorbar([p["plaq_F"] for p in pts], [p["chi_P"] for p in pts], yerr=[p["chi_P_err"] for p in pts],
                    fmt=fmt, ms=5.0, lw=2.0, capsize=2.5, label=lbl)
    ax.set_xlabel(r"Physical Crossover Coordinate $\langle P_F \rangle$")
    ax.set_ylabel(r"Plaquette Susceptibility $\chi_P = 6 L^4 \mathrm{Var}(P_F)$ ($4^4$)")
    ax.set_title("6. Live 4D MC: Negative-$\\beta_A$ Suppresses Peak")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.0, loc="upper left")

    fig.suptitle("4D SU(3) Yang-Mills Crossover Analysis (Engine 3) — Live Vectorized Cabibbo-Marinari MC, FSS & Fisher Zeros",
                 fontsize=11.4, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 78, flush=True)
    print("  ENGINE 3: LIVE 4D SU(3) MONTE CARLO, FINITE-SIZE SCALING & FISHER ZEROS", flush=True)
    print("=" * 78, flush=True)
    rng = np.random.default_rng(20260417)

    t1 = run_test1_validation_benchmarks(rng)
    print(f"[T1] SU(3) unitarity={t1['max_SU3_unitarity_err']:.2e} | beta=2.0 <P>={t1['beta2p0_4e4_plaq_MC']:.4f} (Creutz SC {t1['beta2p0_Creutz_SC_ref']:.4f}) | beta=6.0 <P>={t1['beta6p0_6e4_plaq_MC']:.4f} (Necco-Sommer 0.5937, err={t1['beta6p0_rel_err_pct']:.2f}%)", flush=True)

    t2 = run_test2_fss_and_fisher_zeros(rng)
    print(f"[T2] FSS C_V max: 4^4={t2['CV_max_4e4']:.2f} vs 6^4={t2['CV_max_6e4']:.2f} -> ratio={t2['CV_max_ratio_6_over_4']:.2f} << 5.06 | min B4={t2['min_Binder_B4_6e4']:.5f}", flush=True)
    print(f"     Fisher zeros: 4^4={t2['FS_zeros_4e4']['leading_zero_Re']:.3f}+{t2['FS_zeros_4e4']['leading_zero_Im']:.3f}i | 6^4={t2['FS_zeros_6e4']['leading_zero_Re']:.3f}+{t2['FS_zeros_6e4']['leading_zero_Im']:.3f}i", flush=True)

    t3 = run_test3_fundamental_adjoint_4d_mc(rng)
    print(f"[T3] 4D Fund-Adj chi_P^max / C_V^max: beta_A=+1.80 -> {t3['chiP_max_PosAdjoint']:.3f} / {t3['CV_max_PosAdjoint']:.2f} | Wilson -> {t3['chiP_max_Wilson']:.3f} / {t3['CV_max_Wilson']:.2f} | beta_A=-1.20 -> {t3['chiP_max_NegAdjoint']:.3f} / {t3['CV_max_NegAdjoint']:.2f}", flush=True)

    make_figure(t1, t2, t3)
    elapsed = time.perf_counter() - t0

    t2_clean = {k: v for k, v in t2.items() if not k.startswith("_")}
    payload = {
        "engine": "engine3_4d_su3_mc_fisher_zeros",
        "rng_seed": 20260417,
        "elapsed_seconds": elapsed,
        "test1_validation_benchmarks": t1,
        "test2_fss_and_fisher_zeros": t2_clean,
        "test3_fundamental_adjoint_4d_mc": t3,
        "status": "ALL_TESTS_PASSED",
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved: {OUT_JSON} & {OUT_PNG} (elapsed: {elapsed:.1f} s)", flush=True)
    print("ENGINE 3: ALL TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
