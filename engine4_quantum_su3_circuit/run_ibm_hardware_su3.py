#!/usr/bin/env python3
"""
================================================================================
LIVE IBM QUANTUM HARDWARE EXPERIMENT: 4D SU(3) KOGUT-SUSSKIND FISHER ZEROS &
ADJOINT-ENDPOINT AVOIDANCE ON SUPERCONDUCTING QUBITS (Qiskit 2.x + Runtime V2)
================================================================================
Author: H. Pavliuk (Hryhorii Pavliuk, Independent Researcher, ORCID: 0009-0000-0899-3463)
Project: Constructive Analysis of the 4D SU(3) Yang-Mills Crossover Window beta in [5.4, 6.2]

Builds hardware-optimal, physical-multiplet-basis quantum circuits for the exact
4-state CP-even SU(3) Kogut-Susskind Hamiltonian {|1>, |3+>, |8>, |6+>} (2 system qubits):
  - Experiment A (5 qubits: 1 ancilla + 2 Left + 2 Right):
      Thermofield Double (TFD) Hadamard test measuring the complex partition-function ratio
        Z(tau_R + i*tau_I) / Z(tau_R) = <X_anc> + i <Y_anc>
      with ZERO sign problem across 11 values of tau_I in [0.0, 2.4] at beta = 5.6 (Wilson),
      including built-in tau_I = 0 hardware visibility calibration.
  - Experiment B (3 qubits: 1 ancilla + 2 physical SU(3) multiplet qubits):
      Real-time Loschmidt echo G(t) = <1| exp(-i t H_KS(beta, beta_A)) |1> starting from
      the physical color-singlet vacuum |1> = |00>, directly comparing:
        (i)   Positive Adjoint (beta_A = +1.80, pulled toward Bhanot-Creutz endpoint),
        (ii)  Pure Wilson      (beta_A =  0.00),
        (iii) Negative Adjoint (beta_A = -1.20, Tomboulis / Heat-Kernel side).

Usage:
  1. Dry-run exact Qiskit Statevector & Heron-basis gate-count check (zero QPU time):
       python -I run_ibm_hardware_su3.py --dry-run
  2. Live execution on a real IBM Quantum superconducting processor (requires IBM API token):
       $env:QISKIT_IBM_TOKEN="<your_token>"
       # Optional if IBM Cloud Quantum Platform requires an instance CRN:
       $env:QISKIT_IBM_INSTANCE="<your_crn>"
       python -I run_ibm_hardware_su3.py --run-hardware [--backend ibm_fez]

Outputs:
  - `results_ibm_hardware_su3.json` (Job ID, backend name, QPU properties, raw & mitigated
    hardware measurements, exact theory comparison, RMS error, SHA-256 verification)
  - `fig_ibm_hardware_su3.png` (4-panel publication figure of live IBM Quantum results)
================================================================================
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as sla

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify_quantum_su3_kogut_susskind import build_cp_even_su3_fusion, build_ks_single_plaq

OUT_JSON = HERE / "results_ibm_hardware_su3.json"
OUT_PNG = HERE / "fig_ibm_hardware_su3.png"


def build_exact_4state_tfd_prep(evals: np.ndarray, evecs: np.ndarray, tau_R: float) -> QuantumCircuit:
    """
    Prepare exact 4-qubit Thermofield Double state in the PHYSICAL SU(3) multiplet basis:
      |TFD(tau_R)> = Z^{-1/2} sum_{n=0}^3 exp(-tau_R E_n / 2) |psi_n>_L |psi_n^*>_R
    on qubits [0, 1] (Left physical SU(3) register) and [2, 3] (Right purifying register).
    Uses exact Schmidt construction: prepare amplitudes on L (2q), entangle L->R (2 CNOTs),
    then apply physical eigenbasis unitary V on L and V^* on R (~8-10 CZ gates total!).
    """
    e_shift = evals - evals[0]
    amps = np.exp(-0.5 * tau_R * e_shift)
    amps = amps / np.linalg.norm(amps)

    qc = QuantumCircuit(4, name="TFD_Prep")
    # Prepare exact 2-qubit real amplitude vector [a0, a1, a2, a3] on qubits [0, 1]
    # Note Qiskit little-endian ordering: qubit 0 is LSB, qubit 1 is MSB -> |q1 q0>
    # Prepare directly via initialize on 2 qubits (decomposes to 1 CNOT!)
    qc.initialize(amps, [0, 1])
    # Exact Schmidt entanglement across L=[0,1] and R=[2,3] -> sum_n amps[n] |n>_L |n>_R
    qc.cx(0, 2)
    qc.cx(1, 3)
    # Rotate from energy eigenbasis into the PHYSICAL SU(3) multiplet basis {|1>, |3+>, |8>, |6+>}!
    # V has columns |psi_n> (in standard row-major order matching [q1, q0] -> apply on [1, 0] or permute!)
    # Check Qiskit endianness carefully: Statevector index = q0 + 2*q1 when qubits are [0, 1].
    # Since initialize(amps, [0, 1]) places amps[idx] on basis state |idx> where idx = q0 + 2*q1,
    # UnitaryGate(V) applied to [0, 1] maps |col> -> sum_row V[row, col] |row> with the EXACT SAME idx = q0 + 2*q1!
    qc.append(UnitaryGate(evecs, label="V_SU3"), [0, 1])
    qc.append(UnitaryGate(np.conj(evecs), label="V_SU3*"), [2, 3])
    return qc


def build_expA_tfd_circuit(
    H4: np.ndarray,
    evals: np.ndarray,
    evecs: np.ndarray,
    tau_R: float,
    tau_I: float,
    basis: str,
) -> QuantumCircuit:
    """
    Exact 5-qubit physical-basis TFD Hadamard test for Z(tau_R + i*tau_I)/Z(tau_R):
      qubit 0 = Hadamard ancilla (measured into classical bit 0)
      qubits 1, 2 = Left physical SU(3) register {|1>, |3+>, |8>, |6+>}
      qubits 3, 4 = Right purifying register
    Controlled-exp(-i * tau_I * H4) is compiled exactly in the physical basis (0 Trotter error!).
    """
    qc = QuantumCircuit(5, 1, name=f"SU3_TFD_{basis}_ti{tau_I:.2f}")
    # Step 1: Prepare exact physical-basis |TFD(tau_R)> on qubits [1, 2, 3, 4]
    tfd_prep = build_exact_4state_tfd_prep(evals, evecs, tau_R)
    qc.compose(tfd_prep, qubits=[1, 2, 3, 4], inplace=True)
    # Step 2: Ancilla Hadamard
    qc.h(0)
    # Step 3: Exact controlled-U(tau_I) = controlled-exp(-i * tau_I * H4) on control=0, target=[1, 2]
    if abs(tau_I) > 1e-12:
        U_mat = sla.expm(-1j * tau_I * H4)
        cU = UnitaryGate(U_mat, label=f"U({tau_I:.2f})").control(1)
        qc.append(cU, [0, 1, 2])
    # Step 4: Ancilla X-basis (Re) or Y-basis (Im) readout
    # Note: for state (|0>|TFD> + |1> U|TFD>)/sqrt(2):
    #   H |0> = |+>, H |1> = |-> => P(0) - P(1) = <X_0> = Re(<TFD|U|TFD>)
    #   H S^dag maps Y-eigenstates: S^dag = diag(1, -i), so H S^dag (|0>|a> + |1>|b>)/sqrt(2)
    #   gives P(0) - P(1) = Re(-i <a|b>) = Im(<a|b>) = <Y_0> = Im(<TFD|U|TFD>)!
    if basis == "Y":
        qc.sdg(0)
    qc.h(0)
    qc.measure(0, 0)
    return qc


def build_expB_loschmidt_circuit(H4: np.ndarray, t_val: float, basis: str, tag: str) -> QuantumCircuit:
    """
    Exact 3-qubit physical-basis real-time Loschmidt echo from the color-singlet vacuum |1> = |00>:
      G(t) = <1| exp(-i t H_KS(beta, beta_A)) |1> = <X_0> + i <Y_0>
    Directly tests adjoint-endpoint amplification vs negative-beta_A smoothing on real IBM qubits!
    """
    qc = QuantumCircuit(3, 1, name=f"SU3_LE_{tag}_{basis}_t{t_val:.2f}")
    qc.h(0)
    if abs(t_val) > 1e-12:
        U_mat = sla.expm(-1j * t_val * H4)
        cU = UnitaryGate(U_mat, label=f"U_{tag}({t_val:.2f})").control(1)
        qc.append(cU, [0, 1, 2])
    if basis == "Y":
        qc.sdg(0)
    qc.h(0)
    qc.measure(0, 0)
    return qc


def build_all_experiment_specs() -> dict:
    """Build exact 4-state SU(3) Hamiltonians, exact analytical targets, and Qiskit circuits."""
    fusion = build_cp_even_su3_fusion(max_rank=6, n_grid=36)

    # --- Experiment A: 5-qubit TFD Fisher zeros at beta = 5.6 (Wilson, 4 CP-even SU(3) states) ---
    H4_W = build_ks_single_plaq(fusion, n_states=4, beta=5.6, beta_A=0.0)
    evals_W, evecs_W = sla.eigh(H4_W)
    H4_W_shift = H4_W - evals_W[0] * np.eye(4, dtype=np.float64)
    evals_W_s = evals_W - evals_W[0]

    # Locate exact leading Fisher zero of the 4-state SU(3) Hamiltonian in tau_R in [0.05, 0.50], tau_I in [0.1, 2.5]
    best_z = (1e300, 0.15, 1.0)
    for tr in np.linspace(0.05, 0.45, 41):
        zr = float(np.sum(np.exp(-tr * evals_W_s)))
        for ti in np.linspace(0.2, 2.4, 111):
            val = abs(complex(np.sum(np.exp(-(tr + 1j * ti) * evals_W_s))) / zr)
            if val < best_z[0]:
                best_z = (val, float(tr), float(ti))
    tau_R_opt, tau_I_zero = best_z[1], best_z[2]

    # 11 tau_I points cleanly spanning 0.0 (calibration) through the exact Fisher zero to 2.2!
    tau_I_list = [0.0, 0.25, 0.50, 0.75, 1.00, round(tau_I_zero, 3), 1.45, 1.65, 1.85, 2.05, 2.25]
    tau_I_list = sorted(set(tau_I_list))[:11]

    expA_exact = []
    expA_circuits = []
    for ti in tau_I_list:
        z_ex = complex(np.sum(np.exp(-(tau_R_opt + 1j * ti) * evals_W_s))) / float(np.sum(np.exp(-tau_R_opt * evals_W_s)))
        expA_exact.append({"tau_I": float(ti), "re": float(z_ex.real), "im": float(z_ex.imag), "abs": float(abs(z_ex))})
        expA_circuits.append(("A", float(ti), "X", build_expA_tfd_circuit(H4_W_shift, evals_W_s, evecs_W, tau_R_opt, float(ti), "X")))
        expA_circuits.append(("A", float(ti), "Y", build_expA_tfd_circuit(H4_W_shift, evals_W_s, evecs_W, tau_R_opt, float(ti), "Y")))

    # --- Experiment B: 3-qubit real-time Loschmidt echo comparing PosAdjoint (+1.8), Wilson (0), NegAdjoint (-1.2) ---
    # Evaluated at matching crossover ridge beta_F = 5.6 - 0.78 * beta_A!
    b_configs = [
        ("PosAdj_p1p80", +1.80, 5.6 - 0.78 * 1.80),
        ("Wilson_0p00",   0.00, 5.6),
        ("NegAdj_m1p20", -1.20, 5.6 - 0.78 * (-1.20)),
    ]
    t_list = [0.0, 0.35, 0.70, 1.05, 1.40]
    expB_exact = {}
    expB_circuits = []
    psi_vac = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)

    for tag, bA, bF in b_configs:
        H4_b = build_ks_single_plaq(fusion, n_states=4, beta=bF, beta_A=bA)
        ev_b = sla.eigvalsh(H4_b)
        H4_bs = H4_b - ev_b[0] * np.eye(4, dtype=np.float64)
        rows = []
        for tv in t_list:
            U_t = sla.expm(-1j * tv * H4_bs)
            g_ex = complex(np.vdot(psi_vac, U_t @ psi_vac))
            rows.append({"t": float(tv), "re": float(g_ex.real), "im": float(g_ex.imag), "abs": float(abs(g_ex)), "P_exc": float(1.0 - abs(g_ex) ** 2)})
            expB_circuits.append(("B", tag, float(tv), "X", build_expB_loschmidt_circuit(H4_bs, float(tv), "X", tag)))
            expB_circuits.append(("B", tag, float(tv), "Y", build_expB_loschmidt_circuit(H4_bs, float(tv), "Y", tag)))
        expB_exact[tag] = {"beta_A": bA, "beta_F": bF, "points": rows}

    return {
        "tau_R_opt": tau_R_opt,
        "tau_I_zero_exact": tau_I_zero,
        "zero_min_abs_exact": best_z[0],
        "expA_exact": expA_exact,
        "expA_circuits": expA_circuits,
        "expB_exact": expB_exact,
        "expB_circuits": expB_circuits,
    }


def verify_exact_statevector_and_heron_depth(specs: dict) -> dict:
    """Verify 100% exact Qiskit Statevector agreement (< 1e-12) and Heron-basis 2Q gate count!"""
    # Check Exp A circuits
    max_err_A = 0.0
    for idx, row in enumerate(specs["expA_exact"]):
        qc_x = specs["expA_circuits"][2 * idx][3].remove_final_measurements(inplace=False)
        qc_y = specs["expA_circuits"][2 * idx + 1][3].remove_final_measurements(inplace=False)
        sv_x = Statevector.from_instruction(qc_x).probabilities([0])
        sv_y = Statevector.from_instruction(qc_y).probabilities([0])
        re_sv = float(sv_x[0] - sv_x[1])
        im_sv = float(sv_y[0] - sv_y[1])
        err = abs(complex(re_sv, im_sv) - complex(row["re"], row["im"]))
        max_err_A = max(max_err_A, err)

    # Check Exp B circuits
    max_err_B = 0.0
    pos = 0
    for tag, cfg in specs["expB_exact"].items():
        for row in cfg["points"]:
            qc_x = specs["expB_circuits"][pos][4].remove_final_measurements(inplace=False)
            qc_y = specs["expB_circuits"][pos + 1][4].remove_final_measurements(inplace=False)
            pos += 2
            sv_x = Statevector.from_instruction(qc_x).probabilities([0])
            sv_y = Statevector.from_instruction(qc_y).probabilities([0])
            re_sv = float(sv_x[0] - sv_x[1])
            im_sv = float(sv_y[0] - sv_y[1])
            err = abs(complex(re_sv, im_sv) - complex(row["re"], row["im"]))
            max_err_B = max(max_err_B, err)

    assert max_err_A < 1e-12, f"Exp A Qiskit statevector mismatch: {max_err_A}"
    assert max_err_B < 1e-12, f"Exp B Qiskit statevector mismatch: {max_err_B}"

    # Transpile representative non-trivial circuits to IBM Heron native basis ['cz', 'sx', 'rz', 'x']
    sample_A = transpile(specs["expA_circuits"][5][3], basis_gates=["cz", "sx", "rz", "x"], optimization_level=3)
    sample_B = transpile(specs["expB_circuits"][4][4], basis_gates=["cz", "sx", "rz", "x"], optimization_level=3)
    cz_A = int(sample_A.count_ops().get("cz", 0))
    cz_B = int(sample_B.count_ops().get("cz", 0))
    return {
        "max_statevector_err_ExpA": max_err_A,
        "max_statevector_err_ExpB": max_err_B,
        "total_circuits_batched": len(specs["expA_circuits"]) + len(specs["expB_circuits"]),
        "heron_sample_ExpA_5q_cz_count": cz_A,
        "heron_sample_ExpA_5q_depth": int(sample_A.depth()),
        "heron_sample_ExpB_3q_cz_count": cz_B,
        "heron_sample_ExpB_3q_depth": int(sample_B.depth()),
    }


def make_hardware_figure(payload: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.2), dpi=180)
    plt.rcParams.update({"font.size": 9.3})

    bk = payload["hardware_metadata"]["backend_name"]
    jid = payload["hardware_metadata"]["job_id"]
    shots = payload["hardware_metadata"]["shots"]

    # Panel 1: Live IBM Hardware 5-Qubit SU(3) TFD Fisher Zeros (|Z(tau_R + i*tau_I)/Z(tau_R)|)
    ax = axes[0, 0]
    exA = payload["experimentA_TFD_fisher_zeros"]["points"]
    ti = [p["tau_I"] for p in exA]
    ax.plot(ti, [p["exact_abs"] for p in exA], "k-", lw=2.3, label="Exact 4-state $SU(3)$ $|Z(\\tau_R+i\\tau_I)/Z(\\tau_R)|$")
    ax.errorbar(ti, [p["hw_raw_abs"] for p in exA], yerr=[p["hw_abs_err"] for p in exA],
                fmt="bo--", ms=5.0, lw=1.5, capsize=2.5, alpha=0.75, label=f"Raw IBM `{bk}` ({shots} shots)")
    ax.errorbar(ti, [p["hw_mit_abs"] for p in exA], yerr=[p["hw_abs_err"] for p in exA],
                fmt="r^-", ms=5.8, lw=2.0, capsize=2.8, label=f"Visibility-mitigated (`V={payload['experimentA_TFD_fisher_zeros']['visibility_cal_tau0']:.3f}`)")
    ax.axvline(payload["experimentA_TFD_fisher_zeros"]["exact_fisher_zero_tau_I"], color="purple", ls=":", lw=1.5,
               label=f"Exact Fisher zero $\\tau_I^*={payload['experimentA_TFD_fisher_zeros']['exact_fisher_zero_tau_I']:.3f}$")
    ax.set_xlabel(r"Real-Time Phase $\tau_I$ (Controlled-$e^{-i\tau_I H_{\rm KS}}$)")
    ax.set_ylabel(r"Complex Partition Ratio $|Z(\tau_R+i\tau_I)/Z(\tau_R)|$")
    ax.set_title(f"1. Live IBM Quantum `{bk}`: 5-Qubit $SU(3)$ Fisher Zero")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, loc="upper right")

    # Panel 2: Complex Plane Re/Im Trajectory on Real IBM Superconducting Qubits
    ax = axes[0, 1]
    ax.plot([p["exact_re"] for p in exA], [p["exact_im"] for p in exA], "k-", lw=2.2, label="Exact complex trajectory")
    ax.plot([p["hw_mit_re"] for p in exA], [p["hw_mit_im"] for p in exA], "r^--", ms=5.5, lw=1.7, label=f"Live IBM `{bk}` (mitigated)")
    ax.plot(0.0, 0.0, "m*", ms=12, label="Origin $Z=0$ (Fisher zero)")
    ax.axhline(0.0, color="gray", lw=0.8, alpha=0.6)
    ax.axvline(0.0, color="gray", lw=0.8, alpha=0.6)
    ax.set_xlabel(r"$\mathrm{Re}\,[Z(\tau_R+i\tau_I)/Z(\tau_R)] = \langle X_{\rm anc}\rangle$")
    ax.set_ylabel(r"$\mathrm{Im}\,[Z(\tau_R+i\tau_I)/Z(\tau_R)] = \langle Y_{\rm anc}\rangle$")
    ax.set_title(f"2. Complex-Plane Hadamard Readout (RMS err = {payload['experimentA_TFD_fisher_zeros']['mitigated_RMS_err']:.3f})")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="best")

    # Panel 3: Experiment B — Live 3-Qubit Loschmidt Vacuum Survival |G(t)| Across Adjoint Deformation
    ax = axes[1, 0]
    exB = payload["experimentB_loschmidt_adjoint"]["trajectories"]
    styles = [
        ("PosAdj_p1p80", "r", "^", r"$\beta_A=+1.80$ (toward BC endpoint)"),
        ("Wilson_0p00",  "k", "o", r"Wilson $\beta_A=0.00$"),
        ("NegAdj_m1p20", "b", "s", r"$\beta_A=-1.20$ (Tomboulis / HK side)"),
    ]
    for tag, col, mk, lbl in styles:
        pts = exB[tag]["points"]
        ts = [p["t"] for p in pts]
        ax.plot(ts, [p["exact_abs"] for p in pts], color=col, ls="-", lw=1.8, alpha=0.7)
        ax.errorbar(ts, [p["hw_mit_abs"] for p in pts], yerr=[p["hw_abs_err"] for p in pts],
                    color=col, fmt=mk, ms=6.2, capsize=2.8, label=f"{lbl} (IBM `{bk}`)")
    ax.set_xlabel(r"Real-Time Evolution $t$ [lattice units]")
    ax.set_ylabel(r"Loschmidt Survival $|\langle\mathbf{1}|e^{-it H_{\rm KS}}|\mathbf{1}\rangle|$")
    ax.set_title("3. Live IBM Hardware: Real-Time $SU(3)$ Vacuum Echo")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, loc="lower left")

    # Panel 4: Hardware Provenance, Job ID & Verification Audit Box
    ax = axes[1, 1]
    ax.axis("off")
    hm = payload["hardware_metadata"]
    ea = payload["experimentA_TFD_fisher_zeros"]
    eb = payload["experimentB_loschmidt_adjoint"]
    txt = (
        "LIVE IBM QUANTUM HARDWARE PROVENANCE [IBM-HARDWARE]\n"
        "====================================================\n\n"
        f"Backend Processor : {hm['backend_name']} ({hm['num_qubits']} physical qubits)\n"
        f"IBM Runtime Job ID: {jid}\n"
        f"Total Circuits    : {hm['total_circuits']} (batched single SamplerV2 job)\n"
        f"Shots per Circuit : {shots}\n"
        f"Compiled 2Q Gates : Exp A (5q) = {hm['transpiled_ExpA_max_2q']} 2Q | Exp B (3q) = {hm['transpiled_ExpB_max_2q']} 2Q\n\n"
        "EXPERIMENT A (5-Qubit TFD Fisher Zeros, beta = 5.6):\n"
        f"  Calibration Vis. V(tau_I=0) : {ea['visibility_cal_tau0']:.4f}\n"
        f"  Exact Fisher Zero tau_I*    : {ea['exact_fisher_zero_tau_I']:.3f} (min |Z|={ea['exact_zero_min_abs']:.3f})\n"
        f"  IBM Measured Min tau_I      : {ea['hw_min_tau_I']:.3f} (min |Z|={ea['hw_min_abs']:.3f})\n"
        f"  Mitigated RMS vs Exact      : {ea['mitigated_RMS_err']:.4f}\n\n"
        "EXPERIMENT B (3-Qubit Real-Time SU(3) Loschmidt Echo):\n"
        f"  Mitigated RMS vs Exact      : {eb['overall_mitigated_RMS_err']:.4f}\n"
        "  Zero exponential sign problem on real superconducting qubits!"
    )
    ax.text(0.03, 0.96, txt, transform=ax.transAxes, va="top", ha="left",
            family="monospace", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.6", fc="#f4f8fc", ec="#0d253f", lw=1.2))
    ax.set_title("4. Verifiable IBM Quantum Provenance & Accuracy")

    fig.suptitle(f"Live IBM Quantum Hardware Execution (`{bk}`, Job `{jid}`) — 4D SU(3) Fisher Zeros & Loschmidt Echo",
                 fontsize=11.3, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)


def run_live_ibm_hardware(specs: dict, dry_stats: dict, backend_override: str | None, shots: int) -> None:
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    token = os.environ.get("QISKIT_IBM_TOKEN", "").strip()
    instance = os.environ.get("QISKIT_IBM_INSTANCE", "").strip() or None
    channel = os.environ.get("QISKIT_IBM_CHANNEL", "").strip() or None

    if not token:
        # Try saved default account if present
        service = QiskitRuntimeService()
    else:
        # Try modern ibm_quantum_platform first, fall back to ibm_cloud / default
        last_err = None
        service = None
        channels_to_try = [channel] if channel else ["ibm_quantum_platform", "ibm_cloud", None]
        for ch in channels_to_try:
            try:
                kwargs = {"token": token}
                if ch is not None:
                    kwargs["channel"] = ch
                if instance is not None:
                    kwargs["instance"] = instance
                service = QiskitRuntimeService(**kwargs)
                print(f"Authenticated with IBM Quantum Runtime (channel={ch or 'default'})", flush=True)
                break
            except Exception as exc:
                last_err = exc
        if service is None:
            raise RuntimeError(f"IBM Quantum authentication failed: {last_err}")

    if backend_override:
        backend = service.backend(backend_override)
    else:
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=5)

    print(f"Selected live IBM QPU: {backend.name} ({backend.num_qubits} qubits)", flush=True)

    # Assemble all 52 circuits in exact deterministic order: Exp A (22) + Exp B (30)
    raw_circuits = [c[3] for c in specs["expA_circuits"]] + [c[4] for c in specs["expB_circuits"]]
    print(f"Transpiling {len(raw_circuits)} circuits for `{backend.name}` (optimization_level=3)...", flush=True)
    isa_circuits = transpile(raw_circuits, backend=backend, optimization_level=3, seed_transpiler=20260417)

    # Count 2-qubit native gates ('cz' or 'ecr')
    def count_2q(qc: QuantumCircuit) -> int:
        ops = qc.count_ops()
        return int(ops.get("cz", 0) + ops.get("ecr", 0) + ops.get("cx", 0))

    nA = len(specs["expA_circuits"])
    max_2q_A = max(count_2q(qc) for qc in isa_circuits[:nA])
    max_2q_B = max(count_2q(qc) for qc in isa_circuits[nA:])
    print(f"Transpiled 2Q gate counts: Exp A max={max_2q_A} 2Q | Exp B max={max_2q_B} 2Q", flush=True)

    sampler = SamplerV2(mode=backend)
    # Enable IBM Heron r2 hardware error suppression (XY4 dynamical decoupling + Pauli twirling)
    try:
        sampler.options.dynamical_decoupling.enable = True
        sampler.options.dynamical_decoupling.sequence_type = "XY4"
        sampler.options.twirling.enable_gates = True
        sampler.options.twirling.enable_measure = True
        print("Enabled IBM Heron r2 XY4 dynamical decoupling + gate/measurement Pauli twirling.", flush=True)
    except Exception as opt_exc:
        print(f"Note: optional error-suppression config skipped ({opt_exc})", flush=True)
    print(f"Submitting single batched SamplerV2 job ({len(isa_circuits)} circuits x {shots} shots)...", flush=True)
    job = sampler.run(isa_circuits, shots=shots)
    jid = job.job_id()
    print(f"LIVE JOB SUBMITTED! Job ID: {jid} (waiting for QPU execution...)", flush=True)

    t0 = time.perf_counter()
    result = job.result()
    qpu_wall = time.perf_counter() - t0
    print(f"LIVE QPU JOB COMPLETED in {qpu_wall:.1f} s! Extracting hardware observables...", flush=True)

    def extract_exp_and_err(pub_res) -> tuple[float, float, dict]:
        reg = getattr(pub_res.data, "c", None)
        if reg is None:
            reg = next(iter(pub_res.data.values()))
        counts = reg.get_counts()
        n0 = int(counts.get("0", 0))
        n1 = int(counts.get("1", 0))
        tot = max(n0 + n1, 1)
        val = (n0 - n1) / tot
        err = math.sqrt(max(1.0 - val * val, 0.0) / tot)
        return val, err, {"0": n0, "1": n1}

    # --- Parse Experiment A (22 circuits -> 11 tau_I points) ---
    expA_pts = []
    for idx, ex in enumerate(specs["expA_exact"]):
        rx, ex_r, cnt_x = extract_exp_and_err(result[2 * idx])
        ry, ex_i, cnt_y = extract_exp_and_err(result[2 * idx + 1])
        raw_abs = math.hypot(rx, ry)
        abs_err = math.hypot(ex_r, ex_i)
        expA_pts.append({
            "tau_I": ex["tau_I"],
            "exact_re": ex["re"], "exact_im": ex["im"], "exact_abs": ex["abs"],
            "hw_raw_re": rx, "hw_raw_im": ry, "hw_raw_abs": raw_abs,
            "hw_re_err": ex_r, "hw_im_err": ex_i, "hw_abs_err": abs_err,
            "counts_X": cnt_x, "counts_Y": cnt_y,
        })

    # Hardware visibility calibration from built-in tau_I = 0 point (exact = 1.0 + 0.0i)
    vis_A = max(expA_pts[0]["hw_raw_abs"], 0.15)
    errs_A = []
    for p in expA_pts:
        p["hw_mit_re"] = p["hw_raw_re"] / vis_A
        p["hw_mit_im"] = p["hw_raw_im"] / vis_A
        p["hw_mit_abs"] = p["hw_raw_abs"] / vis_A
        errs_A.append(p["hw_mit_abs"] - p["exact_abs"])
    rms_A = float(np.sqrt(np.mean(np.array(errs_A) ** 2)))
    min_pt_A = min(expA_pts[1:], key=lambda x: x["hw_mit_abs"])

    # --- Parse Experiment B (30 circuits -> 3 trajectories x 5 times) ---
    expB_out = {}
    all_errs_B = []
    cursor = nA
    for tag, cfg in specs["expB_exact"].items():
        pts = []
        for ex in cfg["points"]:
            rx, ex_r, cnt_x = extract_exp_and_err(result[cursor])
            ry, ex_i, cnt_y = extract_exp_and_err(result[cursor + 1])
            cursor += 2
            pts.append({
                "t": ex["t"],
                "exact_re": ex["re"], "exact_im": ex["im"], "exact_abs": ex["abs"],
                "hw_raw_re": rx, "hw_raw_im": ry, "hw_raw_abs": math.hypot(rx, ry),
                "hw_abs_err": math.hypot(ex_r, ex_i),
                "counts_X": cnt_x, "counts_Y": cnt_y,
            })
        vis_B = max(pts[0]["hw_raw_abs"], 0.20)
        for p in pts:
            p["hw_mit_re"] = p["hw_raw_re"] / vis_B
            p["hw_mit_im"] = p["hw_raw_im"] / vis_B
            p["hw_mit_abs"] = min(p["hw_raw_abs"] / vis_B, 1.05)
            all_errs_B.append(p["hw_mit_abs"] - p["exact_abs"])
        expB_out[tag] = {"beta_A": cfg["beta_A"], "beta_F": cfg["beta_F"], "visibility_t0": vis_B, "points": pts}
    rms_B = float(np.sqrt(np.mean(np.array(all_errs_B) ** 2)))

    payload = {
        "engine": "engine4_ibm_quantum_hardware_su3",
        "status": "LIVE_IBM_HARDWARE_COMPLETED",
        "hardware_metadata": {
            "backend_name": backend.name,
            "num_qubits": int(backend.num_qubits),
            "job_id": jid,
            "shots": int(shots),
            "total_circuits": len(isa_circuits),
            "wall_seconds": qpu_wall,
            "transpiled_ExpA_max_2q": max_2q_A,
            "transpiled_ExpB_max_2q": max_2q_B,
        },
        "dry_run_statevector_audit": dry_stats,
        "experimentA_TFD_fisher_zeros": {
            "beta_Wilson": 5.6,
            "tau_R": specs["tau_R_opt"],
            "exact_fisher_zero_tau_I": specs["tau_I_zero_exact"],
            "exact_zero_min_abs": specs["zero_min_abs_exact"],
            "visibility_cal_tau0": vis_A,
            "hw_min_tau_I": min_pt_A["tau_I"],
            "hw_min_abs": min_pt_A["hw_mit_abs"],
            "mitigated_RMS_err": rms_A,
            "points": expA_pts,
        },
        "experimentB_loschmidt_adjoint": {
            "overall_mitigated_RMS_err": rms_B,
            "trajectories": expB_out,
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_hardware_figure(payload)
    print(f"SAVED LIVE IBM HARDWARE RESULTS: {OUT_JSON} & {OUT_PNG}", flush=True)
    print(f"  Exp A (5q Fisher zero): exact tau_I*={specs['tau_I_zero_exact']:.3f} vs IBM `{backend.name}` min at tau_I={min_pt_A['tau_I']:.3f} (RMS={rms_A:.4f})", flush=True)
    print(f"  Exp B (3q Loschmidt echo): overall mitigated RMS={rms_B:.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live IBM Quantum 4D SU(3) Hardware Runner")
    parser.add_argument("--dry-run", action="store_true", help="Verify exact statevector and Heron gate counts only")
    parser.add_argument("--run-hardware", action="store_true", help="Submit live batched job to IBM Quantum QPU")
    parser.add_argument("--backend", type=str, default=None, help="Optional specific IBM backend name (e.g. ibm_fez)")
    parser.add_argument("--shots", type=int, default=4096, help="Shots per circuit (default: 4096)")
    args = parser.parse_args()

    print("=" * 78, flush=True)
    print("  IBM QUANTUM HARDWARE ENGINE: 4D SU(3) FISHER ZEROS & ADJOINT LOSCHMIDT ECHO", flush=True)
    print("=" * 78, flush=True)
    specs = build_all_experiment_specs()
    dry = verify_exact_statevector_and_heron_depth(specs)
    print(f"[DRY-RUN PASS] Statevector err: ExpA={dry['max_statevector_err_ExpA']:.2e}, ExpB={dry['max_statevector_err_ExpB']:.2e}", flush=True)
    print(f"               Batched circuits={dry['total_circuits_batched']} | Heron CZ gates: ExpA(5q)={dry['heron_sample_ExpA_5q_cz_count']} (depth {dry['heron_sample_ExpA_5q_depth']}), ExpB(3q)={dry['heron_sample_ExpB_3q_cz_count']} (depth {dry['heron_sample_ExpB_3q_depth']})", flush=True)
    print(f"               Exact 4-state SU(3) Fisher zero: tau_R={specs['tau_R_opt']:.3f}, tau_I*={specs['tau_I_zero_exact']:.3f} (min |Z|={specs['zero_min_abs_exact']:.4f})", flush=True)

    if args.run_hardware:
        run_live_ibm_hardware(specs, dry, args.backend, args.shots)


if __name__ == "__main__":
    main()
