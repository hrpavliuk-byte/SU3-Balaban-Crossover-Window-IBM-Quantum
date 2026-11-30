#!/usr/bin/env python3
"""
Hardware Submission Template for IBM Quantum (OpenQASM 3.0 -> IBM Heron / Eagle Backend)
========================================================================================
Project: Constructive Analysis of the 4D SU(3) Yang-Mills Crossover Window beta in [5.4, 6.2]
Author:  H. Pavliuk (Hryhorii Pavliuk, Independent Researcher, ORCID: 0009-0000-0899-3463)

Loads the verified 7-qubit Thermofield Double (TFD) Hadamard-test OpenQASM 3.0 circuit
(`su3_tfd_fisher_zeros_7q.qasm`), prepares both X-basis (Re) and Y-basis (Im) readout
variants for sign-problem-free extraction of Z(tau_R + i*tau_I) / Z(tau_R), and submits
to an IBM Quantum Runtime backend when credentials are configured via `QISKIT_IBM_TOKEN`.

Requires optional packages: `pip install qiskit qiskit-ibm-runtime`.
"""

from __future__ import annotations

import math
import os
from pathlib import Path


QASM_PATH = Path(__file__).resolve().parent / "su3_tfd_fisher_zeros_7q.qasm"


def build_xy_qasm_pair(qasm_x: str) -> tuple[str, str]:
    """Return (X-basis QASM, Y-basis QASM) by inserting `sdg q[0];` before final `h q[0];`."""
    marker = "h q[0];\nc[0] = measure q[0];"
    if marker not in qasm_x:
        raise ValueError("Unexpected ancilla readout block in OpenQASM 3.0 file.")
    qasm_y = qasm_x.replace(marker, "sdg q[0];\n" + marker)
    return qasm_x, qasm_y


def main() -> None:
    if not QASM_PATH.exists():
        raise FileNotFoundError(f"Run verify_quantum_su3_kogut_susskind.py first to generate {QASM_PATH.name}.")
    qasm_x, qasm_y = build_xy_qasm_pair(QASM_PATH.read_text(encoding="utf-8"))
    print(f"Loaded OpenQASM 3.0 circuit: {QASM_PATH.name} ({len(qasm_x.splitlines())} lines)")

    try:
        from qiskit import qasm3, transpile
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    except ImportError:
        print("Optional Qiskit packages not installed. To execute on IBM Quantum hardware:")
        print("  pip install qiskit qiskit-ibm-runtime")
        print("  export QISKIT_IBM_TOKEN=<your_ibm_quantum_api_token>")
        print("  python submit_ibm_quantum.py")
        return

    qc_x = qasm3.loads(qasm_x)
    qc_y = qasm3.loads(qasm_y)
    token = os.environ.get("QISKIT_IBM_TOKEN", "").strip()
    if not token:
        print("Parsed both X- and Y-basis 7-qubit circuits successfully in Qiskit!")
        print(f"  Circuit qubits: {qc_x.num_qubits} | depth: {qc_x.depth()} | ops: {dict(qc_x.count_ops())}")
        print("Set QISKIT_IBM_TOKEN in your environment to submit to a live IBM Quantum backend.")
        return

    service = QiskitRuntimeService(channel="ibm_quantum", token=token)
    backend = service.least_busy(operational=True, simulator=False, min_num_qubits=7)
    print(f"Transpiling 7-qubit SU(3) TFD circuits for live backend: {backend.name}")
    isa_x = transpile(qc_x, backend=backend, optimization_level=3)
    isa_y = transpile(qc_y, backend=backend, optimization_level=3)
    sampler = SamplerV2(mode=backend)
    job = sampler.run([isa_x, isa_y], shots=4096)
    print(f"Submitted job ID: {job.job_id()}")
    res = job.result()

    def exp_z(pub_res) -> float:
        counts = pub_res.data.c.get_counts()
        n0 = counts.get("0", 0)
        n1 = counts.get("1", 0)
        return (n0 - n1) / max(n0 + n1, 1)

    re_val = exp_z(res[0])
    im_val = exp_z(res[1])
    print(f"Measured <X_anc> = {re_val:+.4f}, <Y_anc> = {im_val:+.4f} -> |Z(tau_R+i*tau_I)/Z(tau_R)| = {math.hypot(re_val, im_val):.4f}")


if __name__ == "__main__":
    main()
