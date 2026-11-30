#!/usr/bin/env python3
"""
Master Verification & Publication Reproduction Runner
=====================================================
Project: Constructive Analysis of the 4D SU(3) Yang-Mills Crossover Window beta in [5.4, 6.2]
Author:  H. Pavliuk (Hryhorii Pavliuk, Independent Researcher)

Executes all three isolated verification engines in strict `python -I` mode,
compiles the English manuscript HTML + PDF directly from the resulting JSONs,
and writes the cryptographic SHA-256 verification manifest (`MANIFEST_SHA256.json`).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent

ENGINES = [
    ROOT / "engine1_su3_characters_tomboulis_rg/verify_su3_character_tomboulis_rg.py",
    ROOT / "engine2_balaban_kp_matching_bounds/verify_balaban_kp_matching_bounds.py",
    ROOT / "engine3_4d_su3_mc_fisher_zeros/verify_4d_su3_mc_crossover_zeros.py",
    ROOT / "engine4_quantum_su3_circuit/verify_quantum_su3_kogut_susskind.py",
]

PAPER_EN_BUILDER = ROOT / "paper/build_paper_en.py"

MANIFEST_FILES = [
    "engine1_su3_characters_tomboulis_rg/verify_su3_character_tomboulis_rg.py",
    "engine1_su3_characters_tomboulis_rg/results_engine1_su3_tomboulis_rg.json",
    "engine1_su3_characters_tomboulis_rg/fig_engine1_su3_tomboulis_rg.png",
    "engine2_balaban_kp_matching_bounds/verify_balaban_kp_matching_bounds.py",
    "engine2_balaban_kp_matching_bounds/results_engine2_balaban_kp_bounds.json",
    "engine2_balaban_kp_matching_bounds/fig_engine2_balaban_kp_bounds.png",
    "engine3_4d_su3_mc_fisher_zeros/verify_4d_su3_mc_crossover_zeros.py",
    "engine3_4d_su3_mc_fisher_zeros/results_engine3_4d_su3_mc_zeros.json",
    "engine3_4d_su3_mc_fisher_zeros/fig_engine3_4d_su3_mc_zeros.png",
    "engine4_quantum_su3_circuit/verify_quantum_su3_kogut_susskind.py",
    "engine4_quantum_su3_circuit/submit_ibm_quantum.py",
    "engine4_quantum_su3_circuit/run_ibm_hardware_su3.py",
    "engine4_quantum_su3_circuit/run_ibm_boundary_states_5whys.py",
    "engine4_quantum_su3_circuit/su3_tfd_fisher_zeros_7q.qasm",
    "engine4_quantum_su3_circuit/results_engine4_quantum_su3_circuit.json",
    "engine4_quantum_su3_circuit/fig_engine4_quantum_su3_circuit.png",
    "engine4_quantum_su3_circuit/results_ibm_hardware_su3.json",
    "engine4_quantum_su3_circuit/fig_ibm_hardware_su3.png",
    "engine4_quantum_su3_circuit/results_ibm_boundary_5whys.json",
    "engine4_quantum_su3_circuit/fig_ibm_boundary_5whys.png",
    "paper/paper_core.py",
    "paper/build_paper_en.py",
    "paper/SU3_Balaban_Crossover_Lemma_EN.html",
    "paper/SU3_Balaban_Crossover_Lemma_EN.pdf",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_step(script: Path) -> float:
    t0 = time.perf_counter()
    print(f"\n>>> Running: {script.relative_to(ROOT)}")
    res = subprocess.run([sys.executable, "-I", str(script)], check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Step failed (exit {res.returncode}): {script}")
    dt = time.perf_counter() - t0
    print(f"<<< Passed in {dt:.2f} s: {script.relative_to(ROOT)}")
    return dt


def write_manifest() -> None:
    entries = {}
    for rel in MANIFEST_FILES:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing manifest target: {p}")
        entries[rel] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
    manifest = {
        "project": "Constructive Analysis of the 4D SU(3) Yang-Mills Crossover Window beta in [5.4, 6.2]",
        "author": "H. Pavliuk (Hryhorii Pavliuk)",
        "orcid": "0009-0000-0899-3463",
        "license": "CC-BY-4.0",
        "files": entries,
    }
    out = ROOT / "MANIFEST_SHA256.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nWrote cryptographic manifest: {out} ({len(entries)} files verified)")


def main() -> None:
    skip_mc = "--manifest-only" in sys.argv
    if not skip_mc:
        t_start = time.perf_counter()
        for eng in ENGINES:
            run_step(eng)
        if PAPER_EN_BUILDER.exists():
            run_step(PAPER_EN_BUILDER)
        print(f"\nTotal reproduction runtime: {time.perf_counter() - t_start:.1f} s")
    write_manifest()


if __name__ == "__main__":
    main()
