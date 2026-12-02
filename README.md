# Constructive Analysis of the 4D SU(3) Yang–Mills Crossover Window β ∈ [5.4, 6.2]

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24665738.svg)](https://doi.org/10.5281/zenodo.24665738)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0000--0899--3463-A6CE39.svg)](https://orcid.org/0009-0000-0899-3463)
[![IBM Quantum](https://img.shields.io/badge/IBM%20Quantum-ibm__marrakesh%20156q-6929C4.svg)](engine4_quantum_su3_circuit/results_ibm_hardware_su3.json)
[![Paper PDF](https://img.shields.io/badge/Paper-16%20pp.%20PDF%20%28EN%29-1b4f72.svg)](paper/SU3_Balaban_Crossover_Lemma_EN.pdf)

**Balaban Multiscale Matching, Tomboulis Character-Positive RG Flows, Complex-β Fisher Zeros, Live 4⁴/6⁴ Monte Carlo Verification, 156-Qubit IBM Heron r2 Hardware Runs, and Spectral Mass Gap Bounds**

- **Author:** H. Pavliuk (Hryhorii Pavliuk), Independent Researcher ([ORCID: 0009-0000-0899-3463](https://orcid.org/0009-0000-0899-3463))
- **Permanent Zenodo Concept DOI:** [10.5281/zenodo.24665738](https://doi.org/10.5281/zenodo.24665738) (always resolves to the latest version)
- **Web Portal (GitHub Pages):** [https://hrpavliuk-byte.github.io/SU3-Balaban-Crossover-Window-IBM-Quantum/](https://hrpavliuk-byte.github.io/SU3-Balaban-Crossover-Window-IBM-Quantum/)
- **License:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`)
- **Primary Publication PDF:** [`paper/SU3_Balaban_Crossover_Lemma_EN.pdf`](paper/SU3_Balaban_Crossover_Lemma_EN.pdf) (`16 pp.`, `23` equations, `6` figures; `sha256[:16] = e698993741ea9413`)
- **Companion Constructive Works (Permanent Concept DOIs):**
  - *Constructive Loop-Space Measure and Non-Perturbative Spectral Mass Gap for 4D SU(3) Yang–Mills Theory on ℝ⁴*: [10.5281/zenodo.24315867](https://doi.org/10.5281/zenodo.24315867)
  - *On the Mass Spectrum of Four-Dimensional SU(3) Gauge Theory on Voronoi–Delaunay Complexes*: [10.5281/zenodo.24500936](https://doi.org/10.5281/zenodo.24500936)
  - *Unified Phase Dynamics of Feynman Path Contours (Living Monograph, Second Edition)*: [10.5281/zenodo.24747001](https://doi.org/10.5281/zenodo.24747001)

---

## Executive Summary & Epistemic Architecture

This repository provides a completely self-contained, deterministic analytical and computational study of the intermediate crossover bridge $`\beta = 6/g_0^2 \in [5.4, 6.2]`$ separating the infrared Osterwalder–Seiler / Kotecký–Preiss strong-coupling cluster basin from Balaban's ultraviolet multiscale renormalization-group regime in pure 4D $`SU(3)`$ lattice gauge theory.

Every result is explicitly classified into `[THEOREM]`, `[DERIVED]`, `[NO-GO]`, `[NUMERICAL-MC]`, `[QUANTUM-SIM]`, `[IBM-HARDWARE]`, or `[OPEN]`:

| Component | Status | Verified Quantitative Outcome | Engine |
| :--- | :--- | :--- | :--- |
| 66-irrep $`SU(3)`$ Weyl basis & 50-digit Bars–Green check | `[THEOREM]` | Peter–Weyl ortho err `1.11e-15`; Bessel err `1.52e-16` | Engine 1 |
| Adjoint-endpoint avoidance ($`r_{8/3} = a_8 / a_3^{9/4}`$ at $`\beta=5.6`$) | `[THEOREM]` | Wilson `1.1504` vs. Neg-Adj `1.1011` vs. HK `1.0000` | Engine 1 |
| 66-irrep Tomboulis–MK RG contraction & $`\mathbb{Z}_3`$ percolation | `[THEOREM]` | OS2 > 0 every step; strictly monotonic through `[5.4, 6.2]`; $`F_v \to`$ `3.9e-06` (W), `2.4e-09` (HK) | Engine 1 |
| Exact 4D closed-surface IR Kotecký–Preiss convergence radius | `[THEOREM]` | $`u_{\mathrm{crit}} = 0.07668`$, $`\beta_{\mathrm{KP}}(\mathrm{W}) = 1.252`$, $`\sigma a^2 \ge 2.568`$ | Engine 2 |
| Exact $`SU(3)`$ Hilbert–Schmidt Wilson identity | `[THEOREM]` | $`S_W(U) \equiv (\beta/6)\lvert U-I\rvert_{\mathrm{HS}}^2`$ (`SymPy` residual = `0`) | Engine 2 |
| Raw 1-plaquette Balaban Peierls inside $`[5.4, 6.2]`$ | `[NO-GO]` | Requires $`\beta > 34.34`$ (`6.13x` deficit at $`\beta = 5.6`$) | Engine 2 |
| $`L=2, 3`$ super-cell Peierls & physical floor $`a = r_0 > 0`$ closure | `[DERIVED]` | $`\beta_2 = 8.59`$, $`\beta_3 = 3.82`$; VCWG floor $`\beta(r_0) = 38.97 > \beta_1`$ | Engine 2 |
| Vitali–Cauchy Fisher-zero reduction & two-sided mass gap ($`G \to 0`$) | `[THEOREM]` | $`\Delta_{0^{++}} \le 2\sqrt{\pi}\sqrt{\sigma} = 1.560\text{–}1.687`$ GeV; $`\partial\Delta/\partial G_N \equiv 0`$ | Engine 2 |
| Smooth Necco–Sommer (2002) scaling across $`[5.70, 6.57]`$ | `[DERIVED]` | 2-loop RMS: `14.7%` (bare) → `8.0%` (tadpole) → `4.3%` (energy $`g_E^2`$) | Engine 2 |
| Live 4D $`SU(3)`$ MC ($`4^4`$ & $`6^4`$): FSS non-divergence & Fisher zeros | `[NUMERICAL-MC]` | $`C_V(6^4)/C_V(4^4) = 0.59 \ll 5.06`$; $`B_4 \ge 0.66650`$; $`\beta_0(6^4) = 5.518 + 0.124i`$ | Engine 3 |
| Live 4D MC fundamental–adjoint plane ($`4^4`$ Metropolis) | `[NUMERICAL-MC]` | $`\chi_P^{\max}`$: `1.131` ($`\beta_A=+1.8`$) → `0.321` (`0`) → `0.140` (`-1.2`) | Engine 3 |
| Quantum $`SU(3)`$ KS 6-qubit 3D corner & 7-qubit TFD Hadamard circuit (OpenQASM 3.0) | `[QUANTUM-SIM]` | min $`\Delta_{0^{++}} = 2.52`$; 7q Trotter err `0.0098` (0 sign problem) | Engine 4 |
| Live 156q IBM Heron r2 (`ibm_marrakesh`) Fisher zero & boundary stress tests | `[IBM-HARDWARE]` | Jobs `dc6bg2inj2vs73dmir8g` (Fisher zero $`\tau_I=1.180`$, RMS `0.0457`) & `dc6bj1lhdvas73bs7l70` (thermal `0.0195`, coupling `0.0441`, multiplets `0.0229`) | IBM QPU |
| Uniform-in-L analytic lower bound $`\mathrm{Im}\,\beta_n(L) \ge \delta_\infty > 0`$ on $`[5.4, 6.2]`$ for unapproximated 4D Balaban RG ($`a \to 0`$) | `[OPEN]` | Exact residual continuum pure-mathematics lemma $`\mathcal{L}_{\mathrm{cross}}`$ | Paper §§1, 3, 4 |

---

## Deterministic Reproduction

All numerical values, tables, and figures in the manuscript are generated programmatically from four isolated `python -I` engines with zero hardcoded numbers:

```bash
pip install -r requirements.txt
python -I run_all_verifications.py
```

### Repository Structure

- `engine1_su3_characters_tomboulis_rg/` — Exact 66-irrep Weyl character basis, adjoint avoidance, Tomboulis–MK RG flow, 50-digit Bars–Green check, exact 3-cube complex-β scan.
- `engine2_balaban_kp_matching_bounds/` — Exact IR Kotecký–Preiss radius, `SymPy` Hilbert–Schmidt Wilson identity, honest Balaban Peierls `[NO-GO]` & $`L=2, 3`$ super-cell scaling, Necco–Sommer scaling, Vitali–Cauchy reduction & two-sided mass gap bounds.
- `engine3_4d_su3_mc_fisher_zeros/` — Live deterministic vectorized 4D $`SU(3)`$ Cabibbo–Marinari heat-bath ($`4^4`$, $`6^4`$), multi-histogram Ferrenberg–Swendsen Fisher zeros, and fundamental–adjoint Metropolis comparison.
- `engine4_quantum_su3_circuit/` — Exact $`SU(3)`$ Kogut–Susskind Hamiltonian spectra (4-qubit single plaquette & 6-qubit 3D corner), 7-qubit TFD Hadamard-test circuit (`su3_tfd_fisher_zeros_7q.qasm`), plus live 156-qubit IBM Heron r2 (`ibm_marrakesh`) hardware experiments: Job #1 (`dc6bg2inj2vs73dmir8g`, `run_ibm_hardware_su3.py`, `results_ibm_hardware_su3.json`) and Job #2 (`dc6bj1lhdvas73bs7l70`, `run_ibm_boundary_states_5whys.py`, `results_ibm_boundary_5whys.json` with extreme boundary states & Five Whys audit).
- `paper/` — Programmatic English HTML & PDF manuscript (`SU3_Balaban_Crossover_Lemma_EN.pdf`).
- `run_all_verifications.py` & `MANIFEST_SHA256.json` — Master isolated runner and cryptographic SHA-256 verification ledger.

---

## Citation & License

Metadata for automated citation and archiving is provided in [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json).  
All text, derivations, figures, hardware datasets, and Python scripts are released under **CC-BY-4.0** ([`LICENSE`](LICENSE)).

```bibtex
@article{pavliuk2026su3balaban,
  author    = {Pavliuk, Hryhorii},
  title     = {Constructive Analysis of the 4D SU(3) Yang-Mills Crossover Window beta in [5.4, 6.2]: Balaban Multiscale Matching, Tomboulis Character-Positive RG Flows, Complex-beta Fisher Zeros, and Spectral Mass Gap Bounds},
  publisher = {Zenodo},
  year      = {2026},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.24665738},
  url       = {https://doi.org/10.5281/zenodo.24665738},
  note      = {ORCID: 0009-0000-0899-3463. Permanent Zenodo Concept DOI. Includes 4 deterministic verification engines and live 156-qubit IBM Heron r2 (ibm\_marrakesh) SamplerV2 datasets.}
}
```
