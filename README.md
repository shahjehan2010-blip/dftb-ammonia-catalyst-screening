# Catalyst Screening & Activation Energy Using DFTB+ & CI-NEB

**Thermal-Fluid Systems Lab · Pakistan Institute of Engineering and Applied Sciences (PIEAS), Islamabad**  
**Developed by:** Syed Shah Jehan Gillani

This repository contains a complete, reproducible **DFTB+ 24.1 + ASE** workflow for modeling catalytic **ammonia synthesis** ($\mathrm{N_2 + 3H_2 \rightleftharpoons 2NH_3}$), computing **activation energy barriers** via **Climbing-Image Nudged Elastic Band (CI-NEB)**, comparing **`Fe(100)`** vs **`Cu(100)`** using **BEP scaling**, and generating **interactive HTML animations** plus a narrated **HD explainer video**.

---

## Key Results Summary

### 1. Rate-Determining Step: $\mathrm{N_2^* + * \rightarrow 2N^*}$

| Property | **`Fe(100)`** (`trans3d-0-1` + `mio-1-1`) | **`Cu(100)`** (`GFN1-xTB`) | Difference |
|---|---:|---:|---:|
| Adsorbed `d(N–N)` (IS) | `1.130 Å` | `1.109 Å` | Fe activates `N₂` more |
| `N₂*` adsorption energy `E_ads` | **`-1.100 eV`** (`-106.2 kJ/mol`) | `-0.847 eV` (`-81.8 kJ/mol`) | Fe binds `0.25 eV` stronger |
| Reaction energy `ΔE(IS → FS)` | **`+4.487 eV`** (`+432.9 kJ/mol`) | `+5.460 eV` (`+526.8 kJ/mol`) | Cu is `+0.97 eV` less favorable |
| Forward barrier `Eₐ(fwd)` | **`4.548 eV`** (`438.8 kJ/mol`) | **`5.526 eV`** (`533.2 kJ/mol`) | **Cu barrier is `+0.98 eV` higher** |
| Reverse barrier `Eₐ(rev)` | `0.061 eV` | `0.067 eV` | Both have a late TS |

> **BEP Screening Insight:** Because of the **Brønsted–Evans–Polanyi (BEP)** scaling relation ($E_a \approx \alpha\,\Delta E_{\mathrm{rxn}} + \beta$), you can screen dozens of metals using only fast thermodynamic endpoint relaxations ($\Delta E_{\mathrm{rxn}}$ or $E_{\mathrm{ads}}(\mathrm{N})$), and then run expensive CI-NEB only on the best candidates. In our check, `Cu(100)` had a `+0.97 eV` worse `ΔE_rxn` than `Fe(100)`, and sure enough its barrier was **`+0.98 eV` higher**.

### 2. Sequential $\mathrm{NH_3}$ Formation on `Fe(100)`

| Elementary Step | Reaction | `ΔE` (eV) | `Eₐ(fwd)` (eV) | Note |
|---|---|---:|---:|---|
| Step A | $\mathrm{N^* + H^* \rightarrow NH^* + *}$ | `-2.117` | `0.000` | Exothermic downhill (preliminary 40-step NEB) |
| Step B | $\mathrm{NH^* + H^* \rightarrow NH_2^* + *}$ | `-1.962` | `0.000` | Exothermic downhill (preliminary 40-step NEB) |
| Step C | $\mathrm{NH_2^* + H^* \rightarrow NH_3^* + *}$ | `-1.758` | `1.781` | Exothermic across barrier (preliminary 40-step NEB) |
| Desorption | $\mathrm{NH_3^* \rightarrow NH_3(g) + *}$ | `+2.320` | — | Endothermic |

---

## Repository Structure

```text
├── step1_thermodynamics.py       # Gas-phase N2, H2, NH3 verification (mio-1-1)
├── step2_build_and_relax.py      # Build & relax Fe(100) clean slab, IS (N2*), FS (2N*)
├── step3_cineb.py                # 7-image CI-NEB for N2* -> 2N* on Fe(100)
├── step4_plot_and_gif.py         # Static PNG, animated GIF, and JSON coords export
├── step5_nh3_formation.py        # Sequential N* -> NH* -> NH2* -> NH3* on Fe(100)
├── step7_cu_check.py             # Cu(100) evaluation via DFTB+ GFN1-xTB
├── step7b_cu_neb_fast.py         # 5-image CI-NEB on Cu(100)
├── structures/                   # Relaxed geometries & NEB trajectories (.xyz/.traj)
├── results/                      # Summary JSONs, PNG plots, GIF & explainer MP4
│   ├── PIEAS_TFSL_DFTB_Catalyst_Screening.mp4
│   ├── energy_profile.png
│   ├── nh3_formation_profile.png
│   ├── fe_vs_cu_comparison.png
│   └── n2_dissociation_fe100.gif
├── widgets/                      # Self-contained interactive HTML animations
│   ├── ammonia_cineb_animation.html
│   ├── nh3_formation_animation.html
│   ├── fe_vs_cu_comparison.html
│   └── fe_vs_cu_atoms_animation.html
└── video/                        # Video generation pipeline (edge-tts + Pillow + FFmpeg)
    ├── make_audio.py
    ├── render_video.py
    ├── audio/timings.json
    └── assets/pieas_logo.png
```

---

## Setup & Reproduction

1. **Install Python dependencies:**
   ```bash
   pip install ase scipy matplotlib numpy pillow edge-tts
   ```
2. **Install DFTB+ 24.1** from the official [DFTB+ GitHub releases](https://github.com/dftbplus/dftbplus/releases/tag/24.1).
3. **Download Slater-Koster parameter sets** from [`dftbparams`](https://github.com/dftbparams):
   - `trans3d-0-1` (`Fe-Fe`, `Fe-N`, `N-Fe`, `Fe-H`, `H-Fe`)
   - `mio-1-1` (`N-N`, `N-H`, `H-N`, `H-H`)
   - For `Cu(100)`, no external SKF set is needed — `step7_cu_check.py` uses DFTB+ 24.1's built-in `GFN1-xTB`.
4. **Run the pipeline step by step:**
   ```bash
   python3 step1_thermodynamics.py
   python3 step2_build_and_relax.py
   python3 step3_cineb.py
   python3 step4_plot_and_gif.py
   python3 step5_nh3_formation.py
   python3 step7_cu_check.py
   python3 step7b_cu_neb_fast.py
   ```

---

## Scientific Notes & Citations

- **Parameter caveats:** As documented in the `trans3d-0-1` README (Zheng et al., *J. Chem. Theory Comput.* 3, 1349, 2007), the non-spin-polarized `trans3d-0-1` + `mio-1-1` sets reproduce geometries well but carry large energy errors for transition metals. Additionally, `matsci-0-3` is missing `Cu–N.skf` / `N–Cu.skf`, so `Cu(100)` was computed with `GFN1-xTB`. For publication-grade barriers, validate top candidates with **spin-polarized periodic DFT (PBE/RPBE)** and add vibrational ZPE/entropy corrections to obtain $\Delta G^\ddagger(T)$.
- **DFTB+:** Hourahine et al., *J. Chem. Phys.* 152, 124101 (2020).
- **ASE:** Larsen et al., *J. Phys.: Condens. Matter* 29, 273002 (2017).

---

*Thermal-Fluid Systems Lab · PIEAS, Islamabad — Developed by Syed Shah Jehan Gillani*
