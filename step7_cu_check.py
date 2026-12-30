"""Step 7: Evaluate Cu(100) as a catalyst for N2* -> 2N* using DFTB+ GFN1-xTB.

Note: matsci-0-3 is missing Cu-N.skf / N-Cu.skf, so we use DFTB+ 24.1's built-in
GFN1-xTB Hamiltonian which supports Cu, N, and H natively with periodic boundary conditions.
"""
import os
import json
from pathlib import Path
import numpy as np
from ase import Atoms
from ase.build import fcc100, molecule
from ase.calculators.dftb import Dftb
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms
from ase.io import write
from ase.mep import NEB
from ase.optimize import BFGS, FIRE

BASE_DIR = Path("/home/antigravity/ammonia_dftb")
DFTB_BIN_DIR = str(BASE_DIR / "opt/dftbplus-24.1.x86_64-linux/bin")
WORK_DIR = BASE_DIR / "work/step7_cu"
STRUCT_DIR = BASE_DIR / "structures/cu"
RESULTS_DIR = BASE_DIR / "results"
WORK_DIR.mkdir(parents=True, exist_ok=True)
STRUCT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["PATH"] = f"{DFTB_BIN_DIR}:{os.environ.get('PATH', '')}"

K_TO_HA = 3.166811563e-6


def make_xtb_calc(label: str, kpts=None, fermi_temp=1000.0):
    kwargs = dict(
        label=label,
        Hamiltonian_="xTB",
        Hamiltonian_Method="GFN1-xTB",
        Hamiltonian_SCCTolerance=1e-6,
        Hamiltonian_MaxSCCIterations=250,
        Hamiltonian_Filling_="Fermi",
        Hamiltonian_Filling_Temperature=fermi_temp * K_TO_HA,
        Hamiltonian_Mixer_="Broyden",
        Hamiltonian_Mixer_MixingParameter=0.1,
    )
    if kpts is not None:
        kwargs["kpts"] = kpts
    return Dftb(**kwargs)


class SubdirXTB(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, run_dir: Path, label: str, kpts=(2, 2, 1), fermi_temp=1000.0):
        super().__init__()
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.label = label
        self.kpts = kpts
        self.fermi_temp = fermi_temp

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=None):
        super().calculate(atoms, properties, system_changes)
        orig = os.getcwd()
        os.chdir(self.run_dir)
        try:
            a = atoms.copy()
            a.calc = make_xtb_calc(self.label, self.kpts, self.fermi_temp)
            self.results["energy"] = a.get_potential_energy()
            self.results["forces"] = a.get_forces()
        finally:
            os.chdir(orig)


def relax(atoms: Atoms, name: str, kpts=(2, 2, 1), fermi_temp=1000.0, fmax=0.04, steps=100):
    run_dir = WORK_DIR / "relax" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    orig = os.getcwd()
    os.chdir(run_dir)
    try:
        a = atoms.copy()
        a.calc = make_xtb_calc(name, kpts=kpts, fermi_temp=fermi_temp)
        opt = BFGS(a, logfile=str(run_dir / "opt.log"))
        opt.run(fmax=fmax, steps=steps)
        e = a.get_potential_energy()
        f_max = np.linalg.norm(a.get_forces(), axis=1).max()
        write(str(STRUCT_DIR / f"{name}.traj"), a)
        write(str(STRUCT_DIR / f"{name}.xyz"), a)
        print(f"  {name:14s}: E = {e:12.6f} eV, fmax = {f_max:.4f} eV/A")
        return a, e
    finally:
        os.chdir(orig)


def main():
    print("=== Step 7: DFTB+ GFN1-xTB on Cu(100) ===")
    # 1. Gas-phase N2, H2, NH3 at GFN1-xTB level
    n2 = molecule("N2"); n2.center(vacuum=8.0)
    n2, e_n2 = relax(n2, "N2_gas", kpts=None, fermi_temp=300.0, fmax=0.02)
    h2 = molecule("H2"); h2.center(vacuum=8.0)
    h2, e_h2 = relax(h2, "H2_gas", kpts=None, fermi_temp=300.0, fmax=0.02)
    nh3 = molecule("NH3"); nh3.center(vacuum=8.0)
    nh3, e_nh3 = relax(nh3, "NH3_gas", kpts=None, fermi_temp=300.0, fmax=0.02)
    de_gas = 2 * e_nh3 - e_n2 - 3 * e_h2
    print(f"  Gas N2+3H2->2NH3 (GFN1-xTB): dE = {de_gas:.4f} eV ({de_gas*96.4853:.2f} kJ/mol)")

    # 2. Build 2x2x3 fcc Cu(100) slab (12 Cu atoms, bottom layer fixed)
    slab = fcc100("Cu", size=(2, 2, 3), a=3.615, vacuum=6.0)
    z_min = slab.positions[:, 2].min()
    fixed_idx = [i for i, z in enumerate(slab.positions[:, 2]) if z < z_min + 0.5]
    slab.set_constraint(FixAtoms(indices=fixed_idx))
    clean, e_clean = relax(slab, "clean_cu100", kpts=(2, 2, 1), fermi_temp=1000.0, fmax=0.03)

    # Top Cu layer positions
    z_top = clean.positions[:, 2].max()
    top_cu = clean.positions[clean.positions[:, 2] > z_top - 0.5]
    cx, cy = clean.cell.lengths()[0] / 2.0, clean.cell.lengths()[1] / 2.0
    a_nn = 3.615 / np.sqrt(2)  # Cu(100) surface lattice constant ~2.556 A
    print(f"  Cu(100) cell = {clean.cell.lengths()}, surface a_nn = {a_nn:.3f} A, z_top = {z_top:.3f} A")

    # Two adjacent 4-fold hollow sites near cell center
    # fcc100(2x2) has top atoms at (0,0), (a_nn,0), (0,a_nn), (a_nn,a_nn) shifted by 0.5*a_nn
    h_xs = sorted(list(set(np.round(top_cu[:, 0], 2))))
    h_ys = sorted(list(set(np.round(top_cu[:, 1], 2))))
    # Midpoints between neighboring Cu atoms along x for hollow sites
    mid_x = 0.5 * (h_xs[0] + h_xs[1])
    h1 = np.array([mid_x, h_ys[0], z_top + 1.1])
    h2 = np.array([mid_x + a_nn, h_ys[0], z_top + 1.1])
    bridge = np.array([0.5 * (h1[0] + h2[0]), h1[1], z_top + 2.0])

    # 3. Initial state (IS): N2* adsorbed side-on above bridge
    is_atoms = clean.copy()
    is_atoms += Atoms("N2", positions=[
        [bridge[0] - 0.56, bridge[1], z_top + 2.0],
        [bridge[0] + 0.56, bridge[1], z_top + 2.0],
    ])
    is_opt, e_is = relax(is_atoms, "IS_Cu_N2", fmax=0.04)

    # 4. Final state (FS): 2N* dissociated into two adjacent hollow sites
    fs_atoms = clean.copy()
    fs_atoms += Atoms("N2", positions=[
        [h1[0], h1[1], z_top + 0.9],
        [h2[0], h2[1], z_top + 0.9],
    ])
    fs_opt, e_fs = relax(fs_atoms, "FS_Cu_2N", fmax=0.04)

    e_ads = e_is - e_clean - e_n2
    de_diss = e_fs - e_is
    print(f"  Cu(100) d(N-N) IS = {is_opt.get_distance(-2, -1):.4f} A, FS = {fs_opt.get_distance(-2, -1):.4f} A")
    print(f"  Cu(100) E_ads(N2*) = {e_ads:.4f} eV ({e_ads*96.4853:.2f} kJ/mol)")
    print(f"  Cu(100) dE(IS->FS) = {de_diss:.4f} eV ({de_diss*96.4853:.2f} kJ/mol)")

    # 5. CI-NEB (5 intermediate images = 7 total)
    print("\nRunning CI-NEB for N2* -> 2N* on Cu(100)...")
    images = [is_opt.copy()] + [is_opt.copy() for _ in range(5)] + [fs_opt.copy()]
    for img in images:
        img.set_constraint(FixAtoms(indices=fixed_idx))

    neb = NEB(images, climb=True, method="improvedtangent", k=0.1)
    neb.interpolate("idpp")

    for i, img in enumerate(images):
        img.calc = SubdirXTB(WORK_DIR / "neb" / f"img_{i:02d}", label=f"img_{i:02d}")

    neb.climb = False
    FIRE(neb, logfile=str(WORK_DIR / "neb_stage1.log")).run(fmax=0.25, steps=12)

    neb.climb = True
    conv = FIRE(neb, logfile=str(WORK_DIR / "cineb.log")).run(fmax=0.08, steps=60)

    energies = np.array([img.get_potential_energy() for img in images])
    rel_e = energies - energies[0]
    d_nn = np.array([img.get_distance(-2, -1) for img in images])
    coords = [0.0]
    for i in range(1, len(images)):
        coords.append(coords[-1] + float(np.linalg.norm(images[i].positions - images[i - 1].positions)))
    s_norm = np.array(coords) / max(coords[-1], 1e-9)

    ts_idx = int(np.argmax(rel_e))
    ea_fwd = float(rel_e[ts_idx])
    ea_rev = float(rel_e[ts_idx] - rel_e[-1])

    write(str(STRUCT_DIR / "cu_cineb_final.xyz"), images)
    summary = {
        "catalyst": "Cu(100)",
        "method": "DFTB+ 24.1 GFN1-xTB",
        "converged": bool(conv),
        "ts_idx": ts_idx,
        "s_norm": np.round(s_norm, 4).tolist(),
        "rel_e_eV": np.round(rel_e, 4).tolist(),
        "d_nn_A": np.round(d_nn, 4).tolist(),
        "E_ads_N2_eV": round(float(e_ads), 4),
        "Ea_fwd_eV": round(ea_fwd, 4),
        "Ea_fwd_kJmol": round(ea_fwd * 96.4853, 2),
        "Ea_rev_eV": round(ea_rev, 4),
        "dE_rxn_eV": round(float(de_diss), 4),
        "positions": np.round(np.array([img.get_positions() for img in images]), 3).tolist(),
        "symbols": images[0].get_chemical_symbols(),
    }
    with open(RESULTS_DIR / "cu_cineb_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("=" * 64)
    print(f"Cu(100) CI-NEB converged: {conv} | TS img: {ts_idx}")
    print(f"  Ea(fwd) = {ea_fwd:.4f} eV ({ea_fwd*96.4853:.2f} kJ/mol)")
    print(f"  Ea(rev) = {ea_rev:.4f} eV ({ea_rev*96.4853:.2f} kJ/mol)")
    print(f"  dE(rxn) = {de_diss:.4f} eV ({de_diss*96.4853:.2f} kJ/mol)")
    print(f"  TS d(N-N) = {d_nn[ts_idx]:.4f} A")
    print("=" * 64)


if __name__ == "__main__":
    main()
