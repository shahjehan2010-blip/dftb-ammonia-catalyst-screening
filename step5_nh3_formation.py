"""Step 5: Simulate NH3 formation via sequential hydrogenation on Fe(100) using DFTB+ and CI-NEB.

Elementary steps simulated:
  Step A: N*   + H* -> NH*  + *
  Step B: NH*  + H* -> NH2* + *
  Step C: NH2* + H* -> NH3* + *
"""
import os
import json
from pathlib import Path
import numpy as np
from ase import Atoms
from ase.calculators.dftb import Dftb
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.mep import NEB
from ase.optimize import BFGS, FIRE

BASE_DIR = Path("/home/antigravity/ammonia_dftb")
DFTB_BIN_DIR = str(BASE_DIR / "opt/dftbplus-24.1.x86_64-linux/bin")
SKF_DIR = str(BASE_DIR / "skf_fe_n_h") + "/"
WORK_DIR = BASE_DIR / "work/step5_nh3"
STRUCT_DIR = BASE_DIR / "structures/nh3_steps"
RESULTS_DIR = BASE_DIR / "results"
WORK_DIR.mkdir(parents=True, exist_ok=True)
STRUCT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

os.environ["PATH"] = f"{DFTB_BIN_DIR}:{os.environ.get('PATH', '')}"
os.environ["DFTB_PREFIX"] = SKF_DIR

K_TO_HA = 3.166811563e-6


def make_calc(label: str, symbols: list[str], kpts=(2, 2, 1), fermi_temp=1000.0):
    kwargs = dict(
        label=label,
        kpts=kpts,
        Hamiltonian_SCC="Yes",
        Hamiltonian_SCCTolerance=1e-6,
        Hamiltonian_MaxSCCIterations=250,
        Hamiltonian_SlaterKosterFiles_Prefix=SKF_DIR,
        Hamiltonian_MaxAngularMomentum_="",
        Hamiltonian_Filling_="Fermi",
        Hamiltonian_Filling_Temperature=fermi_temp * K_TO_HA,
        Hamiltonian_Mixer_="Broyden",
        Hamiltonian_Mixer_MixingParameter=0.05,
        Hamiltonian_ReadInitialCharges="No",
    )
    unique_syms = set(symbols)
    ang_map = {"Fe": "d", "N": "p", "H": "s"}
    for s in unique_syms:
        kwargs[f"Hamiltonian_MaxAngularMomentum_{s}"] = ang_map[s]
    return Dftb(**kwargs)


class SubdirDftb(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, run_dir: Path, label: str, symbols: list[str], kpts=(2, 2, 1), fermi_temp=1000.0):
        super().__init__()
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.label = label
        self.symbols = symbols
        self.kpts = kpts
        self.fermi_temp = fermi_temp

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=None):
        super().calculate(atoms, properties, system_changes)
        orig = os.getcwd()
        os.chdir(self.run_dir)
        try:
            a = atoms.copy()
            a.calc = make_calc(self.label, self.symbols, self.kpts, self.fermi_temp)
            self.results["energy"] = a.get_potential_energy()
            self.results["forces"] = a.get_forces()
        finally:
            os.chdir(orig)


def relax(atoms: Atoms, name: str, fmax: float = 0.04, steps: int = 100):
    run_dir = WORK_DIR / "relax" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    orig = os.getcwd()
    os.chdir(run_dir)
    try:
        a = atoms.copy()
        a.calc = make_calc(name, a.get_chemical_symbols())
        opt = BFGS(a, logfile=str(run_dir / "opt.log"))
        opt.run(fmax=fmax, steps=steps)
        e = a.get_potential_energy()
        f_max = np.linalg.norm(a.get_forces(), axis=1).max()
        write(str(STRUCT_DIR / f"{name}.traj"), a)
        write(str(STRUCT_DIR / f"{name}.xyz"), a)
        print(f"  Relaxed {name:14s}: E = {e:12.6f} eV, fmax = {f_max:.4f} eV/A")
        return a, e
    finally:
        os.chdir(orig)


def run_step_neb(step_name: str, is_atoms: Atoms, fs_atoms: Atoms, n_inter: int = 3):
    print(f"\n=== CI-NEB {step_name} ===")
    images = [is_atoms.copy()]
    for _ in range(n_inter):
        images.append(is_atoms.copy())
    images.append(fs_atoms.copy())

    z_min = is_atoms.positions[:, 2].min()
    fixed_idx = [i for i, z in enumerate(is_atoms.positions[:, 2]) if z < z_min + 0.5]
    for img in images:
        img.set_constraint(FixAtoms(indices=fixed_idx))

    neb = NEB(images, climb=True, method="improvedtangent", k=0.1)
    neb.interpolate("idpp")

    syms = is_atoms.get_chemical_symbols()
    step_dir = WORK_DIR / "neb" / step_name
    for i, img in enumerate(images):
        img.calc = SubdirDftb(step_dir / f"img_{i:02d}", label=f"img_{i:02d}", symbols=syms)

    neb.climb = False
    opt1 = FIRE(neb, logfile=str(step_dir / "stage1.log"))
    opt1.run(fmax=0.25, steps=10)

    neb.climb = True
    opt2 = FIRE(neb, logfile=str(step_dir / "stage2.log"))
    conv = opt2.run(fmax=0.08, steps=40)

    energies = np.array([img.get_potential_energy() for img in images])
    rel_e = energies - energies[0]
    ts_idx = int(np.argmax(rel_e))
    ea_fwd = float(rel_e[ts_idx])
    ea_rev = float(rel_e[ts_idx] - rel_e[-1])
    dE_rxn = float(rel_e[-1])

    # Cumulative reaction coordinate
    coords = [0.0]
    for i in range(1, len(images)):
        coords.append(coords[-1] + float(np.linalg.norm(images[i].positions - images[i - 1].positions)))
    coords = np.array(coords)
    s_norm = coords / max(coords[-1], 1e-9)

    write(str(STRUCT_DIR / f"{step_name}_neb.traj"), images)
    write(str(STRUCT_DIR / f"{step_name}_neb.xyz"), images)

    print(f"  Converged: {conv} | TS img: {ts_idx} | Ea(fwd) = {ea_fwd:.4f} eV ({ea_fwd*96.4853:.1f} kJ/mol) | dE = {dE_rxn:.4f} eV")
    return {
        "name": step_name,
        "converged": bool(conv),
        "symbols": syms,
        "ts_idx": ts_idx,
        "s_norm": np.round(s_norm, 4).tolist(),
        "energies_eV": np.round(energies, 5).tolist(),
        "rel_e_eV": np.round(rel_e, 4).tolist(),
        "Ea_fwd_eV": round(ea_fwd, 4),
        "Ea_rev_eV": round(ea_rev, 4),
        "dE_rxn_eV": round(dE_rxn, 4),
        "positions": np.round(np.array([img.get_positions() for img in images]), 4).tolist(),
    }


def main():
    clean = read(str(BASE_DIR / "structures/clean_fe100.traj"))
    z_top = clean.positions[:, 2].max()
    # Hollow sites on 2x2x3 Fe(100) with a = 2.866:
    # N sits in hollow site h1 = (1.433, 1.433)
    # Co-adsorbed H sits in adjacent hollow site h2 = (4.299, 1.433)
    h1 = np.array([1.433, 1.433, z_top + 1.15])
    h2 = np.array([4.299, 1.433, z_top + 1.00])

    print("Step A: N* + H* -> NH*")
    is_a = clean.copy()
    is_a += Atoms("NH", positions=[h1, h2])
    is_a, e_is_a = relax(is_a, "A_N_plus_H")

    fs_a = clean.copy()
    fs_a += Atoms("NH", positions=[
        [h1[0], h1[1], z_top + 1.25],
        [h1[0], h1[1], z_top + 2.28],  # H bound upright on N
    ])
    fs_a, e_fs_a = relax(fs_a, "A_NH")

    print("\nStep B: NH* + H* -> NH2*")
    is_b = fs_a.copy()
    is_b += Atoms("H", positions=[h2])
    is_b, e_is_b = relax(is_b, "B_NH_plus_H")

    fs_b = clean.copy()
    fs_b += Atoms("NH2", positions=[
        [h1[0], h1[1], z_top + 1.55],
        [h1[0] - 0.84, h1[1], z_top + 2.12],
        [h1[0] + 0.84, h1[1], z_top + 2.12],
    ])
    fs_b, e_fs_b = relax(fs_b, "B_NH2")

    print("\nStep C: NH2* + H* -> NH3*")
    is_c = fs_b.copy()
    is_c += Atoms("H", positions=[h2])
    is_c, e_is_c = relax(is_c, "C_NH2_plus_H")

    # Place NH3 above N hollow site with C3v pyramidal geometry
    r_nh = 1.02
    z_n = z_top + 2.15
    h_angles = [0.0, 2 * np.pi / 3, 4 * np.pi / 3]
    r_xy = r_nh * np.sin(np.deg2rad(70.0))
    dz_h = r_nh * np.cos(np.deg2rad(70.0))
    fs_c = clean.copy()
    fs_c += Atoms("NH3", positions=[
        [h1[0], h1[1], z_n],
        [h1[0] + r_xy * np.cos(h_angles[0]), h1[1] + r_xy * np.sin(h_angles[0]), z_n + dz_h],
        [h1[0] + r_xy * np.cos(h_angles[1]), h1[1] + r_xy * np.sin(h_angles[1]), z_n + dz_h],
        [h1[0] + r_xy * np.cos(h_angles[2]), h1[1] + r_xy * np.sin(h_angles[2]), z_n + dz_h],
    ])
    fs_c, e_fs_c = relax(fs_c, "C_NH3")

    # Run CI-NEB for each elementary hydrogenation step
    step_a = run_step_neb("stepA_N_to_NH", is_a, fs_a, n_inter=3)
    step_b = run_step_neb("stepB_NH_to_NH2", is_b, fs_b, n_inter=3)
    step_c = run_step_neb("stepC_NH2_to_NH3", is_c, fs_c, n_inter=3)

    # Save combined JSON
    out = {
        "steps": [step_a, step_b, step_c],
        "E_clean_eV": -482.145647,
        "E_NH3_gas_eV": -95.026678,
        "E_H2_gas_eV": -18.366489,
    }
    with open(RESULTS_DIR / "nh3_hydrogenation_summary.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 72)
    print("SUMMARY: Sequential NH3 Formation on Fe(100) via DFTB+ CI-NEB")
    print("=" * 72)
    for st in out["steps"]:
        print(f"  {st['name']:18s} | Ea(fwd) = {st['Ea_fwd_eV']:6.3f} eV ({st['Ea_fwd_eV']*96.4853:6.1f} kJ/mol) | dE = {st['dE_rxn_eV']:+6.3f} eV")
    print(f"  NH3* desorption dE = {(-482.145647 + -95.026678) - e_fs_c:+.3f} eV")
    print("=" * 72)


if __name__ == "__main__":
    main()
