"""Step 7b: Fast CI-NEB for N2* -> 2N* on Cu(100) reusing relaxed GFN1-xTB endpoints."""
import os
import json
from pathlib import Path
import numpy as np
from ase.calculators.dftb import Dftb
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.mep import NEB
from ase.optimize import FIRE

BASE_DIR = Path("/home/antigravity/ammonia_dftb")
DFTB_BIN_DIR = str(BASE_DIR / "opt/dftbplus-24.1.x86_64-linux/bin")
WORK_DIR = BASE_DIR / "work/step7b_cu_fast"
STRUCT_DIR = BASE_DIR / "structures/cu"
RESULTS_DIR = BASE_DIR / "results"
WORK_DIR.mkdir(parents=True, exist_ok=True)

os.environ["PATH"] = f"{DFTB_BIN_DIR}:{os.environ.get('PATH', '')}"
K_TO_HA = 3.166811563e-6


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
            a.calc = Dftb(
                label=self.label,
                kpts=self.kpts,
                Hamiltonian_="xTB",
                Hamiltonian_Method="GFN1-xTB",
                Hamiltonian_SCCTolerance=1e-6,
                Hamiltonian_MaxSCCIterations=250,
                Hamiltonian_Filling_="Fermi",
                Hamiltonian_Filling_Temperature=self.fermi_temp * K_TO_HA,
                Hamiltonian_Mixer_="Broyden",
                Hamiltonian_Mixer_MixingParameter=0.1,
            )
            self.results["energy"] = a.get_potential_energy()
            self.results["forces"] = a.get_forces()
        finally:
            os.chdir(orig)


def main():
    clean = read(str(STRUCT_DIR / "clean_cu100.traj"))
    n2_gas = read(str(STRUCT_DIR / "N2_gas.traj"))
    is_opt = read(str(STRUCT_DIR / "IS_Cu_N2.traj"))
    fs_opt = read(str(STRUCT_DIR / "FS_Cu_2N.traj"))

    e_clean = clean.get_potential_energy()
    e_n2 = n2_gas.get_potential_energy()
    e_is = is_opt.get_potential_energy()
    e_fs = fs_opt.get_potential_energy()
    e_ads = e_is - e_clean - e_n2
    de_diss = e_fs - e_is

    z_min = is_opt.positions[:, 2].min()
    fixed_idx = [i for i, z in enumerate(is_opt.positions[:, 2]) if z < z_min + 0.5]

    # 3 intermediate images = 5 total (fast & clean)
    images = [is_opt.copy()] + [is_opt.copy() for _ in range(3)] + [fs_opt.copy()]
    for img in images:
        img.set_constraint(FixAtoms(indices=fixed_idx))

    neb = NEB(images, climb=True, method="improvedtangent", k=0.1)
    neb.interpolate("idpp")

    for i, img in enumerate(images):
        img.calc = SubdirXTB(WORK_DIR / f"img_{i:02d}", label=f"img_{i:02d}", kpts=(2, 2, 1))

    neb.climb = False
    FIRE(neb, logfile=str(WORK_DIR / "stage1.log")).run(fmax=0.25, steps=8)

    neb.climb = True
    conv = FIRE(neb, logfile=str(WORK_DIR / "cineb.log")).run(fmax=0.10, steps=18)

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
    print(f"  E_ads(N2*) = {e_ads:.4f} eV ({e_ads*96.4853:.2f} kJ/mol)")
    print(f"  Ea(fwd)    = {ea_fwd:.4f} eV ({ea_fwd*96.4853:.2f} kJ/mol)")
    print(f"  Ea(rev)    = {ea_rev:.4f} eV ({ea_rev*96.4853:.2f} kJ/mol)")
    print(f"  dE(rxn)    = {de_diss:.4f} eV ({de_diss*96.4853:.2f} kJ/mol)")
    print(f"  d(N-N)     = {np.round(d_nn, 3).tolist()}")
    print(f"  rel_e (eV) = {np.round(rel_e, 3).tolist()}")
    print("=" * 64)


if __name__ == "__main__":
    main()
