"""Step 3: Run Climbing-Image NEB (CI-NEB) for N2* -> 2N* on Fe(100) using DFTB+."""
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
SKF_DIR = str(BASE_DIR / "skf_fe_n_h") + "/"
WORK_DIR = BASE_DIR / "work/step3_cineb"
STRUCT_DIR = BASE_DIR / "structures"
WORK_DIR.mkdir(parents=True, exist_ok=True)

os.environ["PATH"] = f"{DFTB_BIN_DIR}:{os.environ.get('PATH', '')}"
os.environ["DFTB_PREFIX"] = SKF_DIR

K_TO_HA = 3.166811563e-6


class SubdirDftb(Calculator):
    """Thin wrapper running ASE Dftb inside a dedicated directory per NEB image."""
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
            calc = Dftb(
                label=self.label,
                kpts=self.kpts,
                Hamiltonian_SCC="Yes",
                Hamiltonian_SCCTolerance=1e-6,
                Hamiltonian_MaxSCCIterations=250,
                Hamiltonian_SlaterKosterFiles_Prefix=SKF_DIR,
                Hamiltonian_MaxAngularMomentum_="",
                Hamiltonian_MaxAngularMomentum_Fe="d",
                Hamiltonian_MaxAngularMomentum_N="p",
                Hamiltonian_Filling_="Fermi",
                Hamiltonian_Filling_Temperature=self.fermi_temp * K_TO_HA,
                Hamiltonian_Mixer_="Broyden",
                Hamiltonian_Mixer_MixingParameter=0.05,
                Hamiltonian_ReadInitialCharges="No",
            )
            a.calc = calc
            self.results["energy"] = a.get_potential_energy()
            self.results["forces"] = a.get_forces()
        finally:
            os.chdir(orig)


def main():
    initial = read(str(STRUCT_DIR / "IS_N2_star.traj"))
    final = read(str(STRUCT_DIR / "FS_2N_star.traj"))

    # Wrap check: ensure N2 atoms take the shortest path (not across PBC)
    print(f"Initial d(N-N) = {initial.get_distance(-2, -1):.4f} A, E = {initial.get_potential_energy():.6f} eV")
    print(f"Final   d(N-N) = {final.get_distance(-2, -1):.4f} A, E = {final.get_potential_energy():.6f} eV")

    n_inter = 5
    images = [initial.copy()]
    for _ in range(n_inter):
        images.append(initial.copy())
    images.append(final.copy())

    # Apply the same bottom-layer constraint to every image
    z_min = initial.positions[:, 2].min()
    fixed_idx = [i for i, z in enumerate(initial.positions[:, 2]) if z < z_min + 0.5]
    for img in images:
        img.set_constraint(FixAtoms(indices=fixed_idx))

    neb = NEB(images, climb=True, method="improvedtangent", k=0.1)
    neb.interpolate("idpp")

    # Attach dedicated DFTB+ calculator to each image
    for i, img in enumerate(images):
        img.calc = SubdirDftb(WORK_DIR / f"img_{i:02d}", label=f"img_{i:02d}", kpts=(2, 2, 1), fermi_temp=1000.0)

    # First run 12 steps without climb to stabilize path, then enable climb
    neb.climb = False
    print("Stage 1: Regular NEB pre-optimization (15 steps)...")
    opt1 = FIRE(neb, trajectory=str(WORK_DIR / "neb_stage1.traj"), logfile=str(WORK_DIR / "neb_stage1.log"))
    opt1.run(fmax=0.25, steps=15)

    neb.climb = True
    print("Stage 2: Climbing-Image NEB (CI-NEB) optimization...")
    opt2 = FIRE(neb, trajectory=str(WORK_DIR / "cineb.traj"), logfile=str(WORK_DIR / "cineb.log"))
    converged = opt2.run(fmax=0.08, steps=80)
    print(f"CI-NEB converged: {converged}")

    # Extract final MEP profile
    energies = np.array([img.get_potential_energy() for img in images])
    rel_e = energies - energies[0]
    d_nn = np.array([img.get_distance(-2, -1) for img in images])
    z_n_avg = np.array([0.5 * (img.positions[-2, 2] + img.positions[-1, 2]) for img in images])
    z_fe_top = np.array([img.positions[:12, 2].max() for img in images])
    height_n = z_n_avg - z_fe_top

    # Cumulative reaction coordinate (path length in Angstrom across moving atoms)
    coords = [0.0]
    for i in range(1, len(images)):
        disp = images[i].positions - images[i - 1].positions
        coords.append(coords[-1] + np.linalg.norm(disp))
    coords = np.array(coords)
    coords_norm = coords / coords[-1] if coords[-1] > 0 else coords

    ts_idx = int(np.argmax(rel_e))
    ea_fwd = float(rel_e[ts_idx])
    ea_rev = float(rel_e[ts_idx] - rel_e[-1])
    de_rxn = float(rel_e[-1])

    # Save final images and summary JSON
    write(str(STRUCT_DIR / "cineb_final.traj"), images)
    write(str(STRUCT_DIR / "cineb_final.xyz"), images)
    write(str(STRUCT_DIR / "TS_N2_star.xyz"), images[ts_idx])

    summary = {
        "n_images": len(images),
        "converged": bool(converged),
        "ts_index": ts_idx,
        "energies_eV": energies.tolist(),
        "rel_energies_eV": rel_e.tolist(),
        "d_NN_A": d_nn.tolist(),
        "height_N_above_Fe_A": height_n.tolist(),
        "path_coord_A": coords.tolist(),
        "path_coord_norm": coords_norm.tolist(),
        "Ea_forward_eV": ea_fwd,
        "Ea_forward_kJmol": ea_fwd * 96.4853,
        "Ea_reverse_eV": ea_rev,
        "Ea_reverse_kJmol": ea_rev * 96.4853,
        "dE_reaction_eV": de_rxn,
        "dE_reaction_kJmol": de_rxn * 96.4853,
        "E_clean_slab_eV": -482.145647,
        "E_N2_gas_eV": -129.643737,
        "E_ads_N2_eV": float(energies[0] - (-482.145647) - (-129.643737)),
    }
    with open(WORK_DIR / "cineb_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("=" * 65)
    print(f"{'Img':>3s} | {'s (norm)':>8s} | {'d(N-N) A':>8s} | {'h(N-Fe) A':>9s} | {'dE (eV)':>10s} | {'dE (kJ/mol)':>11s}")
    print("-" * 65)
    for i in range(len(images)):
        tag = " <-- TS" if i == ts_idx else (" (IS)" if i == 0 else (" (FS)" if i == len(images) - 1 else ""))
        print(f"{i:3d} | {coords_norm[i]:8.3f} | {d_nn[i]:8.4f} | {height_n[i]:9.4f} | {rel_e[i]:10.4f} | {rel_e[i]*96.4853:11.2f}{tag}")
    print("=" * 65)
    print(f"Forward Activation Energy Ea(fwd) : {ea_fwd:.4f} eV ({ea_fwd*96.4853:.2f} kJ/mol)")
    print(f"Reverse Activation Energy Ea(rev) : {ea_rev:.4f} eV ({ea_rev*96.4853:.2f} kJ/mol)")
    print(f"Reaction Energy dE (IS -> FS)     : {de_rxn:.4f} eV ({de_rxn*96.4853:.2f} kJ/mol)")
    print(f"Transition State d(N-N)           : {d_nn[ts_idx]:.4f} A")


if __name__ == "__main__":
    main()
