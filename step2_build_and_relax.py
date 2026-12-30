"""Step 2: Build Fe(100) catalyst slab and relax clean slab, IS (N2*), and FS (2N*)."""
import os
from pathlib import Path
import numpy as np
from ase import Atoms
from ase.build import bcc100, add_adsorbate
from ase.calculators.dftb import Dftb
from ase.constraints import FixAtoms
from ase.io import write
from ase.optimize import BFGS

BASE_DIR = Path("/home/antigravity/ammonia_dftb")
DFTB_BIN_DIR = str(BASE_DIR / "opt/dftbplus-24.1.x86_64-linux/bin")
SKF_DIR = str(BASE_DIR / "skf_fe_n_h") + "/"
WORK_DIR = BASE_DIR / "work/step2_states"
STRUCT_DIR = BASE_DIR / "structures"
WORK_DIR.mkdir(parents=True, exist_ok=True)
STRUCT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["PATH"] = f"{DFTB_BIN_DIR}:{os.environ.get('PATH', '')}"
os.environ["DFTB_PREFIX"] = SKF_DIR

K_TO_HA = 3.166811563e-6


def make_slab_calc(label: str, kpts=(2, 2, 1), fermi_temp=1000.0):
    return Dftb(
        label=label,
        kpts=kpts,
        Hamiltonian_SCC="Yes",
        Hamiltonian_SCCTolerance=1e-6,
        Hamiltonian_MaxSCCIterations=250,
        Hamiltonian_SlaterKosterFiles_Prefix=SKF_DIR,
        Hamiltonian_MaxAngularMomentum_="",
        Hamiltonian_MaxAngularMomentum_Fe="d",
        Hamiltonian_MaxAngularMomentum_N="p",
        Hamiltonian_Filling_="Fermi",
        Hamiltonian_Filling_Temperature=fermi_temp * K_TO_HA,
        Hamiltonian_Mixer_="Broyden",
        Hamiltonian_Mixer_MixingParameter=0.05,
        Hamiltonian_ReadInitialCharges="No",
    )


def build_fe100_slab():
    # 2x2x3 bcc Fe(100) slab (12 Fe atoms), bottom layer fixed
    a = 2.866
    slab = bcc100("Fe", size=(2, 2, 3), a=a, vacuum=6.0)
    z_coords = slab.positions[:, 2]
    z_min = z_coords.min()
    fixed_idx = [i for i, z in enumerate(z_coords) if z < z_min + 0.5]
    slab.set_constraint(FixAtoms(indices=fixed_idx))
    return slab


def relax_structure(atoms: Atoms, name: str, fmax: float = 0.03, steps: int = 120):
    run_dir = WORK_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    orig = os.getcwd()
    os.chdir(run_dir)
    try:
        atoms = atoms.copy()
        atoms.calc = make_slab_calc(name, kpts=(2, 2, 1), fermi_temp=1000.0)
        opt = BFGS(atoms, logfile=str(run_dir / "opt.log"), trajectory=str(run_dir / "opt.traj"))
        opt.run(fmax=fmax, steps=steps)
        e = atoms.get_potential_energy()
        f_max = np.linalg.norm(atoms.get_forces(), axis=1).max()
        write(str(STRUCT_DIR / f"{name}.xyz"), atoms)
        write(str(STRUCT_DIR / f"{name}.traj"), atoms)
        return atoms, e, f_max
    finally:
        os.chdir(orig)


if __name__ == "__main__":
    # 1. Clean Fe(100) slab
    clean_slab = build_fe100_slab()
    print(f"Built Fe(100) 2x2x3 slab: {len(clean_slab)} atoms, cell = {clean_slab.cell.lengths()}")
    clean_opt, e_clean, f_clean = relax_structure(clean_slab, "clean_fe100", fmax=0.03)
    print(f"clean_fe100: E = {e_clean:12.6f} eV, fmax = {f_clean:.4f} eV/A")

    # Determine top Fe layer z-coordinate
    z_top = clean_opt.positions[:, 2].max()
    a = 2.866
    # Center of the 2x2 cell is (a, a)
    # 4-fold hollow sites on bcc100 (2x2) with origin at (0,0) top atom:
    # hollow sites are at (0.5a, 0.5a), (1.5a, 0.5a), (0.5a, 1.5a), (1.5a, 1.5a)
    top_fe = clean_opt.positions[clean_opt.positions[:, 2] > z_top - 0.5]
    print("Top Fe positions (x, y, z):")
    for p in top_fe:
        print(f"  {p[0]:.3f}  {p[1]:.3f}  {p[2]:.3f}")

    # Pick two adjacent hollow sites along x by shifting from top Fe atom
    x0, y0 = top_fe[0, 0], top_fe[0, 1]
    h1 = np.array([(x0 + 0.5 * a) % (2 * a), (y0 + 0.5 * a) % (2 * a), z_top + 0.8])
    h2 = np.array([(x0 + 1.5 * a) % (2 * a), (y0 + 0.5 * a) % (2 * a), z_top + 0.8])
    mid = 0.5 * (h1 + h2)
    # Make sure midpoint uses minimum image along x
    if abs(h2[0] - h1[0]) > a:
        # Place both near cell center
        cx = np.mean(clean_opt.cell.lengths()[0] / 2.0)
        cy = np.mean(clean_opt.cell.lengths()[1] / 2.0)
        # Find nearest hollow site x,y
        h1 = np.array([0.5 * a, 0.5 * a, z_top + 0.8])
        h2 = np.array([1.5 * a, 0.5 * a, z_top + 0.8])
        mid = np.array([1.0 * a, 0.5 * a, z_top + 1.5])

    # 2. Initial State (IS): N2* adsorbed horizontally above bridge between h1 and h2
    d_n2 = 1.12
    is_atoms = clean_opt.copy()
    is_atoms += Atoms(
        "N2",
        positions=[
            [mid[0] - d_n2 / 2, mid[1], z_top + 1.6],
            [mid[0] + d_n2 / 2, mid[1], z_top + 1.6],
        ],
    )
    is_opt, e_is, f_is = relax_structure(is_atoms, "IS_N2_star", fmax=0.03)
    nn_is = is_opt.get_distance(-2, -1)
    print(f"IS_N2_star : E = {e_is:12.6f} eV, fmax = {f_is:.4f} eV/A, d(N-N) = {nn_is:.4f} A")

    # 3. Final State (FS): 2N* dissociated into the two adjacent 4-fold hollow sites
    fs_atoms = clean_opt.copy()
    fs_atoms += Atoms(
        "N2",
        positions=[
            [h1[0], h1[1], z_top + 0.8],
            [h2[0], h2[1], z_top + 0.8],
        ],
    )
    fs_opt, e_fs, f_fs = relax_structure(fs_atoms, "FS_2N_star", fmax=0.03)
    nn_fs = fs_opt.get_distance(-2, -1)
    print(f"FS_2N_star : E = {e_fs:12.6f} eV, fmax = {f_fs:.4f} eV/A, d(N-N) = {nn_fs:.4f} A")

    # Gas-phase N2 energy from Step 1
    e_n2_gas = -129.643737
    e_ads = e_is - e_clean - e_n2_gas
    dE_diss = e_fs - e_is
    print("-" * 60)
    print(f"N2 adsorption energy E_ads(N2*) = {e_ads:.4f} eV ({e_ads*96.4853:.2f} kJ/mol)")
    print(f"Dissociation reaction dE (IS->FS) = {dE_diss:.4f} eV ({dE_diss*96.4853:.2f} kJ/mol)")
