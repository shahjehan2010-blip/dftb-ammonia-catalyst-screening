"""Step 1: Verify DFTB+ setup and compute gas-phase ammonia synthesis thermodynamics."""
import os
from pathlib import Path
from ase.build import molecule, bcc100, bcc110
from ase.calculators.dftb import Dftb
from ase.optimize import BFGS

BASE_DIR = Path("/home/antigravity/ammonia_dftb")
DFTB_BIN_DIR = str(BASE_DIR / "opt/dftbplus-24.1.x86_64-linux/bin")
SKF_DIR = str(BASE_DIR / "skf_fe_n_h") + "/"
WORK_DIR = BASE_DIR / "work/step1_gas"
WORK_DIR.mkdir(parents=True, exist_ok=True)

os.environ["PATH"] = f"{DFTB_BIN_DIR}:{os.environ.get('PATH', '')}"
os.environ["DFTB_PREFIX"] = SKF_DIR


def make_calc(label: str, kpts=None, fermi_temp=300.0):
    kwargs = dict(
        label=label,
        Hamiltonian_SCC="Yes",
        Hamiltonian_SCCTolerance=1e-7,
        Hamiltonian_MaxSCCIterations=200,
        Hamiltonian_SlaterKosterFiles_Prefix=SKF_DIR,
        Hamiltonian_MaxAngularMomentum_="",
        Hamiltonian_MaxAngularMomentum_H="s",
        Hamiltonian_MaxAngularMomentum_N="p",
        Hamiltonian_Filling_="Fermi",
        Hamiltonian_Filling_Temperature=fermi_temp * 3.166811563e-6,  # K -> Hartree
        Hamiltonian_Mixer_="Broyden",
        Hamiltonian_Mixer_MixingParameter=0.1,
    )
    if kpts is not None:
        kwargs["kpts"] = kpts
    return Dftb(**kwargs)


def relax_molecule(name: str):
    mol_dir = WORK_DIR / name
    mol_dir.mkdir(parents=True, exist_ok=True)
    orig = os.getcwd()
    os.chdir(mol_dir)
    try:
        atoms = molecule(name)
        atoms.center(vacuum=8.0)
        atoms.calc = make_calc(name, fermi_temp=300.0)
        opt = BFGS(atoms, logfile=str(mol_dir / "opt.log"))
        opt.run(fmax=0.01)
        e = atoms.get_potential_energy()
        return atoms, e
    finally:
        os.chdir(orig)


if __name__ == "__main__":
    results = {}
    for name in ["N2", "H2", "NH3"]:
        atoms, e = relax_molecule(name)
        results[name] = (atoms, e)
        print(f"{name:4s}: E = {e:12.6f} eV")
        if name == "N2":
            print(f"      N-N bond length = {atoms.get_distance(0, 1):.4f} A (exp: 1.098 A)")
        elif name == "H2":
            print(f"      H-H bond length = {atoms.get_distance(0, 1):.4f} A (exp: 0.741 A)")
        elif name == "NH3":
            print(f"      N-H bond length = {atoms.get_distance(0, 1):.4f} A (exp: 1.012 A)")
            print(f"      H-N-H angle     = {atoms.get_angle(1, 0, 2):.2f} deg (exp: 106.7 deg)")

    dE_eV = 2 * results["NH3"][1] - results["N2"][1] - 3 * results["H2"][1]
    dE_kJ = dE_eV * 96.4853
    print("-" * 60)
    print(f"Overall reaction: N2 + 3 H2 -> 2 NH3")
    print(f"DFTB+ (mio-1-1) dE = {dE_eV:.4f} eV ({dE_kJ:.2f} kJ/mol)")
    print(f"DFTB+ dE per NH3   = {dE_eV/2:.4f} eV ({dE_kJ/2:.2f} kJ/mol)")
    print(f"Exp. dH(298 K)     ~ -0.958 eV (-92.4 kJ/mol, -46.2 kJ/mol per NH3)")
