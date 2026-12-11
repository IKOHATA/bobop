import time
import math
import numpy as np
from ase.io import read
import glob
import os
from ase.io.vasp import read_vasp_out
from ase.io.lammpsdata import write_lammps_data
import torch
from torch_geometric.loader import DataLoader
from genbop.modules.cutoff import PolynomialCutoff, TanhCutoff
from genbop.modules.twobody import MorseEnergy, CoulumbAsymmetricMorseEnergy
from genbop.modules.radial import ExpBasis
from genbop.modules.reference import ReferenceStructureContainer, get_refstructure
from genbop.utils.atomicdataset import AtomicInMemoryDataset
from genbop.utils.atomicdata import AtomicData
from genbop.utils.trainer import Trainer
from genbop.modules.angular import AngularComponent, AngularCoupling
from genbop.representation.genbop_representation import GenBOP
from genbop.modules.output import InversePowOutput
from genbop.calculators.genbop_calculator import GenBOPCalculator

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(device)

""" common parameters """
cutoff = 5.5
n_rbf = 6
l_max = 4
zs = [1,6,7,8]
nelem = len(zs)
atomic_energy = [-13.587222780835477,-1029.4889999855063,-1484.9814568572233,-2041.9816003861047]
reference_mode = 'atom'
""" """

if reference_mode == 'structure':
    structures = get_refstructure(dataset_filename,zs)
    refcontainer = ReferenceStructureContainer(structures,nelem,cutoff)

cutoff_radial = TanhCutoff(cutoff, requires_grad=False)
cutoff_radial.Bc.fill_(1.0)
cutoff_twobody = TanhCutoff(cutoff, requires_grad=True)
radial_basis = ExpBasis(1,cutoff,trainable=False)
angular_basis = AngularComponent(l_max=l_max)
angular_coupling = AngularCoupling(
    l_max = l_max,
    lxlylz_list = angular_basis.get_lxlylz_list(),
    n_rbf = n_rbf,
    nelem = nelem,
    body_order = 4,
    embedding_dim = 8,
    #l_max_list = [4,4,2],
)

twobody = CoulumbAsymmetricMorseEnergy(int(nelem*(nelem+1)/2))

output = InversePowOutput(
    input_dicts = angular_coupling.n_basis_dict,
    zeta_size = 32,
    nelem = nelem,
    embedding_dim = 8,
    hidden_dimensions = [36,36],
    max_eta = 1.05,
)

if reference_mode == 'structure':

    model = GenBOP(
        zs = zs,
        cutoff_distance = cutoff,
        radial_basis = radial_basis,
        angular_basis = angular_basis,
        angular_coupling = angular_coupling,
        cutoff_twobody = cutoff_twobody,
        cutoff_radial = cutoff_radial,
        twobody = twobody,
        output = output,
        reference_mode = reference_mode,
        reference_structure = refcontainer,
    ).to(device)

elif reference_mode == 'atom':

    model = GenBOP(
        zs = zs,
        cutoff_distance = cutoff,
        radial_basis = radial_basis,
        angular_basis = angular_basis,
        angular_coupling = angular_coupling,
        cutoff_twobody = cutoff_twobody,
        cutoff_radial = cutoff_radial,
        twobody = twobody,
        output = output,
        reference_mode = reference_mode,
        reference_atomic_energy = atomic_energy,
    ).to(device)


calculator = GenBOPCalculator(
    model=model,
    model_path='model_final3.pth',
    cutoff=5.5,
    device=device
)

filenames = ["test_300K.xyz","test_600K.xyz","test_1200K.xyz","test_dih.xyz"]

for filename in filenames:

    print(filename)

    structures = read(filename, index=':')

    energy_dft_list = []
    energy_model_list = []

    force_dft_list = []
    force_model_list = []

    for count, atoms in enumerate(structures,1):

        # -----------------------------
        # DFT values stored in xyz
        # -----------------------------
        energy_dft = atoms.get_potential_energy()
        force_dft = atoms.get_forces()

        natoms = len(atoms)

        # -----------------------------
        # GenBOP prediction
        # -----------------------------
        atoms.calc = calculator

        energy_model = atoms.get_potential_energy()
        force_model = atoms.get_forces()

        # energy per atom
        energy_dft_list.append(energy_dft / natoms)
        energy_model_list.append(energy_model / natoms)

        # flatten all Cartesian force components
        force_dft_list.append(force_dft.reshape(-1))
        force_model_list.append(force_model.reshape(-1))


    # ============================================================
    # Convert to numpy arrays
    # ============================================================

    energy_dft = np.array(energy_dft_list)
    energy_model = np.array(energy_model_list)

    force_dft = np.concatenate(force_dft_list)
    force_model = np.concatenate(force_model_list)


    # ============================================================
    # Errors
    # ============================================================

    energy_rmse = np.sqrt(np.mean((energy_model - energy_dft)**2))
    energy_mae = np.mean(np.abs(energy_model - energy_dft))

    force_rmse = np.sqrt(np.mean((force_model - force_dft)**2))
    force_mae = np.mean(np.abs(force_model - force_dft))

    print(f"Energy RMSE: {energy_rmse:.6f} eV/atom")
    print(f"Energy MAE : {energy_mae:.6f} eV/atom")

    print(f"Force RMSE : {force_rmse:.6f} eV/Ang")
    print(f"Force MAE  : {force_mae:.6f} eV/Ang")

