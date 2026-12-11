import torch
import numpy as np
from ase.io import read
from ase import Atoms
import math
from genbop.utils.preprocess import create_datasets
from torch_geometric.loader import DataLoader
from genbop.modules.cutoff import PolynomialCutoff, TanhCutoff
from genbop.modules.twobody import MorseEnergy, CoulumbAsymmetricMorseEnergy
from genbop.modules.radial import ExpBasis
from genbop.modules.reference import ReferenceStructureContainer, get_refstructure
from genbop.utils.atomicdataset import AtomicInMemoryDataset
from genbop.utils.atomicdata import AtomicData
from genbop.representation.genbop_representation import GenBOP
from genbop.utils.trainer import Trainer
from genbop.modules.output import InversePowOutput
from genbop.modules.angular import AngularComponent, AngularCoupling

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


pytorch_total_params = sum(p.numel() for p in model.parameters())

print(pytorch_total_params)

create_datasets("train_300K.xyz","tmp3bpa",6.0)
create_datasets("test_300K.xyz","tmp3bpa_300k",6.0)
create_datasets("test_600K.xyz","tmp3bpa_600k",6.0)
create_datasets("test_1200K.xyz","tmp3bpa_1200k",6.0)
create_datasets("test_dih.xyz","tmp3bpa_dih",6.0)

train_loader = DataLoader(AtomicInMemoryDataset('tmp3bpa'), batch_size=2, shuffle=True)
valid_300k_loader = DataLoader(AtomicInMemoryDataset('tmp3bpa_300k'), batch_size=30, shuffle=False)
valid_600k_loader = DataLoader(AtomicInMemoryDataset('tmp3bpa_600k'), batch_size=30, shuffle=False)
valid_1200k_loader = DataLoader(AtomicInMemoryDataset('tmp3bpa_1200k'), batch_size=30, shuffle=False)
valid_dih_loader = DataLoader(AtomicInMemoryDataset('tmp3bpa_dih'), batch_size=30, shuffle=False)

valid_args = {
    'labels': ['Valid 300 K', 'Valid 600 K', 'Valid 1200 K', 'Valid Dihedral'],
    'loaders': [valid_300k_loader,valid_600k_loader,valid_1200k_loader,valid_dih_loader],
    'intervals': [20,20,20,20]
}


pytorch_total_params = sum(p.numel() for p in model.parameters())
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, betas=(0.9, 0.999), weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=50, factor=0.8)
trainer = Trainer(model,optimizer,rho=0.1,angular_reg_weight=0.0,output_reg_weight=0.0,exponent_reg_weight=0.0,log_file='results.log',scheduler=scheduler)

with open(trainer.log_file, 'w') as f:
    f.write('Device: '+str(device) + '\n')
    f.write('Number of parameters: '+str(pytorch_total_params) + '\n')

trainer.run(nepoch=8000,train_loader=train_loader,device=device,valid_args=valid_args,filename_best='model_best1.pth',stop_lr=1e-4)
torch.save(model.state_dict(), 'model_final1.pth')

trainer.rho = 10
trainer.optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-3)
trainer.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(trainer.optimizer, 'min', patience=50, factor=0.8)
trainer.run(nepoch=8000,train_loader=train_loader,device=device,valid_args=valid_args,filename_best='model_best2.pth',stop_lr=1e-5)
torch.save(model.state_dict(), 'model_final2.pth')

trainer.rho = 1000
trainer.optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=1e-3)
trainer.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(trainer.optimizer, 'min', patience=50, factor=0.8)
trainer.run(nepoch=8000,train_loader=train_loader,device=device,valid_args=valid_args,filename_best='model_best3.pth',stop_lr=1e-6)
torch.save(model.state_dict(), 'model_final3.pth')