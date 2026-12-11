import torch
import numpy as np
from ase.io import read
from ase import Atoms
import math
from torch_geometric.loader import DataLoader
from genbop.utils.preprocess import create_datasets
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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(device)

""" common parameters """
cutoff = 5.5
n_rbf = 12
l_max = 6
zs = [6]
nelem = len(zs)
atomic_energy = [-0.16027818]
embedding_dim = 1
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
    body_order = 3,
    embedding_dim = embedding_dim,
)

twobody = CoulumbAsymmetricMorseEnergy(int(nelem*(nelem+1)/2))

#print(angular_coupling.n_basis)

output = InversePowOutput(
    input_dicts = angular_coupling.n_basis_dict,
    zeta_size = 256,
    nelem = nelem,
    embedding_dim = embedding_dim,
    hidden_dimensions = [12],
    max_eta = 12,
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

create_datasets("C_dataset.xyz","tmpcarbon",5.5)

train_loader = DataLoader(AtomicInMemoryDataset('tmpcarbon'), batch_size=16, shuffle=True)


pytorch_total_params = sum(p.numel() for p in model.parameters())
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=40, factor=0.6)
trainer = Trainer(model,optimizer,rho=1,log_file='results.log',scheduler=scheduler)

with open(trainer.log_file, 'w') as f:
    f.write('Device: '+str(device) + '\n')
    f.write('Number of parameters: '+str(pytorch_total_params) + '\n')

trainer.run(nepoch=8000,train_loader=train_loader,device=device,filename_best='model_best1.pth',stop_lr=1e-5)
torch.save(model.state_dict(), 'model_final1.pth')

trainer.rho = 10
trainer.optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=1e-3)
trainer.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(trainer.optimizer, 'min', patience=40, factor=0.6)
trainer.run(nepoch=8000,train_loader=train_loader,device=device,filename_best='model_best2.pth',stop_lr=1e-6)
torch.save(model.state_dict(), 'model_final2.pth')