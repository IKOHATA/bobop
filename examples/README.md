# BOBOP Examples

This directory contains example applications of BOBOP to molecular and
material systems.

## 3BPA

The `3BPA/` directory provides an example of training and evaluating
BOBOP for the 3BPA molecular system.

The model is trained using configurations sampled at 300 K and evaluated
on configurations at different temperatures as well as along dihedral
scans.

### Dataset

-   `train_300K.xyz` --- training dataset sampled at 300 K
-   `test_300K.xyz` --- test dataset sampled at 300 K
-   `test_600K.xyz` --- test dataset sampled at 600 K
-   `test_1200K.xyz` --- test dataset sampled at 1200 K
-   `test_dih.xyz` --- test dataset for dihedral configurations

### Scripts

-   `train.py` --- trains the BOBOP model
-   `test.py` --- evaluates trained models on the test datasets

### Model checkpoints

-   `model_best1.pth`
-   `model_best2.pth`
-   `model_best3.pth`
-   `model_final1.pth`
-   `model_final2.pth`
-   `model_final3.pth`

To train the model, run

``` bash
cd 3BPA
python train.py
```

To evaluate the trained models, run

``` bash
python test.py
```

### Reference

The 3BPA dataset used in this example is from:

D. P. Kovács, C. van der Oord, J. Kucera, A. E. A. Allen, D. J. Cole, C.
Ortner, and G. Csányi,\
["Linear Atomic Cluster Expansion Force Fields for Organic Molecules:
Beyond RMSE"](https://doi.org/10.1021/acs.jctc.1c00647),\
*J. Chem. Theory Comput.* **17**, 7696--7711 (2021).

## Carbon

The `carbon/` directory provides an example of training and evaluating
BOBOP for carbon systems.

### Dataset

-   `C_dataset.xyz` --- carbon structures with reference energies and
    forces

### Scripts

-   `train.py` --- trains the BOBOP model
-   `test.py` --- evaluates trained models against the reference data

### Model checkpoints

-   `model_best1.pth`
-   `model_best2.pth`

To train the model, run

``` bash
cd carbon
python train.py
```

To evaluate the trained models, run

``` bash
python test.py
```

### Reference

The carbon dataset used in this example is from:

M. Qamar, M. Mrovec, Y. Lysogorskiy, A. Bochkarev, and R. Drautz,\
["Atomic Cluster Expansion for Quantum-Accurate Large-Scale Simulations
of Carbon"](https://doi.org/10.1021/acs.jctc.2c01149),\
*J. Chem. Theory Comput.* **19**, 5151--5167 (2023).
