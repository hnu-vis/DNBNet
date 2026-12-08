# Rethinking Irregular Time Series Forecasting from the Perspective of Basis Functions

Official PyTorch implementation of **DNBNet (Debiased Neural Basis Function Network)**.


## Overview

<img width="1025" height="540" alt="image" src="https://github.com/user-attachments/assets/5df98016-9029-47f9-a9d1-a109bf631533" />


DNBNet revisits irregular multivariate time series forecasting from the perspective of temporal basis functions. Nonuniform timestamp sampling can bias conventional basis-response estimates, while predefined basis functions may limit adaptability. DNBNet combines:

- **Density correction:** inverse-density weighting based on kernel density estimation (KDE).
- **Learnable neural basis functions:** flexible temporal functions learned from data.
- **Multi-scale response extraction:** masked average pooling and mass-aware fusion across scales.
- **Dual-branch prediction:** a feature decoder and a basis-function prediction branch.


## Installation

We recommend Linux (or WSL), Python 3.10+, and a CUDA-compatible GPU. The dependencies include PyTorch 2.1+ and PyTorch Geometric 2.4+.

```bash
git clone https://github.com/hnu-vis/DNBNet.git
cd DNBNet

conda create -n dnbnet python=3.10 -y
conda activate dnbnet
pip install -r requirements.txt
```

Install a PyTorch build compatible with your CUDA environment. The provided experiment scripts use Bash.

## Datasets

The current release includes dataset adapters and DNBNet scripts for the following four datasets:

| Dataset | Name in code | Data location |
| --- | --- | --- |
| HumanActivity | `HumanActivity` | `data/datasets/HumanActivity/` |
| StudentLife | `StudentLife` | `data/datasets/StudentLife/` |
| PhysioNet 2012 | `P12` | `data/tsdm_cache/` |
| USHCN | `USHCN` | `data/tsdm_cache/` |

Dataset paths are configured in [`scripts/globals.sh`](scripts/globals.sh). Processed data and caches are included under `data/`.

**MIMIC:** access is subject to the dataset provider's requirements. The current release does not include the MIMIC data or a complete DNBNet adapter and experiment script for it.

## Running DNBNet

Run a dataset-specific script from the repository root:

```bash
# HumanActivity
bash scripts/DNBNet/HumanActivity.sh

# PhysioNet 2012
bash scripts/DNBNet/P12.sh

# StudentLife
bash scripts/DNBNet/StudentLife.sh

# USHCN
bash scripts/DNBNet/USHCN.sh
```

Each script configures the dataset, forecasting horizon, and model hyperparameters, then launches training, validation, and testing through `main.py`. Adjust the arguments in the corresponding script for your experiment.

Key DNBNet arguments:

| Argument | Description |
| --- | --- |
| `--dnbnet_num_basis` | Number of neural basis functions |
| `--dnbnet_te_dim` | Dimension of the time embedding |
| `--dnbnet_avgpool_window_sizes` | Pooling window sizes, measured in sequence positions |
| `--dnbnet_avgpool_strides` | Corresponding pooling strides |
| `--train_epochs` | Maximum number of training epochs |
| `--itr` | Number of training runs with different random seeds |

Additional options are defined in `utils/ExpConfigs.py`. Baseline scripts are provided in the other subdirectories of `scripts/`.


## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{li2027dnbnet,
  title     = {Rethinking Irregular Time Series Forecasting from the Perspective of Basis Functions},
  author    = {Li, Rongwen and Chen, Changjian},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgments

Our experiment framework builds on [PyOmniTS](https://github.com/Ladbaby/PyOmniTS). We thank its authors and the authors of the baseline implementations and datasets.

