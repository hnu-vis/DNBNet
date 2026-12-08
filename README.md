# Rethinking Irregular Time Series Forecasting from the Perspective of Basis Functions



This is the official implementation of the AAAI'27 paper titled [**"Rethinking Irregular Time Series Forecasting from the Perspective of Basis Functions"**]([https://www.arxiv.org/abs/2508.01971](https://arxiv.org/abs/2608.17284))
"



## Overview

<img width="1025" height="540" alt="image" src="https://github.com/user-attachments/assets/5df98016-9029-47f9-a9d1-a109bf631533" />


DNBNet revisits irregular multivariate time series forecasting from the perspective of temporal basis functions. Nonuniform timestamp sampling can bias conventional basis-response estimates, while predefined basis functions may limit adaptability. Therefore, DNBNet mainly combines:

- **Density correction:** inverse-density weighting based on kernel density estimation (KDE).
- **Learnable neural basis functions:** flexible temporal basis functions learned from data.


## Installation

You can quickly download by:

```bash
git clone https://github.com/hnu-vis/DNBNet.git
cd DNBNet

conda create -n dnbnet python=3.10 -y
conda activate dnbnet
pip install -r requirements.txt
```


## Running

You can quickly run by:

```bash
bash scripts/DNBNet/<dataset>.sh
```


## Citation

You can cite our work by:

```bibtex
@inproceedings{li2027dnbnet,
  title     = {Rethinking Irregular Time Series Forecasting from the Perspective of Basis Functions},
  author    = {Li, Rongwen and Chen, Changjian},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgments

Our experiment framework builds on [PyOmniTS](https://github.com/Ladbaby/PyOmniTS). 

