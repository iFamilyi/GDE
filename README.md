# GDE

This repository contains the PyTorch implementation of *More Paths, Less Drift: Generalized Drift Estimation for Class-Incremental Hashing*, accepted at **AAAI 2027**.

Hailiang Dong<sup>1</sup>, Yu Zhang<sup>1</sup>, Jiaqi Zhao<sup>1</sup>, Yong Chen<sup>1</sup>, and Dell Zhang<sup>2</sup>

<sup>1</sup> School of Computer Science, Beijing University of Posts and Telecommunications, Beijing, China<br>
<sup>2</sup> XSci, London, UK

Yong Chen is the corresponding author (<alphawolf.chen@gmail.com>).

**Generalized Drift Estimation (GDE)** addresses representation drift in class-incremental image retrieval. As the feature extractor adapts to new classes, GDE aligns historical feature statistics with the current feature space and reconstructs the query hash layer in closed form. This lets the model learn new classes without replaying past images or re-encoding existing database entries.

- **Multi-path drift estimation** combines direct cross-task projections with recursively composed historical projections to reduce accumulated alignment error.
- **Identity-anchored projection** estimates a regularized residual around the identity mapping to stabilize alignment when few current-task samples are available.
- **Subspace projection alignment** preserves consistency in the historical principal subspace while leaving orthogonal directions available for learning new classes.

The paper evaluates GDE on CIFAR-100, ImageNet-R, ImageNet-A, and FGVC-Aircraft.

## 1. Dataset Preparation

- CIFAR-224: The dataset will be downloaded automatically to `./data` on first run.
- ImageNet-A: Place the data under `./data/imagenet-a/train` and `./data/imagenet-a/test`.
- ImageNet-R: Place the data under `./data/imagenet-r/train` and `./data/imagenet-r/test`.
- FGVC-Aircraft: Place the official dataset under `./data/fgvc-aircraft-2013b/data`.

We have implemented the pre-processing datasets as follows:
- CIFAR100: will be automatically downloaded by the code.
- ImageNet-R: https://drive.google.com/file/d/1SG4TbiL8_DooekztyCVK8mPmfhMo8fkR/view?usp=sharing
- ImageNet-A: https://drive.google.com/file/d/19l52ua_vvTtttgVRziCZJjal0TPE9f2p/view?usp=sharing
- FGVC-Aircraft: https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz
## 2. Run Commands

### CIFAR-224
```bash
python main.py --config ./exps/cifar.json
```

### Aircraft
```bash
python main.py --config ./exps/aircraft.json
```

### ImageNet-A
```bash
python main.py --config ./exps/imageneta.json
```

### ImageNet-R
```bash
python main.py --config ./exps/imagenetr.json
```

## 3. Output Location

- Training logs: `./logs/`

## 4. Key Files

- [`main.py`](main.py) loads the experiment configuration and starts training.
- [`trainer.py`](trainer.py) runs training and retrieval evaluation across incremental tasks.
- [`models/model.py`](models/model.py) implements drift estimation, hash losses, and closed-form hash layer reconstruction.
- [`backbone/vit_multi_adapter.py`](backbone/vit_multi_adapter.py) defines the ViT backbone and its task-specific adapters.

## 5. Citation

If you use GDE in your research, please cite the paper.

> Hailiang Dong, Yu Zhang, Jiaqi Zhao, Yong Chen, and Dell Zhang. *More Paths, Less Drift: Generalized Drift Estimation for Class-Incremental Hashing*. AAAI 2027.
