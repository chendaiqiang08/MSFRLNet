# ASFRLNet
ASFRL Network for Sparse-view CT Reconstruction


## Overview

Sparse-view CT reduces radiation dose but yields a severely ill-posed inverse problem. We formulate reconstruction as a learnable variational model with **two complementary residual priors**:

- a sparsification-error prior, which explicitly models the residual left after sparse thresholding and recovers anatomical detail that hard sparsity would otherwise discard;
- a fidelity-residual prior, which characterizes the diverse, spatially varying errors induced by the ill-conditioned Radon operator.

Alternating minimization of this model yields an interpretable deep unfolding network, where each stage is a closed-form update with learnable parameters.

Key contributions

1. A variational formulation that treats sparsity as an **approximation** rather than a constraint, introducing an explicit, learnable sparsification-error term absent from classical MBIR and prior unfolding networks.
2. A closed-form alternating update scheme with a **sparse residual learning module (SRLM)** and a **fidelity residual learning module (FRLM)**, each with a clear variational interpretation.
3. Consistent gains in PSNR, SSIM and RMSE across $N_v = 60, 90, 120, 180$, with the largest gain of 3 dB at the most severe undersampling ($N_v = 60$) — where the null space of the Radon operator is largest.

---

## Installation

```bash
git clone https://github.com/<your-username>/ASFRNet.git
cd ASFRNet
conda create -n asfrnet python=3.9 -y
conda activate asfrnet
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install numpy scipy odl h5py tqdm scikit-image
```

Verified with Python 3.9, PyTorch 2.1, CUDA 11.8. CPU-only execution is supported but slow.

---

## Dataset preparation

Experiments use the **2016 NIH-AAPM-Mayo Clinic Low Dose CT Grand Challenge** dataset (120 kVp, 235 effective mAs, 1 mm slice thickness). We randomly select 1600 slices from 34 patients: 1000 for training, 100 for validation, and 500 from held-out patients for testing.

1. Download the dataset from [the official challenge page](https://www.aapm.org/GrandChallenge/LowDoseCT/) (access requires registration).
2. Convert DICOM slices to `.npy` at $512 \times 512$ resolution.
3. Place the files as follows:

```
data/AAPM/
  train/   # 1000 slices
  val/     # 100 slices
  test/    # 500 slices (unseen patients)
```

1. Fan-beam sinograms are simulated with the differentiable operator in [ODL](https://odl.readthedocs.io/). Sparse views are uniformly sampled over $360^\circ$ at $N_v \in \{60, 90, 120, 180\}$. Poisson noise ($5\times10^6$ incident photons) and electronic Gaussian noise (5% std.) are added. The full-view reconstruction serves as ground truth; FBP from undersampled data is the network input $x^0$.

> If you cannot redistribute the AAPM dataset, do **not** include it in the repository. Provide only the conversion script and the expected directory layout.

---

## Usage

All hyperparameters are in `config.py`.

### Training

```bash
python main.py --mode train --views 60 --epochs 100 --batch_size 4
```

### Evaluation

```bash
python main.py --mode test --views 60 --ckpt ./checkpoints/asfrnet_60.pth
```

### Reproducing all sparse-view settings

```bash
for v in 60 90 120 180; do
  python main.py --mode train --views $v
  python main.py --mode test  --views $v
done
```

---

