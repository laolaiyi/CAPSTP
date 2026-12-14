# CAPSTP

Code for **From Individual to Joint Perturbations: Investigating the
Adversarial Vulnerability of Implicit Neural Representation-Based
Arbitrary-Scale Super-Resolution Models**.

This work studies the effect of spatial transformation perturbations on
arbitrary-scale super-resolution models and introduces CAPSTP, which combines
additive and spatial perturbations using a learnable pixel-wise fusion map.
The repository provides both STP-only and CAPSTP implementations.

## Environment

Use Linux with an NVIDIA GPU and install a CUDA-compatible PyTorch and
torchvision pair. From the repository root, install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

## Pretrained Weights

Download the LIIF, LTE, A-LIIF, and LMF checkpoints used in the experiments and
place them in `pre-models/`. The loader expects these filenames:

- LIIF: `edsr-baseline-liif.pth`
- LTE: `edsr-baseline-lte.pth`
- A-LIIF: `edsr-baseline-aliif.pth`
- LMF: `edsr-b_lm-liif.pth`

## Datasets

Download Set5, Set14, B100 (BSD100), and Urban100. Place each dataset in the
location specified by `test_dataset.dataset.args.root_path` in its YAML file
under `configs/test_attack/`, or update that field to point to your local files.

## Run

```bash
bash run_capstp.sh 0 capstp
bash run_capstp.sh 0 stp
```

The first argument selects the GPU. Each command runs the selected mode on
all four datasets and saves results by mode and dataset. To test one image:

```bash
python CAPSTP.py --gpu 0 \
  --config configs/test_attack/test-Set5-attack.yaml \
  --methods capstp --sources liif --start 0 --end 1 \
  --seed 20261019 --scales 4 --output results/smoke
```

Use `--methods stp` to run STP only or `--methods stp capstp` to run both.
Use a separate output directory for each configuration.
