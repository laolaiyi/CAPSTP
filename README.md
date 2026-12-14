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

## Running STP and CAPSTP

Run `CAPSTP.py` from the repository root. For example, to run both methods
on Set5 using LIIF as the source model:

```bash
python CAPSTP.py --gpu 0 \
  --config configs/test_attack/test-Set5-attack.yaml \
  --methods stp capstp --sources liif --start 0 --end 5 \
  --output results/set5-liif
```

| Argument | Description |
| --- | --- |
| `--gpu` | CUDA device index. |
| `--config` | Dataset and attack configuration YAML. |
| `--methods` | `stp` for STP-only, `capstp` for CAPSTP, or both as shown above. Default: `capstp`. |
| `--sources` | Source models used to generate perturbed inputs. Choices: `liif`, `lte`, `aliif`, `lmf`. All four are selected by default and are always evaluated as target models. |
| `--start`, `--end` | Zero-based image range, including start and excluding end. Set end to the dataset size for a full run. |
| `--seed` | Random seed. Default: 42. |
| `--scales` | Optional list of evaluation scales. Omit it to use the benchmark defaults. |
| `--chunk` | Number of query coordinates processed per chunk. Default: 8192. |
| `--output` | Directory for results. Use a separate directory for each configuration. |
| `--validate-only` | Check the gradient implementation without running the full evaluation. |

Perturbation budgets are configured in the YAML under `attack_setting`:
`flow_alpha` controls the spatial perturbation budget, and `alpha` controls
the additive perturbation budget used by CAPSTP.
