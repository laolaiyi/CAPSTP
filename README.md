# CAPSTP

## Setup

Use Linux and a CUDA-compatible PyTorch/torchvision pair. Install the remaining
dependencies with `python -m pip install -r requirements.txt`.

Place the four original checkpoints under `pre-models/`:
`edsr-baseline-liif.pth`, `edsr-baseline-lte.pth`,
`edsr-baseline-aliif.pth`, and `edsr-b_lm-liif.pth`.

Set5, Set14, and B100 read existing images from
`load/benchmark/<dataset>/LR_bicubic/X4/`. Urban100 reads
`load/benchmark/Urban100/HR/` and constructs x8 LR inputs at load time.
To use other locations, edit the dataset root in `configs/test_attack/`.

## Run

```bash
bash run_capstp.sh 0 capstp
bash run_capstp.sh 0 stp
```

The first argument selects the GPU. Each command evaluates all four datasets
and all four source and target models at nine scales. Results are separated
by mode and dataset. To test one image:

```bash
python experiments/pgd_components/run.py --gpu 0 \
  --config configs/test_attack/test-Set5-attack.yaml \
  --methods capstp --sources liif --start 0 --end 1 \
  --seed 20261019 --scales 4 --output results/smoke
```

Use `--methods stp` to run STP only or `--methods stp capstp` to run both.
Use a separate output directory for each configuration.
