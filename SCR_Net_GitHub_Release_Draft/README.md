# SCR-Net: Structure-Aware Context Restoration for Electrical Borehole Images with Missing Data

**Status: pre-publication release draft.** This repository package was organized
from the authors' `AOTFDT2` source archive. Please complete the release checklist
before making it public or citing it in a manuscript. The package has been
checked for Python syntax, **not** validated by end-to-end training or inference.

## Overview

The supplied generator implementation is located at `src/model/aotgan.py`.
It includes components corresponding to:

- **DRFR:** dynamic receptive-field reasoning (the `AOTBlock` and
  `RegionAnalyzer` / `DynamicRateGenerator` implementations).
- **BiFPEM:** bidirectional multi-scale feature pyramid enhancement
  (`BiFPEM`).
- **HCT:** hierarchical contextual transformer (`HierarchicalTransformer`).

Training, testing, and evaluation scripts are included under `src/`.
The original codebase retains filenames and CLI conventions inherited
from AOT-GAN, including `aotgan.py` and the `--model aotgan` default.

## Installation

The supplied environment specification is `environment.yml` and reflects
the authors' original environment (Python 3.8, PyTorch 1.8.1, CUDA 10.2).
Compatibility with newer hardware or Python/PyTorch versions has **not**
been verified.

```bash
conda env create -f environment.yml
conda activate inpainting
```

## Data

No training/test dataset is included in this archive. Supply images and masks
in directories accessible to the scripts, and document the dataset split,
mask generation and preprocessing used for the reported experiments.
See [docs/DATA_AND_REPRODUCIBILITY.md](docs/DATA_AND_REPRODUCIBILITY.md).

## Training

Run commands from the `src/` directory because imports use its relative path:

```bash
cd src
python train.py --dir_image /path/to/train/images \
  --dir_mask /path/to/train/masks --mask_type pconv \
  --image_size 256 --model aotgan
```

This command is an **entry-point example**, not a verified reproduction of
the published results. The `pconv` option expects mask files compatible
with the data loader. See `src/utils/option.py` for all arguments.

## Inference

Inference requires a compatible trained generator checkpoint and CUDA.
With images and corresponding mask files:

```bash
cd src
python test.py --pre_train /path/to/generator.pt \
  --dir_image /path/to/test/images --dir_mask /path/to/test/masks \
  --mask_type pconv --image_size 256 --outputs ../outputs
```

## Evaluation

The provided scripts include `src/eval.py` and `evaluate_metrics.py`.
For example, the latter evaluates PSNR and SSIM against same-named images:

```bash
python evaluate_metrics.py --help
```

**Important:** The submitted archive does not include the diffusion-teacher
pseudo-label generation pipeline, an LPIPS evaluation implementation,
pretrained model weights, or the EILIR-D image pairs. These materials
and exact reproduction instructions must be supplied or clearly documented
before the repository is described as fully reproducible.

## Acknowledgment and licensing

The supplied project is derived from
[AOT-GAN for Inpainting](https://github.com/researchmm/AOT-GAN-for-Inpainting)
(Zeng et al., *Aggregated Contextual Transformations for High-Resolution
Image Inpainting*, arXiv:2104.01431). The original archive contains an
Apache License 2.0 file and an upstream copyright notice; both are
preserved. See `LICENSE` and
[docs/UPSTREAM_AOTGAN_README.md](docs/UPSTREAM_AOTGAN_README.md).

## Release checklist

See [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md).
