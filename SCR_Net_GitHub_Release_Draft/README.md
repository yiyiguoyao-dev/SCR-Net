# SCR-Net: Structure-Aware Context Restoration for Electrical Borehole Images with Missing Data

This repository contains the implementation of **SCR-Net**, a deep learning
framework for restoring missing regions in electrical borehole images. The
method integrates adaptive local context modeling, multi-scale feature fusion,
and hierarchical contextual representations.

## Method

The SCR-Net implementation includes three main components:

- **Dynamic Receptive Field Reasoning (DRFR):** adaptive contextual feature
  aggregation, implemented through `AOTBlock`, `RegionAnalyzer`, and
  `DynamicRateGenerator`.
- **Bidirectional Feature Pyramid Enhancement Module (BiFPEM):**
  multi-scale feature interaction and fusion.
- **Hierarchical Context Transformer (HCT):**
  contextual feature modeling across multiple resolutions.

The generator is implemented in `src/model/aotgan.py`. The region analysis
components are defined in `src/model/region_analyzer.py`.

## Repository structure

```text
SCR-Net/
├── src/
│   ├── model/             # Network architecture
│   ├── data/              # Data loading and masks
│   ├── loss/              # Loss functions
│   ├── metric/            # Evaluation components
│   ├── train.py           # Training entry point
│   ├── test.py            # Inference entry point
│   └── eval.py            # Evaluation entry point
├── docs/                  # Data notes and upstream attribution
├── evaluate_metrics.py    # PSNR and SSIM evaluation
├── environment.yml        # Conda environment
├── pyproject.toml
└── LICENSE
```

## Environment

The supplied Conda environment specifies Python 3.8, PyTorch 1.8.1, and
CUDA 10.2.

```bash
conda env create -f environment.yml
conda activate inpainting
```

## Training

Prepare the training images and masks, then run the training entry point
from the `src` directory:

```bash
cd src
python train.py --dir_image /path/to/train/images \
  --dir_mask /path/to/train/masks \
  --mask_type pconv --image_size 256 --model aotgan
```

The `aotgan` command-line model name is retained for compatibility with
the existing implementation. Additional settings are available in
`src/utils/option.py`.

## Inference

Provide a trained generator checkpoint, test images, and corresponding
masks:

```bash
cd src
python test.py --pre_train /path/to/generator.pt \
  --dir_image /path/to/test/images \
  --dir_mask /path/to/test/masks \
  --mask_type pconv --image_size 256 --outputs ../outputs
```

The inference script uses CUDA.

## Evaluation

The repository includes evaluation utilities in `src/eval.py`,
`src/metric/`, and `evaluate_metrics.py`. To compute PSNR and SSIM for
corresponding reference and restored images:

```bash
python evaluate_metrics.py \
  --original /path/to/reference/images \
  --reconstructed /path/to/restored/images
```

## Data and resources

The EILIR-D image data and trained model checkpoints are not included in
this repository. Data access and additional information about the
evaluation workflow are described in
[docs/DATA_AND_REPRODUCIBILITY.md](docs/DATA_AND_REPRODUCIBILITY.md).

## Acknowledgments and license

This implementation builds on
[AOT-GAN for Inpainting](https://github.com/researchmm/AOT-GAN-for-Inpainting),
associated with *Aggregated Contextual Transformations for High-Resolution
Image Inpainting* (Zeng et al., arXiv:2104.01431).
The upstream attribution and Apache License 2.0 are retained in
[LICENSE](LICENSE) and
[docs/UPSTREAM_AOTGAN_README.md](docs/UPSTREAM_AOTGAN_README.md).
