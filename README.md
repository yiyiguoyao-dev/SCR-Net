# SCR-Net: Structure-Aware Context Restoration for Electrical Borehole Images with Missing Data

Source code for SCR-Net, including training, inference, evaluation, and diffusion-teacher setup.

## Network architecture

<p align="center"><img src="docs/fig2.png" alt="SCR-Net teacher–student network architecture" width="100%"></p>

*Overview of SCR-Net: diffusion-based pseudo-label generation and the structure-aware student restoration network (DRFR, BiFPEM and HCT).*

## Visual results on EILIR-D samples

Representative paired static and dynamic electrical borehole images from the EILIR-D dataset, together with their corresponding SCR-Net restoration results, are provided in the [examples/images](examples/images/) directory.

| Sample | Static original | Static restoration | Dynamic original | Dynamic restoration |
|:---:|:---:|:---:|:---:|:---:|
| 001 | <img src="examples/images/static_001_original.png" width="200" alt="Static original 001"> | <img src="examples/images/static_001_restored.png" width="200" alt="Static restored 001"> | <img src="examples/images/dynamic_001_original.png" width="200" alt="Dynamic original 001"> | <img src="examples/images/dynamic_001_restored.png" width="200" alt="Dynamic restored 001"> |
| 002 | <img src="examples/images/static_002_original.png" width="200" alt="Static original 002"> | <img src="examples/images/static_002_restored.png" width="200" alt="Static restored 002"> | <img src="examples/images/dynamic_002_original.png" width="200" alt="Dynamic original 002"> | <img src="examples/images/dynamic_002_restored.png" width="200" alt="Dynamic restored 002"> |
| 003 | <img src="examples/images/static_003_original.png" width="200" alt="Static original 003"> | <img src="examples/images/static_003_restored.png" width="200" alt="Static restored 003"> | <img src="examples/images/dynamic_003_original.png" width="200" alt="Dynamic original 003"> | <img src="examples/images/dynamic_003_restored.png" width="200" alt="Dynamic restored 003"> |
| 004 | <img src="examples/images/static_004_original.png" width="200" alt="Static original 004"> | <img src="examples/images/static_004_restored.png" width="200" alt="Static restored 004"> | <img src="examples/images/dynamic_004_original.png" width="200" alt="Dynamic original 004"> | <img src="examples/images/dynamic_004_restored.png" width="200" alt="Dynamic restored 004"> |
| 005 | <img src="examples/images/static_005_original.png" width="200" alt="Static original 005"> | <img src="examples/images/static_005_restored.png" width="200" alt="Static restored 005"> | <img src="examples/images/dynamic_005_original.png" width="200" alt="Dynamic original 005"> | <img src="examples/images/dynamic_005_restored.png" width="200" alt="Dynamic restored 005"> |

## 1. Prerequisites

The manuscript reports Ubuntu 20.04.6, Python 3.8.20, PyTorch 2.1.0, NVIDIA RTX 4090D, and 256x256 images. Install a CUDA-compatible PyTorch 2.1.0 environment and then the project dependencies. The environment configuration is a reference and may require platform-specific adjustment.

```bash
python -m pip install -r requirements_scrnet.txt
# Optional model-shape check (requires torch/torchvision):
python scripts/smoke_test_model.py
```

## 2. Dataset preparation

EILIR-D contains **390 paired static/dynamic image pairs** (780 images). The manuscript specifies **312 training pairs, 39 validation pairs, and 39 test pairs**. See [Dataset and preparation](docs/DATASET.md) for the required data format and preparation workflow.

To organize paired images using a split manifest:

```bash
python scripts/prepare_pairs.py --manifest /path/to/split_manifest.csv --output /path/to/scrnet_prepared
```

The script organizes images into `train/`, `val/`, and `test/`, each with `static/` and `dynamic/` subdirectories.

## 3. Generate pseudo-complete labels with the diffusion teacher

The teacher implementation and `teacher_model/download.sh` are taken from [FPEM-GAN](https://github.com/ZZY19980203/FPEM-GAN). The script retrieves pretrained diffusion-teacher files from upstream hosts.

```bash
cd teacher_model
pip install --upgrade gdown
bash ./download.sh
# Edit image/mask/output paths in the actual configuration file:
python test.py --conf_path confs/test_inet256_thick.yml
```

The included teacher configuration is `test_inet256_thick.yml`. Configure the input image, mask, and output directories before running. See [Teacher model notes](teacher_model/README_SCRNET.md).

## 4. Train SCR-Net

The original training code is in `src/train.py`, with CLI options defined in `src/utils/option.py`. Use teacher-generated pseudo-label targets in the layout expected by the loader. The following command sets the reported image size, batch size, iteration count, and learning rates:

```bash
cd src
python train.py --dir_image /path/to/pseudo_complete_images --dir_mask /path/to/masks --data_train train --image_size 256 --batch_size 4 --iterations 250000 --lrg 0.0001 --lrd 0.0001 --mask_type pconv
```

The manuscript uses stripe masks. Supply the corresponding mask files and pseudo-complete targets during training. The training loader reads images from the `--dir_image/--data_train` subdirectory when present; the command above therefore expects a `train/` directory of pseudo-complete training targets. For `pconv`, provide PNG masks in `--dir_mask/pconv/` or directly under `--dir_mask`.

## 5. Pretrained SCR-Net generator and inference

The pretrained SCR-Net generator is available for download:

| Model | Iterations | Download |
|---|---:|---|
| SCR-Net | 250,000 | [G250000.pt](https://github.com/yiyiguoyao-dev/SCR-Net/releases/download/v1.0.0/G250000.pt) |

Place the downloaded checkpoint in `checkpoints/G250000.pt`.

The trained SCR-Net generator checkpoint is named `G250000.pt`. It is distinct from the FPEM-GAN diffusion-teacher weights downloaded in Section 3.

Model distribution: [GitHub Releases](https://github.com/yiyiguoyao-dev/SCR-Net/releases).

Place the checkpoint at `checkpoints/G250000.pt` (see [checkpoint instructions](checkpoints/README.md)) and run inference with `src/test.py`:

```bash
cd src
python test.py --pre_train ../checkpoints/G250000.pt --dir_image /path/to/test_images --dir_mask /path/to/test_masks --mask_type pconv --image_size 256 --outputs ../outputs
```

The `--pre_train` argument expects an SCR-Net generator checkpoint, **not** a diffusion-teacher checkpoint. Replace the example input and mask paths with your own files.

## 6. Evaluation and expected outputs

The evaluation scripts are `src/eval.py` and `evaluate_metrics.py`. Quantitative evaluation requires predictions and corresponding reference images. The manuscript reports **PSNR 26.12 dB, SSIM 0.9383, FID 34.26, and LPIPS 0.158**.

Training checkpoints from the original trainer are named `Gxxxxxxx.pt`, `Dxxxxxxx.pt`, `Oxxxxxxx.pt` and stored in the configured experiment directory. The test script writes restored image files to `--outputs`.

## 7. License and acknowledgements

The original SCR-Net contributions are provided under the MIT License (see `LICENSE`), subject to the rights of the respective copyright holders. This license does not supersede licenses for third-party components.

The repository includes code originating from [AOT-GAN](https://github.com/researchmm/AOT-GAN-for-Inpainting); its original Apache 2.0 license and copyright notice are preserved in `third_party/LICENSE_AOT_GAN.txt`. The diffusion teacher code is based on [FPEM-GAN](https://github.com/ZZY19980203/FPEM-GAN) and Guided Diffusion. The Guided Diffusion license is preserved in `third_party/LICENSE_guided_diffusion.txt`. Users must also comply with any applicable upstream notices and licenses for teacher code.

## 8. Citation

SCR-Net manuscript: *SCR-Net: Structure-Aware Context Restoration for Electrical Borehole Images with Missing Data* (under review). Please use the final journal bibliographic details after publication.
