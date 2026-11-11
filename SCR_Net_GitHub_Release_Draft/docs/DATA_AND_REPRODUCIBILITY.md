# Dataset and reproducibility notes

The original `AOTFDT2.rar` contains source code but no image dataset,
training checkpoint or trained model release.

Before submission/publication, document:

1. Source and permissions for EILIR-D images and masks.
2. Exact construction of the 390 static/dynamic image pairs and split.
3. Image sizes, preprocessing and mask convention (missing pixels = 1).
4. The diffusion-teacher pseudo-label generation process and checkpoint,
   or a precise external reference and reproducible procedure.
5. Exact training CLI, hardware, seeds, optimizer and training iterations.
6. Inference checkpoint(s) and checksum(s), if distributable.
7. Evaluation commands, including the code for LPIPS, and handling of
   reference images used to compute PSNR, SSIM and FID.
8. Citation, access conditions and restrictions for the dataset.

## Known limitations of the supplied archive

- `src/model/aotgan.py` includes DRFR/BiFPEM/HCT implementations.
- `src/metric/metric.py` uses a `places2_fid.pt` cache path in the FID
  routine; verify this is appropriate for the EILIR-D experiment.
- `src/test.py` requires CUDA and a pretrained checkpoint.
- The original README was the upstream AOT-GAN README and did not
  describe SCR-Net; it has been preserved separately for attribution.
- No claim of reproduction of the paper's quantitative results has
  been verified from this package.
