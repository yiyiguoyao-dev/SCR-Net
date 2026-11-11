# Pre-release checklist / 公开仓库前检查

- [ ] Confirm that this is the **final** SCR-Net implementation used for the paper.
- [ ] Confirm permission from all code contributors and retain the upstream
      AOT-GAN attribution and Apache 2.0 notices.
- [ ] Replace remaining AOT-GAN/Places2 defaults and descriptions where
      they differ from the actual SCR-Net experiments.
- [ ] Provide the exact training, testing and evaluation commands used.
- [ ] Provide the diffusion-teacher pseudo-label generation code or
      reproducible instructions and citation.
- [ ] Provide LPIPS evaluation code/instructions if reporting LPIPS.
- [ ] State the availability and access restrictions of EILIR-D.
- [ ] Provide pretrained weights or document why they cannot be shared.
- [ ] Test installation, training and inference on a clean environment.
- [ ] Verify published metrics against the paper.
- [ ] Check for secrets, private paths, personal data and copyrighted images.
- [ ] Publish the GitHub repository as Public and verify the URL in a
      signed-out browser.
- [ ] Add the verified URL to the manuscript's Code availability section.

This preparation package deliberately excludes `.idea/`, `__pycache__/`,
and `nohup.out` and does not contain dataset files or model weights.
