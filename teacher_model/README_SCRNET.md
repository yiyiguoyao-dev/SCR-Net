# Diffusion teacher used by SCR-Net

The diffusion teacher is based on [FPEM-GAN](https://github.com/ZZY19980203/FPEM-GAN) for reference. Credit belongs to its original authors and underlying guided-diffusion contributors. See `third_party/LICENSE_guided_diffusion.txt` and the upstream repository for licensing and provenance.

From `teacher_model/`, the upstream script is `bash download.sh`. It retrieves pretrained model files from the upstream hosts. Use `confs/test_inet256_thick.yml`. Set the YAML input/mask/output paths before invoking `python test.py --conf_path confs/test_inet256_thick.yml`.

The diffusion teacher generates pseudo-complete supervision targets. It is **not** the SCR-Net student checkpoint, and its pretrained weights cannot substitute for SCR-Net generator weights.
