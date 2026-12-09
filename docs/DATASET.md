# EILIR-D: dataset and preparation

EILIR-D contains 390 paired static/dynamic images (780 images in total). The training, validation and testing sets contain 312, 39 and 39 pairs, respectively (624, 78 and 78 images).

## Data organization

Prepare a CSV with columns `pair_id,split,static_path,dynamic_path`. Assign each pair to one split. Example:

```csv
pair_id,split,static_path,dynamic_path
example001,train,/path/to/static/example001.png,/path/to/dynamic/example001.png
```

```bash
python scripts/prepare_pairs.py --manifest /path/to/split_manifest.csv --output /path/to/scrnet_prepared
```

The preparation utility resizes images to 256x256 and organizes them into `train/`, `val/` and `test/`, each containing `static/` and `dynamic/` subdirectories. Use the original experimental split assignments for paper-equivalent evaluation.

## Training inputs

Generate pseudo-complete targets using the diffusion teacher as described in the main README. Supply the targets and corresponding masks in the layout required by `src/data/dataset.py`.
