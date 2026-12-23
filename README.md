<p align="center">
  <img src="assets/segdfusion.svg" width="116" alt="SegDFusion">
</p>

<h1 align="center">SegDFusion</h1>

<p align="center"><strong>Segmentation Alone Is Not Enough</strong><br>
Infrared-Visible Image Fusion with Region and Relative Depth Priors</p>

SegDFusion combines infrared and visible images using two cues. Region boundaries trace object contours, while relative depth distinguishes points at different distances within the same region.

## Release status

| Component | Status |
| :--- | :---: |
| **Model & inference** · [`model/`](model/) · [`test.py`](test.py) | ![Released][released] |
| **Training & ablations** · [`main.py`](main.py) · [`run_ablation.py`](run_ablation.py) | ![Released][released] |
| **Evaluation** · [14 fusion metrics](ablation_eval.py) | ![Released][released] |
| **SegDFusion checkpoints** · full model and ablations | ![Coming soon][coming-soon] |

[released]: https://raw.githubusercontent.com/0neDawn/CoReFusion/main/assets/status-released.svg
[coming-soon]: https://raw.githubusercontent.com/0neDawn/CoReFusion/main/assets/status-coming-soon.svg

## Setup and model weights

Run the commands from the repository root. We recommend Python 3.10. Install compatible builds of [PyTorch and torchvision](https://pytorch.org/get-started/locally/) (2.6+ and 0.21+), then install the remaining dependencies.

```bash
python -m pip install -e '.[priors]' einops timm matplotlib tensorboardX
python -m pip install -r requirements-metrics.txt
python check_priors.py
```

`check_priors.py` uses synthetic features to test all nine prior configurations without a dataset or model weights. Run the cache command below to test SAM and Depth Anything V2 on real images.

Download the source code and checkpoints for both prior models into `external/`. The examples use these paths.

| Model | Checkpoint |
| :--- | :--- |
| [SAM ViT-H](https://github.com/facebookresearch/segment-anything#model-checkpoints) | `external/segment-anything-main/checkpoints/sam_vit_h_4b8939.pth` |
| [Depth Anything V2 ViT-L](https://github.com/DepthAnything/Depth-Anything-V2#pre-trained-models) | `external/Depth-Anything-V2-main/checkpoints/depth_anything_v2_vitl.pth` |

PyTorch Hub downloads [DINO ViT-B/16](https://github.com/facebookresearch/dino#pretrained-models) on first use. Train SegDFusion as shown below to obtain `best_model.pth` for inference.

## Extract priors

Download [MSRS](https://github.com/Linfeng-Tang/MSRS). Each infrared and visible pair must be aligned and share the same dimensions and filename stem. Use a unique stem for each pair.

```text
data/MSRS/
├── train/
│   ├── ir/
│   └── vi/
└── test/
    ├── ir/00931N.png
    └── vi/00931N.png
```

Run SAM and Depth Anything V2 on both modalities. The cache command expects `vis` by default, so the example specifies `--vis-dir vi`.

```bash
for split in train test; do
  python -m region_depth_fusion cache \
    --models-root external \
    --data-root "data/MSRS/$split" \
    --ir-dir ir --vis-dir vi \
    --cache-dir "cache/MSRS/$split" \
    --sam-points-per-batch 8 \
    --depth-flip-consistency --resume || break
done
```

Each pair produces one file, such as `cache/MSRS/test/00931N.npz`. The flag `--depth-flip-consistency` adds confidence maps for both modalities. Use `--limit 2` for a quick check, then remove the limit and keep `--resume` to skip matching entries.

[Prior preprocessing](prior_cache.py) combines the two quality-weighted boundary maps with their pixelwise maximum. It normalizes the two depth maps independently and adds their confidence-weighted average. A frozen DINO encoder extracts features from each three-channel input.

## Train SegDFusion

Use the top-level [main.py](main.py) and [test.py](test.py) for the paper model. The `train` and `infer` subcommands in `region_depth_fusion` use a separate model with incompatible checkpoints.

The [trainer](train.py) applies the same random flips, rotations and crops to both images and their priors. It uses AdamW with a base learning rate of `1e-4`, weight decay of `0.05` and a [fusion loss](util.py) of `L_SSIM + 10 × L_grad + L_int`.

```bash
python main.py \
  --data-root data/MSRS/train \
  --prior-cache cache/MSRS/train \
  --variant full --seed 42 \
  --epoch 120 --batch_size 4 --patch-size 224 --workers 8 \
  --savePTH savePTH_sam_depth
```

Choose a patch size that is a multiple of 16 and at least 48 pixels. Starting at epoch 91, the trainer saves a checkpoint whenever the training loss improves and at the final epoch. The command above writes the final checkpoint to `savePTH_sam_depth/epoch120/best_model.pth`. Use a new `--savePTH` directory to start a fresh run.

## Inference

```bash
python test.py \
  --data-root data/MSRS/test \
  --prior-cache cache/MSRS/test \
  --fusion-checkpoint savePTH_sam_depth/epoch120/best_model.pth \
  --output OUTPUT/MSRS \
  --save-raw-y
```

Fused images retain the visible filenames. The loader rounds each dimension down to a multiple of 16. The optional `--save-raw-y` flag saves floating-point luminance in `OUTPUT/MSRS/_raw_y/`.

For the [M³FD fusion subset](https://github.com/JinyuanLiu-CV/TarDAL#download) or [FMB](https://github.com/JinyuanLiu-CV/SegMiF#download), generate a separate cache and update `--data-root`, `--prior-cache` and `--output` for inference.

## Evaluate fusion quality

Evaluate saved images against their source pairs without weights or caches.

```bash
python ablation_eval.py --data-root data/MSRS/test --fused-dir OUTPUT/MSRS
```

The [evaluation script](ablation_eval.py) computes 14 metrics on grayscale images. Both dimensions must exceed 160 pixels for MS-SSIM. In `OUTPUT/MSRS/metrics_14/`, use `per_image.csv` for individual scores and `summary.csv` for means. Check `nonfinite.csv` before reporting results.

## Ablation studies

All variants read the cached priors, including `none`. The four core variants use identical source pairs.

| `--variants` | Region prior | Relative depth prior | Purpose |
| --- | :---: | :---: | --- |
| `none` | Off | Off | Establish a baseline without external priors |
| `region` | IR and VIS | Off | Measure the contribution of region boundaries |
| `depth` | Off | IR and VIS | Measure the contribution of relative depth |
| `full` | IR and VIS | IR and VIS | Measure the combined effect of both priors |

```bash
python run_ablation.py --stage all --variants none region depth full --seeds 42 --dry-run
```

Remove `--dry-run` to train, test and evaluate. Use `--stage test-eval` with existing checkpoints or `--stage eval` with saved images. The [runner](run_ablation.py) keeps each seed and variant in separate directories under `savePTH_ablation/` and `OUTPUT/ablation/MSRS/`.

The default report directory is `OUTPUT/ablation/MSRS/metrics_14/`. The file `per_seed.csv` contains the mean scores for each variant and seed. The file `paired_deltas.csv` records differences for each image pair.

| Contrast | Interpretation |
| --- | --- |
| `full-region` | Gain from adding relative depth when the region prior is already present |
| `full-depth` | Gain from adding region boundaries when the depth prior is already present |
| `full-region-depth+none` | Interaction between the priors, measured as the joint gain minus the sum of the two individual gains |

To remove a single prior from one modality, use `no_ir_region`, `no_vis_region`, `no_ir_depth`, or `no_vis_depth`. The `mean_depth` variant replaces the confidence-weighted depth average with an arithmetic mean. It requires both flip-consistency confidence maps in the training and test caches.

## Acknowledgments

The fusion backbone builds on [PhyFusion](https://openaccess.thecvf.com/content/CVPR2026F/html/Jiang_PhyFusion_Physics-Aware_Infrared_and_Visible_Image_Fusion_via_Modality-Specific_Physical_CVPRF_2026_paper.html). We thank the authors of Segment Anything, Depth Anything V2, DINO, Restormer, and Metric_Python.
