<h1 align="center">4DGS-Fixer</h1>

<p align="center">
  <strong>Generative Sparse-View 4D Gaussian Splatting with Iterative Refinement Guided by Video Diffusion Priors</strong><br>
  SIGGRAPH Asia 2026 &nbsp;·&nbsp; Technical Communications
</p>

<p align="center">
  Haitao Huang<sup>1,*</sup>, <a href="https://www.linkedin.com/in/shenghao-z-a051082a6/">Shenghao Zhao</a><sup>2,*</sup>, Boyuan Tian<sup>1</sup>,
  <a href="https://www.linkedin.com/in/shin-fang-chng-7765a1200">Shin-Fang Chng</a><sup>1</sup>, <a href="https://songlin1998.github.io/">Songlin Yang</a><sup>3</sup>,<br>
  Sheila Lim Yann Tsern<sup>2</sup>, <a href="https://huangying-zhan.github.io/">Huangying Zhan</a><sup>1,†</sup>, <a href="https://www.linkedin.com/in/yi-xu-42654823">Yi Xu</a><sup>1</sup>,
  <a href="https://anyirao.com/">Anyi Rao</a><sup>3</sup>, <a href="https://sites.google.com/view/frankguan/home">Frank Guan</a><sup>2</sup>
</p>

<p align="center">
  <sup>1</sup> <a href="https://www.goertek.com/">Goertek Alpha Labs</a> &nbsp;·&nbsp;
  <sup>2</sup> <a href="https://www.singaporetech.edu.sg/">Singapore Institute of Technology</a> &nbsp;·&nbsp;
  <sup>3</sup> <a href="https://www.hkust.edu.hk/">The Hong Kong University of Science and Technology</a><br>
  <sup>*</sup> Equal contribution &nbsp;·&nbsp; <sup>†</sup> Corresponding author
</p>

<p align="center">
  <a href="https://gtk-lab-sw.github.io/4DGS-Fixer/"><strong>Project Page</strong></a> &nbsp;·&nbsp;
  <a href="https://doi.org/10.1145/3829339.3847859"><strong>ACM Paper</strong></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2609.21176"><strong>arXiv</strong></a> &nbsp;·&nbsp;
  <a href="#citation"><strong>BibTeX</strong></a>
</p>

## <a id="table-of-contents" name="table-of-contents"></a>📑 Table of Contents

**Research** &nbsp; <a href="#overview"><kbd>🎬 Overview</kbd></a> <a href="#results"><kbd>📊 Results</kbd></a> <a href="#getting-started"><kbd>🧭 Getting started</kbd></a>

**Setup** &nbsp; <a href="#installation"><kbd>🔧 Installation</kbd></a> <a href="#checkpoints"><kbd>💾 Checkpoints</kbd></a> <a href="#prepare-a-scene"><kbd>📸 Prepare a scene</kbd></a>

**Experiments** &nbsp; <a href="#training"><kbd>🚀 Training</kbd></a> <a href="#evaluation"><kbd>🎥 Evaluation</kbd></a> <a href="#multi-gpu-training"><kbd>⚡ Multi-GPU training</kbd></a> <a href="#troubleshooting"><kbd>🩺 Troubleshooting</kbd></a>

**Reference** &nbsp; <a href="#project-layout"><kbd>📁 Project layout</kbd></a> <a href="#acknowledgments"><kbd>🙏 Acknowledgments</kbd></a> <a href="#license"><kbd>📄 License</kbd></a> <a href="#citation"><kbd>📚 Citation</kbd></a>

## <a id="overview" name="overview"></a>🎬 Overview

![4DGS-Fixer initializes 4D Gaussians from fused depth, then refines them using restored novel views.](assets/pipeline.png)

1. **Initialize the geometry.** We estimate depth from the training views at each timestamp and fuse the depth maps into a dense point cloud. These points give the Gaussians a starting position in regions where sparse reconstruction leaves gaps.
2. **Refine novel views.** At a fixed timestamp, we render a sequence along a path between two observed cameras. A frozen video diffusion model restores the sequence using the endpoint images as references. We cache the restored frames and train the Gaussians against both the observed images and the cached targets.

## <a id="results" name="results"></a>📊 Results

On six Neural3DV scenes, 4DGS-Fixer improves held-out PSNR by **1.89 dB** over 4C4D.
[Table 1 of the paper](https://doi.org/10.1145/3829339.3847859) reports the following scores using cameras **1, 10, 13 and 20** for training and all remaining cameras for testing.

| Method | PSNR (dB) ↑ | DSSIM₁ ↓ | DSSIM₂ ↓ | LPIPS ↓ |
|:--|--:|--:|--:|--:|
| STGS (Li et al., 2024) | 17.70 | 0.158 | 0.107 | 0.325 |
| 4DGS (Yang et al., 2024) | 20.60 | 0.143 | 0.094 | 0.244 |
| 4DGaussians (Wu et al., 2024) | 20.82 | 0.117 | 0.077 | 0.190 |
| 4C4D (Zhou et al., 2026) | 22.29 | 0.098 | 0.062 | 0.146 |
| **4DGS-Fixer (ours)** | **24.18** | **0.086** | **0.053** | **0.128** |

## <a id="getting-started" name="getting-started"></a>🧭 Getting started

The walkthrough uses **50 frames of one scene**. Run the Bash commands from the repository root. Keep the same shell open so the scene paths remain available across Conda environments.

| Starting point | Steps |
|:--|:--|
| Raw Neural3DV videos | [Install dependencies](#installation) → [Convert the scene](#prepare-a-scene) → [Prepare point clouds](#dense-point-clouds) |
| Prepared images, cameras and colored point clouds | [Install the training environment](#installation) → [Check the scene](#check-the-scene) → [Train a baseline](#training) |
| Ready to run 4DGS-Fixer | [Download the refinement weights](#generative-refinement) → [Train with refinement](#train-with-refinement) → [Evaluate](#evaluation) |
| Full 300-frame scene | [Train six segments and merge](#multi-gpu-training) |

Some components restrict use to non-commercial research. Review the [license terms](#license) before use.

## <a id="installation" name="installation"></a>🔧 Installation

Use Linux with an NVIDIA GPU, a C++ compiler and a CUDA toolkit compatible with your PyTorch build. The examples use Python 3.10, PyTorch 2.6 and CUDA 12.6. Check that `nvidia-smi` and `nvcc --version` work before building the extensions.

### Training and evaluation

```bash
conda create -n 4dgsfixer python=3.10 -y
conda activate 4dgsfixer

# PyTorch (example: CUDA 12.6)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
pip install ninja "setuptools<81" wheel

# Python dependencies
pip install -r requirements.txt
```

### CUDA extensions

The [Lite configuration](configs/n3d_lite/n3d.json) uses `simple_knn`, `mmcv.ops.knn`, the three-channel STGS rasterizer and the local copy of gsplat. Build these extensions in the active `4dgsfixer` environment. The commands below fetch the STGS sources and GLM headers into a local build directory.

```bash
DEPS="$PWD/.build-deps"
mkdir -p "$DEPS"

# STGS CUDA extensions (simple-knn + ch3 rasterizer for Lite)
git clone https://github.com/oppo-us-research/SpacetimeGaussians.git "$DEPS/SpacetimeGaussians"
git -C "$DEPS/SpacetimeGaussians" checkout 427abfc58309a4a5213843dd673fb22c4529306c
STG_EXT="$DEPS/SpacetimeGaussians/thirdparty/gaussian_splatting/submodules"
pip install --no-build-isolation "$STG_EXT/simple-knn" "$STG_EXT/gaussian_rasterization_ch3"

# GLM headers for the vendored gsplat
git clone --depth 1 --branch v1.5.3 --recurse-submodules https://github.com/nerfstudio-project/gsplat.git "$DEPS/gsplat"
GLM=gsplat/cuda/csrc/third_party/glm
mkdir -p "thirdparty/gsplat/$GLM"
git -C "$DEPS/gsplat/$GLM" archive HEAD | tar -x -C "thirdparty/gsplat/$GLM"
pip install --no-build-isolation -e thirdparty/gsplat

# MMCV ops (required at import time by helper_model.py)
MMCV_WITH_OPS=1 pip install --no-build-isolation --no-binary mmcv mmcv==2.2.0

python - <<'PYTHON'
import torch, gsplat, diff_gaussian_rasterization_ch3
from simple_knn._C import distCUDA2
from mmcv.ops import knn

if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access CUDA")
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
PYTHON
```

For full-model configurations, also build the nine-channel rasterizer following the [STGS instructions](https://github.com/oppo-us-research/SpacetimeGaussians#installation).

<details>
<summary><strong>Preprocessing environment for raw videos</strong></summary>

Install the [COLMAP command-line tools](https://colmap.github.io/) and make sure `colmap` is on your `PATH`. The Python helpers also import PyTorch. Skip this environment if you already have [prepared images and cameras](#scene-layout).

```bash
conda create -n colmapenv python=3.10 -y
conda activate colmapenv
colmap -h
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install opencv-python-headless==4.11.0.86 numpy==1.26.3 Pillow tqdm natsort pycolmap
conda activate 4dgsfixer
```

</details>

## <a id="checkpoints" name="checkpoints"></a>💾 Checkpoints

Download only the weights needed for your next step. The [LPIPS metric](thirdparty/gaussian_splatting/lpipsPyTorch/modules/utils.py) may also download weights on first use, including during baseline evaluation.

### Dense initialization

Skip these weights if you already have a colored `point3D.ply` built from training cameras for every timestamp.
The included [MVSAnywhere runner](thirdparty/mvsanywhere/src/mvsanywhere/run_stg_gpu.py)
uses the two weights below. See [Dense point clouds](#dense-point-clouds).

```bash
mkdir -p thirdparty/mvsanywhere/weights
wget -O thirdparty/mvsanywhere/weights/mvsanywhere_hero.ckpt \
  https://storage.googleapis.com/niantic-lon-static/research/mvsanywhere/mvsanywhere_hero.ckpt
wget -O thirdparty/mvsanywhere/weights/dinov2_vitb14_pretrain.pth \
  https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth
```

### Generative refinement

[`train.py`](train.py) imports the included [GSFixer implementation](gsfixer/cogvideo/inference.py)
and uses the weights below. Baseline training and standalone evaluation skip GSFixer.

```bash
conda activate 4dgsfixer
python script/download_checkpoints.py
```

| Local path | Hugging Face |
|---|---|
| `checkpoints/GSFixer` | [flow666/GSFixer](https://huggingface.co/flow666/GSFixer) |
| `checkpoints/CogVideoX-5b-I2V` | [zai-org/CogVideoX-5b-I2V](https://huggingface.co/zai-org/CogVideoX-5b-I2V) |
| `checkpoints/blip2-opt-2.7b` | [Salesforce/blip2-opt-2.7b](https://huggingface.co/Salesforce/blip2-opt-2.7b) |
| `checkpoints/dinov2-with-registers-large` | [facebook/dinov2-with-registers-large](https://huggingface.co/facebook/dinov2-with-registers-large) |
| `checkpoints/VGGT-1B/model.pt` | [facebook/VGGT-1B](https://huggingface.co/facebook/VGGT-1B) |

To fetch a subset of the five models, use `--only` followed by the folder names, for example `python script/download_checkpoints.py --only GSFixer CogVideoX-5b-I2V`. If a download requires authentication, set `HF_TOKEN` in your environment.

## <a id="prepare-a-scene" name="prepare-a-scene"></a>📸 Prepare a scene

The example uses `sear_steak` from [Neural 3D Video](https://github.com/facebookresearch/Neural_3D_Video). Set these paths once, including when starting from prepared data. Use absolute paths without spaces for the data directories. Set `FRAMES=300` for [multi-GPU training](#multi-gpu-training).

```bash
RAW=/path/to/Neural3DV/sear_steak
SCENE=/path/to/prepared/sear_steak
FRAMES=50
```

### Convert raw videos

The raw directory should contain `cam00.mp4`, `cam01.mp4`, … and `poses_bounds.npy`. The first command writes extracted frames and COLMAP projects under `$RAW`. The second writes images and camera files under `$SCENE`. You still need to supply the point clouds.

```bash
conda activate colmapenv
python script/pre_n3d.py --mode default --videopath "$RAW" \
  --startframe 0 --endframe "$FRAMES"
python script/colmap_data.py --src_root "$RAW" --dst_root "$SCENE" \
  --start 0 --end "$((FRAMES - 1))"
```

The extractor excludes the end frame and the converter includes it. For `FRAMES=50` both process timestamps 0–49.

> [!IMPORTANT]
> The converter assigns camera IDs by position in the numerically sorted file list. With `cam00` through `cam20`, `cam10` becomes `0010.png`. Missing cameras can shift these IDs. Check the mapping before using the four-view split.

<details>
<summary>Alternative preprocessing modes</summary>

```bash
python script/pre_n3d.py --mode metric --videopath "$RAW" --save_mask
python script/pre_n3d.py --mode no_prior --videopath "$RAW" --refframe 0
```

`--mode no_prior` estimates poses without `poses_bounds.npy` and writes projects under `$RAW/point/`. Convert those projects separately.

</details>

### Scene layout

Each numbered directory represents one timestamp. Each image must have a matching camera file.

```text
sear_steak/
├── 0/
│   ├── images/       # 0000.png, 0001.png, ...
│   ├── camera/       # matching .txt per image (K 1×9, R 3×3, t 1×3)
│   └── point3D.ply   # colored points for this timestamp
├── 1/
│   └── ...
└── 49/
    └── ...
```

Each camera file contains five lines. Write the intrinsic matrix `K` as nine row-major values on the first line, the three rows of the world-to-camera rotation `R` on the next three lines and the translation `t` on the last line. The PLY vertex fields must include `x, y, z, red, green, blue`.

### Dense point clouds

If every timestamp already has a colored `point3D.ply` built from training views only, continue to [Check the scene](#check-the-scene).

> [!WARNING]
> Use only training cameras for depth estimation. The example below creates a separate input directory for the [MVSAnywhere runner](thirdparty/mvsanywhere/src/mvsanywhere/run_stg_gpu.py) to keep held-out images out of the point clouds.

<details>
<summary><strong>Generate point clouds with MVSAnywhere</strong></summary>

1. Download the [two depth checkpoints](#dense-initialization).
2. Create a separate `mvsanywhere` environment using the [upstream environment file](https://github.com/nianticlabs/mvsanywhere/blob/5bd49bba0992aa56060e1aa3bb40b2150b04726f/environment.yml). It uses a different PyTorch version from the training environment.
3. Mount this repository at `/workspace` for the local DINOv2 paths in [vit_modules.py](thirdparty/mvsanywhere/src/mvsanywhere/modules/vit_modules.py). Make sure `$SCENE` is accessible from the same environment.

The following block creates a fresh directory of symlinks, loads the local [simple dataset configuration](thirdparty/mvsanywhere/configs/data/simple_dataset/simple_dataset.yaml) and copies the resulting point clouds back to the scene. Run it only for a scene without existing point clouds.

```bash
conda activate mvsanywhere
(
  set -eu
  MVS="$PWD/thirdparty/mvsanywhere"
  export PYTHONPATH="$MVS/src${PYTHONPATH:+:$PYTHONPATH}"
  MVS_SCENE=$(mktemp -d "$SCENE-mvs.XXXXXXXX")
  echo "MVS working directory: $MVS_SCENE"

  for ((t=0; t<FRAMES; t++)); do
    test ! -e "$SCENE/$t/point3D.ply" || { echo "Existing PLY at $t"; exit 1; }
    mkdir -p "$MVS_SCENE/$t/images" "$MVS_SCENE/$t/camera"
    for cam in 0001 0010 0013 0020; do
      test -f "$SCENE/$t/images/$cam.png"
      test -f "$SCENE/$t/camera/$cam.txt"
      ln -s "$SCENE/$t/images/$cam.png" "$MVS_SCENE/$t/images/$cam.png"
      ln -s "$SCENE/$t/camera/$cam.txt" "$MVS_SCENE/$t/camera/$cam.txt"
    done
  done

  python "$MVS/src/mvsanywhere/run_stg_gpu.py" \
    --name mvsanywhere \
    --config_file "$MVS/configs/models/mvsanywhere_model.yaml" \
    --load_weights_from_checkpoint "$MVS/weights/mvsanywhere_hero.ckpt" \
    --data_config_file "$MVS/configs/data/simple_dataset/simple_dataset.yaml" \
    --scan_parent_directory "$MVS_SCENE" \
    --output_base_path "$MVS_SCENE/results" \
    --extrinsic_type world_to_cam --fast_cost_volume \
    --batch_size 1 --image_height 480 --image_width 640 --voxel_size 0.5

  for ((t=0; t<FRAMES; t++)); do
    test -s "$MVS_SCENE/$t/point3D.ply" || { echo "Missing PLY at $t"; exit 1; }
  done
  for ((t=0; t<FRAMES; t++)); do
    cp "$MVS_SCENE/$t/point3D.ply" "$SCENE/$t/"
  done
)
```

</details>

### Check the scene

Set [`SCENE` and `FRAMES`](#prepare-a-scene) first. This read-only check verifies the filenames, camera split and colored PLY vertices before training. It cannot verify which images were used to build a point cloud.

<details>
<summary>Run the input check in the training environment</summary>

```bash
conda activate 4dgsfixer
python - "$SCENE" "$FRAMES" <<'PYTHON'
from pathlib import Path
import sys
from plyfile import PlyData

root, count = Path(sys.argv[1]), int(sys.argv[2])
if count not in (50, 300):
    raise SystemExit("Use 50 or 300 frames for this walkthrough")
train = {"0001", "0010", "0013", "0020"}
for t in range(count):
    frame = root / str(t)
    ids = {p.stem for p in (frame / "images").glob("*.png") if p.is_file()}
    if train - ids:
        raise SystemExit(f"{frame}: missing training cameras {sorted(train - ids)}")
    if not ids - train:
        raise SystemExit(f"{frame}: no held-out camera")
    for cam in ids:
        path = frame / "camera" / f"{cam}.txt"
        if not path.is_file():
            raise SystemExit(f"Missing camera file: {path}")
        rows = [list(map(float, line.split())) for line in path.read_text().splitlines()[:5]]
        if list(map(len, rows)) != [9, 3, 3, 3, 3]:
            raise SystemExit(f"Malformed camera file: {path}")
    ply = frame / "point3D.ply"
    if not ply.is_file():
        raise SystemExit(f"Missing point cloud: {ply}")
    vertices = PlyData.read(str(ply), mmap="r")["vertex"].data
    if not len(vertices) or not {"x", "y", "z", "red", "green", "blue"} <= set(vertices.dtype.names):
        raise SystemExit(f"Expected colored vertices in {ply}")
print(f"Checked {count} timestamps in {root}")
PYTHON
```

</details>

## <a id="training" name="training"></a>🚀 Training

Both examples use [N3D Lite](configs/n3d_lite/n3d.json) at half resolution for 15,000 iterations. Pass the **first timestamp directory** (`$SCENE/0`) to train on timestamps 0–49. Keep `--eval` enabled. Without it the [scene loader](thirdparty/gaussian_splatting/scene/dataset_readers.py) trains on every camera.

### Train a baseline

Use this run to check the data and renderer without downloading the refinement weights. The baseline uses the same input point clouds as the refined model.

```bash
conda activate 4dgsfixer
MODEL=log/sear_steak_baseline/0
python train_baseline.py --quiet --eval \
  --configpath configs/n3d_lite/n3d.json \
  --model_path "$MODEL" --source_path "$SCENE/0"
```

### Train with refinement

Download the [refinement weights](#generative-refinement) first. This run trains from scratch, so you can skip the baseline.

```bash
conda activate 4dgsfixer
MODEL=log/sear_steak_4dgsfixer/0
python train.py --quiet --eval \
  --configpath configs/n3d_lite/n3d.json \
  --model_path "$MODEL" --source_path "$SCENE/0"
```

The model directory contains `cfg_args` and checkpoints under `point_cloud/iteration_10000/` and `point_cloud/iteration_15000/`. For a visual check of the restored targets, look under `$MODEL/repair_cache_visualization/`.

## <a id="evaluation" name="evaluation"></a>🎥 Evaluation

Use the `MODEL` value from either training command. [`test.py`](test.py) loads `$MODEL/cfg_args` and reads the prepared scene again. Keep the source data in place and use only trusted run directories. If the data moved, pass the new `--source_path "$SCENE/0"`.

```bash
conda activate 4dgsfixer
python test.py -m "$MODEL" \
  --configpath configs/n3d_lite/n3d.json \
  --valloader mvsanywherevalid \
  --rdpip train_ours_lite --rgbfunction None \
  --test_iterations 15000 --skip_train
```

Set `--valloader` explicitly because the training config only sets `loader`. To compare the model before and after refinement, use `--test_iterations 10000 15000`. The command writes the following files relative to `$MODEL`.

| Output | Contents |
|:--|:--|
| `test/ours_15000/renders/` and `test/ours_15000/gt/` | Rendered and reference PNGs with matching filenames |
| `15000_runtimeresults.json` | Mean metrics over held-out views |
| `15000_runtimeperview.json` | Scores for each image |

[`train.py`](train.py) also writes `15000_train_test_average_metrics.json` at the end of training. Report its `test` section for held-out results. The combined average includes training views.

## <a id="multi-gpu-training" name="multi-gpu-training"></a>⚡ Multi-GPU training

Prepare **300 timestamps** with `FRAMES=300`. Pass the scene root to [the launcher](parallel_train.py). It assigns six independent 50-frame segments starting at 0, 50, 100, 150, 200 and 250 to available GPUs. Choose one command per experiment and use a fresh output directory.

```bash
conda activate 4dgsfixer
# Baseline
python parallel_train.py log/sear_steak_baseline_full "$SCENE" \
  --layout simple --train_script train_baseline.py

# With generative refinement
python parallel_train.py log/sear_steak_fixer_full "$SCENE" \
  --layout simple --train_script train.py
```

The launcher uses **30,000 iterations per segment** by default. Set `--iterations 15000` to match the single-segment iteration budget. The launcher also overrides several [optimization flags](parallel_train.py), including `--scaling_lr` and `--densify_until_iter`. Increasing the total iteration count alone leaves the refinement window unchanged.

Each offset has its own model directory. Logs go to `_logs_multi_gpu/` under the output root. After all jobs succeed, [the CPU postprocessor](post_super.py) merges the held-out metrics, images and point clouds.

<details>
<summary>Merge outputs or retry a merge</summary>

To rerun just the merge, use the same output root, iteration count and training mode. Use `--mode baseline` for `train_baseline.py`.

```bash
python post_super.py log/sear_steak_fixer_full --iteration 30000 --mode enhanced
```

| File or directory in the output root | Contents |
|:--|:--|
| `30000_runtimeresults.json` | Held-out metrics weighted by view count |
| `test/ours_30000/{renders,gt}/` | Images prefixed by segment |
| `point_cloud90.ply` | Viewer export with segment IDs in the omega channels and a shared background from the last segment |

Keep the individual checkpoints for evaluation. Run the merge before standalone evaluation, since `test.py` writes additional images into the same render directories and the merge checks image counts. For example, set `MODEL=log/sear_steak_fixer_full/50` and use `--test_iterations 30000` to evaluate the second segment.

</details>

## <a id="troubleshooting" name="troubleshooting"></a>🩺 Troubleshooting

| Symptom | What to check |
|:--|:--|
| Missing `simple_knn`, `mmcv._ext` or `diff_gaussian_rasterization_ch3` | Activate `4dgsfixer` and repeat the [extension import check](#cuda-extensions) with the same PyTorch build used for compilation. |
| A training camera or `point3D.ply` is missing | Run the [scene check](#check-the-scene) and verify the [camera numbering](#convert-raw-videos) for the reported timestamp. |
| No free GPU at startup | The launcher checks `nvidia-smi` for utilization below 5% and memory usage below 200 MB. Check the device allocation before adjusting `--util_threshold` or `--mem_threshold_mb`. |
| Evaluation cannot find `cfg_args` | Point `-m` at an individual segment directory containing `cfg_args` and `point_cloud/`. |
| `--novel_views` fails on `duration` | The MP4 exporter expects a renderer that returns `duration`. The default Lite renderer omits this field. |

Run `python -m unittest discover -s tests -v` from the repository root for the CPU checks covering segmented training and merging.

## <a id="project-layout" name="project-layout"></a>📁 Project layout

```text
.
├── train.py                 # with generative enhancement
├── train_baseline.py        # without generative enhancement
├── parallel_train.py        # multi-GPU 50-frame segments
├── test.py                  # held-out evaluation
├── post_super.py            # merge multi-segment outputs
├── repair_utils.py          # repair cache & visualization
├── camera_utils.py          # novel-trajectory camera helpers
├── eval_utils.py
├── helper_*.py
├── configs/n3d_lite/        # recommended N3D Lite configs
├── gsfixer/                 # GSFixer inference and VGGT
├── thirdparty/              # MVSAnywhere, gsplat, STGS/3DGS, COLMAP helpers
├── script/                  # preprocessing and checkpoint downloads
├── tests/                   # CPU release checks
├── assets/
├── LICENSE
└── requirements.txt
```

## <a id="acknowledgments" name="acknowledgments"></a>🙏 Acknowledgments

We thank the authors of [Spacetime Gaussians](https://github.com/oppo-us-research/SpacetimeGaussians), [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [gsplat](https://github.com/nerfstudio-project/gsplat), [MVSAnywhere](https://github.com/nianticlabs/mvsanywhere) and [GSFixer](https://github.com/GVCLab/GSFixer) for sharing their implementations, and the [Neural 3D Video](https://github.com/facebookresearch/Neural_3D_Video) team for the dataset.

## <a id="license" name="license"></a>📄 License

The [MIT License](LICENSE) applies only to our original, independent contributions.

Third-party code, derivative works, assets, and dependencies remain subject to
their respective licenses and copyright notices. See the relevant license files
and the notes for [MVSAnywhere](thirdparty/mvsanywhere/README.md) and [GSFixer](gsfixer/README.md).

## <a id="citation" name="citation"></a>📚 Citation

If you use 4DGS-Fixer in your research, please cite our paper.

```bibtex
@inproceedings{Huang_4DGSFixer_2026_SA,
  title     = {{4DGS-Fixer}: Generative Sparse-View {4D} Gaussian Splatting
               with Iterative Refinement Guided by Video Diffusion Priors},
  author    = {Huang, Haitao and Zhao, Shenghao and Tian, Boyuan
               and Chng, Shin-Fang and Yang, Songlin and Lim, Sheila
               and Zhan, Huangying and Xu, Yi and Rao, Anyi and Guan, Frank},
  booktitle = {SIGGRAPH Asia 2026 Technical Communications
               (SA Technical Communications '26)},
  year      = {2026},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3829339.3847859},
  url       = {https://doi.org/10.1145/3829339.3847859}
}
```
