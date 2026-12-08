# Geometry-Aware Surface Gaussian Generation for Dual-Branch Rendering and Reconstruction

## Installation

Run commands from the repository root. A CUDA-capable NVIDIA GPU, compatible
PyTorch/CUDA toolkit, C++ compiler, and the local CUDA extensions are required.

```bash
conda env create -f environment.yml
conda activate dual_gs
python -m pip install 'git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch'
```

`environment.yml` retains the supplied legacy Python 3.7 / PyTorch 1.12.1 /
CUDA 11.6 dependency baseline; it is not a newly validated environment lock.
For newer GPUs, use a compatible toolchain and rebuild the local extensions:

```bash
python -m pip install ./gaussian_splatting/submodules/diff-gaussian-rasterization
python -m pip install ./gaussian_splatting/submodules/simple-knn
```

The CUDA extension sources and third-party license files are included; compiled
binaries are intentionally excluded. `tinycudann` is required by the SDF branch.
The default mesh exporter uses PyMCubes; `torchmcubes` is only required if its
alternative backend is selected. LPIPS may download pretrained network weights
on first use. Datasets, depth-prior generation models, and trained checkpoints
are not bundled.

## Dataset and configuration

All supplied scene configurations use COLMAP-format datasets, including DTU.
Each scene needs images and the COLMAP camera/image/point files under `sparse/0/`.
Edit the selected YAML before training:

```yaml
dataset:
  root_dir: /path/to/datasets/DTU/scan24
```

## Joint training

```bash
GPU=0 TAG=release_scan24 bash train.sh configs/dtu/scan24.yaml
```

Use a unique tag per experiment. Gaussian outputs are saved in `output/<tag>/`.
SDF checkpoints, configuration snapshots, validation images, and meshes are saved
under `exp/<scene>/<trial>/`; TensorBoard logs are under `runs/`.
`EXP_DIR` changes the SDF experiment root; it does not change the Gaussian output
root.

To process all configured scenes of a dataset sequentially:

```bash
GPU=0 TAG_PREFIX=release bash train_all.sh dtu
```

Supported groups: `dtu`, `mipnerf360`, `tnt`, `db`, `thin`. Configure every selected
scene first. These wrappers replace the old dataset-specific shell scripts.

## Rendering, metrics, and meshes

```bash
python render.py -m output/release_scan24 --config configs/dtu/scan24.yaml
python metrics.py -m output/release_scan24
```

Rendering uses the same normalization configuration as training. The metrics
script evaluates saved RGB renders using PSNR, SSIM, and LPIPS.
SDF meshes are exported during validation by `NeuSSystem.export()` according to
`model.geometry.isosurface` and `export` in the configuration. The old independent
TSDF `mesh.py` entry point is not part of this release.

## Code layout

- `launch.py`: joint training and Lightning setup.
- `instant_nsr/systems/neus.py`: joint losses, depth-prior processing, surface
  Gaussian generation, validation, and SDF mesh export.
- `instant_nsr/models/`: SDF geometry, rendering, sampling, and appearance.
- `instant_nsr/datasets/`: COLMAP-format data loading and normalization.
- `gaussian_splatting/`: Gaussian representation, rendering, and CUDA sources.
- `configs/`: scene configuration templates.
- `render.py`, `metrics.py`: RGB rendering and image-quality evaluation.

## Credits and licenses

This implementation builds on [GSDF](https://github.com/city-super/GSDF),
[Scaffold-GS](https://github.com/city-super/Scaffold-GS),
[Instant-NSR](https://github.com/bennyguo/instant-nsr-pl), and Gaussian Splatting.
Original source credits also acknowledge GaussianPro and PermutoSDF.
The existing `LICENSE.md`, source copyright headers, and bundled third-party
licenses are retained. This cleanup does not change their license terms.
