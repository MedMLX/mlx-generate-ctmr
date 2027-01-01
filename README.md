<div align="center">

# MLX-Generate-CTMR

Generate synthetic 3D CT and MRI scans with NVIDIA NV-Generate.

[![PyPI](https://img.shields.io/pypi/v/mlx-generate-ctmr)](https://pypi.org/project/mlx-generate-ctmr/)
[![Python](https://img.shields.io/pypi/pyversions/mlx-generate-ctmr)](https://pypi.org/project/mlx-generate-ctmr/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/mlx-generate-ctmr.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/mlx-generate-ctmr/blob/v0.11.0/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/mlx-generate-ctmr)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/mlx-generate-ctmr/"><img src="https://raw.githubusercontent.com/MedMLX/mlx-generate-ctmr/main/docs/example.png" alt="Synthetic axial CT of the abdomen, liver and chest, and synthetic T1, T2 and FLAIR brain MR" width="100%"></a>

<sub>Synthetic CT generated with paired masks (top) and synthetic T1, T2 and FLAIR brain MRI (bottom).</sub>

[Model guide](https://medmlx.org/models/mlx-generate-ctmr/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/MedMLX/mlx-generate-ctmr) · [Original model](https://github.com/NVIDIA-Medtech/NV-Generate-CTMR)

</div>

| Input | Output |
| :--- | :--- |
| MAISI label mask | Synthetic 3D CT |
| Anatomy selection with size controls or a mask archive | Synthetic 3D CT and labels |
| Noise and the selected MR modality | Synthetic 3D MRI |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `mlx-generate-ctmr-ct` | 1.9 GB | 8.6 GB | 256³ paired CT and labels, 8.1 GB for CT from a mask on an M5 Max |
| `mlx-generate-ctmr-mr-brain` | 806 MB | 7.0 GB | 256×256×128 MR-Brain, guided batch 2 |
| `mlx-generate-ctmr-mr` | 806 MB | 7.5 GB | 128×256×256 general MR |

The [technical notes](https://github.com/MedMLX/mlx-generate-ctmr/blob/main/docs/technical.md)
give the precision and settings of these measurements.

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "mlx-generate-ctmr>=0.11.0"
```

## Run

Both MRI models generate images from noise. They reject segmentation masks and
anatomy controls. Only `mlx-generate-ctmr-ct` accepts a MAISI mask as `label_map_path`.

For MRI, `run` requires only `model` and `output_dir`. Choose `mlx-generate-ctmr-mr`
for general MRI or `mlx-generate-ctmr-mr-brain` for brain MRI. The example below
shows the default T1 contrast and seed explicitly.

```python
from mlx_generate_ctmr import run

result = run(
    model="mlx-generate-ctmr-mr-brain",
    modality="mri_t1",
    output_dir="out",
    seed=0,
)
print(result["outputs"])
```

`run` returns a `RunResult[str]` dictionary. Here, `result["outputs"]["image"]` is the
absolute path string for the 3D int16 NIfTI file `out/synthetic_mr_brain.nii.gz`.

The selected configuration's weights download from `MedMLX/mlx-generate-ctmr` on first
use; `medmlx setup mlx-generate-ctmr-mr-brain` downloads them ahead of time. For local
weights, pass one configuration folder as `weights_path`, as shown below. The CT
selection also includes the mask network.

| `model` | Generates |
| --- | --- |
| `mlx-generate-ctmr-ct` | CT from a MAISI label mask, or paired CT and labels |
| `mlx-generate-ctmr-mr` | Image-only MR; the default grid generates head MRI |
| `mlx-generate-ctmr-mr-brain` | Image-only brain MR |

### Local weights

To use a local folder, download the MR-Brain bundle and pass `weights_path`:

```python
from pathlib import Path

from huggingface_hub import snapshot_download
from mlx_generate_ctmr import run

weights_root = Path(snapshot_download(
    "MedMLX/mlx-generate-ctmr",
    revision="08f664c9b31245001cd0536e0ba91447ae77428d",
    allow_patterns=["mr-brain/model.safetensors", "mr-brain/conversion.json"],
    local_dir="ctmr-weights",
))

result = run(
    model="mlx-generate-ctmr-mr-brain",
    modality="mri_t1",
    weights_path=weights_root / "mr-brain",
    output_dir="out",
    seed=0,
)
print(result["outputs"])
```

The [model repository](https://huggingface.co/MedMLX/mlx-generate-ctmr/tree/08f664c9b31245001cd0536e0ba91447ae77428d) has one folder per use:

| Folder | Pass as |
| --- | --- |
| `ct/` | `weights_path` for CT; also holds the learned paired-CT `configs/` and `datasets/` files |
| `mask/` | `mask_weights_path` for learned paired CT |
| `mr/` | `weights_path` for general MR, under NVIDIA's noncommercial terms |
| `mr-brain/` | `weights_path` for MR-Brain |

Each folder holds `model.safetensors`, with tensors under `vae.`, `unet.` and, for
CT, `controlnet.` prefixes. A local `weights_path` folder may also contain `mask/`.

### MR

`modality` is a contrast name from the upstream mapping or its index; the default is
T1 (9). Other contrasts are rejected. Set `guidance_execution="sequential"` to run the
conditional and unconditional passes separately with lower activation memory; the
default `"batched"` runs both in one batch.

| | General MR (`mr`) | MR-Brain (`mr-brain`) |
| :--- | :--- | :--- |
| `modality` | Unspecified (8) or T1 (9) | T1, T2, FLAIR, MRA and SWI (9, 10, 11, 16, 20) and their skull-stripped variants (29, 30, 31, 33, 32) |
| `guidance_scale` default | 15 | 2 |
| Default grid | 128×256×256 at 1.25×1×1 mm | 256×256×128 at 0.94×0.94×1.36 mm |
| Output | `synthetic_mr.nii.gz` | `synthetic_mr_brain.nii.gz` |

General MR is NVIDIA's `rflow-mr`. Its default grid is the T1 brain field of view, so
it generates head MRI. T2 and FLAIR are rejected because they come out unusable (T2 is
T1-weighted and FLAIR forms no recognizable brain), as in NVIDIA's reference pipeline.
For brain MRI use MR-Brain. NVIDIA lists few MR-Brain training scans for MRA, and its
MRA output is of low quality.

- The `guidance_scale` defaults are those of the pinned inference configurations.
- `output_size` axes must be positive multiples of 32. Larger grids need more memory and
  time.
- Outputs are int16, with a diagonal RAS affine from `spacing_mm`. As upstream, decoded
  values are multiplied by 1000, clipped below zero only and truncated, so intensities
  are arbitrary scaled units.
- Skull stripping is a modality embedding, not a brain mask. MR needs no input image.

### CT

`generation_mode` is `from_mask` when `label_map_path` is given and `paired` otherwise.

- **From a mask:** `label_map_path` is a MAISI label NIfTI with labels 0 to 132 and the
  required body label 200, 256×256×128 or 256×256×256, with equal X and Y spacing.
- **Paired, learned mask:** `anatomy` lists the MAISI anatomy to keep, and
  `anatomy_size` gives size controls such as `{"pancreas": 0.3}` (0 to 1, or -1;
  one controlled tumor). It needs the `mask/` weights,
  `configs/label_dict_124_to_132.json` from NV-Generate-CTMR
  (`mask_label_dict_path`) and `datasets/all_anatomy_size_conditions.json` from
  `nvidia/NV-Generate-CT` (`anatomy_size_conditions_path`), found in the weights
  folder or passed explicitly. Unrequested slots, tumors included, come from the
  database row the upstream code selects; request every tumor slot to control it.
- **Paired, archive mask:** without sizes, `mask_database_path` and
  `mask_directory` point at `datasets/candidate_masks_flexible_size_and_spacing_4000.json`
  and the extracted `datasets/all_masks_flexible_size_and_spacing_4000.zip` from
  `nvidia/NV-Generate-CT`, which the weights do not include, and `body_regions`
  filters the candidates. Selected masks go through the upstream augmentation routes.

Paired grids are 256×256×256 (the default) or 256×256×128, at 1.5 mm by default.
Only learned masks use `mask_generation_num_inference_steps` (1000 DDPM steps by default).

**CT intensity QC** is on by default.

- Each image is checked against the pinned per-region median HU statistics and
  regenerated with a derived seed, up to `ct_qc_max_attempts` (2) attempts. If all fail,
  the run raises `ModelExecutionError`.
- `ct_intensity_qc=False` records an opt-out, and `ct_qc_statistics_path` replaces the
  statistics.
- With QC on, outputs are under `stages/ct_qc/attempt-N/`.

| Role | File |
| --- | --- |
| `image` | `synthetic_ct.nii.gz`, float32 HU in [-1000, 1000] |
| `target_mask` | `synthetic_ct_label.nii.gz`. From-mask uses the conditioning labels after filling body holes. Paired runs keep the requested anatomy and fold other anatomy into body label 200. |
| `prepared_mask` | `input_mask_ras.nii.gz`, the input in canonical RAS before any hole filling |
| `mask_qc` | `mask_qc.json` for the generated mask in learned mode or the CT input mask otherwise |
| `conditioning_mask` | Both paired modes condition the CT on the full int16 label map `stages/mask/conditioning_mask.nii.gz` |
| `generated_mask` | Only learned mode returns the int16 label map `stages/mask/generated_mask.nii.gz` |
| `conditioning_mask_qc` | CT input mask report in both paired modes. In archive mode this is the same file as `mask_qc`. |
| `ct_intensity_qc` | `ct_intensity_qc.json` for the accepted attempt when intensity checks are enabled |

The CT and its labels share the prepared mask's grid.

### Other arguments

| Argument | Meaning |
| --- | --- |
| `output_dir` | Directory for the outputs; created when missing |
| `seed` | Integer from 0 to 2⁶⁴ − 1, default 0; paired CT derives the mask and CT seeds from it |
| `num_inference_steps` | 1 to 1000; default 30 |
| `sliding_window_size`, `sliding_window_overlap`, `autoencoder_tp_num_splits` | VAE decode windows in latent voxels (multiples of 16), overlap, and split count (1, 2, 4, 8 or 16) |
| `overwrite` | `False` by default, which refuses to replace existing outputs |
| `precision` | `fast-fp32` (default), `fast-fp16` (convolutions and attention in float16; normalization, conditioning, the scheduler and outputs stay float32), or `source-fp32` (CUDA operation order) |
| `attention_scratch_bytes` | Optional byte budget for attention score matrices; not a total memory limit |

`run` returns `{"outputs": {role: path}, "artifacts": {role: ...}, "details": {...}}`.
`artifacts` says what each output holds: images are `synthetic_image` (CT in HU), label maps list
their MAISI label names, and QC receipts are reports. Run metadata is in `details`.

| Error | Raised when |
| :--- | :--- |
| `InvalidInputError` | Inputs are invalid |
| `AssetNotReadyError` | Weights are missing or mismatched |
| `ModelExecutionError` | The model fails, including a generated mask that fails QC |

### Python API

The module functions port the NV-Generate, MAISI and MONAI components. They take
caller-supplied weights and `mx`, and tensors use NCDHW.

```python
from pathlib import Path

import mlx.core as mx
from mlx_generate_ctmr import attention_memory_budget, precision_mode
from mlx_generate_ctmr.image import sample_image_ncdhw
from mlx_generate_ctmr.maisi_mlx_from_mask import (
    PRODUCTION_UNET_CONSTRUCTOR, PRODUCTION_VAE_CONSTRUCTOR,
)
from mlx_generate_ctmr.weights import load_network

# A downloaded copy of the model repository's mr/ folder.
weights = Path("ctmr-weights/mr/model.safetensors")
vae, _ = load_network(weights, network="vae", mx=mx, configuration="mr")
unet, scale_factor = load_network(weights, network="unet", mx=mx, configuration="mr")

with precision_mode("source-fp32"), attention_memory_budget(512 * 1024**2):
    result = sample_image_ncdhw(
        (128, 128, 128), (1.0, 1.0, 1.0),  # output voxels (D, H, W) and spacing in mm
        unet_weights=unet, vae_weights=vae,
        unet_constructor=PRODUCTION_UNET_CONSTRUCTOR,
        vae_constructor=PRODUCTION_VAE_CONSTRUCTOR,
        mx=mx, scale_factor=scale_factor, configuration="mr", seed=0,
    )
print(result.image.shape, result.affine)  # (1, 1, 128, 128, 128) int16 image
```

- The [Python API reference](https://github.com/MedMLX/mlx-generate-ctmr/blob/main/docs/api.md)
  lists the arguments and results of the MR, VAE, UNet, ControlNet and mask functions.
- `load_network` takes `configuration="ct"`, `"mr"` or `"mr-brain"` and checks parameter
  keys, shapes, finite float32 values and the UNet scale factor.
- The two context managers apply to a complete call in the current thread or task, not
  to a new process; use the runner arguments in worker requests.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `mlx-generate-ctmr-ct`, `mlx-generate-ctmr-mr` and `mlx-generate-ctmr-mr-brain` from an MCP client. Weights download on first use.

For the CLI and MCP server, install the `generate` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[generate,mcp]>=0.18.0"
medmlx doctor mlx-generate-ctmr-mr-brain
medmlx describe mlx-generate-ctmr-mr-brain
```

The generated T1 volume is `outputs/cli-brain/synthetic_mr_brain.nii.gz`.

```sh
medmlx run mlx-generate-ctmr-mr-brain modality=mri_t1 seed=0 output_dir=outputs/cli-brain
```

## License

[Apache-2.0](https://github.com/MedMLX/mlx-generate-ctmr/blob/v0.11.0/LICENSE). See [third-party notices](https://github.com/MedMLX/mlx-generate-ctmr/blob/v0.11.0/THIRD_PARTY_NOTICES.md). Model weights retain their publisher terms. General-MR weights have noncommercial terms; CT component terms require publisher clarification.
