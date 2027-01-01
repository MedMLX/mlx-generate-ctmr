# MLX Generate CTMR Python API (`mlx_generate_ctmr`)

`run` generates a scan and writes NIfTI files. The other functions work on arrays:
load the networks with `load_network`, sample a latent, then decode it with the VAE.
Tensors are NCDHW. Import submodule functions from their module, for example
`from mlx_generate_ctmr.vae import decode_vae_ncdhw`.

## Generate a scan

### `run`

```python
run(
    *,
    model: ModelId,
    output_dir: _PathArg,
    weights_path: _PathArg | None = None,
    modality: str | int | None = None,
    output_size: Sequence[int] | None = None,
    spacing_mm: Sequence[float] | None = None,
    guidance_scale: float | None = None,
    guidance_execution: GuidanceExecution = 'batched',
    label_map_path: _PathArg | None = None,
    anatomy: Sequence[str] | None = None,
    anatomy_size: Mapping[str, float] | None = None,
    mask_weights_path: _PathArg | None = None,
    mask_label_dict_path: _PathArg | None = None,
    anatomy_size_conditions_path: _PathArg | None = None,
    generation_mode: GenerationMode | None = None,
    body_regions: Sequence[str] = (),
    mask_database_path: _PathArg | None = None,
    mask_directory: _PathArg | None = None,
    seed: int = 0,
    num_inference_steps: int | None = None,
    mask_generation_num_inference_steps: int | None = None,
    sliding_window_size: Sequence[int] | None = None,
    sliding_window_overlap: float | None = None,
    autoencoder_tp_num_splits: int | None = None,
    overwrite: bool = False,
    ct_intensity_qc: bool | None = None,
    ct_qc_statistics_path: _PathArg | None = None,
    ct_qc_max_attempts: int = 2,
    attention_scratch_bytes: int | None = None,
    precision: Precision = 'fast-fp32',
) -> RunResult[str]
```

Run NV-Generate for one configuration and write NIfTI outputs.

`model` selects the configuration: `mlx-generate-ctmr-ct`, `mlx-generate-ctmr-mr` or `mlx-generate-ctmr-mr-brain` (MedMLX passes the declared ID). CT dispatches further on `generation_mode`; arguments marked CT below are refused for the MR configurations. A supplied CT mask selects `from_mask` by default; otherwise CT defaults to `paired`. MR produces an image without a label map.

For CT, each generated image is checked against per-region median HU statistics (`ct_intensity_qc`, on by default). A rejected image is regenerated with a derived seed, up to `ct_qc_max_attempts` attempts in total (default 2); if every attempt is rejected a `ModelExecutionError` is raised. Passing `ct_intensity_qc=False` records an explicit opt-out. CT QC cannot be enabled for MR; a statistics override or nondefault attempt count requires enabled QC.

`attention_scratch_bytes` opts into request-scoped query chunk sizing for dense self/cross-attention, including every QC retry. It budgets three FP32 score matrices; weights, Q/K/V, outputs, allocator cache and backend workspace are excluded. See `attention_memory_budget` for the exact scope. The original token-threshold policy remains the default. Under `precision="fast-fp32"` the image networks' self-attention computes scores block by block and needs no budget; mask-generation attention still uses it.

`precision` selects the image UNet/ControlNet/VAE-decoder and paired-mask UNet/VAE arithmetic (see `mlx_generate_ctmr.precision`). `"fast-fp32"` (default) uses native FP32 operations, with M5 split-FP16 neural-accelerator kernels where hardware and macOS support them and ordinary MLX GPU operations otherwise. It accumulates in a different reduction order and decodes without `autoencoder_tp_num_splits` splits, which only bound memory. `"fast-fp16"` uses 1-MMA FP16 NAX convolutions and FP16 NAX flash attention while keeping GroupNorm statistics, time/conditioning embeddings, scheduler arithmetic, and final UNet/VAE outputs in FP32. `"source-fp32"` keeps the CUDA operation order the seeded references and the retained pretrained MR-Brain comparison used, and the mask UNet's generic MLX ops.

**Arguments**

- `output_dir`: Directory for generated NIfTI files and associated records.
- `model`: MedMLX model ID of the configuration, described above.
- `weights_path`: Optional selected native model folder. Omit to download the `ct`, `mr` or `mr-brain` subfolder of `MedMLX/mlx-generate-ctmr`; CT also downloads its paired-mask companion folder. Uses `model.safetensors` with `vae.`/`unet.` tensor prefixes (also `controlnet.` for CT). The UNet must include `scale_factor`. Conversion receipts are not required.
- `modality`: Modality name or integer index. CT uses "ct". General MR accepts "mri" or "mri_t1". MR-Brain accepts "mri_t1", "mri_t2", "mri_flair", "mri_mra" or "mri_swi", each with an optional "_skull_stripped" suffix. Both MR configurations default to "mri_t1".
- `output_size`: Requested three-axis voxel shape for CT paired or MR generation. CT from-mask takes its shape from the mask and rejects this argument.
- `spacing_mm`: Requested voxel spacing in mm for CT paired or MR generation. CT from-mask takes spacing from the mask and rejects this argument.
- `guidance_scale`: MR classifier-free guidance scale; rejected for CT.
- `guidance_execution`: `"batched"` (default) or lower-memory `"sequential"` for MR.
- `label_map_path`: CT from-mask input NIfTI (`.nii` or `.nii.gz`) with MAISI labels 0..132 and required body-envelope label 200.
- `anatomy`: Canonical MAISI names to retain in CT paired output; required for paired mode and rejected for from-mask and MR.
- `anatomy_size`: CT paired size controls keyed by selected anatomy, with scales 0..1 or -1. A nonempty mapping selects learned mask generation with the managed weights. Without it, paired CT needs a separate mask archive supplied via mask_database_path and mask_directory. Unspecified slots, including tumors, come from the selected source database row, so a mask can contain a tumor that was not requested.
- `mask_weights_path`: Native mask UNet and VAE directory for learned paired CT. Automatic CT downloads use the managed root's `mask` folder beside `ct`. With explicit local weights, `<weights_path>/mask` is used when present. An explicit value overrides discovery. Uses mask-generation `model.safetensors` with `unet.`/`vae.` prefixes. The UNet must include `scale_factor`; no conversion receipt is required.
- `mask_label_dict_path`: Source label-remapping JSON for learned paired CT.
- `anatomy_size_conditions_path`: Source anatomy-size database for learned paired CT.
- `generation_mode`: CT `from_mask` or `paired`; MR accepts `image` or None.
- `body_regions`: Body-region filters for archive-based paired CT; cannot be combined with anatomy-size controls.
- `mask_database_path`: Candidate-mask database for archive-based paired CT.
- `mask_directory`: Directory containing the candidate masks for archive-based paired CT.
- `seed`: Nonnegative root seed below 2**64; paired CT derives separate mask and CT seeds.
- `num_inference_steps`: Image-generation steps, 1..1000; None uses the default.
- `mask_generation_num_inference_steps`: Learned paired CT mask steps, 1..1000. Requires `anatomy_size`.
- `sliding_window_size`: Three positive multiples of 16 for latent decoding, or None for the configuration default.
- `sliding_window_overlap`: Decoder window overlap in [0, 1), or None for the default.
- `autoencoder_tp_num_splits`: Decoder split count 1, 2, 4, 8 or 16, or None for default.
- `overwrite`: Allow existing output files to be replaced.
- `ct_intensity_qc`: Enable or disable CT intensity QC; None enables it for CT.
- `ct_qc_statistics_path`: Optional CT QC statistics file; requires enabled CT QC.
- `ct_qc_max_attempts`: Maximum positive number of CT generation attempts, default 2.
- `attention_scratch_bytes`: Optional positive byte budget for attention score matrices, with exclusions described above.
- `precision`: `"fast-fp32"` (default), `"fast-fp16"`, or `"source-fp32"`.

Returns `{"outputs": {role: absolute posix path}, "artifacts": {role: ...}, "details": {...}}`. The details record seeds, shapes, dtypes, timings, peak MLX memory and the upstream and weight pins. Outputs are synthetic and need human review.

`artifacts` describes every output role. All NIfTI files are in `image_physical` space on a generated or reoriented grid, so none sets `grid_of`. `image` is a `synthetic_image` (CT in `HU`; MR has no units). The CT label maps (`target_mask`, `prepared_mask`, `conditioning_mask`, `generated_mask`) are `label_map` artifacts whose labels are the nonzero MAISI values that file contains, named from the MAISI label table. CT returns a `mask_qc` JSON report. Both paired modes also return `conditioning_mask` and `conditioning_mask_qc`. Only learned mode returns `generated_mask`. With intensity checks enabled, `ct_intensity_qc` points to the accepted attempt's JSON report.

**Raises**

- `InvalidInputError`: If an argument is invalid or an output exists and `overwrite` is false.
- `AssetNotReadyError`: If converted weights or reference files are missing or do not match the pinned catalog.
- `MissingDependencyError`: If MLX or its Metal GPU is unavailable.
- `ModelExecutionError`: If generation fails or every CT QC attempt is rejected.

## Load weights and set precision

### `load_network`

```python
load_network(
    path: Path,
    *,
    network: str,
    mx: MlxRuntime,
    catalog: Mapping[str, object] | None = None,
    configuration: str = 'ct',
) -> tuple[dict[str, Array], float | None]
```

Load one native image network (`"vae"`, `"unet"` or `"controlnet"`).

Returns `(weights, scale_factor)`. `weights` maps tensor names to float32 arrays in Torch layouts (convolution weights are transposed back from the channels-last layout stored on disk). `scale_factor` is the checkpoint's latent scale for the UNet and `None` for the other networks. `path` is an `.safetensors` file. A file named `model.safetensors` uses `<network>.`-prefixed keys; other files use unprefixed keys for one network. Every selected tensor is checked against the catalog for name, shape, dtype and finiteness. Host tensors are read and converted individually while the safetensors mapping is open. A conversion receipt is not required.

**Raises**

- `InvalidInputError`: If the file does not match the configured tensor catalog.

### `precision_mode`

```python
precision_mode(precision: Precision) -> Generator[None]
```

Select the image-network precision for calls made inside the block.

Nested calls restore the previous precision, including on exceptions. Like `attention_memory_budget` the setting is isolated between threads/tasks and does not propagate into newly spawned processes.

### `attention_memory_budget`

```python
attention_memory_budget(max_bytes: int) -> Generator[None]
```

Limit estimated dense attention scratch per evaluated query chunk.

The estimate includes three score-sized arrays (QK product, scaled scores, probabilities), using at least FP32 storage. It excludes weights, Q/K/V, outputs, backend workspace and allocator cache, so it is not a process memory limit. Nested calls restore the previous budget, including on exceptions. Each query still attends to all keys; query partitioning may change the runtime kernel shape, so bitwise equivalence is not guaranteed by this option. Use around a complete CT/MR generation call. Without this explicit option the qualified, token-threshold chunking policy is retained.

## Sample MR and decode it with the VAE

`sample_image_ncdhw` does both steps. To run them separately:

```python
import mlx.core as mx
from medmlx_core.weights import weights_dir
from mlx_generate_ctmr.maisi_mlx_from_mask import PRODUCTION_VAE_CONSTRUCTOR
from mlx_generate_ctmr.mr import sample_mr_latent_ncdhw
from mlx_generate_ctmr.vae import decode_vae_ncdhw
from mlx_generate_ctmr.weights import load_network

# Downloads the weights on first use.
path = weights_dir("mlx-generate-ctmr-mr-brain") / "model.safetensors"
unet, scale_factor = load_network(path, network="unet", mx=mx, configuration="mr-brain")
vae, _ = load_network(path, network="vae", mx=mx, configuration="mr-brain")

mx.random.seed(0)
noise = mx.random.normal((1, 4, 32, 32, 32))  # a quarter of the output size on each axis
latent = sample_mr_latent_ncdhw(
    noise, unet, modality_code=9, spacing_mm=(1.5, 1.5, 1.5), guidance_scale=2.0, mx=mx
)
_, image = decode_vae_ncdhw(
    latent / scale_factor, vae, constructor=PRODUCTION_VAE_CONSTRUCTOR, mx=mx
)
print(image.shape)  # (1, 1, 128, 128, 128)
```

### `sample_image_ncdhw`

```python
sample_image_ncdhw(
    output_size: Sequence[int],
    spacing_mm: Sequence[float] | RealArray,
    *,
    unet_weights: Mapping[str, Array],
    vae_weights: Mapping[str, Array],
    unet_constructor: RflowConstructor,
    vae_constructor: VaeConstructor,
    mx: MlxRuntime,
    scale_factor: float,
    configuration: str = 'ct',
    modality: str | int | None = None,
    guidance_scale: float | None = None,
    guidance_execution: str = 'batched',
    seed: int | None = None,
    latent: Array | None = None,
    num_inference_steps: int = 30,
    roi: Sequence[int] = (80, 80, 80),
    overlap: float = 0.4,
) -> ImageArrays
```

Sample an image from noise (no ControlNet, mask or CT-specific QC).

`output_size` is the output volume shape in voxels (array axes D, H, W); each value must be a positive multiple of `4 * 2**(len(num_channels) - 1)` from `unet_constructor` (32 for the production constructor). `spacing_mm` is the voxel size in mm along the same axes and is fed to the network as `spacing * 100` rounded through FP16. The latent is `(1, in_channels, D/4, H/4, W/4)`. Provide a non-negative `seed` (seeds MLX's global RNG) or a ready `latent`. `guidance_scale=None` uses the configuration default; `modality=None` the configuration's default modality. `scale_factor` is the UNet checkpoint's latent scale. `roi`/`overlap` set the VAE decode window in latent voxels.

**Raises**

- `ValueError`: If a size, seed, latent, scale or guidance value is invalid.
- `InvalidInputError`: If the configuration or modality is unsupported.

### `sample_mr_latent_ncdhw`

```python
sample_mr_latent_ncdhw(
    latent: Array,
    weights: Mapping[str, Array],
    *,
    modality_code: int,
    spacing_mm: Sequence[float],
    guidance_scale: float,
    mx: MlxRuntime,
    num_inference_steps: int = 30,
    constructor: RflowConstructor = PRODUCTION_UNET_CONSTRUCTOR,
) -> Array
```

Sample an MR latent with modality classifier-free guidance.

`latent` is the initial noise `(1, 4, D, H, W)`. Each step runs a doubled batch, conditioned class (`modality_code`, an index of 8 or more) first and unconditional class 0 second, with identical spacing and time, then applies `unconditional + guidance_scale * (conditioned - unconditioned)`. Returns the final latent, not yet divided by the scale factor.

**Raises**

- `InvalidInputError`: If the latent shape, modality code, guidance scale or spacing is invalid.

### `decode_vae_ncdhw`

```python
decode_vae_ncdhw(
    latent: Array,
    weights: Mapping[str, Array],
    *,
    constructor: VaeConstructor,
    mx: MlxRuntime,
    arithmetic: VaeArithmetic = ops,
) -> tuple[Array, Array]
```

Decode a latent: `post_quant_conv` then the decoder.

`latent` is `(N, latent_channels, D, H, W)` and must already be divided by the autoencoder scale factor. Returns `(post_quant, decoded)` where `decoded` has `out_channels` channels and spatial axes multiplied by `2 ** (len(num_channels) - 1)` (4 for the production constructor). `arithmetic` selects the primitives (`medmlx_core.ops` by default, `source_vae` for the CUDA-matched path).

## CT from a label mask

### `sample_ct_from_mask_ncdhw`

```python
sample_ct_from_mask_ncdhw(
    label: HostArray,
    spacing_mm: Sequence[float],
    *,
    unet_weights: Mapping[str, Array],
    controlnet_weights: Mapping[str, Array],
    vae_weights: Mapping[str, Array],
    unet_constructor: RflowConstructor,
    controlnet_constructor: ControlnetConstructor,
    vae_constructor: VaeConstructor,
    mx: MlxRuntime,
    scale_factor: float,
    seed: int | None = None,
    latent: Array | None = None,
    num_inference_steps: int = 30,
    guidance_scale: float = 0.0,
    affine: HostArray | None = None,
    roi: Sequence[int] = (48, 48, 64),
    overlap: float = 0.6666,
) -> FromMaskArrays
```

Generate a CT latent and volume from a MAISI label map with MLX.

`label` is a host integer array `(N, 1, D, H, W)` of MAISI label ids (0..132 plus body 200, which must be present) with each spatial size a multiple of 4. `spacing_mm` is the voxel size in mm along the same axes. `scale_factor` is the UNet checkpoint's latent scale (no default is supplied). Provide either `seed` (seeds MLX's global RNG) or a ready `latent` of shape `(N, 4, D/4, H/4, W/4)`. `num_inference_steps` is the rflow step count; `guidance_scale` must be 0 (the CT path uses ControlNet, not guidance). `roi`/`overlap` set the VAE decode window in latent voxels. `affine` is carried through to the result unchanged. Label validation and affine handling use host arrays; neural inference uses MLX. Result MLX arrays are evaluated.

**Raises**

- `ValueError`: If `label`, `latent`, `spacing_mm`, `affine`, `scale_factor` or `guidance_scale` is invalid, or neither `seed` nor `latent` is given.

### `denoise_unet_ncdhw`

```python
denoise_unet_ncdhw(
    x: Array,
    timesteps: Array,
    class_labels: Array | None,
    spacing: Array | None,
    weights: Mapping[str, Array],
    *,
    constructor: RflowConstructor,
    mx: MlxRuntime,
    down_block_additional_residuals: Sequence[Array] | None = None,
    mid_block_additional_residual: Array | None = None,
    top_region_index: Array | None = None,
    bottom_region_index: Array | None = None,
) -> tuple[Array, Array]
```

Run one denoiser pass; returns `(t_emb, y)`.

`x` is the noisy latent `(N, in_channels, D, H, W)` float32 and `y` the network output `(N, out_channels, D, H, W)` (a velocity for rflow-CT/MR, the noise estimate for ddpm-ct). `t_emb` is the sinusoidal timestep embedding `(N, num_channels[0])`. `timesteps` is `(N,)` in 0..1000 and `class_labels` `(N,)` int. `spacing` is `(N, 3)` voxel size in mm multiplied by 100 (see `condition.spacing_tensor_ncdhw`). `weights` is a flat state dict with Torch tensor layouts (`Linear` `(out, in)`). `down_block_additional_residuals` and `mid_block_additional_residual` are the ControlNet outputs added to the skip connections and the mid block.

`top_region_index`/`bottom_region_index` are the `(N, 4)` ddpm-ct body-region one-hot inputs (`include_top_region_index_input` and `include_bottom_region_index_input`); rflow-ct leaves both `None`. The timestep range, one-hot values, and matching batch sizes are caller expectations rather than validations performed by this entry point.

**Raises**

- `ValueError`: If an input has the wrong shape, a required conditioning input is missing, or the constructor requests an unsupported feature.

### `controlnet_residuals_ncdhw`

```python
controlnet_residuals_ncdhw(
    x: Array,
    timesteps: Array,
    class_labels: Array | None,
    cond: Array,
    weights: Mapping[str, Array],
    *,
    constructor: ControlnetConstructor,
    mx: MlxRuntime,
    conditioning_scale: float = 1.0,
    conditioning_embedding: Array | None = None,
) -> tuple[list[Array], Array]
```

Run the ControlNet; returns `(down, mid)` residuals for the UNet.

`x` is the noisy latent `(N, in_channels, D, H, W)`. `cond` is the packed label condition `(N, 8, D*s, H*s, W*s)` (see `condition.binarize_labels_ncdhw`) with `s = 2 ** (len(conditioning_embedding_num_channels) - 1)`, i.e. 4 for the released network. `down` has one residual per UNet skip connection and `mid` one for the mid block; both are multiplied by `conditioning_scale`. `timesteps` and `class_labels` are as in `unet.denoise_unet_ncdhw`. `conditioning_embedding` may reuse `encode_controlnet_condition_ncdhw`'s float32 `(N, num_channels[0], D, H, W)` result for the same condition and weights. Only the mask encoder is reused; latent/time-dependent blocks run on every call. Shape and dtype are checked, but provenance remains caller-owned.

**Raises**

- `ValueError`: If shapes do not match the constructor, a required input is missing, or the constructor requests an unsupported feature.

## Generate and clean a label mask

### `sample_mask_labels_ncdhw`

```python
sample_mask_labels_ncdhw(
    *,
    anatomy_size: HostArray,
    unet_weights: Mapping[str, Array],
    vae_weights: Mapping[str, Array],
    label_id_map: Sequence[int] | HostArray,
    scale_factor: float,
    constructor: MaskUnetConstructor = PRODUCTION_MASK_UNET_CONSTRUCTOR,
    vae_constructor: VaeConstructor,
    mx: MlxRuntime,
    num_inference_steps: int = 1000,
    input_noise: Array | None = None,
    latent_shape: Sequence[int] = (1, 4, 64, 64, 64),
    seed: int = 0,
    schedule: MaskDdpmSchedule | None = None,
    step_noises: Sequence[Array] | None = None,
    decode_roi: Sequence[int] = (48, 48, 64),
    decode_overlap: float = 0.6666,
) -> tuple[Array, Array]
```

Sample a paired-mask latent and decode it to canonical MAISI label ids.

Returns `(latent, labels)` where `labels` is `(N, 1, 4D, 4H, 4W)` int32 holding ids remapped through `label_id_map` (see `mask_decode.load_mask_label_id_map`), before any host post-processing. `scale_factor` is the mask UNet checkpoint's latent scale; `decode_roi` and `decode_overlap` set the VAE decode window in latent voxels.

### `postprocess_mask`

```python
postprocess_mask(labels: HostArray, *, target_tumor_label: int | None) -> IntArray
```

Clean up a generated MAISI label volume, following the pinned source without Torch.

`labels` is a 3D array of MAISI ids (axes `(X, Y, Z)`). The body support is eroded, reduced to its largest 26-connected component and re-dilated; selected organ labels undergo largest-component filtering; tumor labels other than the target are replaced by their host organ, and the target tumor is closed and refined against its host organ. `target_tumor_label` is `None` or one of 23, 24, 26, 27, 128. Returns an int16 array of the same shape. Like the pinned source, enclosed background is left unfilled; the CT stage conditions on this map unchanged.

Two source behaviors are deliberately not reproduced: the hepatic-union threshold, whose `>1` test cannot hold for mutually exclusive labels, and restoration outside retained support, which would resurrect rejected components. Original hepatic vessel voxels inside retained support are restored as liver label 1, and airway voxels inside body support are restored as airway label 132.

**Raises**

- `ValueError`: If `target_tumor_label` is unsupported, `labels` is not 3D, or a lung tumor has no labeled neighboring tissue.
