# Technical notes

## VAE decode windows

As in NV-Generate's `dynamic_infer`, a latent with no more voxels than the decode
window is decoded in one pass. A larger latent is tiled with Gaussian blending, the
window clamped to the latent on each axis. The default windows are 48×48×64 latent
voxels for CT and 80³ for MR. The 64×64×32 latent of a 256×256×128 CT therefore
decodes in one pass, although two of its axes are longer than the window, and a
256³ CT decodes in four windows.

## 256³ CT from a mask

On an M5 Max, the peak MLX allocation fell from **9.33 to 7.56 GiB** during
VAE decoding. Median decode time increased by 1.11 s. The released v0.8.1
decoder and the initial cleanup that shared the window-placement code both
peaked at 9.33 GiB on this input.

| Stage or measurement | v0.8.1 | Depth-slab decoder |
| --- | ---: | ---: |
| Denoising peak MLX allocation (GiB) | 5.09 | 5.09 |
| Decoding peak MLX allocation (GiB) | 9.33 | 7.56 |
| Denoising (s) | 6.20 | 6.14 |
| VAE decoding and window blending (s) | 10.62 | 11.73 |
| Full runner call (s) | 18.79 | 19.89 |
| Peak process footprint (GiB) | 35.11 | 33.50 |

The highest allocation occurred in a full-resolution VAE residual block.
The accelerator path evaluates its two convolutions in eight-plane depth
slabs, keeping one neighboring plane on each side. Normalization uses the
whole spatial extent of each channel group. The shortcut projection runs
as the second convolution consumes each slab. The four decode windows
accumulate Gaussian weights on the latent grid, where each weight represents
a 4×4×4 block of decoded voxels.

The table gives medians of six alternating fresh-process pairs on an M5 Max
(128 GB), MLX 0.32.5, with checkpoint `080ba61`. Both variants used the same
256³ abdominal MAISI label mask at 1.5 mm, seed 0, 30 steps, intensity QC off
and the default `fast-fp32` arithmetic with split-FP16 convolution operands
and FP32 accumulation. The MLX peak counter was reset between
denoising and decoding. The public runner also reported 7.56 GiB with its
ordinary whole-run counter. Process footprint comes from macOS `time -l`.
The 96.9% paired ratios were 0.798–0.810 for the decode allocation and
1.008–1.220 for decode time.

Every run produced byte-identical compressed CT and label NIfTI files. When
both decoders received the same saved 30-step latent, all 16,777,216 decoded
FP32 voxels matched bit for bit before intensity conversion.

## Paired CT: learned-mask decoding

The mask autoencoder upsamples with ConvTranspose3d (kernel 3, stride 2, padding 1,
output padding 1). MLX 0.32.5 evaluates this configuration by unfolding all 27 taps
over the zero-dilated output grid. For the 64-channel input of the last upsample in
one 48×48×64 latent window (96×96×128 voxels), that unfold peaked at 63.3 GiB to
produce a 2.25 GiB output. The fast path now computes each of the eight output
parities as a stride-1 convolution with its one or two taps per axis and writes it
into a preallocated output. Each decode window also releases its decoded logits and
their reordered copy before the blending accumulator evaluates.

| Measurement | Unfold | Phase convolutions |
| --- | ---: | ---: |
| Last upsample, one window: peak MLX allocation (GiB) | 63.3 | 3.4 |
| Last upsample, one window (s) | 1.73 | 0.18 |
| 256³ mask decode: peak MLX allocation (GiB) | 69.5 | 16.7 |
| 256³ mask decode (s) | 17.7 | 7.2 |

A complete paired run (two anatomy entries, one size control, seed 0, 1000 mask
steps, 30 CT steps, intensity QC off) took 183 s and peaked at 8.6 GB during mask
generation. CT generation from the same 256³ mask peaked at 8.1 GB.

The phase route reorders float32 sums. On the released weights with a standard
normal input, its outputs differed from the unfold by at most 2.6e-6 at magnitudes
up to 2.2, and on a 32³ output corner it was closer to a float64 reference than the
unfold (maximum error 1.25e-6 against 1.68e-6). It matches Torch's ConvTranspose3d
within rtol 1e-5 and atol 1e-6. Decoding the same random 64³ latent changed 6 of
16,777,216 labels. The `source-fp32` path keeps the unfold.

The upsample comparison used six alternating fresh-process pairs at a smaller input
(48×48×64 voxels, 64 channels): warm time fell to 0.138–0.142 of the unfold (97%
interval) and peak process footprint growth from 8,101 to 619 MB. The other figures
are single M5 Max (128 GB) runs with MLX 0.32.5, the released mask weights and the
default `fast-fp32` precision.

## Released MRI measurements

With MLX 0.32.5, released weights, seed 0, 30 steps and default `fast-fp32`
precision, `mlx-generate-ctmr-mr-brain` peaked at 7.0 GB on a 256×256×128
grid with guided batch 2. General `mlx-generate-ctmr-mr` peaked at 7.5 GB
on a 128×256×256 grid. Both figures are whole-run MLX allocations.
