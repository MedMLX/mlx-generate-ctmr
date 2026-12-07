# Technical notes

## 256³ CT from a mask

On an M5 Max, the peak MLX allocation fell from **9.33 to 7.56 GiB** during
VAE decoding. Median decode time increased by 1.11 s. The released v0.8.1
decoder and the initial cleanup that shared the window-placement code both
peaked at 9.33 GiB on this input. The earlier release measurement was 10.8 GiB.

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

## Released MRI measurements

With MLX 0.32.5, released weights, seed 0, 30 steps and default `fast-fp32`
precision, `mlx-generate-ctmr-mr-brain` peaked at 8.1 GiB on a 256×256×128
grid with guided batch 2. General `mlx-generate-ctmr-mr` peaked at 8.1 GiB
on a 128×256×256 grid. Both figures are whole-run MLX allocations.
