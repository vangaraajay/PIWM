# Denoiser as an encoder and a decoder

The denoiser is one UNet. The **down path is its encoder**. The **up path is its decoder**. They are not `Encoder` and `Decoder` in `src/models/encoder_decoder.py`.

Both halves see the same side vector on every block: noise level of the target, noise level of the past frames, and the 4 actions. That vector is 2048 numbers.

Frames are RGB in **[-1, 1]**. `sigma_data` is 0.5.

## What goes into the encoder

One training or dream step builds a 16-channel image at 30×120:

| Channels | Source |
|---|---|
| 12 | last 4 frames × 3, stacked. Noised during training |
| 1 | soft mask (full-res blue/green, or zeros) |
| 3 | noisy guess of the next frame |

A 3×3 conv turns those 16 channels into **128**. The map is padded from 30×120 to **32×120** so three stride-2 steps land on whole pixels.

## Encoder (down path)

Four levels. Each level downsamples, then runs 2 residual blocks. Attention turns on at 512 and 1024.

| Level | After downsample | After the blocks |
|---|---|---|
| 0 | 128 × 32 × 120 (no downsample) | 128 × 32 × 120 |
| 1 | 128 × 16 × 60 | 256 × 16 × 60 |
| 2 | 256 × 8 × 30 | 512 × 8 × 30 |
| 3 | 512 × 4 × 15 | **1024 × 4 × 15** |

Every block output is kept as a skip for the decoder.

The encoder output is the bottleneck: **1024 channels, 4×15**. Two more blocks run there (the middle). `extract_latent` returns this map and stops. The normal forward pass does not. It hands the map to the decoder.

## Decoder (up path)

Four levels, reverse order. Each level doubles height and width (nearest-neighbor, then a 3×3 conv), concatenates the matching encoder skips, and runs residual blocks. The last block of each level drops back to the channel count of the encoder level below it.

| Level | After upsample | After the blocks |
|---|---|---|
| 3 | 1024 × 4 × 15 (no upsample) | 512 × 4 × 15 |
| 2 | 512 × 8 × 30 | 256 × 8 × 30 |
| 1 | 256 × 16 × 60 | 128 × 16 × 60 |
| 0 | 128 × 32 × 120 | **128 × 32 × 120** |

Crop off the padding: **128 × 30 × 120**.

GroupNorm, SiLU, and a 3×3 conv take 128 channels down to **3**. That is the decoder output: one RGB map, same size as the noisy guess. The last conv starts at zero.

## What comes out of the decoder

The 3-channel map is not the finished image yet. EDM turns it into a frame:

```text
frame = clamp(c_skip * noisy guess + c_out * decoder output, -1, 1)
```

`c_skip` and `c_out` depend on how noisy the guess was. The result is the predicted next frame, `(3, 30, 120)` in [-1, 1].

During training the loss compares the decoder's 3-channel output to

```text
(clean frame - c_skip * noisy guess) / c_out
```

on real pixels only. That predicted frame is written back into the clip, so the next position's encoder can see it.

At test time the fast sampler starts the guess from pure noise (`sigma` near 5) and takes **one** Euler step down to 0. Dreaming further means dropping the oldest of the 4 frames, appending this new frame, and running the encoder and decoder again.
