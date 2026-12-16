# Denoiser if `Encoder` and `Decoder` were put inside it

This is a design note. Nothing here is wired up. The running denoiser is still the UNet in `README_DENOISER.md`. `Encoder` and `Decoder` live in `src/models/encoder_decoder.py`. Today only `Encoder` is used, and only by the TTC head, on one finished RGB frame.

The picture below is what the low-res denoiser would be if that pair replaced the UNet's front and back.

Noise is still added **before** those networks run. `apply_noise` adds Gaussian noise to the clean next frame. The networks predict a 3-channel residual. EDM still turns that residual into a frame:

```text
frame = clamp(c_skip * noisy guess + c_out * residual, -1, 1)
```

`sigma_data` is 0.5. Frames are RGB in **[-1, 1]**. The fast sampler still takes one Euler step from `sigma` near 5.

## What would stay

One training or dream step still builds a 16-channel image at 30×120:

| Channels | Source |
|---|---|
| 12 | last 4 frames × 3, stacked. Noised during training |
| 1 | soft mask (full-res blue/green, or zeros) |
| 3 | noisy guess of the next frame |

The noise level and the 4 actions are still packed into one **2048**-number vector. The upsampler is a second, smaller UNet and is outside this swap.

## The three parts

```text
16-channel stack at 30×120
        |
Encoder          front. 4 stride-2 stages. No condition vector.
        |
256 × 2 × 8      latent
        |
middle            two blocks on that latent, reading the 2048-number vector
        |
Decoder          back. 4 nearest ×2 stages.
        |
3-channel residual
        |
EDM mix          frame in [-1, 1], written back for the next step
```

The middle is the piece that would have to be written. `encoder_decoder.py` has no block that reads the 2048-number vector. The UNet's middle cannot sit here: it expects **1024 × 4 × 15**.

## Front: `Encoder`

Defaults: depths `[2, 2, 2, 2]`, channels `[128, 192, 256, 256]`, attention off. A 3×3 conv goes from 3 channels to 128. Each level runs 2 residual blocks, saves that map, then a stride-2 conv. On a 30×120 frame:

| Level | After the blocks (skip) | After downsample |
|---|---|---|
| 0 | 128 × 30 × 120 | 128 × 15 × 60 |
| 1 | 192 × 15 × 60 | 192 × 8 × 30 |
| 2 | 256 × 8 × 30 | 256 × 4 × 15 |
| 3 | 256 × 4 × 15 | **256 × 2 × 8** |

The latent is the map **after** the last downsample: **256 × 2 × 8**. Flattened, that is 4096. The current UNet bottleneck is **1024 × 4 × 15** (61440 values) and still sits at the resolution of its last blocks, because that UNet only downsamples three times and pads 30×120 to 32×120 first.

`Encoder` also divides its input by 255 and subtracts 0.5, which is the uint8 path used for TTC.

## Middle

Two residual blocks at **256 × 2 × 8**, attention on, conditioned the way the UNet's middle is: AdaGroupNorm from the 2048-number vector (noise level of the target, noise level of the past frames, 4 actions). Output shape stays **256 × 2 × 8**.

That module is not in the repo. Leaving it out means the actions and the noise level never enter the network.

## Back: `Decoder`

Same channel list, four nearest-neighbor ×2 stages, then a 3×3 conv and `0.5 * tanh`. Skips default to off. Starting from 2×8:

| Level | After upsample | Skip the encoder saved | After the blocks |
|---|---|---|---|
| 3 | 256 × 4 × 16 | 256 × 4 × 15 | 256 × 4 × 16 |
| 2 | 256 × 8 × 32 | 256 × 8 × 30 | 192 × 8 × 32 |
| 1 | 192 × 16 × 64 | 192 × 15 × 60 | 128 × 16 × 64 |
| 0 | 128 × 32 × 128 | 128 × 30 × 120 | **128 × 32 × 128** |

The conv then makes **3 × 32 × 128**, with values in about **[-0.5, 0.5]**.

The denoiser slot needs **3 × 30 × 120**, unbounded. The current UNet reaches that by cropping the padded 32×120 map and using a zero-init conv with no `tanh`.

## Problems

**The front does not take the 16-channel stack.** `Encoder.startconv` is 3 input channels. The denoiser's stack is 16: four past frames, the mask, and the noisy next frame. Passing only the noisy next frame keeps the class unchanged and drops the history and the mask, so the step cannot see the clip it is continuing.

**The `/255` step wipes the denoiser's values.** TTC hands the encoder pixels in 0–255. The denoiser has already scaled frames by `1 / sigma_data`, so they sit around [-2, 2]. Dividing those by 255 collapses them to about 0.

**Actions have nowhere to go.** Residual blocks in this file use plain GroupNorm. The 2048-number vector is built in `InnerModel` and every UNet block reads it. This encoder and decoder have no argument for it. Two different actions produce the same residual.

**The noise level only shows up as louder pixels, and then the `/255` removes that too.** The UNet also gets `c_noise = log(sigma) / 4` inside every block, which is how a one-step sampler at `sigma` 5 differs from a training step at a small sigma.

**The latent is a different grid.** 256 × 2 × 8 versus the UNet's 1024 × 4 × 15. The old middle, `extract_latent`, and any UNet checkpoint tensor at that bottleneck do not match. Encoder plus decoder is about **16 million** parameters (8.1 million + 7.7 million). The current denoiser is about **330 million**, with channels 128, 256, 512, 1024 and attention on the last two levels.

**Four downsamples do not undo to 30×120.** Stride-2 on odd sizes gives 30×120 → 15×60 → 8×30 → 4×15 → 2×8. Four exact ×2 ups give 2×8 → 4×16 → 8×32 → 16×64 → 32×128. The loss and the write-back into the clip both expect 30×120. The UNet avoids this by padding to 32×120 and cropping on the way out.

**Skips do not line up, and they are off anyway.** `use_skips` defaults to `False`. Turning it on adds each skip with a 1×1 conv. The channel counts match, the spatial sizes do not (4×16 against 4×15, 8×32 against 8×30, 16×64 against 15×60, 32×128 against 30×120), so the add fails. The UNet concatenates skips that were saved at the same size it upsamples back to.

**`0.5 * tanh` cannot represent the training target.** The loss fits the residual to `(clean - c_skip * noisy) / c_out`. `c_out` tops out near `sigma_data` (0.5), so a clean pixel at ±1 already asks for a residual near ±2, and low noise asks for a larger one. The decoder can only emit ±0.5. At the sampler's `sigma` of 5, `c_out` is about 0.5, so that capped residual can only move the frame by about **±0.25**. The UNet's last conv is unbounded and starts at zero, so early training predicts `c_skip * noisy`. This decoder's last conv is randomly initialized.

**The epoch-48 checkpoint cannot load.** Its weights are the UNet. This pair would train from scratch. After the edits that make the shapes fit (16 input channels, no `/255`, a condition vector in the blocks, padding back to 30×120, no `tanh`), the front is a different network from the Mamba encoder that flattens a plain 3-channel frame to 4096.

The TTC path can keep using `Encoder` on a finished frame either way. That use is the one already in `SharedEncoderTTC`. It does not require this denoiser swap.
