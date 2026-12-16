# PIWM on this machine

This repo predicts future bird's-eye driving frames, then reads **time-to-collision (TTC)** off those frames.

Two separate systems do that work:

1. **World model.** An EDM diffusion UNet. It dreams the next image.
2. **TTC reader.** An Encoder plus a small MLP. It looks at one frame and guesses seconds until a crash.

The world model is trained first. TTC is trained afterward, on frames from that model. Switching the TTC reader does not change the world model.

HiPerGator env: `piwmenv-home` (Python 3.10, conda). Repo on the cluster: `/home/avangara/physics-wm-main`.

## What runs when

| Goal | Command | What it trains or runs |
|---|---|---|
| Train the world model (and the 5× upsampler) | `sbatch scripts/train.sbatch` | Denoiser + upsampler. Does **not** train TTC. |
| Look at predicted frames | `sbatch scripts/predict_baseline.sbatch` | Loads a denoiser checkpoint, rolls out 20 frames, saves images. |
| Train TTC, then score it | `sbatch scripts/train_latent_ttc.sbatch` | Encoder + `TTCPredictor`, then dream-rollout eval. |
| Count parameters | `sbatch scripts/check_sizes.sbatch` | Prints sizes. No training. |

Submit from the repo root after `mkdir -p logs`.

## Picture

```text
                         WORLD MODEL  (train.sbatch)
recorded low-res frames (30×120) + action + soft mask
        │
        ▼
   Denoiser (EDM UNet)  ──►  next low-res frame (30×120)
        │
        │ optional, same training job
        ▼
   Upsampler (second EDM UNet)  ──►  high-res frame (150×600)


                         TTC  (train_latent_ttc.sbatch)
one low-res frame (real, or a dreamed frame)
        │
        ▼
   Encoder  ──►  feature map (256, 2, 8)  ──►  flatten to 4096 numbers
        │
        ▼
   TTCPredictor  ──►  one number: seconds until collision

Decoder exists in the repo for an autoencoder-style comparison.
PIWM frame prediction and TTC eval do not call it.
```

The upsampler is **after** the denoiser, on the image. It is not in front of the Encoder, and it is not between Encoder and Decoder. TTC reads the **low-res** frame.

## Data

Episodes live under the 200-step dataset:

```text
/blue/iruchkin/avangara/dataset_episodes_1000_200steps/
    low_res/train/     low-res frames used to train and to read TTC
    low_res/test/
    full_res/          150×600 frames; used to build the soft mask
```

Each frame the network sees is stored as RGB in **[-1, 1]**.

| Thing | Shape / values |
|---|---|
| Low-res frame | `(3, 30, 120)`, range [-1, 1] |
| Full-res frame | `(3, 150, 600)`, range [-1, 1] |
| Action | one integer, 51 possible actions |
| Soft mask | one extra channel, same height/width as the low-res frame |
| `obs_ttc` | seconds until collision, one number per frame |
| Time per step | `dt = 0.1` seconds |

The soft mask is built from the full-res image (blue traffic, green ego). During world-model training it is concatenated onto the conditioning frames so the UNet can attend to those objects. TTC dream rollouts pass a **zero** mask, so the dream is not steered by a mask the model invented.

## Piece by piece

### Denoiser (the world model)

File: `src/models/diffusion/`. Config: `config/agent/piwm.yaml`.

| | |
|---|---|
| In | Last **4** low-res frames, the actions that go with them, a soft-mask channel, and a noisy guess of the next frame |
| Out | A clean next frame, `(3, 30, 120)` in [-1, 1] |
| How | Start from noise and denoise (Euler, 1 denoising step in the fast sampler). Repeat: drop the oldest frame, append the new one, denoise again |
| Params | about **330.5 million** |

Future actions in eval are the **recorded** actions from the episode. The model does not choose the steering; it only paints the next image given that action.

Errors stack. Step +3 is conditioned on frames the model already dreamed, so a bad early frame makes later frames worse.

### Upsampler

Same training job as the denoiser (`scripts/train.sbatch`). A second, smaller EDM UNet.

| | |
|---|---|
| In | A low-res frame |
| Out | The same moment at **150×600** (5×) |
| Params | about **51.1 million** |

`predict_baseline.sbatch` and TTC eval use the low-res denoiser only. The upsampler is for a high-res picture of a frame the denoiser already predicted.

### Encoder

File: `src/models/encoder_decoder.py`. This is the CNN shared with the other model you compare against.

| | |
|---|---|
| In | One RGB frame. The module itself expects values it can treat like 0–255. The TTC wrapper converts PIWM's [-1, 1] frames into that range before calling it |
| Out | A spatial map `(256 channels, 2, 8)` for a 30×120 frame |
| Params | **8,124,672** |

Four stride-2 downsamples shrink 30×120. The last layer has 256 channels. Flattening is `256 × 2 × 8 = 4096`. That 4096 is **one vector**, not 4096 separate vectors.

`latent_dim` on the TTC head is the length of that vector. The name used to be `mamba_dim`. It is only an input size. There is no Mamba layer in this repo.

The default `TTCPredictor(latent_dim=1024)` is **295,425** parameters and does not match this Encoder. Training builds `TTCPredictor(latent_dim=4096)`, which is **1,081,857** parameters. Using 1024 would mean compressing 4096 numbers down to 1024 first, then retraining the head.

### Decoder

Same file as the Encoder. Turns a spatial latent back into a 3-channel image (`0.5 * tanh`, so about [-0.5, 0.5]).

| | |
|---|---|
| Params | **7,681,795** |

Counted by `scripts/count_params.py` so you can compare with an autoencoder. **Nothing in PIWM training or TTC eval calls it.**

### TTCPredictor

File: `src/models/ttc_predictor.py`.

| | |
|---|---|
| In | The flattened Encoder vector, length 4096. A sequence is `(batch, time, 4096)` |
| Out | Seconds, shape `(batch, time)` or `(batch,)` |
| Inside | Linear 4096→256, ReLU, dropout 0.2, Linear 256→128, ReLU, dropout 0.2, Linear 128→1 |
| Params | **1,081,857** at latent_dim 4096 |

It has no memory. Each frame is scored on its own. The old TTC head (`LatentTTCHead` in `src/models/ttc_head.py`) is different: it pools the UNet bottleneck and runs an LSTM. That version is saved under `ttc_variants/unet_lstm/` and is not what `scripts/` runs today.

### SharedEncoderTTC

File: `src/models/shared_encoder_ttc.py`. Glue only: frame in [-1, 1] → Encoder → flatten → `TTCPredictor`.

Together, Encoder + head are **9,206,529** parameters.

## Training the world model

```bash
sbatch scripts/train.sbatch
```

That runs `python src/main.py` with:

- low-res data: `.../dataset_episodes_1000_200steps/low_res`
- full-res data: `.../dataset_episodes_1000_200steps`
- batch size 8, gradient accumulation 10
- a new run directory: `/blue/iruchkin/avangara/piwm_runs/<date>/<time>/`

The trainer fits **both** the denoiser and the upsampler. Loss inside the denoiser is the EDM denoising loss (predict the clean frame from a noisy one). It is not the pixel MAE you see in TTC plots.

Checkpoints:

```text
/blue/iruchkin/avangara/piwm_runs/<date>/<time>/checkpoints/agent_versions/agent_epoch_XXXXX.pt
```

Config saves an agent every 2 epochs and runs 48 final epochs (`config/trainer.yaml`). Logs from this job are `logs/train_<jobid>.log` relative to the directory you submitted from. Submit from `/home/avangara/physics-wm-main`.

## Testing predicted frames

Edit `scripts/predict_baseline.sbatch` so `--ckpt_path` is the epoch you care about, then:

```bash
sbatch scripts/predict_baseline.sbatch
```

It runs `scripts/visualize_trajectories.py` for 5 test episodes, 20 rollout steps. Images go to the `--output_dir` in that file (currently `/blue/iruchkin/avangara/piwm_tests-2/epoch48`).

The grid is: ground-truth frames, predicted frames, a pixel-error heatmap, and the physics mask. The MSE printed on those images is computed in **0–255** pixel units, so the numbers are large. That is a different scale from TTC pixel loss.

## Training and testing TTC

Active variant: **shared encoder**. Confirm with:

```bash
head -1 scripts/train_latent_ttc.py
```

The first line should say `Train the shared-encoder TTC path`.

```bash
sbatch scripts/train_latent_ttc.sbatch
```

Before submitting, set the three paths at the top of `scripts/train_latent_ttc.sbatch`:

| Variable | Meaning |
|---|---|
| `CKPT` | The **world-model** checkpoint used later to dream frames. Eval needs this. TTC training itself does not. |
| `DATA` | `.../dataset_episodes_1000_200steps/low_res` (the folder that contains `train/` and `test/`) |
| `ENCODER_CKPT` | Weights for `Encoder`. A plain state dict, or a bigger file whose encoder keys start with `encoder.` |

If you do not have encoder weights yet, replace the `--encoder_ckpt "$ENCODER_CKPT" \` line with `--train_encoder \`. The encoder is then trained here with the TTC loss and saved inside the TTC checkpoint (`encoder_state_dict`). The head is `model_state_dict`.

Training details (`scripts/train_latent_ttc.py`):

- 50 epochs, 100 steps per epoch, batch 16, lr `1e-4`
- context length 20: each sample is a short clip of real frames
- loss: **Huber** (`smooth_l1`) between predicted seconds and `obs_ttc`
- the checkpoint that is kept is the one with the best validation **MAE** (mean absolute error, in seconds)
- if `TTC_OUT` already exists and is a shared-encoder checkpoint, training **resumes**. Delete the file to start over.

Default output:

```text
/blue/iruchkin/avangara/piwm_ttc/shared_encoder/best_ttc.pt
```

The same sbatch then runs eval. Eval will not start if training failed (`set -e`).

### What eval actually does

`scripts/evaluate_piwm_ttc.py`, 20 test episodes, 20 lookahead steps:

1. Score TTC on 20 **real** context frames (the head warming up on the true video).
2. From that moment, dream 20 future frames with the denoiser.
3. Score TTC on each **dreamed** frame (the dream line).
4. Score TTC on the **real** frame at the same time (the control line).
5. Compare both to ground-truth `obs_ttc`.

Both lines on `dream_vs_real_control.png` are **error**, in seconds. Lower is better.

- Dream line: how wrong TTC is when the input is a world-model frame.
- Real line: how wrong TTC is when the input is the recorded frame.
- The gap is how much the dreamed video hurts you. The dashed ground truth is on the per-episode trajectory plots, not on this error plot.

### Pixel loss on TTC plots

Dreamed and real frames are mapped from [-1, 1] to **[0, 1]** before the error is computed.

| Metric | Range | Where you see it |
|---|---|---|
| Pixel MAE | 0 to 1 | column `pixel_mae` in the CSV |
| Pixel MSE | 0 to 1 | the pixel plots and `overall_pixel_mse` |
| TTC MAE | seconds | the number to quote: `overall_mae_seconds` |
| TTC MSE / RMSE | seconds² / seconds | also saved; plots often show MSE |

On the old [-1, 1] frame range, MAE could reach 2 and MSE could reach 4. Re-run eval to get the 0–1 pixel numbers.

### Files worth opening

All under the eval `--output_dir` (currently `.../piwm_ttc/shared_encoder/eval_epoch48/`):

| File | Read it for |
|---|---|
| `eval_summary.json` | Headline numbers. Start here. |
| `dream_vs_real_control.png` | Dream error vs real-frame error across the 20 steps |
| `episode_*_ttc_trajectory.png` | One episode: ground truth, dream prediction, real-frame prediction |
| `eval_ttc_predictions.csv` | Every episode × step |
| `eval_horizon_metrics.csv` | Mean error at each lookahead step |
| `latent_ttc_horizon_metrics.png` | TTC MSE, RMSE, MAE, and pixel MSE side by side |

`overall_mae_seconds` is the average TTC error on dreamed frames. `real_control_mae_seconds` is the same head on real frames.

## Switching TTC variants

Only three files differ. The world model code stays put.

```bash
cp ttc_variants/unet_lstm/scripts/* scripts/         # old: UNet bottleneck + LSTM head
cp ttc_variants/shared_encoder/scripts/* scripts/    # current: Encoder + TTCPredictor
```

Details, including which source files each variant needs, are in `ttc_variants/README.md`.

Checkpoints are not interchangeable. A shared-encoder eval refuses a UNet/LSTM checkpoint instead of loading it wrong. The two sbatch files also write to different folders.

If you edit `scripts/train_latent_ttc.py` (or the eval / sbatch next to it), copy those three files back into `ttc_variants/shared_encoder/scripts/` before switching, or the edit is overwritten.

## Parameter check

```bash
sbatch scripts/check_sizes.sbatch
```

Log: `/home/avangara/physics-wm-main/logs/check_sizes_<jobid>.log`.

Approximate counts at 30×120:

| Module | Parameters | In this pipeline? |
|---|---|---|
| Denoiser | 330,490,371 | Yes. This is frame prediction. |
| Upsampler | 51,149,187 | Yes, inside `train.sbatch`. Not used by TTC. |
| Encoder | 8,124,672 | Yes, for TTC. |
| Decoder | 7,681,795 | No. Comparison only. |
| TTCPredictor (`latent_dim=4096`) | 1,081,857 | Yes, for TTC. |
| TTCPredictor default (`latent_dim=1024`) | 295,425 | No. Wrong input size for this Encoder. |
| Old LatentTTCHead (LSTM) | 2,451,329 | Only if you switch to `unet_lstm`. |

`python3 scripts/count_params.py` on a laptop fails with `No module named 'hydra'` because the Mac interpreter does not have the training env. Run it in `piwmenv-home`.

## Path mismatch to watch

`predict_baseline.sbatch` currently points at `piwm_runs-2` and `piwm_tests-2`. `train_latent_ttc.sbatch` still points at `piwm_runs` and a checkpoint dated `2026-10-25/14-12-33`. TTC dreams are only meaningful if `CKPT` is the same world-model file you believe you trained.

The original project page, install steps, and citation stay in `README.md`.
