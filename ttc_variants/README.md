# TTC variants

Two interchangeable ways of reading TTC from PIWM. The world model (EDM UNet) and its
training are identical in both; only the TTC reader differs.

| | `shared_encoder` (active now) | `unet_lstm` (original) |
|---|---|---|
| Features | one frame -> `Encoder` (`src/models/encoder_decoder.py`), flattened | PIWM UNet bottleneck (`extract_latent`) over 4 frames + actions |
| TTC head | `TTCPredictor` (`src/models/ttc_predictor.py`, MLP, per frame) | `LatentTTCHead` (conv + LSTM) |
| Training needs | Encoder weights | PIWM checkpoint |
| Default outputs | `/blue/iruchkin/avangara/piwm_ttc/shared_encoder/` | `/blue/iruchkin/avangara/piwm_ttc/` |

Both write the same eval files (`eval_summary.json`, `eval_ttc_predictions.csv`, plots, ...).

## What is in each folder

Each folder holds its own copy of the only three files that differ:

    scripts/train_latent_ttc.py
    scripts/evaluate_piwm_ttc.py
    scripts/train_latent_ttc.sbatch

`unet_lstm/` is the untouched original. The copies in the repo's `scripts/` are the ones that run.

## Switching

From the repo root (`/home/avangara/physics-wm-main` on HiPerGator):

    cp ttc_variants/unet_lstm/scripts/* scripts/         # back to the original
    cp ttc_variants/shared_encoder/scripts/* scripts/    # to the shared encoder

Then `sbatch scripts/train_latent_ttc.sbatch` as usual.

Which one is active:

    head -1 scripts/train_latent_ttc.py

- `"""Train the shared-encoder TTC path ...` -> `shared_encoder`
- `"""Train LatentTTCHead on frozen PIWM ...` -> `unet_lstm`

If you edit a file in `scripts/`, copy it back into its variant folder before switching,
otherwise the edit is overwritten:

    cp scripts/train_latent_ttc.py scripts/evaluate_piwm_ttc.py scripts/train_latent_ttc.sbatch ttc_variants/shared_encoder/scripts/

## Files both variants rely on (do not delete)

- `unet_lstm`: `src/models/ttc_head.py`, and `extract_latent` in `src/models/diffusion/denoiser.py` and `inner_model.py`
- `shared_encoder`: `src/models/shared_encoder_ttc.py`, `src/models/encoder_decoder.py`, `src/models/ttc_predictor.py`

These live side by side, so switching never touches them.

## Checkpoints are not interchangeable

A TTC checkpoint only works with the variant that trained it. The shared-encoder scripts
refuse a `unet_lstm` checkpoint instead of overwriting or misreading it, and the two
sbatch files write to different folders.

## Encoder weights (`shared_encoder` only)

`scripts/train_latent_ttc.sbatch` expects the Encoder weights the Mamba model uses:

    ENCODER_CKPT=/blue/iruchkin/avangara/shared_encoder/encoder.pt

Accepted: a plain `Encoder` state_dict, or a larger checkpoint whose encoder keys start
with `encoder.`. The encoder is then frozen and only the TTC head is trained.

No weights yet: in the sbatch, replace the line `--encoder_ckpt "$ENCODER_CKPT" \` with
`--train_encoder \`. The encoder is then trained here from scratch with the TTC loss. The
result is saved inside the TTC checkpoint under `encoder_state_dict` (and the head under
`model_state_dict`), so the same weights can be handed to the Mamba side.

Training resumes automatically if the `--save_path` file already exists; delete it to start fresh.

## Comparing against Mamba

For the numbers to be comparable, the Mamba evaluation has to match:

- the same Encoder weights;
- the same latent: the Encoder output flattened, which is 4096 values for 30x120 frames
  (`TTCPredictor` is built with `latent_dim=4096`; the class default of 1024 is the wrong size here);
- the same test episodes, context length (20) and lookahead (20 steps);
- the same error definition: `abs_error` in `eval_ttc_predictions.csv`, averaged into
  `overall_mae_seconds` in `eval_summary.json`.
