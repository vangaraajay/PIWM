"""Train the shared-encoder TTC path on real PIWM frames.

    frame -> Encoder (src/models/encoder_decoder.py) -> flat latent -> TTCPredictor (src/models/ttc_predictor.py)

Frames and obs_ttc labels are the ones the UNet/LSTM variant trains on
(ttc_variants/unet_lstm); only the feature path differs. No PIWM checkpoint is needed
here: the world model only enters at evaluation, where it generates the frames.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data import Dataset, BatchSampler, collate_segments_to_batch, Batch
from models.shared_encoder_ttc import SharedEncoderTTC, load_encoder_weights

OmegaConf.register_new_resolver("eval", eval, replace=True)


def compute_ttc_targets_for_batch(
    batch: Batch,
    num_cond: int,
    dt: float = 0.1,
    max_ttc: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Ground-truth TTC for each step after conditioning.
    Prefers continuous obs_ttc from batch.info; falls back to crash step-counting.
    """
    b, seq_len = batch.end.shape
    num_targets = seq_len - num_cond
    device = batch.end.device

    fallback_val = max_ttc if (max_ttc is not None and max_ttc > 0) else 15.0
    targets = torch.full((b, num_targets, 1), fallback_val, dtype=torch.float32, device=device)
    valid_masks = batch.mask_padding[:, num_cond - 1 : num_cond - 1 + num_targets].clone()

    has_obs_ttc_list = (
        hasattr(batch, "info")
        and isinstance(batch.info, (list, tuple))
        and len(batch.info) > 0
        and isinstance(batch.info[0], dict)
        and "obs_ttc" in batch.info[0]
    )
    has_obs_ttc_dict = hasattr(batch, "info") and isinstance(batch.info, dict) and "obs_ttc" in batch.info

    if has_obs_ttc_list:
        raw_ttc = torch.stack([s_info["obs_ttc"] for s_info in batch.info]).to(device).float()
        for step in range(num_targets):
            curr_idx = num_cond + step - 1
            val = torch.clamp(raw_ttc[:, curr_idx], min=0.0)
            if max_ttc is not None and max_ttc > 0:
                val = torch.clamp(val, max=max_ttc)
            targets[:, step, 0] = val
    elif has_obs_ttc_dict:
        raw_ttc = batch.info["obs_ttc"].to(device).float()
        for step in range(num_targets):
            curr_idx = num_cond + step - 1
            val = torch.clamp(raw_ttc[:, curr_idx], min=0.0)
            if max_ttc is not None and max_ttc > 0:
                val = torch.clamp(val, max=max_ttc)
            targets[:, step, 0] = val
    else:
        for i in range(b):
            end_seq = batch.end[i]
            crash_indices = torch.where(end_seq == 1)[0]
            has_crash = len(crash_indices) > 0
            crash_idx = crash_indices[0].item() if has_crash else -1
            for step in range(num_targets):
                curr_idx = num_cond + step - 1
                if has_crash and curr_idx <= crash_idx:
                    ttc_seconds = (crash_idx - curr_idx) * dt
                    targets[i, step, 0] = min(ttc_seconds, fallback_val)
                else:
                    targets[i, step, 0] = fallback_val

    return targets, valid_masks


def train_latent_ttc(args):
    device = torch.device(args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu")
    print(f"Training shared-encoder TTC predictor on device: {device}")

    config_dir = str(REPO_ROOT / "config")
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(config_name="trainer")

    # Only used to pick the same frames / labels inside each segment as the UNet/LSTM variant.
    num_cond = cfg.agent.denoiser.inner_model.num_steps_conditioning

    train_path = Path(args.dataset_path) / "train"
    if not train_path.exists():
        train_path = Path(args.dataset_path)
    test_path = Path(args.dataset_path) / "test"
    if not test_path.exists():
        test_path = train_path

    print(f"Loading train dataset from {train_path}...")
    train_dataset = Dataset(train_path, None, "train_dataset")
    train_dataset.load_from_default_path()
    print(f"Loading val dataset from {test_path}...")
    val_dataset = Dataset(test_path, None, "test_dataset")
    val_dataset.load_from_default_path()

    print(f"Loaded train dataset: {train_dataset.num_episodes} episodes ({train_dataset.num_steps} steps).")
    print(f"Loaded val dataset: {val_dataset.num_episodes} episodes ({val_dataset.num_steps} steps).")
    if train_dataset.num_episodes == 0:
        raise RuntimeError(f"No episodes found in {train_path}. Run convert_npz_csv_dataset.py first.")

    if args.max_ttc is not None and args.max_ttc > 0:
        max_ttc = args.max_ttc
        print(f"Using user-specified max TTC cap: {max_ttc:.2f}s")
    else:
        max_ttc = None
        print("Training with UNCAPPED continuous TTC targets.")

    seq_len = num_cond + args.context_len
    train_sampler = BatchSampler(
        train_dataset, rank=0, world_size=1, batch_size=args.batch_size, seq_length=seq_len, sample_weights=None
    )
    train_loader = DataLoader(
        train_dataset, batch_sampler=train_sampler, collate_fn=collate_segments_to_batch, num_workers=args.num_workers
    )
    val_sampler = BatchSampler(
        val_dataset, rank=0, world_size=1, batch_size=args.batch_size, seq_length=seq_len, sample_weights=None
    )
    val_loader = DataLoader(
        val_dataset, batch_sampler=val_sampler, collate_fn=collate_segments_to_batch, num_workers=args.num_workers
    )

    train_iter = iter(train_loader)
    val_iter = iter(val_loader)

    frame_hw = tuple(next(val_iter).obs.shape[-2:])
    model = SharedEncoderTTC(frame_hw, hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
    print(f"Frames {frame_hw[0]}x{frame_hw[1]} -> Encoder -> flat latent dim {model.latent_dim} -> TTCPredictor")

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    resume_ckpt = None
    if os.path.exists(args.save_path):
        resume_ckpt = torch.load(args.save_path, map_location=device, weights_only=False)
        if not isinstance(resume_ckpt, dict) or "encoder_state_dict" not in resume_ckpt:
            raise SystemExit(
                f"{args.save_path} already exists and is not a shared-encoder TTC checkpoint "
                "(probably the UNet/LSTM variant). Choose another --save_path so it is not overwritten."
            )
        model.encoder.load_state_dict(resume_ckpt["encoder_state_dict"])
        model.head.load_state_dict(resume_ckpt["model_state_dict"])
    elif args.encoder_ckpt:
        if not os.path.exists(args.encoder_ckpt):
            raise SystemExit(
                f"Encoder checkpoint not found: {args.encoder_ckpt}\n"
                "Point --encoder_ckpt at the Encoder weights the Mamba model uses, or drop it and pass "
                "--train_encoder to train the encoder here."
            )
        load_encoder_weights(model.encoder, args.encoder_ckpt)
        print(f"Loaded Encoder weights from {args.encoder_ckpt}")
    elif not args.train_encoder:
        raise SystemExit(
            "No Encoder weights: pass --encoder_ckpt (the weights the Mamba model uses), "
            "or --train_encoder to train the encoder here together with the TTC head."
        )

    model.encoder.requires_grad_(args.train_encoder)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"Encoder is {'TRAINED with the TTC loss' if args.train_encoder else 'frozen'}.")

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_val_mae = float("inf")
    start_epoch = 1
    if resume_ckpt is not None:
        optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        best_val_mae = resume_ckpt["val_mae"]
        start_epoch = resume_ckpt["epoch"] + 1
        for _ in range(start_epoch - 1):
            scheduler.step()
        print(
            f"--> Resumed {args.save_path} from epoch {start_epoch}/{args.epochs} "
            f"(Best Val MAE: {best_val_mae:.4f}s). Delete that file to start fresh."
        )

    def predict(obs: torch.Tensor) -> torch.Tensor:
        """Segment frames (B, seq_len, 3, H, W) -> TTC (B, context_len, 1), aligned with the targets."""
        frames = obs[:, num_cond - 1 : num_cond - 1 + args.context_len]
        with torch.set_grad_enabled(args.train_encoder and model.training):
            latents = model.encode(frames)
        return model.head(latents).unsqueeze(-1)

    val_steps = max(10, args.steps_per_epoch // 5)

    print(
        f"\nStarting training from epoch {start_epoch} to {args.epochs} "
        f"({args.steps_per_epoch} steps/epoch) with context_len={args.context_len}..."
    )
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        train_loss_total = 0.0

        pbar = tqdm(range(args.steps_per_epoch), desc=f"Epoch {epoch}/{args.epochs} [Train]")
        for _ in pbar:
            batch = next(train_iter)
            targets, masks = compute_ttc_targets_for_batch(batch, num_cond=num_cond, dt=args.dt, max_ttc=max_ttc)
            targets = targets.to(device)
            masks = masks.to(device)

            pred_ttc = predict(batch.obs.to(device))

            if args.loss_fn == "mse":
                loss = F.mse_loss(pred_ttc[masks], targets[masks])
            elif args.loss_fn in ("huber", "smooth_l1"):
                loss = F.smooth_l1_loss(pred_ttc[masks], targets[masks])
            else:
                raise ValueError(f"Unsupported loss function: {args.loss_fn}")

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()

            train_loss_total += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        scheduler.step()
        avg_train_loss = train_loss_total / max(1, args.steps_per_epoch)

        model.eval()
        val_mae_total = 0.0
        val_mse_total = 0.0
        val_samples = 0

        with torch.no_grad():
            for _ in range(val_steps):
                batch = next(val_iter)
                targets, masks = compute_ttc_targets_for_batch(batch, num_cond=num_cond, dt=args.dt, max_ttc=max_ttc)
                targets = targets.to(device)
                masks = masks.to(device)

                pred_ttc = predict(batch.obs.to(device))

                valid_preds = pred_ttc[masks]
                valid_targs = targets[masks]
                if len(valid_preds) > 0:
                    val_mae_total += F.l1_loss(valid_preds, valid_targs, reduction="sum").item()
                    val_mse_total += F.mse_loss(valid_preds, valid_targs, reduction="sum").item()
                    val_samples += len(valid_preds)

        avg_val_mae = val_mae_total / max(1, val_samples)
        avg_val_mse = val_mse_total / max(1, val_samples)

        print(
            f"Epoch {epoch:03d} | Train Loss: {avg_train_loss:.4f} | "
            f"Val: MAE={avg_val_mae:.4f}s, MSE={avg_val_mse:.4f}s², RMSE={avg_val_mse ** 0.5:.4f}s"
        )

        if avg_val_mae < best_val_mae:
            best_val_mae = avg_val_mae
            checkpoint_payload = {
                "epoch": epoch,
                # Head and encoder are stored separately so each loads straight into a bare
                # models.ttc_predictor.TTCPredictor / models.encoder_decoder.Encoder.
                "model_state_dict": model.head.state_dict(),
                "encoder_state_dict": model.encoder.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_mae": avg_val_mae,
                "val_mse": avg_val_mse,
                "max_ttc": max_ttc,
                "config": {
                    "ttc_variant": "shared_encoder",
                    "frame_hw": list(frame_hw),
                    "latent_dim": model.latent_dim,
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "encoder_ckpt": args.encoder_ckpt,
                    "train_encoder": args.train_encoder,
                    "context_len": args.context_len,
                    "dt": args.dt,
                    "loss_fn": args.loss_fn,
                },
            }
            torch.save(checkpoint_payload, args.save_path)
            print(f"--> Saved new best model (Val MAE: {best_val_mae:.4f}s) to {args.save_path}")

    print(f"\nTraining Complete. Best Validation MAE: {best_val_mae:.4f}s. Saved to: {args.save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train shared Encoder -> TTCPredictor on PIWM frames")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to low_res dataset (with train/ and test/)")
    parser.add_argument("--encoder_ckpt", type=str, default=None, help="Encoder weights shared with the Mamba model")
    parser.add_argument("--train_encoder", action="store_true", help="Train the encoder with the TTC loss instead of freezing it")
    parser.add_argument("--save_path", type=str, default="checkpoints/best_shared_encoder_ttc.pt")
    parser.add_argument("--loss_fn", type=str, default="huber", choices=["mse", "huber", "smooth_l1"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--steps_per_epoch", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--context_len", type=int, default=20, help="Frames used per sampled segment")
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--max_ttc", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    train_latent_ttc(args)
