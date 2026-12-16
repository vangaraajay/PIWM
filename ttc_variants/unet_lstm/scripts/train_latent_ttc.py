"""Train LatentTTCHead on frozen PIWM denoiser bottleneck features.

Adapted from diamond-latent-ttc/scripts/train_latent_ttc.py for PIWM
(soft-mask channel, larger UNet, Hydra trainer config).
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
from hydra.utils import instantiate
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from agent import Agent
from data import Dataset, BatchSampler, collate_segments_to_batch, Batch
from models.ttc_head import LatentTTCHead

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


def extract_latents_for_sequence(
    agent: Agent,
    obs: torch.Tensor,
    act: torch.Tensor,
    num_cond: int,
    context_len: int,
) -> torch.Tensor:
    """
    Extract bottleneck latents across a context window in one batched pass.
    obs: (B, seq_len, 3, H, W)
    Returns: (B, context_len, C_mid, H_mid, W_mid)
    """
    b, seq_len, c, h, w = obs.shape
    windows_obs = torch.stack([obs[:, t : t + num_cond] for t in range(context_len)], dim=1)
    windows_act = torch.stack([act[:, t : t + num_cond] for t in range(context_len)], dim=1)

    flat_obs = windows_obs.reshape(b * context_len, num_cond, c, h, w)
    flat_act = windows_act.reshape(b * context_len, num_cond)

    flat_z = agent.denoiser.extract_latent(flat_obs, flat_act, mask=None)
    _, c_mid, h_mid, w_mid = flat_z.shape
    return flat_z.reshape(b, context_len, c_mid, h_mid, w_mid)


def train_latent_ttc(args):
    device = torch.device(args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu")
    print(f"Training Latent TTC Predictor on device: {device}")

    config_dir = str(REPO_ROOT / "config")
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(config_name="trainer")

    num_actions = cfg.env.num_actions
    print("Instantiating PIWM Agent...")
    agent = Agent(instantiate(cfg.agent, num_actions=num_actions)).to(device).eval()

    if os.path.exists(args.checkpoint):
        print(f"Loading PIWM checkpoint from {args.checkpoint}...")
        agent.load(args.checkpoint, load_denoiser=True, load_upsampler=False)
        print("PIWM Denoiser weights loaded successfully.")
    else:
        print(f"Warning: Checkpoint {args.checkpoint} not found. Running with initialized weights.")

    for param in agent.denoiser.parameters():
        param.requires_grad = False
    agent.denoiser.eval()

    num_cond = cfg.agent.denoiser.inner_model.num_steps_conditioning
    print(f"PIWM conditioning history steps: {num_cond}")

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

    in_channels = cfg.agent.denoiser.inner_model.channels[-1]
    print(f"LatentTTCHead in_channels={in_channels} (PIWM bottleneck)")
    ttc_head = LatentTTCHead(
        in_channels=in_channels,
        hidden_dim=args.hidden_dim,
        use_temporal_lstm=not args.no_lstm,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(ttc_head.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    best_val_mae = float("inf")
    start_epoch = 1

    if args.resume and os.path.exists(args.save_path):
        print(f"Loading checkpoint to resume from {args.save_path}...")
        try:
            ckpt = torch.load(args.save_path, map_location=device, weights_only=False)
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                ttc_head.load_state_dict(ckpt["model_state_dict"])
                if "optimizer_state_dict" in ckpt:
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                best_val_mae = ckpt.get("val_mae", float("inf"))
                start_epoch = ckpt.get("epoch", 0) + 1
                for _ in range(start_epoch - 1):
                    scheduler.step()
                print(f"--> Resumed from epoch {start_epoch}/{args.epochs} (Best Val MAE: {best_val_mae:.4f}s)")
        except Exception as e:
            print(f"Warning: Failed to resume ({e}). Starting fresh.")

    train_iter = iter(train_loader)
    val_iter = iter(val_loader)
    val_steps = max(10, args.steps_per_epoch // 5)

    print(
        f"\nStarting training from epoch {start_epoch} to {args.epochs} "
        f"({args.steps_per_epoch} steps/epoch) with context_len={args.context_len}..."
    )
    for epoch in range(start_epoch, args.epochs + 1):
        ttc_head.train()
        train_loss_total = 0.0

        pbar = tqdm(range(args.steps_per_epoch), desc=f"Epoch {epoch}/{args.epochs} [Train]")
        for _ in pbar:
            batch = next(train_iter)
            obs = batch.obs.to(device)
            act = batch.act.to(device)

            targets, masks = compute_ttc_targets_for_batch(batch, num_cond=num_cond, dt=args.dt, max_ttc=max_ttc)
            targets = targets.to(device)
            masks = masks.to(device)

            with torch.no_grad():
                latents_seq = extract_latents_for_sequence(agent, obs, act, num_cond, args.context_len)

            pred_ttc, _ = ttc_head(latents_seq)

            if args.loss_fn == "mse":
                loss = F.mse_loss(pred_ttc[masks], targets[masks])
            elif args.loss_fn in ("huber", "smooth_l1"):
                loss = F.smooth_l1_loss(pred_ttc[masks], targets[masks])
            else:
                raise ValueError(f"Unsupported loss function: {args.loss_fn}")

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ttc_head.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_total += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        scheduler.step()
        avg_train_loss = train_loss_total / max(1, args.steps_per_epoch)

        ttc_head.eval()
        val_mae_total = 0.0
        val_mse_total = 0.0
        val_samples = 0
        context_val_mae_total = 0.0
        context_val_mse_total = 0.0
        context_val_samples = 0

        with torch.no_grad():
            for _ in range(val_steps):
                batch = next(val_iter)
                obs = batch.obs.to(device)
                act = batch.act.to(device)

                targets, masks = compute_ttc_targets_for_batch(batch, num_cond=num_cond, dt=args.dt, max_ttc=max_ttc)
                targets = targets.to(device)
                masks = masks.to(device)

                latents_seq = extract_latents_for_sequence(agent, obs, act, num_cond, args.context_len)
                pred_ttc, _ = ttc_head(latents_seq)

                valid_preds = pred_ttc[masks]
                valid_targs = targets[masks]
                if len(valid_preds) > 0:
                    val_mae_total += F.l1_loss(valid_preds, valid_targs, reduction="sum").item()
                    val_mse_total += F.mse_loss(valid_preds, valid_targs, reduction="sum").item()
                    val_samples += len(valid_preds)

                last_mask = masks[:, -1]
                if last_mask.any():
                    last_preds = pred_ttc[:, -1, 0][last_mask]
                    last_targs = targets[:, -1, 0][last_mask]
                    context_val_mae_total += F.l1_loss(last_preds, last_targs, reduction="sum").item()
                    context_val_mse_total += F.mse_loss(last_preds, last_targs, reduction="sum").item()
                    context_val_samples += last_mask.sum().item()

        avg_val_mae = val_mae_total / max(1, val_samples)
        avg_val_mse = val_mse_total / max(1, val_samples)
        avg_context_val_mae = context_val_mae_total / max(1, context_val_samples)
        avg_context_val_mse = context_val_mse_total / max(1, context_val_samples)
        avg_context_val_rmse = avg_context_val_mse ** 0.5

        print(
            f"Epoch {epoch:03d} | Train Loss: {avg_train_loss:.4f} | "
            f"Context Val: MAE={avg_context_val_mae:.4f}s, MSE={avg_context_val_mse:.4f}s², "
            f"RMSE={avg_context_val_rmse:.4f}s | (Seq Avg MAE: {avg_val_mae:.4f}s)"
        )

        if avg_context_val_mae < best_val_mae:
            best_val_mae = avg_context_val_mae
            checkpoint_payload = {
                "epoch": epoch,
                "model_state_dict": ttc_head.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_mae": avg_context_val_mae,
                "val_mse": avg_context_val_mse,
                "seq_val_mae": avg_val_mae,
                "seq_val_mse": avg_val_mse,
                "max_ttc": max_ttc,
                "config": {
                    "in_channels": in_channels,
                    "hidden_dim": args.hidden_dim,
                    "use_temporal_lstm": not args.no_lstm,
                    "context_len": args.context_len,
                    "dt": args.dt,
                    "loss_fn": args.loss_fn,
                },
            }
            torch.save(checkpoint_payload, args.save_path)
            print(f"--> Saved new best model (Context Val MAE: {best_val_mae:.4f}s) to {args.save_path}")

    print(f"\nTraining Complete. Best Context Validation MAE: {best_val_mae:.4f}s. Saved to: {args.save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Latent TTC Head from PIWM UNet features")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to pretrained PIWM agent checkpoint")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to low_res dataset (with train/ and test/)")
    parser.add_argument("--save_path", type=str, default="checkpoints/best_latent_ttc.pt")
    parser.add_argument("--loss_fn", type=str, default="huber", choices=["mse", "huber", "smooth_l1"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--steps_per_epoch", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--context_len", type=int, default=20)
    parser.add_argument("--no_lstm", action="store_true")
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--max_ttc", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    train_latent_ttc(args)
