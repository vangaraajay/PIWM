#!/usr/bin/env python3
"""
test_checkpoint_upsampled.py
-----------------------------
Evaluates PIWM with 1-step or multi-step denoiser at low-res (30x120),
then optionally applies 5x Upsampler for display-only (150x600).
The upsampler does NOT feed back into the autoregressive loop.
"""

import sys
import os
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

repo_root = os.path.abspath(os.path.dirname(__file__))
if repo_root not in sys.path:
    sys.path.append(repo_root)
src_path = os.path.join(repo_root, "src")
if src_path not in sys.path:
    sys.path.append(src_path)

from models.diffusion.denoiser import Denoiser, DenoiserConfig
from models.diffusion.inner_model import InnerModelConfig
from models.diffusion.diffusion_sampler import DiffusionSampler, DiffusionSamplerConfig
from data.dataset import Dataset
from data.segment import SegmentId


def tensor_to_image(tensor):
    img = tensor.detach().cpu().numpy()
    img = np.transpose(img, (1, 2, 0))
    img = (img + 1.0) / 2.0 * 255.0
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Evaluate PIWM Checkpoint with Display-Only Upsampling")
    parser.add_argument("--ckpt_path", type=str, default="outputs/2026-08-14/19-02-20/checkpoints/agent_versions/agent_epoch_00033.pt")
    parser.add_argument("--steps", type=int, default=1, help="Denoising steps")
    parser.add_argument("--order", type=int, default=1, help="Integration order (1: Euler)")
    parser.add_argument("--use_upsampler", action="store_true", help="Apply 5x Upsampler for display only")
    parser.add_argument("--up_steps", type=int, default=1, help="Upsampler denoising steps")
    parser.add_argument("--episode_idx", type=int, default=15)
    parser.add_argument("--rollout_steps", type=int, default=10)
    parser.add_argument("--output_img", type=str, default="checkpoint_test_ep15_sharp.png")
    parser.add_argument("--data_low_res", type=str, default="/home/r.kothamasu/research/donald_processed")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Evaluating checkpoint: {args.ckpt_path}")
    print(f"[INFO] Denoising steps: {args.steps} | Order: {args.order} | Upsampler (display only): {args.use_upsampler}")

    # Build Denoiser
    inner_cfg = InnerModelConfig(
        img_channels=3,
        num_steps_conditioning=4,
        cond_channels=2048,
        depths=[2, 2, 2, 2],
        channels=[128, 256, 512, 1024],
        attn_depths=[0, 0, 1, 1],
        num_actions=51,
        extra_cond_channels=1,
    )
    denoiser_cfg = DenoiserConfig(
        inner_model=inner_cfg,
        sigma_data=0.5,
        sigma_offset_noise=0.1,
        noise_previous_obs=True,
    )
    denoiser = Denoiser(denoiser_cfg)

    ckpt = torch.load(args.ckpt_path, map_location=device, weights_only=False)
    denoiser_sd = {}
    upsampler_sd = {}
    for k, v in ckpt.items():
        if k.startswith("denoiser."):
            denoiser_sd[k[len("denoiser."):]] = v
        elif k.startswith("upsampler."):
            upsampler_sd[k[len("upsampler."):]] = v

    denoiser.load_state_dict(denoiser_sd)
    denoiser.to(device)
    denoiser.eval()
    print(f"[INFO] Denoiser loaded ({sum(p.numel() for p in denoiser.parameters())} params)")

    # Denoiser Sampler
    sampler_config = DiffusionSamplerConfig(
        num_steps_denoising=args.steps,
        sigma_min=2e-3,
        sigma_max=5.0,
        rho=7,
        order=args.order,
        s_churn=0.0,
        s_cond=0.005,
    )
    sampler = DiffusionSampler(denoiser, sampler_config)

    # Optional Upsampler (display-only, not in autoregressive loop)
    upsampler = None
    upsampler_sampler = None
    if args.use_upsampler and len(upsampler_sd) > 0:
        up_inner_cfg = InnerModelConfig(
            img_channels=3,
            num_steps_conditioning=1,
            is_upsampler=True,
            cond_channels=2048,
            depths=[2, 2, 2, 2],
            channels=[64, 64, 128, 256],
            attn_depths=[0, 0, 0, 1],
            num_actions=51,
            extra_cond_channels=0,
        )
        up_denoiser_cfg = DenoiserConfig(
            inner_model=up_inner_cfg,
            sigma_data=0.5,
            sigma_offset_noise=0.1,
            noise_previous_obs=False,
            upsampling_factor=5,
        )
        upsampler = Denoiser(up_denoiser_cfg)
        upsampler.load_state_dict(upsampler_sd)
        upsampler.to(device)
        upsampler.eval()
        print(f"[INFO] 5x Upsampler loaded ({sum(p.numel() for p in upsampler.parameters())} params)")

        up_sampler_config = DiffusionSamplerConfig(
            num_steps_denoising=args.up_steps,
            sigma_min=2e-3,
            sigma_max=5.0,
            rho=7,
            order=1,
            s_churn=0.0,
            s_cond=0.0,
        )
        upsampler_sampler = DiffusionSampler(upsampler, up_sampler_config)
    elif args.use_upsampler:
        print("[WARN] --use_upsampler set but no upsampler weights found in checkpoint!")

    # Load test dataset
    test_dataset = Dataset(Path(args.data_low_res) / "test", None, "test_dataset", cache_in_ram=True)
    test_dataset.load_from_default_path()
    print(f"[INFO] Test dataset: {test_dataset.num_episodes} episodes, {test_dataset.num_steps} steps")

    num_cond = 4
    K = args.rollout_steps
    total_frames = num_cond + K

    seg_id = SegmentId(args.episode_idx, 0, total_frames)
    segment = test_dataset[seg_id]

    obs = segment.obs.to(device)
    act = segment.act.to(device)
    prev_obs = obs[:num_cond].clone()
    _, _, H, W = obs.shape

    gt_frames = []
    pred_frames_lowres = []
    mse_losses = []

    # === STEP 1: Autoregressive rollout at LOW-RES ONLY (30x120) ===
    print("\n--- Autoregressive Rollout (Low-Res 30x120) ---")
    with torch.no_grad():
        for step in range(K):
            t_idx = num_cond + step
            gt_frame = obs[t_idx]
            gt_frames.append(gt_frame)

            print(f"[INPUT STATS] t={t_idx}: prev_obs mean={prev_obs.mean().item():.4f}, std={prev_obs.std().item():.4f}")

            prev_obs_batch = prev_obs.unsqueeze(0)
            act_batch = act[step:num_cond+step].unsqueeze(0)

            zero_mask = torch.zeros(1, 1, H, W, device=device)
            pred, _ = sampler.sample(prev_obs_batch, act_batch, prev_mask=zero_mask)
            pred_frame = pred.squeeze(0)
            pred_frames_lowres.append(pred_frame)

            print(f"[PRED STATS] t={t_idx}: min={pred_frame.min().item():.4f}, max={pred_frame.max().item():.4f}, mean={pred_frame.mean().item():.4f}")

            mse = F.mse_loss(pred_frame, gt_frame).item()
            mse_losses.append(mse)

            # Feed LOW-RES prediction back into conditioning (NOT upsampled)
            prev_obs = torch.cat([prev_obs[1:], pred_frame.unsqueeze(0)], dim=0)

    mean_mse = np.mean(mse_losses)
    print(f"\n[RESULTS] Episode {args.episode_idx} | Steps {args.steps} | Rollout {K} steps | Mean MSE: {mean_mse:.6f}\n")

    # === STEP 2: Apply 5x Upsampler for DISPLAY ONLY ===
    display_gt = gt_frames
    display_pred = pred_frames_lowres

    if upsampler_sampler is not None:
        print("--- Applying 5x Upsampler for Display ---")
        display_gt = []
        display_pred = []
        with torch.no_grad():
            for i in range(K):
                # Upsample GT for display
                gt_hi = F.interpolate(gt_frames[i].unsqueeze(0), scale_factor=5, mode="bicubic", align_corners=False)
                display_gt.append(gt_hi.squeeze(0))

                # Upsample prediction through learned upsampler
                low_res_up = F.interpolate(pred_frames_lowres[i].unsqueeze(0), scale_factor=5, mode="bicubic", align_corners=False)
                up_prev_obs = torch.stack([low_res_up.squeeze(0), low_res_up.squeeze(0)], dim=0).unsqueeze(0)
                pred_hi, _ = upsampler_sampler.sample(up_prev_obs, None)
                display_pred.append(pred_hi.squeeze(0))
                print(f"[UPSAMPLE] t={num_cond+i}: done ({pred_hi.shape[-2]}x{pred_hi.shape[-1]})")

    # === STEP 3: Save Visualization Grid ===
    fig, axes = plt.subplots(2, K, figsize=(3 * K, 6))
    for i in range(K):
        axes[0, i].imshow(tensor_to_image(display_gt[i]))
        axes[0, i].set_title(f"GT t={i+4}")
        axes[0, i].axis("off")
        axes[1, i].imshow(tensor_to_image(display_pred[i]))
        axes[1, i].set_title(f"Pred t={i+4}")
        axes[1, i].axis("off")

    up_tag = " (5x display)" if upsampler_sampler else ""
    plt.suptitle(f"Ep {args.episode_idx} | {os.path.basename(args.ckpt_path)} | Steps: {args.steps}{up_tag} | MSE: {mean_mse:.4f}", fontsize=14)
    plt.tight_layout()
    plt.savefig(args.output_img, dpi=150)
    plt.close()
    print(f"[INFO] Saved to: {args.output_img}")


if __name__ == "__main__":
    main()
