import sys, os, argparse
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
from models.mask_utils import build_mask_from_fullres
from data.dataset import Dataset, DonaldFullResDataset
from data.segment import SegmentId

def tensor_to_image(tensor):
    img = tensor.detach().cpu().numpy()
    img = np.transpose(img, (1, 2, 0))
    img = (img + 1.0) / 2.0 * 255.0
    return np.clip(img, 0, 255).astype(np.uint8)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, default="outputs/2026-08-14/19-02-20/checkpoints/agent_versions/agent_epoch_00022.pt")
    parser.add_argument("--episode_idx", type=int, default=15)
    parser.add_argument("--rollout_steps", type=int, default=10)
    parser.add_argument("--output_img", type=str, default="sweep_steps3.png")
    parser.add_argument("--data_low_res", type=str, default="/home/r.kothamasu/research/donald_processed")
    parser.add_argument("--data_full_res", type=str, default="/home/r.kothamasu/research/sorted_ttc_padding_fix")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Evaluating checkpoint: {args.ckpt_path}")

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
    for k, v in ckpt.items():
        if k.startswith("denoiser."):
            denoiser_sd[k[len("denoiser."):]] = v
    missing, unexpected = denoiser.load_state_dict(denoiser_sd, strict=True)
    print(f"[LOAD CHECK] missing={missing}, unexpected={unexpected}")
    denoiser.to(device)
    denoiser.eval()
    print(f"[INFO] Denoiser loaded ({sum(p.numel() for p in denoiser.parameters())} params)")

    sampler_config = DiffusionSamplerConfig(
        num_steps_denoising=3,
        sigma_min=2e-3,
        sigma_max=5.0,
        rho=7,
        order=1,
        s_churn=0.0,
        s_cond=0.005,
    )
    sampler = DiffusionSampler(denoiser, sampler_config)

    dataset_full_res = DonaldFullResDataset(Path(args.data_full_res))
    test_dataset = Dataset(Path(args.data_low_res) / "test", dataset_full_res, "test_dataset", cache_in_ram=True)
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
    print(f"[INFO] Observation shape: {obs.shape}")

    gt_frames = []
    pred_frames = []
    mse_losses = []

    print("\n--- Starting Evaluation ---")
    with torch.no_grad():
        for step in range(K):
            t_idx = num_cond + step
            gt_frame = obs[t_idx]
            gt_frames.append(gt_frame)
            print(f"[INPUT STATS] t={t_idx}: prev_obs mean={prev_obs.mean().item():.4f}, std={prev_obs.std().item():.4f}, min={prev_obs.min().item():.4f}, max={prev_obs.max().item():.4f}")

            prev_obs_batch = prev_obs.unsqueeze(0)
            act_batch = act[step:num_cond+step].unsqueeze(0)

            episode_id = args.episode_idx
            seg_full = test_dataset[SegmentId(episode_id, t_idx - 1, t_idx)]
            full_res_frame = seg_full.info["full_res"].to(device)
            mask = build_mask_from_fullres(full_res_frame, H, W, gain=0.45)

            pred, _ = sampler.sample(prev_obs_batch, act_batch, prev_mask=mask)
            pred_frame = pred.squeeze(0)
            pred_frames.append(pred_frame)
            print(f"[PRED STATS] t={t_idx}: min={pred_frame.min().item():.4f}, max={pred_frame.max().item():.4f}, mean={pred_frame.mean().item():.4f}, std={pred_frame.std().item():.4f}")

            mse = F.mse_loss(pred_frame, gt_frame).item()
            mse_losses.append(mse)
            prev_obs = torch.cat([prev_obs[1:], pred_frame.unsqueeze(0)], dim=0)

    mean_mse = np.mean(mse_losses)
    print(f"\n[RESULTS] Episode {args.episode_idx} | Rollout {K} steps | Mean MSE: {mean_mse:.6f}\n")

    fig, axes = plt.subplots(2, K, figsize=(3 * K, 6))
    for i in range(K):
        axes[0, i].imshow(tensor_to_image(gt_frames[i]))
        axes[0, i].set_title(f"GT t={num_cond+i}")
        axes[0, i].axis("off")
        axes[1, i].imshow(tensor_to_image(pred_frames[i]))
        axes[1, i].set_title(f"Pred t={num_cond+i}")
        axes[1, i].axis("off")
    plt.suptitle(f"Ep {args.episode_idx} | {os.path.basename(args.ckpt_path)} | MSE: {mean_mse:.4f}", fontsize=14)
    plt.tight_layout()
    plt.savefig(args.output_img, dpi=150)
    plt.close()
    print(f"[INFO] Saved to: {args.output_img}")

if __name__ == "__main__":
    main()
