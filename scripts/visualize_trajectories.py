#!/usr/bin/env python3
import numpy as np
if not hasattr(np, 'float_'):
    np.float_ = np.float64
if not hasattr(np, 'complex_'):
    np.complex_ = np.complex128

"""
visualize_trajectories.py
─────────────────────────
Qualitative evaluation of the PIWM denoiser.

For each selected test episode, runs the denoiser autoregressively for
K steps and saves a visualization grid showing:
  Row 1: Ground-truth frames
  Row 2: PIWM predicted frames
  Row 3: Absolute pixel-error heatmap
  Row 4: Physics mask overlay (what the model uses as guidance)

Usage:
    python scripts/visualize_trajectories.py                     # default settings
    python scripts/visualize_trajectories.py --num_episodes 10   # more episodes
    python scripts/visualize_trajectories.py --rollout_steps 50  # longer rollout
    python scripts/visualize_trajectories.py --ckpt_path /path/to/state.pt
"""

import sys, os, argparse
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.append(repo_root)
src_path = os.path.join(repo_root, "src")
if src_path not in sys.path:
    sys.path.append(src_path)

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("eval", eval, replace=True)

from src.data.episode import Episode
from src.data.dataset import Dataset, DonaldFullResDataset
from src.agent import Agent
from src.models.mask_utils import build_mask_from_fullres, set_mask_params
from src.utils import set_seed


# ─── helpers ──────────────────────────────────────────────────────────

def tensor_to_image(t: torch.Tensor) -> np.ndarray:
    """Convert [-1,1] float tensor (C,H,W) → uint8 (H,W,C) numpy."""
    t_np = t.detach().cpu().numpy()
    if t_np.ndim == 3:
        t_np = t_np.transpose(1, 2, 0)
    return np.clip((t_np + 1.0) / 2.0 * 255.0, 0, 255).astype(np.uint8)


def count_colored_blobs(frame_np: np.ndarray, channel: int, thresh: float = 0.4) -> int:
    """Count approximate number of distinct colored blobs in a channel.
    
    Uses connected-component analysis on thresholded channel.
    channel: 0=red, 1=green, 2=blue.
    """
    try:
        import cv2
        gray = frame_np[:, :, channel].astype(np.float32) / 255.0
        # suppress other channels
        other = np.max(np.delete(frame_np, channel, axis=2), axis=2).astype(np.float32) / 255.0
        mask = ((gray > thresh) & ((gray - other) > 0.1)).astype(np.uint8) * 255
        # Opening erases objects only a few pixels across, i.e. every car at 30x120
        if mask.shape[0] >= 100:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        n_labels, _ = cv2.connectedComponents(mask)
        return max(0, n_labels - 1)  # subtract background
    except ImportError:
        return -1  # cv2 not available


def count_green_blobs(frame_np: np.ndarray) -> tuple:
    """Count green (ego) blobs in an (H,W,3) frame in [0,1]; also flag near-uniform frames."""
    blank = bool(frame_np.std() < 0.02)
    blobs = count_colored_blobs((np.clip(frame_np, 0, 1) * 255).astype(np.uint8), 1)
    return blobs, blank


def compute_physics_annotations(gt_frames: list, pred_frames: list) -> dict:
    """Compute physics sanity-check annotations for a trajectory."""
    annotations = {
        "gt_vehicle_counts": [],
        "pred_vehicle_counts": [],
        "gt_ego_present": [],
        "pred_ego_present": [],
        "per_frame_mse": [],
    }
    for gt, pred in zip(gt_frames, pred_frames):
        gt_np = gt if isinstance(gt, np.ndarray) else tensor_to_image(gt)
        pred_np = pred if isinstance(pred, np.ndarray) else tensor_to_image(pred)
        
        # Count blue blobs (traffic vehicles)
        annotations["gt_vehicle_counts"].append(count_colored_blobs(gt_np, 2))
        annotations["pred_vehicle_counts"].append(count_colored_blobs(pred_np, 2))
        
        # Check ego presence (green blobs)
        annotations["gt_ego_present"].append(count_colored_blobs(gt_np, 1) > 0)
        annotations["pred_ego_present"].append(count_colored_blobs(pred_np, 1) > 0)
        
        # Per-frame MSE
        mse = np.mean((gt_np.astype(np.float32) - pred_np.astype(np.float32)) ** 2)
        annotations["per_frame_mse"].append(mse)
    
    return annotations


# ─── main visualization ──────────────────────────────────────────────

@torch.no_grad()
def run_autoregressive_rollout(
    denoiser,
    obs_sequence: torch.Tensor,    # (T, C, H, W) – full episode obs in [-1,1]
    act_sequence: torch.Tensor,    # (T,) – actions
    full_res_frames: torch.Tensor | None,  # (T, C, Hf, Wf) if available
    num_cond: int,
    rollout_steps: int,
    device: torch.device,
    mask_gain_infer: float = 0.45,
) -> dict:
    """Run the denoiser autoregressively and collect GT/pred frame pairs."""
    
    from models.diffusion import DiffusionSampler, DiffusionSamplerConfig
    
    sampler_cfg = DiffusionSamplerConfig(
        num_steps_denoising=20,
        sigma_min=0.002,
        sigma_max=5.0,
        rho=7,
        order=1,
        s_churn=0.0,
        s_cond=0.005,
    )
    sampler = DiffusionSampler(denoiser, sampler_cfg)
    
    T = obs_sequence.shape[0]
    C, H, W = obs_sequence.shape[1:]
    max_steps = min(rollout_steps, T - num_cond)
    
    # Initialize buffer with conditioning frames
    obs_buffer = obs_sequence[:num_cond].unsqueeze(0).to(device)  # (1, n, C, H, W)
    
    gt_frames = []
    pred_frames = []
    mask_frames = []
    
    frame_results = []
    
    for step in range(max_steps):
        t_idx = num_cond + step
        if t_idx >= T:
            break
            
        gt_frame = obs_sequence[t_idx]
        act = act_sequence[t_idx - 1: t_idx].unsqueeze(0).to(device)  # (1, 1)
        # Build mask from full-res if available
        mask = None
        extra_cond = getattr(denoiser.cfg.inner_model, 'extra_cond_channels', 0)
        if extra_cond > 0:
            if full_res_frames is not None and t_idx - 1 < full_res_frames.shape[0] and t_idx - 1 >= 0:
                fr = full_res_frames[t_idx - 1].unsqueeze(0).to(device)
                mask = build_mask_from_fullres(fr, H, W, mask_gain_infer)
            else:
                mask = torch.zeros(1, 1, H, W, device=device)
                
            print(f"[t={t_idx}] mask min={mask.min().item():.4f} max={mask.max().item():.4f} "
                  f"mean={mask.mean().item():.4f} nonzero_frac={(mask > 0.01).float().mean().item():.4f}")
        else:
            mask = None
        
        # Prepare input: last num_cond frames
        prev_obs = obs_buffer[:, -num_cond:]  # (1, n, C, H, W)
        
        # Sample next frame
        # Build action tensor for conditioning
        act_cond = act_sequence[t_idx - num_cond: t_idx].unsqueeze(0).to(device)
        
        # Build input: last num_cond frames (for flat sampling input)
        prev_obs_flat = prev_obs.reshape(1, num_cond * C, H, W)
        if mask is not None:
            prev_obs_with_mask = torch.cat((prev_obs_flat, mask), dim=1)
        else:
            prev_obs_with_mask = prev_obs_flat
        
        print(f"[INPUT STATS] t={t_idx}: prev_obs mean={prev_obs.mean():.4f}, std={prev_obs.std():.4f}, min={prev_obs.min():.4f}, max={prev_obs.max():.4f}, act={act_cond.squeeze().tolist()}")
        next_obs, trajectory = sampler.sample(prev_obs, act_cond, mask)
        print(f"[PRED STATS] t={t_idx}: min={next_obs.min():.4f}, max={next_obs.max():.4f}, mean={next_obs.mean():.4f}, std={next_obs.std():.4f}")
        
        frame_np = ((next_obs.squeeze(0).permute(1, 2, 0).cpu().numpy() + 1) / 2).clip(0, 1)
        gt_np = ((gt_frame.permute(1, 2, 0).cpu().numpy() + 1) / 2).clip(0, 1)
        blobs, blank = count_green_blobs(frame_np)
        gt_blobs, _ = count_green_blobs(gt_np)
        # Count raw green pixels in [0, 1] frame
        g_ch = frame_np[..., 1]
        r_ch = frame_np[..., 0]
        b_ch = frame_np[..., 2]
        green_px = int(((g_ch > 0.3) & (g_ch > r_ch * 1.3) & (g_ch > b_ch * 1.3)).sum())
        frame_results.append((t_idx, blobs, gt_blobs, blank, green_px))
        
        gt_frames.append(gt_frame.cpu())
        pred_frames.append(next_obs.squeeze(0).cpu())
        if mask is not None:
            mask_frames.append(mask.squeeze(0).cpu())
        else:
            mask_frames.append(torch.zeros(1, H, W))
        
        # Autoregressive: feed prediction back
        next_obs_expanded = next_obs.unsqueeze(1)  # (1, 1, C, H, W)
        obs_buffer = torch.cat([obs_buffer, next_obs_expanded], dim=1)
    
    # Judge against the ground-truth frame, not a fixed count of 1
    all_pass = all((not blank) and (blobs == gt_blobs) for _, blobs, gt_blobs, blank, _ in frame_results)
    print("\n=== GREEN CAR CHECK RESULTS ===")
    for t_idx, blobs, gt_blobs, blank, green_px in frame_results:
        status = "OK" if (not blank and blobs == gt_blobs) else "FAIL"
        print(f"  t={t_idx:3d}  pred_blobs={blobs}  gt_blobs={gt_blobs}  green_px={green_px:3d}  blank={blank}  -> {status}")
    print(f"OVERALL: {'PASS' if all_pass else 'FAIL'}")
    
    return {
        "gt_frames": gt_frames,
        "pred_frames": pred_frames,
        "mask_frames": mask_frames,
        "cond_frames": [obs_sequence[i].cpu() for i in range(num_cond)],
    }


def create_trajectory_grid(
    result: dict,
    episode_id: int,
    annotations: dict,
    output_path: Path,
    max_display_frames: int = 20,
):
    """Create a 4-row visualization grid and save to disk."""
    
    gt = result["gt_frames"]
    pred = result["pred_frames"]
    masks = result["mask_frames"]
    cond = result["cond_frames"]
    
    n_frames = min(len(gt), max_display_frames)
    if n_frames == 0:
        print(f"  [WARN] Episode {episode_id}: no frames to display")
        return
    
    # Subsample evenly if too many frames
    if len(gt) > max_display_frames:
        indices = np.linspace(0, len(gt) - 1, max_display_frames, dtype=int)
    else:
        indices = list(range(len(gt)))
    
    n_cols = len(indices)
    fig_w = max(n_cols * 2.5, 12)
    fig = plt.figure(figsize=(fig_w, 12))
    gs = gridspec.GridSpec(5, n_cols, hspace=0.3, wspace=0.05,
                           height_ratios=[1, 1, 1, 0.5, 0.8])
    
    for col_idx, frame_idx in enumerate(indices):
        gt_img = tensor_to_image(gt[frame_idx])
        pred_img = tensor_to_image(pred[frame_idx])
        diff = np.abs(gt_img.astype(float) - pred_img.astype(float))
        diff_norm = (diff.mean(axis=2) / 255.0)
        mask_img = masks[frame_idx].squeeze(0).numpy()
        
        # Row 1: Ground truth
        ax = fig.add_subplot(gs[0, col_idx])
        ax.imshow(gt_img)
        ax.set_xticks([]); ax.set_yticks([])
        if col_idx == 0:
            ax.set_ylabel("Ground\nTruth", fontsize=10, fontweight='bold', rotation=0, labelpad=50, va='center')
        ax.set_title(f"t={frame_idx}", fontsize=8)
        
        # Row 2: Prediction
        ax = fig.add_subplot(gs[1, col_idx])
        ax.imshow(pred_img)
        ax.set_xticks([]); ax.set_yticks([])
        if col_idx == 0:
            ax.set_ylabel("PIWM\nPred", fontsize=10, fontweight='bold', rotation=0, labelpad=50, va='center')
        
        # Row 3: Error heatmap
        ax = fig.add_subplot(gs[2, col_idx])
        im = ax.imshow(diff_norm, cmap='hot', vmin=0, vmax=0.5)
        ax.set_xticks([]); ax.set_yticks([])
        if col_idx == 0:
            ax.set_ylabel("Error\nMap", fontsize=10, fontweight='bold', rotation=0, labelpad=50, va='center')
        
        # Row 4: Mask overlay
        ax = fig.add_subplot(gs[3, col_idx])
        ax.imshow(mask_img, cmap='viridis', vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        if col_idx == 0:
            ax.set_ylabel("Mask", fontsize=10, fontweight='bold', rotation=0, labelpad=50, va='center')
    
    # Row 5: Physics annotations plot
    ax_ann = fig.add_subplot(gs[4, :])
    frame_indices_for_plot = list(range(len(gt)))
    
    mse_vals = annotations["per_frame_mse"]
    gt_counts = annotations["gt_vehicle_counts"]
    pred_counts = annotations["pred_vehicle_counts"]
    
    ax_ann.plot(frame_indices_for_plot, mse_vals, 'r-', label='Per-frame MSE', linewidth=1.5)
    ax_ann.set_ylabel("MSE", color='r', fontsize=9)
    ax_ann.tick_params(axis='y', labelcolor='r')
    ax_ann.set_xlabel("Frame (autoregressive step)", fontsize=9)
    
    if gt_counts[0] >= 0:  # cv2 available
        ax2 = ax_ann.twinx()
        ax2.plot(frame_indices_for_plot, gt_counts, 'b--', label='GT vehicles', linewidth=1, alpha=0.7)
        ax2.plot(frame_indices_for_plot, pred_counts, 'b-', label='Pred vehicles', linewidth=1, alpha=0.7)
        ax2.set_ylabel("Vehicle count", color='b', fontsize=9)
        ax2.tick_params(axis='y', labelcolor='b')
        ax2.legend(loc='upper right', fontsize=7)
    
    # Ego loss markers
    ego_lost = [i for i, (g, p) in enumerate(
        zip(annotations["gt_ego_present"], annotations["pred_ego_present"])
    ) if g and not p]
    if ego_lost:
        ax_ann.axvspan(ego_lost[0], ego_lost[-1], alpha=0.15, color='orange', label='Ego lost')
    
    ax_ann.legend(loc='upper left', fontsize=7)
    ax_ann.set_title("Physics Sanity Checks", fontsize=10, fontweight='bold')
    
    # Title
    mean_mse = np.mean(mse_vals)
    fig.suptitle(
        f"Episode {episode_id} — {len(gt)} autoregressive steps — Mean MSE: {mean_mse:.1f}",
        fontsize=13, fontweight='bold', y=0.98
    )
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}  (mean MSE={mean_mse:.1f})")


def create_summary_figure(all_annotations: dict, output_dir: Path):
    """Create a summary comparison figure across all episodes."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 1. MSE over time for each episode
    ax = axes[0]
    for ep_id, ann in all_annotations.items():
        ax.plot(ann["per_frame_mse"], label=f"Ep {ep_id}", alpha=0.7)
    ax.set_xlabel("Autoregressive Step")
    ax.set_ylabel("Per-frame MSE")
    ax.set_title("Error Accumulation")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    
    # 2. Vehicle count drift
    ax = axes[1]
    for ep_id, ann in all_annotations.items():
        gt_c = np.array(ann["gt_vehicle_counts"])
        pred_c = np.array(ann["pred_vehicle_counts"])
        if gt_c[0] >= 0:
            drift = pred_c - gt_c
            ax.plot(drift, label=f"Ep {ep_id}", alpha=0.7)
    ax.axhline(0, color='k', linestyle='--', alpha=0.3)
    ax.set_xlabel("Autoregressive Step")
    ax.set_ylabel("Vehicle Count Drift (pred - GT)")
    ax.set_title("Object Permanence")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    
    # 3. Ego tracking
    ax = axes[2]
    for ep_id, ann in all_annotations.items():
        ego_track = [1 if p else 0 for p in ann["pred_ego_present"]]
        ax.plot(ego_track, label=f"Ep {ep_id}", alpha=0.7, marker='.', markersize=3)
    ax.set_xlabel("Autoregressive Step")
    ax.set_ylabel("Ego Detected")
    ax.set_title("Ego Vehicle Tracking")
    ax.set_ylim(-0.1, 1.1)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    
    plt.suptitle("PIWM Physical Consistency — Summary", fontsize=14, fontweight='bold')
    plt.tight_layout()
    summary_path = output_dir / "summary.png"
    plt.savefig(summary_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"\nSummary saved: {summary_path}")


# ─── main ─────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Qualitative PIWM trajectory visualization")
    parser.add_argument("--ckpt_path", type=str, default=None,
                        help="Path to state.pt checkpoint. If None, uses latest in outputs/")
    parser.add_argument("--num_episodes", type=int, default=5,
                        help="Number of test episodes to visualize")
    parser.add_argument("--rollout_steps", type=int, default=20,
                        help="Number of autoregressive steps per episode")
    parser.add_argument("--start_frame", type=int, default=0,
                        help="Starting frame within each episode")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory for visualizations")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_display_frames", type=int, default=15,
                        help="Max frames to show per row in the grid")
    parser.add_argument("--episode_ids", type=int, nargs="*", default=None,
                        help="Specific episode IDs to visualize (overrides --num_episodes)")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Path to low-res test dataset directory")
    parser.add_argument("--full_res_dir", type=str, default=None,
                        help="Path to full-res dataset directory")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    
    # ── Config ──
    config_dir = os.path.join(repo_root, "config")
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(config_name="trainer")
    
    # ── Checkpoint ──
    if args.ckpt_path:
        ckpt_path = Path(args.ckpt_path)
    else:
        outputs_root = Path(repo_root) / "outputs"
        ckpt_candidates = list(outputs_root.rglob("checkpoints/state.pt"))
        if not ckpt_candidates:
            # Fallback to project root checkpoints
            ckpt_path = Path(repo_root) / "checkpoints" / "state.pt"
        else:
            ckpt_path = max(ckpt_candidates, key=lambda p: p.stat().st_mtime)
    
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    print(f"[INFO] Using checkpoint: {ckpt_path}")
    
    # ── Output directory ──
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(repo_root) / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Output directory: {output_dir}")
    
    # ── Device ──
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    
    # ── Build model ──
    num_actions = cfg.env.num_actions
    agent = Agent(instantiate(cfg.agent, num_actions=num_actions)).to(device).eval()
    
    # Load checkpoint weights (agent only)
    state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    agent_state = {k.replace("agent.", ""): v for k, v in state.items() if k.startswith("agent.")}
    if not agent_state:
        # try direct load
        agent_state = state.get("agent", state)
    try:
        agent.load_state_dict(agent_state, strict=False)
    except Exception as e:
        print(f"[WARN] Could not load agent directly, trying nested: {e}")
        # The state.pt stores a Trainer state dict — agent is nested
        if "agent" in state:
            agent.load_state_dict(state["agent"], strict=False)
    
    agent.eval()
    denoiser = agent.denoiser
    
    # Set mask params
    try:
        set_mask_params(
            w_blue=cfg.agent.denoiser.mask_w_blue,
            w_green=cfg.agent.denoiser.mask_w_green,
            sigma_global_ratio=cfg.agent.denoiser.mask_sigma_global_ratio,
            sigma_ego_scale=cfg.agent.denoiser.mask_sigma_ego_scale,
            sigma_min_px=cfg.agent.denoiser.mask_sigma_min_px,
            downsample_mode=cfg.agent.denoiser.mask_downsample_mode,
        )
    except Exception:
        pass
    
    num_cond = cfg.agent.denoiser.inner_model.num_steps_conditioning
    mask_gain = cfg.agent.denoiser.mask_gain_infer
    
    # ── Load test data ──
    raw_data_path = Path(args.data_dir) if getattr(args, "data_dir", None) else Path(cfg.static_dataset.path) / "test"
    if not raw_data_path.exists():
        cluster_fallback = Path("/home/r.kothamasu/research/donald_processed/test")
        if cluster_fallback.exists():
            raw_data_path = cluster_fallback
    data_path = raw_data_path

    raw_full_res_path = Path(args.full_res_dir) if getattr(args, "full_res_dir", None) else Path(cfg.env.path_data_full_res)
    if not raw_full_res_path.exists():
        cluster_fallback_fr = Path("/home/r.kothamasu/research/sorted_ttc_padding_fix")
        if cluster_fallback_fr.exists():
            raw_full_res_path = cluster_fallback_fr
    full_res_path = raw_full_res_path
    
    dataset = Dataset(data_path, None, "test_viz", cache_in_ram=True)
    dataset.load_from_default_path()
    
    # Full-res dataset for mask building
    full_res_dataset = DonaldFullResDataset(full_res_path)
    
    print(f"[INFO] Test dataset: {dataset.num_episodes} episodes, {dataset.num_steps} steps")
    print(f"[INFO] Full-res dataset: {full_res_dataset.num_episodes} episodes")
    
    # ── Select episodes ──
    if args.episode_ids is not None:
        episode_ids = args.episode_ids
    else:
        np.random.seed(args.seed)
        n = min(args.num_episodes, dataset.num_episodes)
        episode_ids = sorted(np.random.choice(dataset.num_episodes, n, replace=False).tolist())
    
    print(f"[INFO] Visualizing episodes: {episode_ids}")
    print(f"[INFO] Rollout steps: {args.rollout_steps}, start frame: {args.start_frame}")
    print()
    
    # ── Run rollouts ──
    all_annotations = {}
    
    for ep_id in episode_ids:
        print(f"Episode {ep_id}:")
        episode = dataset.load_episode(ep_id)
        obs = episode.obs  # (T, C, H, W) in [-1, 1]
        act = episode.act  # (T,)
        
        # Load full-res for this episode
        full_res_frames = None
        if hasattr(episode, 'info') and isinstance(episode.info, dict):
            orig_id = episode.info.get("original_file_id", None)
            if orig_id is not None:
                try:
                    from src.data.segment import SegmentId
                    seg = full_res_dataset[SegmentId(orig_id, 0, full_res_dataset._length_one_episode)]
                    full_res_frames = seg.obs  # (T, C, Hf, Wf) in [-1,1]
                    print(f"  Full-res loaded: {full_res_frames.shape}")
                except Exception as e:
                    print(f"  [WARN] Could not load full-res: {e}")
        
        # Slice from start_frame
        start = args.start_frame
        obs_slice = obs[start:]
        act_slice = act[start:]
        fr_slice = full_res_frames[start:] if full_res_frames is not None else None
        
        # Run autoregressive rollout
        result = run_autoregressive_rollout(
            denoiser=denoiser,
            obs_sequence=obs_slice,
            act_sequence=act_slice,
            full_res_frames=fr_slice,
            num_cond=num_cond,
            rollout_steps=args.rollout_steps,
            device=device,
            mask_gain_infer=mask_gain,
        )
        
        print(f"  Generated {len(result['gt_frames'])} frames")
        
        # Physics annotations
        annotations = compute_physics_annotations(result["gt_frames"], result["pred_frames"])
        all_annotations[ep_id] = annotations
        
        # Visualization grid
        grid_path = output_dir / f"episode_{ep_id:04d}.png"
        create_trajectory_grid(
            result, ep_id, annotations, grid_path,
            max_display_frames=args.max_display_frames,
        )
    
    # Summary figure
    if len(all_annotations) > 1:
        create_summary_figure(all_annotations, output_dir)
    
    print(f"\nDone! All visualizations saved to {output_dir}/")


if __name__ == "__main__":
    main()
