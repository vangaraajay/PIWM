"""Count PIWM / shared-encoder TTC parameters.

Adapted from the Mamba param-count script. PIWM has no Mamba latent dynamics
module: next-frame prediction is the EDM denoiser UNet. The shared-encoder TTC
path is Encoder -> flatten -> TTCPredictor, with TTCPredictor.latent_dim set to
the flattened encoder size (not the default of 1024).
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict

import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from agent import Agent
from models.encoder_decoder import Decoder, Encoder
from models.shared_encoder_ttc import SharedEncoderTTC
from models.ttc_head import LatentTTCHead
from models.ttc_predictor import TTCPredictor

OmegaConf.register_new_resolver("eval", eval, replace=True)


def n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Count PIWM and TTC parameter sizes")
    parser.add_argument("--out-h", type=int, default=30, help="Low-res frame height (PIWM default 30)")
    parser.add_argument("--out-w", type=int, default=120, help="Low-res frame width (PIWM default 120)")
    parser.add_argument("--hidden-dim", type=int, default=256, help="TTCPredictor hidden dim")
    parser.add_argument("--dropout", type=float, default=0.2, help="TTCPredictor dropout")
    parser.add_argument(
        "--include-upsampler",
        action="store_true",
        help="Also count the 5x upsampler, if the agent config has one",
    )
    parser.add_argument(
        "--include-legacy-ttc",
        action="store_true",
        help="Also count the original UNet-bottleneck LatentTTCHead",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_dir = os.path.join(REPO_ROOT, "config")
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(config_name="trainer")

    agent = Agent(instantiate(cfg.agent, num_actions=cfg.env.num_actions))
    encoder = Encoder()
    decoder = Decoder()

    with torch.no_grad():
        spatial = encoder(torch.zeros(1, 3, args.out_h, args.out_w))
    latent_dim = int(spatial.flatten(1).size(1))
    formula_dim = (args.out_h // 2 ** len(encoder.channels)) * (args.out_w // 2 ** len(encoder.channels)) * encoder.channels[-1]

    ttc_predictor = TTCPredictor(latent_dim=latent_dim, hidden_dim=args.hidden_dim, dropout=args.dropout)
    shared = SharedEncoderTTC((args.out_h, args.out_w), hidden_dim=args.hidden_dim, dropout=args.dropout)

    models: Dict[str, nn.Module] = {
        "Denoiser (world model)": agent.denoiser,
        "Encoder": encoder,
        "Decoder": decoder,
        "TTC_Predictor": ttc_predictor,
    }
    if args.include_upsampler and agent.upsampler is not None:
        models["Upsampler"] = agent.upsampler
    if args.include_legacy_ttc:
        in_channels = cfg.agent.denoiser.inner_model.channels[-1]
        models["LatentTTCHead (UNet/LSTM variant)"] = LatentTTCHead(
            in_channels=in_channels, hidden_dim=128, use_temporal_lstm=True, dropout=0.1
        )

    print(f"Frame size: {args.out_h}x{args.out_w}")
    print(f"Encoder spatial latent: {tuple(spatial.shape)}  ->  flat D={latent_dim}")
    if formula_dim != latent_dim:
        print(
            f"Note: (H//16)*(W//16)*C = {formula_dim} does not match the Encoder output "
            f"for this frame size. Use D={latent_dim}."
        )
    print(f"TTCPredictor built with latent_dim={latent_dim} (Encoder flatten), not the default 1024.")
    print("Decoder is counted for comparison with the Mamba AE; PIWM frame prediction does not use it.")
    print()

    total = 0
    for name, module in models.items():
        count = n_params(module)
        print(f"{name}: {count:,}")
        total += count
    print(f"Total Params: {total:,}")
    print()
    print(f"SharedEncoderTTC (Encoder + TTC_Predictor): {n_params(shared):,}")
    print(f"Default TTCPredictor(latent_dim=1024) would be: {n_params(TTCPredictor()):,}")


if __name__ == "__main__":
    main()
