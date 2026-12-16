"""Shared-encoder TTC path: frame -> Encoder -> flat latent -> TTCPredictor.

Uses the Encoder / TTCPredictor modules living next to this file
(``models.encoder_decoder``, ``models.ttc_predictor``), the same classes the
Mamba side should load for a fair comparison.
"""

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from .encoder_decoder import Encoder
from .ttc_predictor import TTCPredictor


class SharedEncoderTTC(nn.Module):
    def __init__(self, frame_hw: Tuple[int, int], hidden_dim: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.encoder = Encoder()
        with torch.no_grad():
            self.latent_dim = self.encoder(torch.zeros(1, 3, *frame_hw)).flatten(1).size(1)
        self.head = TTCPredictor(latent_dim=self.latent_dim, hidden_dim=hidden_dim, dropout=dropout)

    def encode(self, obs: Tensor) -> Tensor:
        """PIWM frames in [-1, 1], shape (..., 3, H, W) -> flat latents (..., D)."""
        lead = obs.shape[:-3]
        # Encoder normalises its input as uint8 (x / 255 - 0.5), so hand it 0..255 values.
        pixels = (obs.reshape(-1, *obs.shape[-3:]) + 1) * 127.5
        return self.encoder(pixels).flatten(1).reshape(*lead, -1)

    def forward(self, obs: Tensor) -> Tensor:
        """(..., 3, H, W) -> TTC in seconds, shape (...)."""
        return self.head(self.encode(obs))


def load_encoder_weights(encoder: Encoder, path: str) -> None:
    """Load Encoder weights from a plain state_dict, or from a larger checkpoint whose
    encoder keys are prefixed with ``encoder.``."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    for wrapper in ("encoder_state_dict", "model_state_dict", "state_dict"):
        if isinstance(sd, dict) and wrapper in sd:
            sd = sd[wrapper]
    wanted = encoder.state_dict().keys()
    file_keys = list(sd)
    if not all(k in sd for k in wanted):
        sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    missing = [k for k in wanted if k not in sd]
    if missing:
        raise KeyError(
            f"{path} does not hold weights for models.encoder_decoder.Encoder "
            f"(missing e.g. {missing[:3]}; file has e.g. {file_keys[:3]})."
        )
    encoder.load_state_dict({k: sd[k] for k in wanted})


def load_shared_encoder_ttc(path: str, device: torch.device) -> Tuple[SharedEncoderTTC, Dict[str, Any]]:
    """Rebuild the model saved by scripts/train_latent_ttc.py. Returns (model, checkpoint dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or "encoder_state_dict" not in ckpt:
        raise ValueError(
            f"{path} is not a shared-encoder TTC checkpoint. "
            "If it was trained with the UNet/LSTM variant, see ttc_variants/README.md."
        )
    cfg = ckpt["config"]
    model = SharedEncoderTTC(tuple(cfg["frame_hw"]), hidden_dim=cfg["hidden_dim"], dropout=cfg["dropout"]).to(device)
    model.encoder.load_state_dict(ckpt["encoder_state_dict"])
    model.head.load_state_dict(ckpt["model_state_dict"])
    return model, ckpt
