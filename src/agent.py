from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from models.diffusion import Denoiser, DenoiserConfig, SigmaDistributionConfig
from utils import extract_state_dict


@dataclass
class AgentConfig:
    denoiser: DenoiserConfig
    upsampler: Optional[DenoiserConfig]
    num_actions: int

    def __post_init__(self) -> None:
        self.denoiser.inner_model.num_actions = self.num_actions
        if self.upsampler is not None:
            self.upsampler.inner_model.num_actions = self.num_actions


class Agent(nn.Module):
    def __init__(self, cfg: AgentConfig) -> None:
        super().__init__()
        self.denoiser = Denoiser(cfg.denoiser)
        self.upsampler = Denoiser(cfg.upsampler) if cfg.upsampler is not None else None

    @property
    def device(self):
        return self.denoiser.device

    def setup_training(
        self,
        sigma_distribution_cfg: SigmaDistributionConfig,
        sigma_distribution_cfg_upsampler: Optional[SigmaDistributionConfig],
    ) -> None:
        self.denoiser.setup_training(sigma_distribution_cfg)
        if self.upsampler is not None:
            self.upsampler.setup_training(sigma_distribution_cfg_upsampler)

    def load(
        self,
        path_to_ckpt: Path,
        load_denoiser: bool = True,
        load_upsampler: bool = True,
    ) -> None:
        sd = torch.load(Path(path_to_ckpt), map_location=self.device, weights_only=False)
        # Trainer state.pt nests weights under "agent"
        if isinstance(sd, dict) and "agent" in sd and isinstance(sd["agent"], dict):
            sd = sd["agent"]
        if load_denoiser:
            den_sd = extract_state_dict(sd, "denoiser")
            if not den_sd and any(k.startswith("inner_model") for k in sd):
                den_sd = sd  # raw denoiser state dict
            if not den_sd:
                raise KeyError(
                    f"No denoiser weights found in {path_to_ckpt}. "
                    f"Expected keys like 'denoiser.*' or nested under 'agent'."
                )
            self.denoiser.load_state_dict(den_sd, strict=True)
        if load_upsampler and self.upsampler is not None:
            up_sd = extract_state_dict(sd, "upsampler")
            if up_sd:
                self.upsampler.load_state_dict(up_sd, strict=True)

