import math
from dataclasses import dataclass
from typing import List, Optional

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from ..blocks import Conv3x3, FourierFeatures, GroupNorm, UNet

#conditional UNet

@dataclass
class InnerModelConfig:
    img_channels: int
    num_steps_conditioning: int
    cond_channels: int
    depths: List[int]
    channels: List[int]
    attn_depths: List[bool]
    num_actions: Optional[int] = None 
    is_upsampler: Optional[bool] = None  
    extra_cond_channels: int = 0


class InnerModel(nn.Module):
    def __init__(self, cfg: InnerModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.noise_emb = FourierFeatures(cfg.cond_channels)
        self.noise_cond_emb = FourierFeatures(cfg.cond_channels)
        self.act_emb = None if cfg.is_upsampler else nn.Sequential(
            nn.Embedding(cfg.num_actions, cfg.cond_channels // cfg.num_steps_conditioning),
            nn.Flatten(), 
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(cfg.cond_channels, cfg.cond_channels),
            nn.SiLU(),
            nn.Linear(cfg.cond_channels, cfg.cond_channels),
        )
        in_channels = (cfg.num_steps_conditioning + int(cfg.is_upsampler) + 1) * cfg.img_channels + cfg.extra_cond_channels   # mask concat
        self.conv_in = Conv3x3(in_channels, cfg.channels[0])
        # conv_in = Conv2d(16, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.unet = UNet(cfg.cond_channels, cfg.depths, cfg.channels, cfg.attn_depths)

        self.norm_out = GroupNorm(cfg.channels[0])
        self.conv_out = Conv3x3(cfg.channels[0], cfg.img_channels)
        nn.init.zeros_(self.conv_out.weight)

    def _embed_act(self, act: Optional[Tensor]) -> Tensor:
        if self.act_emb is not None:
            assert act.ndim == 2 or (act.ndim == 3 and act.size(2) == self.act_emb[0].num_embeddings and set(act.unique().tolist()).issubset(set([0, 1])))
            return self.act_emb(act) if act.ndim == 2 else self.act_emb[1]((act.float() @ self.act_emb[0].weight))
        assert act is None
        return 0

    def extract_latent(self, obs: Tensor, act: Optional[Tensor], mask: Optional[Tensor] = None) -> Tensor:
        """
        Encode clean conditioning frames (+ optional soft mask) into UNet bottleneck latents.
        Matches diamond-latent-ttc: dummy next-frame zeros and c_noise = 0 (no diffusion noise).

        obs: (B, T, C, H, W) or (B, T*C[+mask], H, W). If mask is passed separately and
        extra_cond_channels > 0, it is concatenated before the dummy next frame (same layout
        as training: [prev frames | mask | next]).
        """
        if obs.ndim == 5:
            b, t, c, h, w = obs.shape
            obs = obs.reshape(b, t * c, h, w)
        else:
            b, _, h, w = obs.shape

        if self.cfg.extra_cond_channels > 0:
            expected_without_mask = self.cfg.num_steps_conditioning * self.cfg.img_channels
            if obs.size(1) == expected_without_mask:
                if mask is None:
                    mask = torch.zeros(b, self.cfg.extra_cond_channels, h, w, device=obs.device, dtype=obs.dtype)
                obs = torch.cat((obs, mask), dim=1)

        dummy_c_noise = torch.zeros(b, device=obs.device, dtype=obs.dtype)
        cond = self.cond_proj(
            self.noise_emb(dummy_c_noise) + self.noise_cond_emb(dummy_c_noise) + self._embed_act(act)
        )

        dummy_next = torch.zeros(b, self.cfg.img_channels, h, w, device=obs.device, dtype=obs.dtype)
        x = self.conv_in(torch.cat((obs, dummy_next), dim=1))

        *_, h_x, w_x = x.size()
        n = self.unet._num_down
        padding_h = math.ceil(h_x / 2 ** n) * 2 ** n - h_x
        padding_w = math.ceil(w_x / 2 ** n) * 2 ** n - w_x
        x = F.pad(x, (0, padding_w, 0, padding_h))

        for block, down in zip(self.unet.d_blocks, self.unet.downsamples):
            x_down = down(x)
            x, _ = block(x_down, cond)

        x, _ = self.unet.mid_blocks(x, cond)
        return x

    def forward(self, noisy_next_obs: Tensor, c_noise: Tensor, c_noise_cond: Tensor, obs: Tensor, act: Optional[Tensor]) -> Tensor:
        act_emb = self._embed_act(act)
        cond = self.cond_proj(self.noise_emb(c_noise) + self.noise_cond_emb(c_noise_cond) + act_emb)
        x = self.conv_in(torch.cat((obs, noisy_next_obs), dim=1))
        x, _, _ = self.unet(x, cond)
        x = self.conv_out(F.silu(self.norm_out(x)))
        return x
