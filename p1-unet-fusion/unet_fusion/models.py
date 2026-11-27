"""Two small U-Net variants for P1 (label 1 = newly flooded).

Both models output one logit map of shape (B, 1, 256, 256); the probability
of "newly flooded" is sigmoid(logit), binarized afterwards with a threshold
selected on the VAL set (see train.py). Neither model regresses area
directly: area is computed from the binarized mask with the image's own
georeferencing, exactly like the SAR baseline.

Model A  UNetConcat ("concat"):
    pre-disaster optical (4 ch, incl. the unknown auxiliary 4th channel) and
    post-disaster SAR (1 ch) are stacked into ONE 5-channel input fed to a
    single small U-Net. Fusion happens implicitly in the first convolution.

Model B  UNetDual ("dual"):
    optical (4 ch) and SAR (1 ch) each get their OWN encoder (same small
    architecture). The two bottlenecks are concatenated and passed through a
    fused bottleneck, then ONE decoder upsamples, receiving fused skip
    connections from BOTH branches at every level (concat -> 1x1).

Sizes (base_channels=16, levels=4, 256x256 input):
    UNetConcat ~ 0.49 M parameters
    UNetDual   ~ 1.23 M parameters
The exact count is computed and written to run_info.json at every run.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(conv 3x3 -> BN -> ReLU) x 2"""

    def __init__(self, cin: int, cout: int, mid: int | None = None):
        super().__init__()
        mid = mid or cout
        self.block = nn.Sequential(
            nn.Conv2d(cin, mid, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """MaxPool 2x2 + DoubleConv (encoder level)."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(cin, cout)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    """Bilinear upsample x2 + skip concat + DoubleConv (decoder level)."""

    def __init__(self, up_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = DoubleConv(up_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class FusedUp(nn.Module):
    """Decoder level for the dual-branch model: upsample the feature map,
    fuse the TWO branch skips (concat -> 1x1 -> skip_ch), then concat +
    DoubleConv."""

    def __init__(self, up_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.skip_fuse = nn.Conv2d(2 * skip_ch, skip_ch, 1, bias=False)
        self.conv = DoubleConv(up_ch + skip_ch, out_ch)

    def forward(self, x, skip_opt, skip_sar):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if x.shape[-2:] != skip_opt.shape[-2:]:
            x = F.interpolate(x, size=skip_opt.shape[-2:], mode="bilinear", align_corners=False)
        s = self.skip_fuse(torch.cat([skip_opt, skip_sar], dim=1))
        return self.conv(torch.cat([x, s], dim=1))


class UNetConcat(nn.Module):
    """Single-encoder U-Net on the stacked 5-channel (optical+SAR) input."""

    def __init__(self, in_ch: int = 5, out_ch: int = 1, base: int = 16, levels: int = 4):
        super().__init__()
        assert levels >= 2
        self.levels = levels
        self.enc = nn.ModuleList([DoubleConv(in_ch, base)])
        ch = base
        for _ in range(levels - 1):
            self.enc.append(Down(ch, ch * 2))
            ch *= 2
        self.dec = nn.ModuleList()
        for _ in range(levels - 1):
            self.dec.append(Up(ch, ch // 2, ch // 2))
            ch //= 2
        self.head = nn.Conv2d(ch, out_ch, 1)

    def forward(self, x):
        skips = []
        for m in self.enc:
            x = m(x)
            skips.append(x)
        x = skips.pop()
        for up in self.dec:
            x = up(x, skips.pop())
        return self.head(x)


class _Encoder(nn.Module):
    """Shared small encoder used by both branches of UNetDual."""

    def __init__(self, in_ch: int, base: int, levels: int):
        super().__init__()
        self.blocks = nn.ModuleList([DoubleConv(in_ch, base)])
        ch = base
        for _ in range(levels - 1):
            self.blocks.append(Down(ch, ch * 2))
            ch *= 2

    def forward(self, x):
        outs = []
        for m in self.blocks:
            x = m(x)
            outs.append(x)
        return outs


class UNetDual(nn.Module):
    """Dual-branch U-Net: one encoder per modality, fused bottleneck,
    single decoder with dual skip fusion at every level."""

    def __init__(self, in_opt: int = 4, in_sar: int = 1, out_ch: int = 1,
                 base: int = 16, levels: int = 4):
        super().__init__()
        assert levels >= 2
        self.enc_opt = _Encoder(in_opt, base, levels)
        self.enc_sar = _Encoder(in_sar, base, levels)
        bot = base * 2 ** (levels - 1)
        self.bottleneck = DoubleConv(2 * bot, bot, mid=bot)
        ch = bot
        self.dec = nn.ModuleList()
        for _ in range(levels - 1):
            self.dec.append(FusedUp(ch, ch // 2, ch // 2))
            ch //= 2
        self.head = nn.Conv2d(ch, out_ch, 1)

    def forward(self, opt, sar):
        fo = self.enc_opt(opt)
        fs = self.enc_sar(sar)
        x = self.bottleneck(torch.cat([fo[-1], fs[-1]], dim=1))
        fo.pop()
        fs.pop()
        for up in self.dec:
            x = up(x, fo.pop(), fs.pop())
        return self.head(x)


def concat_input(cfg: dict, opt: torch.Tensor, sar: torch.Tensor) -> torch.Tensor:
    """Stack the configured optical / SAR channels for the concat U-Net.

    opt is (B, C_opt, H, W) and sar is (B, C_sar, H, W) (or (B, H, W) for SAR).
    Uses the first in_optical_channels of opt (0 drops optical; 3 drops the
    unknown 4th auxiliary band) and the first in_sar_channels of sar (0 drops
    SAR). At least one channel must remain.
    """
    n_opt = int(cfg["model"]["in_optical_channels"])
    n_sar = int(cfg["model"]["in_sar_channels"])
    if n_opt < 0 or n_sar < 0 or (n_opt + n_sar) <= 0:
        raise ValueError(
            f"need at least one input channel, got in_optical_channels={n_opt}, "
            f"in_sar_channels={n_sar}"
        )
    if opt.dim() != 4:
        raise ValueError(f"optical tensor must be (B, C, H, W), got {tuple(opt.shape)}")
    if sar.dim() == 3:
        sar = sar.unsqueeze(1)
    if sar.dim() != 4:
        raise ValueError(f"SAR tensor must be (B, C, H, W), got {tuple(sar.shape)}")
    parts = []
    if n_opt > 0:
        if opt.size(1) < n_opt:
            raise ValueError(f"optical has {opt.size(1)} channels, need {n_opt}")
        parts.append(opt[:, :n_opt])
    if n_sar > 0:
        if sar.size(1) < n_sar:
            raise ValueError(f"SAR has {sar.size(1)} channels, need {n_sar}")
        parts.append(sar[:, :n_sar])
    return torch.cat(parts, dim=1)


def make_model(cfg: dict) -> tuple[nn.Module, dict]:
    """Build the configured model; returns (model, info) with the exact
    parameter count."""
    m = cfg["model"]
    base = int(m["base_channels"])
    levels = int(m["levels"])
    if m["name"] == "concat":
        model = UNetConcat(
            in_ch=int(m["in_optical_channels"]) + int(m["in_sar_channels"]),
            out_ch=1, base=base, levels=levels,
        )
    elif m["name"] == "dual":
        model = UNetDual(
            in_opt=int(m["in_optical_channels"]),
            in_sar=int(m["in_sar_channels"]),
            out_ch=1, base=base, levels=levels,
        )
    else:  # pragma: no cover - config validation rejects this first
        raise ValueError(f"unknown model.name: {m['name']}")
    n_params = sum(p.numel() for p in model.parameters())
    info = {
        "name": m["name"],
        "base_channels": base,
        "levels": levels,
        "in_optical_channels": int(m["in_optical_channels"]),
        "in_sar_channels": int(m["in_sar_channels"]),
        "n_parameters": int(n_params),
    }
    return model, info


def forward_prob(model: nn.Module, cfg: dict, opt: torch.Tensor, sar: torch.Tensor,
                 device: torch.device) -> torch.Tensor:
    """Run one model on one sample; returns a (H, W) float32 probability map."""
    norm = float(cfg["model"]["input_norm"])
    opt_t = (opt.to(device).float() / norm).unsqueeze(0)          # (1,4,H,W)
    sar_t = (sar.to(device).float() / norm).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    with torch.no_grad():
        if cfg["model"]["name"] == "concat":
            x = concat_input(cfg, opt_t, sar_t)
            logit = model(x)
        else:
            logit = model(opt_t, sar_t)
    return torch.sigmoid(logit).squeeze(0).squeeze(0).cpu()        # (H,W)
