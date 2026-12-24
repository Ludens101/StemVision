"""
BS-RoFormer: splits a song into six parts, cleaner than Demucs.

A small version for playing back trained weights only, in plain PyTorch. The network follows "Music Source Separation
with Band-Split RoPE Transformer" (Lu et al., 2023) and lucidrains' MIT-licensed BS-RoFormer; the names of the layers
have to match the weights. The weights ("BS-Rofo-SW") are not part of this project: they are downloaded when someone
first chooses them, and their author has not published a license.
"""

import hashlib
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import nn

URL = "https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt"
SIZE = 699_412_152
SHA256 = "24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e"

SAMPLE_RATE = 44100
STEMS = ("bass", "drums", "other", "vocals", "guitar", "piano")
BANDS = (2,) * 24 + (4,) * 12 + (12,) * 8 + (24,) * 8 + (48,) * 8 + (128, 129)  # bins of the spectrum, narrow at the low end
FFT, HOP = 2048, 512
CHUNK = 588_800  # samples the network was trained to hear at once, 13 seconds


class Norm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class Rotary(nn.Module):
    """Tells the attention how far apart two places are, by turning pairs of values."""

    def __init__(self, dim: int):
        super().__init__()
        self.freqs = nn.Parameter(torch.zeros(dim // 2), requires_grad=False)

    def forward(self, x):
        angle = torch.outer(torch.arange(x.shape[-2], device=x.device, dtype=torch.float32), self.freqs.float())
        cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int = 8, head_dim: int = 64):
        super().__init__()
        self.heads = heads
        self.rotary_embed = Rotary(head_dim)
        self.norm = Norm(dim)
        self.to_qkv = nn.Linear(dim, heads * head_dim * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(heads * head_dim, dim, bias=False))

    def forward(self, x):
        x = self.norm(x)
        batch, length, _ = x.shape
        q, k, v = self.to_qkv(x).view(batch, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(self.rotary_embed(q), self.rotary_embed(k), v)
        out = out * self.to_gates(x).transpose(1, 2)[..., None].sigmoid()
        return self.to_out(out.transpose(1, 2).flatten(2))


class FeedForward(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(Norm(dim), nn.Linear(dim, dim * 4), nn.GELU(), nn.Identity(), nn.Linear(dim * 4, dim))

    def forward(self, x):
        return self.net(x)


class Transformer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleList([Attention(dim), FeedForward(dim)])])

    def forward(self, x):
        for attention, feed_forward in self.layers:
            x = x + attention(x)
            x = x + feed_forward(x)
        return x


class BandSplit(nn.Module):
    def __init__(self, dim: int, widths):
        super().__init__()
        self.widths = widths
        self.to_features = nn.ModuleList([nn.Sequential(Norm(w), nn.Linear(w, dim)) for w in widths])

    def forward(self, x):
        return torch.stack([f(band) for f, band in zip(self.to_features, x.split(self.widths, dim=-1))], dim=-2)


class MaskEstimator(nn.Module):
    def __init__(self, dim: int, widths):
        super().__init__()
        self.to_freqs = nn.ModuleList([
            nn.Sequential(nn.Sequential(nn.Linear(dim, dim * 4), nn.Tanh(), nn.Linear(dim * 4, w * 2)), nn.GLU(dim=-1))
            for w in widths
        ])

    def forward(self, x):
        return torch.cat([f(band) for f, band in zip(self.to_freqs, x.unbind(dim=-2))], dim=-1)


class BSRoformer(nn.Module):
    def __init__(self, dim: int = 256, depth: int = 12):
        super().__init__()
        widths = [w * 4 for w in BANDS]  # left and right, real and imaginary
        self.layers = nn.ModuleList([nn.ModuleList([Transformer(dim), Transformer(dim)]) for _ in range(depth)])
        self.final_norm = Norm(dim)
        self.band_split = BandSplit(dim, widths)
        self.mask_estimators = nn.ModuleList([MaskEstimator(dim, widths) for _ in STEMS])

    def forward(self, audio):
        """(2, samples) -> (stems, 2, samples)"""
        window = torch.hann_window(FFT, device=audio.device)
        spectrum = torch.stft(audio.float(), FFT, HOP, window=window, return_complex=True)  # (2, bins, frames)
        x = self.band_split(torch.view_as_real(spectrum).permute(2, 1, 0, 3).flatten(1))  # (frames, bands, dim)
        for along_time, along_bands in self.layers:
            x = along_bands(along_time(x.transpose(0, 1)).transpose(0, 1))
        x = self.final_norm(x)
        out = []
        for estimate in self.mask_estimators:
            mask = estimate(x).float().view(len(x), FFT // 2 + 1, 2, 2).contiguous()
            part = spectrum * torch.view_as_complex(mask).permute(2, 1, 0)
            out.append(torch.istft(part, FFT, HOP, window=window, length=audio.shape[-1]))
        return torch.stack(out)


def weights_path(models_dir: Path) -> Path:
    return models_dir / "bs_roformer" / "BS-Rofo-SW-Fixed.ckpt"


def is_downloaded(models_dir: Path) -> bool:
    path = weights_path(models_dir)
    return path.exists() and path.stat().st_size == SIZE


def download(models_dir: Path, on_progress: Callable[[float], None] = lambda share: None) -> Path:
    """Gets the weights if they are not there. Goes on where an earlier try stopped; keeps only the exact known file."""
    path = weights_path(models_dir)
    if is_downloaded(models_dir):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    have = part.stat().st_size if part.exists() else 0
    if have > SIZE:
        part.unlink()
        have = 0
    if shutil.disk_usage(path.parent).free < SIZE - have + 200_000_000:
        raise OSError("Not enough disk space for the separation model (700 MB)")
    if have < SIZE:
        with urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": f"bytes={have}-"}), timeout=30) as reply:
            if reply.status != 206:  # the server starts from the beginning
                have = 0
            with open(part, "ab" if have else "wb") as f:
                while block := reply.read(1024 * 1024):
                    f.write(block)
                    have += len(block)
                    on_progress(min(1.0, have / SIZE))  # may raise to cancel; the part stays for the next try
    if part.stat().st_size < SIZE:
        raise OSError("The download of the separation model was interrupted. Try again to go on with it")
    digest = hashlib.sha256()
    with open(part, "rb") as f:
        while block := f.read(8 * 1024 * 1024):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        part.unlink()
        raise OSError("The downloaded separation model is not the expected file and was deleted")
    os.replace(part, path)
    return path


def load(path: Path) -> BSRoformer:
    model = BSRoformer()
    # weights_only: a checkpoint can otherwise run any code when it is opened
    model.load_state_dict(torch.load(str(path), map_location="cpu", weights_only=True), strict=True)
    return model.eval()


@torch.inference_mode()
def separate(
    model: nn.Module, mix: torch.Tensor, device: str, on_progress: Callable[[float], None] = lambda share: None, chunk: int = CHUNK,
) -> torch.Tensor:
    """(2, samples) at 44.1 kHz -> (stems, 2, samples). Works in overlapping pieces that are faded into each other."""
    step, length = chunk // 2, mix.shape[1]
    edge = chunk - step
    padded = F.pad(mix[None], (edge, edge), mode="reflect" if length > edge else "constant")[0]
    total = padded.shape[1]
    fade = chunk // 10
    window = torch.ones(chunk)
    window[:fade] = torch.linspace(0, 1, fade)
    window[-fade:] = torch.linspace(1, 0, fade)
    out: Optional[torch.Tensor] = None
    weight = torch.zeros(total)
    for start in range(0, total, step):
        piece = padded[:, start:start + chunk]
        size = piece.shape[1]
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            parts = model(F.pad(piece, (0, chunk - size)).to(device)).float().cpu()
        if out is None:
            out = torch.zeros(len(parts), 2, total)
        out[..., start:start + size] += parts[..., :size] * window[:size]
        weight[start:start + size] += window[:size]
        on_progress(min(1.0, (start + size) / total))
        if start + chunk >= total:
            break
    out /= weight.clamp(min=1e-3)
    return torch.nan_to_num(out[..., edge:edge + length])
