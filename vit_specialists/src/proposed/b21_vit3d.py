"""B21: plain 3D ViT-S/8 encoder, light UNETR-style conv decoder, and MAE wrapper.

Encoder: 3D conv patch embedding (kernel = stride = patch), learnable absolute
position embedding (trilinearly interpolated for other grids), 12 pre-norm
blocks of width 384 / 6 heads / MLP ratio 4, drop path 0.1. Attention uses
``F.scaled_dot_product_attention`` (FlashAttention on H100). No windows, no
hierarchy.

Decoder: tokens from blocks 3, 6, 9, 12 as 16^3 maps (for a 128^3 crop), a
cheap conv stem on the raw image for 1, 1/2, 1/4 resolution skips (32/64/128
channels), transposed-conv upsampling with one residual conv block per scale
(256 -> 128 -> 64 -> 32), 1x1x1 head. Outputs are logits (sigmoid outside),
channel order ET, TC, WT as in the baseline's ``get_brats_classes``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

IN_CHANNELS = 4
PATCH = 8
WIDTH = 384
DEPTH = 12
HEADS = 6
MLP_RATIO = 4.0
DROP_PATH = 0.1
TAP_BLOCKS = (3, 6, 9, 12)  # 1-indexed transformer blocks feeding the decoder
CROP = (128, 128, 128)
HEAD_KEYS = ("head.weight", "head.bias")


# --------------------------------------------------------------------------- helpers

def grid_for(size: Sequence[int], patch: int) -> tuple[int, int, int]:
    return tuple(int(s) // patch for s in size)  # type: ignore[return-value]


def interpolate_pos_embed(pos: torch.Tensor, base_grid: Sequence[int], grid: Sequence[int]) -> torch.Tensor:
    """(1, N_base, C) -> (1, N_grid, C), trilinear in (d, h, w); identity on the base grid."""
    if tuple(grid) == tuple(base_grid):
        return pos
    channels = pos.shape[-1]
    volume = pos.reshape(1, *base_grid, channels).permute(0, 4, 1, 2, 3).float()
    volume = F.interpolate(volume, size=tuple(grid), mode="trilinear", align_corners=False)
    return volume.flatten(2).transpose(1, 2).to(pos.dtype)


def tensor_hash(value: torch.Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.float()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode()); digest.update(str(tuple(tensor.shape)).encode())
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


# --------------------------------------------------------------------------- transformer

class DropPath(nn.Module):
    def __init__(self, p: float):
        super().__init__(); self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        if dim % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float, drop_path: float):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


def _init_transformer(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight); nn.init.zeros_(module.bias)


class ViTEncoder3D(nn.Module):
    """Plain ViT over non-overlapping 3D patches."""

    def __init__(self, in_channels: int = IN_CHANNELS, patch: int = PATCH, dim: int = WIDTH,
                 depth: int = DEPTH, heads: int = HEADS, mlp_ratio: float = MLP_RATIO,
                 drop_path: float = DROP_PATH, crop: Sequence[int] = CROP):
        super().__init__()
        self.patch, self.dim, self.in_channels = patch, dim, in_channels
        self.base_grid = grid_for(crop, patch)
        self.patch_embed = nn.Conv3d(in_channels, dim, kernel_size=patch, stride=patch)
        self.pos_embed = nn.Parameter(torch.zeros(1, math.prod(self.base_grid), dim))
        rates = torch.linspace(0, drop_path, depth).tolist()
        self.blocks = nn.ModuleList(Block(dim, heads, mlp_ratio, rate) for rate in rates)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.patch_embed.weight.view(dim, -1)); nn.init.zeros_(self.patch_embed.bias)
        self.blocks.apply(_init_transformer); _init_transformer(self.norm)

    def tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        x = self.patch_embed(x)
        grid = tuple(x.shape[2:])
        return x.flatten(2).transpose(1, 2) + interpolate_pos_embed(self.pos_embed, self.base_grid, grid), grid

    def run_blocks(self, tokens: torch.Tensor, taps: Sequence[int] = ()) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Returns the final-norm output and the tapped block outputs (last tap normed)."""
        depth, features = len(self.blocks), []
        for index, block in enumerate(self.blocks, start=1):
            tokens = block(tokens)
            if index in taps and index != depth:
                features.append(tokens)
        tokens = self.norm(tokens)
        if depth in taps:
            features.append(tokens)
        return tokens, features

    def forward(self, x: torch.Tensor, taps: Sequence[int] = TAP_BLOCKS) -> tuple[list[torch.Tensor], tuple[int, int, int]]:
        tokens, grid = self.tokens(x)
        return self.run_blocks(tokens, taps)[1], grid


# --------------------------------------------------------------------------- conv decoder

def conv_block(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv3d(cin, cout, 3, stride=stride, padding=1, bias=False),
                         nn.InstanceNorm3d(cout, affine=True), nn.LeakyReLU(0.01, inplace=True))


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = conv_block(cin, cout)
        self.conv2 = nn.Sequential(nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout, affine=True))
        self.skip = nn.Identity() if cin == cout else nn.Sequential(
            nn.Conv3d(cin, cout, 1, bias=False), nn.InstanceNorm3d(cout, affine=True))
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


def up(cin: int, cout: int) -> nn.ConvTranspose3d:
    return nn.ConvTranspose3d(cin, cout, kernel_size=2, stride=2)


class ViTSeg3D(nn.Module):
    """ViT-S/8 encoder + UNETR-style light decoder. ``out_channels`` 3 (ET, TC, WT) or 1 (specialist)."""

    def __init__(self, out_channels: int = 3, in_channels: int = IN_CHANNELS, patch: int = PATCH,
                 drop_path: float = DROP_PATH, crop: Sequence[int] = CROP):
        super().__init__()
        if patch not in (8, 16):
            raise ValueError("patch must be 8 (default) or 16 (fallback)")
        self.name, self.out_channels, self.patch = f"ViT3D-S{patch}", out_channels, patch
        self.encoder = ViTEncoder3D(in_channels, patch=patch, drop_path=drop_path, crop=crop)
        d = self.encoder.dim
        # conv stem: high-resolution skips at 1, 1/2, 1/4
        self.stem0 = nn.Sequential(conv_block(in_channels, 32), conv_block(32, 32))
        self.stem1 = nn.Sequential(conv_block(32, 64, stride=2), conv_block(64, 64))
        self.stem2 = nn.Sequential(conv_block(64, 128, stride=2), conv_block(128, 128))
        # token maps arrive at 1/patch; bring them to 1/8 first when patch = 16
        self.token_up = nn.Identity() if patch == 8 else up(d, d)
        self.bottleneck = nn.Sequential(nn.Conv3d(2 * d, 256, 1, bias=False),  # z12 + z9 fused at 1/8;
                                        nn.InstanceNorm3d(256, affine=True),    # a 3^3 block here alone
                                        nn.LeakyReLU(0.01, inplace=True))      # would cost 5.3 M params
        self.z6_up = up(d, 128)                                          # 1/8 -> 1/4
        self.z3_up = nn.Sequential(up(d, 128), nn.InstanceNorm3d(128, affine=True),
                                   nn.LeakyReLU(0.01, inplace=True), up(128, 64))  # 1/8 -> 1/2
        self.up4, self.dec4 = up(256, 128), ResBlock(128 * 3, 128)       # 1/4: x, stem2, z6
        self.up2, self.dec2 = up(128, 64), ResBlock(64 * 3, 64)          # 1/2: x, stem1, z3
        self.up1, self.dec1 = up(64, 32), ResBlock(32 * 2, 32)           # 1:   x, stem0
        self.head = nn.Conv3d(32, out_channels, kernel_size=1)

    def _maps(self, features: list[torch.Tensor], grid: Sequence[int]) -> list[torch.Tensor]:
        b, _, c = features[0].shape
        return [self.token_up(f.transpose(1, 2).reshape(b, c, *grid)) for f in features]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[2:]
        multiple = max(self.patch, 8)
        pad = [(-s) % multiple for s in size]
        if any(pad):  # pad the end of each axis to a multiple of the patch, crop back afterwards
            x = F.pad(x, (0, pad[2], 0, pad[1], 0, pad[0]))
        s0 = self.stem0(x); s1 = self.stem1(s0); s2 = self.stem2(s1)
        features, grid = self.encoder(x)
        z3, z6, z9, z12 = self._maps(features, grid)
        y = self.bottleneck(torch.cat([z12, z9], 1))
        y = self.dec4(torch.cat([self.up4(y), s2, self.z6_up(z6)], 1))
        y = self.dec2(torch.cat([self.up2(y), s1, self.z3_up(z3)], 1))
        y = self.dec1(torch.cat([self.up1(y), s0], 1))
        y = self.head(y)
        return y[..., : size[0], : size[1], : size[2]]


# --------------------------------------------------------------------------- MAE (B21 stage 1)

class MAE3D(nn.Module):
    """Masked autoencoder: encoder sees visible tokens only; loss on masked, per-patch-normalised voxels."""

    def __init__(self, encoder: ViTEncoder3D, mask_ratio: float = 0.75, dec_dim: int = 256,
                 dec_depth: int = 4, dec_heads: int = 8):
        super().__init__()
        self.encoder, self.mask_ratio = encoder, mask_ratio
        self.enc_to_dec = nn.Linear(encoder.dim, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        self.dec_pos = nn.Parameter(torch.zeros(1, math.prod(encoder.base_grid), dec_dim))
        self.dec_blocks = nn.ModuleList(Block(dec_dim, dec_heads, MLP_RATIO, 0.0) for _ in range(dec_depth))
        self.dec_norm = nn.LayerNorm(dec_dim, eps=1e-6)
        self.pred = nn.Linear(dec_dim, encoder.patch ** 3 * encoder.in_channels)
        nn.init.trunc_normal_(self.dec_pos, std=0.02); nn.init.normal_(self.mask_token, std=0.02)
        for module in (self.enc_to_dec, self.dec_blocks, self.dec_norm, self.pred):
            module.apply(_init_transformer)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, D, H, W) -> (B, N, p^3 * C), token order identical to the patch embedding."""
        b, c, d, h, w = x.shape; p = self.encoder.patch
        x = x.reshape(b, c, d // p, p, h // p, p, w // p, p).permute(0, 2, 4, 6, 3, 5, 7, 1)
        return x.reshape(b, (d // p) * (h // p) * (w // p), p ** 3 * c)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens, grid = self.encoder.tokens(x)
        b, n, _ = tokens.shape; keep = int(round(n * (1 - self.mask_ratio)))
        order = torch.rand(b, n, device=x.device).argsort(1); restore = order.argsort(1)
        visible = torch.gather(tokens, 1, order[:, :keep, None].expand(-1, -1, tokens.shape[-1]))
        latent, _ = self.encoder.run_blocks(visible)
        y = self.enc_to_dec(latent)
        y = torch.cat([y, self.mask_token.expand(b, n - keep, -1)], 1)
        y = torch.gather(y, 1, restore[..., None].expand(-1, -1, y.shape[-1]))
        y = y + interpolate_pos_embed(self.dec_pos, self.encoder.base_grid, grid)
        for block in self.dec_blocks:
            y = block(y)
        prediction = self.pred(self.dec_norm(y))
        target = self.patchify(x).float()
        target = (target - target.mean(-1, keepdim=True)) / (target.var(-1, keepdim=True) + 1e-6).sqrt()
        mask = torch.ones(b, n, device=x.device); mask[:, :keep] = 0
        mask = torch.gather(mask, 1, restore)
        loss = ((prediction.float() - target) ** 2).mean(-1)
        return (loss * mask).sum() / mask.sum(), prediction, mask


# --------------------------------------------------------------------------- utilities

def load_base_into_specialist(specialist: ViTSeg3D, base_state: dict[str, torch.Tensor]) -> list[dict[str, Any]]:
    """Copy every base weight except the output head into a specialist; verify by hash."""
    target = specialist.state_dict(); copied, manifest = {}, []
    for name, value in target.items():
        if name in HEAD_KEYS:
            copied[name] = value; continue
        if name not in base_state:
            raise RuntimeError(f"base checkpoint lacks {name}")
        if base_state[name].shape != value.shape:
            raise RuntimeError(f"shape mismatch {name}: {tuple(base_state[name].shape)} -> {tuple(value.shape)}")
        copied[name] = base_state[name].clone()
        manifest.append({"parameter": name, "source_hash": tensor_hash(copied[name])})
    specialist.load_state_dict(copied, strict=True)
    actual = specialist.state_dict()
    for row in manifest:
        row["target_hash"] = tensor_hash(actual[row["parameter"]])
        row["hash_verified"] = row["source_hash"] == row["target_hash"]
        if not row["hash_verified"]:
            raise RuntimeError(f"weight transfer hash mismatch: {row['parameter']}")
    return manifest


def parameter_counts(model: ViTSeg3D) -> dict[str, int]:
    count = lambda module: sum(p.numel() for p in module.parameters())
    encoder, head = count(model.encoder), count(model.head)
    stem = sum(count(m) for m in (model.stem0, model.stem1, model.stem2))
    total = count(model)
    return {"encoder": encoder, "conv_stem": stem, "decoder": total - encoder - stem - head,
            "head": head, "total": total}


def forward_flops(model: nn.Module, size: Sequence[int] = CROP, device: str = "cpu") -> int:
    """FLOPs (multiply and add counted separately) of one forward pass on a 1 x 4 x size crop."""
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.zeros(1, IN_CHANNELS, *size, device=device)
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        model(x)
    return int(counter.get_total_flops())
