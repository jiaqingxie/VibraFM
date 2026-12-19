"""VibraTrans-v3 (SF-DiT): Physical Wavenumber-Aware Spectral-Fourier Diffusion Transformer.

Key Architectural Innovations over VibraTrans-v2 (strictly parameter-matched <= 22.8M):
  1. Continuous Physical Wavenumber RoPE (nu-RoPE) + Multi-Scale Wavenumber Fourier Embedding:
     Encodes true physical wavenumber coordinates (cm^-1) rather than discrete token indices,
     providing exact physical shift equivariance across homogeneous and asymmetric grids.
  2. adaLN-Modulated Parallel 1D Spectral-Fourier Mixing Branch (SF-DiT Block):
     Every Transformer block fuses RoPE self-attention (sparse long-range quantum selection rules)
     with a parallel grouped complex 1D rFFT spectral operator + local depthwise conv (global
     continuous harmonic/envelope bias), dynamically gated by condition c via PixArt-style
     Shared-Base + Per-Layer Low-Rank adaLN modulation (freeing ~4.5M redundant adaLN params
     for genuine spectral capacity at the exact same <= 22.8M budget).
  3. Physical Cross-Grid Wavenumber Attention Decoder + Overlap Prior (for Asymmetric Grids):
     Whenever source and target physical wavenumber grids differ (e.g. RRUFF 402-3996 cm^-1 IR
     vs 150-1500 cm^-1 Raman, or SpectroGen 370-4002 vs 26-1799 cm^-1), combines exact physical
     overlap resampling (with explicit binary overlap mask) and nu-RoPE cross-attention from
     target wavenumber queries to all encoded source tokens.
  4. Full SpecAdapt (SpectralCalibrationAdapter + LoRA) compatibility and built-in multi-band
     rFFT spectral-amplitude fidelity loss.
"""
import math
from typing import Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Reference physical wavenumber scale: 3600 cm^-1 / 128 tokens = 28.125 cm^-1 per RoPE unit
PHYS_ROPE_SCALE_CM1 = 28.125


def default_wavenumbers(length: int) -> np.ndarray:
    if length == 1024:
        return np.linspace(400.0, 4000.0, 1024, dtype=np.float32)
    if length == 3501:
        return np.linspace(500.0, 4000.0, 3501, dtype=np.float32)
    if length == 3500:
        return np.linspace(500.0, 3999.0, 3500, dtype=np.float32)
    return np.linspace(400.0, 4000.0, length, dtype=np.float32)


def compute_token_wavenumbers(wn: np.ndarray, patch_size: int) -> torch.Tensor:
    """Compute physical wavenumber center (cm^-1) for each strided patch token."""
    wn = np.asarray(wn, dtype=np.float32)
    L = len(wn)
    pad = (patch_size - (L % patch_size)) % patch_size
    if pad > 0:
        step = float(wn[-1] - wn[-2]) if L > 1 else 1.0
        extra = wn[-1] + step * np.arange(1, pad + 1, dtype=np.float32)
        wn_pad = np.concatenate([wn, extra], axis=0)
    else:
        wn_pad = wn
    tok_wn = wn_pad.reshape(-1, patch_size).mean(axis=1)
    return torch.from_numpy(tok_wn.astype(np.float32))


def build_physical_rope_cache(
    tok_wn: torch.Tensor,
    head_dim: int,
    base: float = 10000.0,
    scale_cm1: float = PHYS_ROPE_SCALE_CM1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Continuous Physical Wavenumber RoPE cache using exact cm^-1 coordinates."""
    device = tok_wn.device
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = tok_wn.float() / scale_cm1  # continuous physical coordinate
    angles = torch.outer(pos, inv_freq)  # (N, half)
    return torch.cos(angles)[None, None, :, :], torch.sin(angles)[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    cos = cos[:, :, : x.shape[2], :].to(x.dtype)
    sin = sin[:, :, : x.shape[2], :].to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class WavenumberFourierEmbed(nn.Module):
    """Multi-scale continuous physical wavenumber embedding (cm^-1 -> D)."""

    def __init__(self, dim: int, num_freqs: int = 32):
        super().__init__()
        freqs = torch.exp(torch.linspace(0.0, math.log(64.0), num_freqs)) * math.pi
        self.register_buffer("freqs", freqs, persistent=True)
        self.proj = nn.Sequential(
            nn.Linear(num_freqs * 2 + 1, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        # Small init so initial token distribution stays close to stem output
        nn.init.normal_(self.proj[-1].weight, std=0.02)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, tok_wn: torch.Tensor) -> torch.Tensor:
        # tok_wn: (N,) in cm^-1 -> normalized to [0, 1] via / 4000 cm^-1
        u = (tok_wn.float() / 4000.0).unsqueeze(-1)  # (N, 1)
        ang = u * self.freqs[None, :]  # (N, K)
        feats = torch.cat([u, torch.sin(ang), torch.cos(ang)], dim=-1)  # (N, 2K+1)
        return self.proj(feats)  # (N, D)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scale
        return out + delta


class MultiScaleSourceEncoder(nn.Module):
    def __init__(self, hidden_size: int, in_chans: int = 1):
        super().__init__()
        mid = max(hidden_size // 2, 128)
        self.stem = nn.Conv1d(in_chans, mid, kernel_size=7, padding=3)
        self.b1 = nn.Conv1d(mid, mid, kernel_size=5, padding=2, dilation=1)
        self.b2 = nn.Conv1d(mid, mid, kernel_size=5, padding=4, dilation=2)
        self.b3 = nn.Conv1d(mid, mid, kernel_size=5, padding=8, dilation=4)
        self.fuse = nn.Sequential(
            nn.GroupNorm(8, mid * 3),
            nn.SiLU(),
            nn.Conv1d(mid * 3, hidden_size, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, x_source: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.stem(x_source))
        h = torch.cat([self.b1(h), self.b2(h), self.b3(h)], dim=1)
        h = self.fuse(h)
        return self.proj(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1))


class MultiScaleSpectralStem(nn.Module):
    def __init__(self, in_chans: int, stem_dim: int, embed_dim: int, patch_size: int):
        super().__init__()
        self.patch_size = patch_size
        c_part = stem_dim // 4
        c_rem = stem_dim - 3 * c_part
        self.k3 = nn.Conv1d(in_chans, c_part, kernel_size=3, padding=1)
        self.k7 = nn.Conv1d(in_chans, c_part, kernel_size=7, padding=3)
        self.k15 = nn.Conv1d(in_chans, c_part, kernel_size=15, padding=7)
        self.k1 = nn.Conv1d(in_chans, c_rem, kernel_size=1)
        self.hi_norm = nn.GroupNorm(8, stem_dim)
        self.hi_res = nn.Sequential(
            nn.Conv1d(stem_dim, stem_dim, kernel_size=5, padding=2),
            nn.GroupNorm(8, stem_dim),
            nn.SiLU(),
            nn.Conv1d(stem_dim, stem_dim, kernel_size=3, padding=1),
        )
        if patch_size == 8:
            self.down = nn.Sequential(
                nn.Conv1d(stem_dim, embed_dim // 2, kernel_size=4, stride=2, padding=1),
                nn.GroupNorm(8, embed_dim // 2),
                nn.SiLU(),
                nn.Conv1d(embed_dim // 2, embed_dim, kernel_size=4, stride=4, padding=0),
            )
        elif patch_size == 16:
            self.down = nn.Sequential(
                nn.Conv1d(stem_dim, embed_dim // 2, kernel_size=4, stride=4, padding=0),
                nn.GroupNorm(8, embed_dim // 2),
                nn.SiLU(),
                nn.Conv1d(embed_dim // 2, embed_dim, kernel_size=4, stride=4, padding=0),
            )
        elif patch_size == 4:
            self.down = nn.Sequential(
                nn.Conv1d(stem_dim, embed_dim // 2, kernel_size=4, stride=2, padding=1),
                nn.GroupNorm(8, embed_dim // 2),
                nn.SiLU(),
                nn.Conv1d(embed_dim // 2, embed_dim, kernel_size=4, stride=2, padding=1),
            )
        else:
            self.down = nn.Conv1d(stem_dim, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, int]:
        L = x.shape[-1]
        pad = (self.patch_size - (L % self.patch_size)) % self.patch_size
        x_pad = F.pad(x, (0, pad), mode="constant", value=0.0) if pad > 0 else x
        hi = torch.cat([self.k3(x_pad), self.k7(x_pad), self.k15(x_pad), self.k1(x_pad)], dim=1)
        hi = F.silu(self.hi_norm(hi))
        hi = hi + self.hi_res(hi)
        tokens = self.down(hi).transpose(1, 2)  # (B, N, D)
        return tokens, hi[:, :, :L], L


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2)
        self.w3 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(self.drop(F.silu(a) * b)))


class RoPEAttention(nn.Module):
    """Self-attention or Cross-attention with Continuous Physical Wavenumber RoPE."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0, is_cross: bool = False):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.is_cross = is_cross
        if is_cross:
            self.q_proj = nn.Linear(dim, dim)
            self.kv_proj = nn.Linear(dim, dim * 2)
        else:
            self.qkv = nn.Linear(dim, dim * 3)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = dropout
        self.proj_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos_q: torch.Tensor,
        rope_sin_q: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        rope_cos_k: Optional[torch.Tensor] = None,
        rope_sin_k: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, Nq, D = x.shape
        if self.is_cross:
            assert context is not None
            Nk = context.shape[1]
            q = self.q_proj(x).reshape(B, Nq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            kv = self.kv_proj(context).reshape(B, Nk, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            k, v = kv[0], kv[1]
            ck = rope_cos_k if rope_cos_k is not None else rope_cos_q
            sk = rope_sin_k if rope_sin_k is not None else rope_sin_q
        else:
            qkv = self.qkv(x).reshape(B, Nq, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            ck, sk = rope_cos_q, rope_sin_q

        q = apply_rope(self.q_norm(q), rope_cos_q, rope_sin_q)
        k = apply_rope(self.k_norm(k), ck, sk)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        out = out.transpose(1, 2).reshape(B, Nq, D)
        return self.proj_drop(self.proj(out))


class SpectralFourierBranch1D(nn.Module):
    """Parameter-efficient Grouped Complex 1D Fourier Spectral Operator + Local Depthwise Bypass.

    Runs rFFT/irFFT strictly in FP32 for exact numerical stability under BF16 autocast,
    and dynamically adapts to arbitrary token sequence lengths N.
    """

    def __init__(self, dim: int, spec_dim: int = 192, groups: int = 6, modes: int = 36, dropout: float = 0.0):
        super().__init__()
        assert spec_dim % groups == 0
        self.spec_dim = spec_dim
        self.groups = groups
        self.g_dim = spec_dim // groups
        self.modes = modes

        self.in_proj = nn.Linear(dim, spec_dim)
        scale = 1.0 / math.sqrt(self.g_dim * self.g_dim)
        self.weight_re = nn.Parameter(scale * torch.randn(groups, self.g_dim, self.g_dim, modes))
        self.weight_im = nn.Parameter(scale * torch.randn(groups, self.g_dim, self.g_dim, modes))
        # High-frequency / local peak sharpness bypass (depthwise k=3 conv + pointwise residual)
        self.local_dw = nn.Conv1d(spec_dim, spec_dim, kernel_size=3, padding=1, groups=spec_dim)
        self.norm = nn.GroupNorm(min(8, spec_dim), spec_dim)
        self.drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(spec_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, D)
        orig_dtype = x.dtype
        B, N, _ = x.shape
        z = self.in_proj(x).transpose(1, 2)  # (B, C, N)

        # FP32 rFFT complex spectral mixing (disable autocast so einsum stays strictly FP32!)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            zf = torch.fft.rfft(z.float(), dim=-1, norm="ortho")  # (B, C, F)
            m = min(self.modes, zf.shape[-1])
            zr = zf[:, :, :m].real.view(B, self.groups, self.g_dim, m)
            zi = zf[:, :, :m].imag.view(B, self.groups, self.g_dim, m)
            wr = self.weight_re[:, :, :, :m].float()
            wi = self.weight_im[:, :, :, :m].float()

            or_ = torch.einsum("bgim,giom->bgom", zr, wr) - torch.einsum("bgim,giom->bgom", zi, wi)
            oi_ = torch.einsum("bgim,giom->bgom", zr, wi) + torch.einsum("bgim,giom->bgom", zi, wr)

            out_ft = torch.zeros_like(zf)
            out_ft[:, :, :m] = torch.complex(or_.float().reshape(B, self.spec_dim, m), oi_.float().reshape(B, self.spec_dim, m))
            z_spec = torch.fft.irfft(out_ft, n=N, dim=-1, norm="ortho").to(orig_dtype)

        # Fuse global Fourier spectral mixing with sharp local peak bypass
        h = z_spec + self.local_dw(z)
        h = self.drop(F.silu(self.norm(h))).transpose(1, 2)  # (B, N, C)
        return self.out_proj(h)


class SFDiTBlock(nn.Module):
    """Spectral-Fourier DiT Block: parallel nu-RoPE Attention + 1D rFFT Spectral Operator + SwiGLU,
    conditioned via Shared-Base + Per-Layer Low-Rank adaLN-Zero modulation (7 gates/shifts/scales).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_hidden: int = 832,
        spec_dim: int = 192,
        spec_groups: int = 6,
        spec_modes: int = 36,
        adaln_rank: int = 64,
        dropout: float = 0.0,
        use_spec_branch: bool = True,
    ):
        super().__init__()
        self.use_spec_branch = use_spec_branch
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = RoPEAttention(dim, num_heads, dropout=dropout, is_cross=False)
        self.spec = (
            SpectralFourierBranch1D(dim, spec_dim=spec_dim, groups=spec_groups, modes=spec_modes, dropout=dropout)
            if use_spec_branch else None
        )
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = SwiGLU(dim, ffn_hidden, dropout=dropout)

        # PixArt-style per-layer shift/scale/gate table + low-rank condition delta (7 * dim)
        # Initialize residual branch gates (g_attn, g_spec, g_mlp) to tiny 0.05 for clean step-0 gradient flow
        self.adaLN_table = nn.Parameter(torch.zeros(1, 7 * dim))
        with torch.no_grad():
            self.adaLN_table[0, 2 * dim : 4 * dim] = 0.05
            self.adaLN_table[0, 6 * dim : 7 * dim] = 0.05
        self.adaLN_delta = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, adaln_rank, bias=False),
            nn.SiLU(),
            nn.Linear(adaln_rank, 7 * dim),
        )
        nn.init.zeros_(self.adaLN_delta[-1].weight)
        nn.init.zeros_(self.adaLN_delta[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        c_base_7: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        mod = c_base_7 + self.adaLN_table + self.adaLN_delta(c)
        s1, sc1, g_attn, g_spec, s2, sc2, g_mlp = mod.chunk(7, dim=1)
        h = self.norm1(x) * (1.0 + sc1[:, None, :]) + s1[:, None, :]
        attn_out = self.attn(h, rope_cos, rope_sin)
        if self.use_spec_branch and self.spec is not None:
            x = x + g_attn[:, None, :] * attn_out + g_spec[:, None, :] * self.spec(h)
        else:
            x = x + g_attn[:, None, :] * attn_out
        h2 = self.norm2(x) * (1.0 + sc2[:, None, :]) + s2[:, None, :]
        x = x + g_mlp[:, None, :] * self.mlp(h2)
        return x


class CrossGridDecoderBlock(nn.Module):
    """Cross-Grid Physical Wavenumber Decoder Block:
    nu-RoPE Cross-Attention (target queries -> encoded source tokens) + Target SF-DiT Self/Fourier + SwiGLU.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_hidden: int = 640,
        spec_dim: int = 128,
        spec_groups: int = 4,
        spec_modes: int = 24,
        adaln_rank: int = 48,
        dropout: float = 0.0,
        use_spec_branch: bool = True,
    ):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm_kv = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.cross_attn = RoPEAttention(dim, num_heads, dropout=dropout, is_cross=True)
        self.self_block = SFDiTBlock(
            dim, num_heads, ffn_hidden=ffn_hidden, spec_dim=spec_dim,
            spec_groups=spec_groups, spec_modes=spec_modes, adaln_rank=adaln_rank, dropout=dropout,
            use_spec_branch=use_spec_branch,
        )
        self.cross_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, adaln_rank, bias=False),
            nn.SiLU(),
            nn.Linear(adaln_rank, 3 * dim),
        )
        nn.init.zeros_(self.cross_mod[-1].weight)
        nn.init.zeros_(self.cross_mod[-1].bias)
        self.cross_gate_bias = nn.Parameter(torch.full((1, dim), 0.1))  # mild initial cross flow

    def forward(
        self,
        q_tgt: torch.Tensor,
        h_src: torch.Tensor,
        c: torch.Tensor,
        c_base_7: torch.Tensor,
        rope_cos_tgt: torch.Tensor,
        rope_sin_tgt: torch.Tensor,
        rope_cos_src: torch.Tensor,
        rope_sin_src: torch.Tensor,
    ) -> torch.Tensor:
        sq, scq, gc = self.cross_mod(c).chunk(3, dim=1)
        hq = self.norm_q(q_tgt) * (1.0 + scq[:, None, :]) + sq[:, None, :]
        hkv = self.norm_kv(h_src)
        ca = self.cross_attn(hq, rope_cos_tgt, rope_sin_tgt, context=hkv, rope_cos_k=rope_cos_src, rope_sin_k=rope_sin_src)
        q_tgt = q_tgt + (gc + self.cross_gate_bias)[:, None, :] * ca
        return self.self_block(q_tgt, c, c_base_7, rope_cos_tgt, rope_sin_tgt)


class MultiScaleSpectralRefiner(nn.Module):
    def __init__(self, embed_dim: int, stem_dim: int, patch_size: int, use_hi_skip: bool = True):
        super().__init__()
        self.patch_size = patch_size
        self.use_hi_skip = use_hi_skip
        self.norm_final = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=1e-6)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, 2 * embed_dim))
        self.token_to_feat = nn.Linear(embed_dim, stem_dim * patch_size)
        self.stem_dim = stem_dim

        in_ref = stem_dim * 2 if use_hi_skip else stem_dim
        self.fuse = nn.Sequential(
            nn.Conv1d(in_ref, stem_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, stem_dim),
            nn.SiLU(),
        )
        self.res1 = nn.Sequential(
            nn.Conv1d(stem_dim, stem_dim, kernel_size=7, padding=3),
            nn.GroupNorm(8, stem_dim),
            nn.SiLU(),
            nn.Conv1d(stem_dim, stem_dim, kernel_size=3, padding=1),
        )
        self.res2 = nn.Sequential(
            nn.Conv1d(stem_dim, stem_dim, kernel_size=5, padding=2),
            nn.GroupNorm(8, stem_dim),
            nn.SiLU(),
            nn.Conv1d(stem_dim, stem_dim, kernel_size=3, padding=1),
        )
        self.film = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, 2 * stem_dim))
        self.out_conv = nn.Conv1d(stem_dim, 1, kernel_size=3, padding=1)
        nn.init.normal_(self.out_conv.weight, std=1e-3)
        nn.init.zeros_(self.out_conv.bias)

    def forward(
        self,
        tokens: torch.Tensor,
        c: torch.Tensor,
        hi_skip: Optional[torch.Tensor],
        target_length: int,
    ) -> torch.Tensor:
        shift, scale = self.adaLN(c).chunk(2, dim=1)
        h = self.norm_final(tokens) * (1.0 + scale[:, None, :]) + shift[:, None, :]
        B, N, _ = h.shape
        up = self.token_to_feat(h)
        up = up.reshape(B, N, self.patch_size, self.stem_dim).permute(0, 3, 1, 2).reshape(B, self.stem_dim, N * self.patch_size)
        if up.shape[-1] != target_length:
            if up.shape[-1] >= target_length:
                up = up[:, :, :target_length]
            else:
                up = F.interpolate(up, size=target_length, mode="linear", align_corners=False)

        if self.use_hi_skip and hi_skip is not None and hi_skip.shape[-1] == target_length:
            f = self.fuse(torch.cat([up, hi_skip], dim=1))
        else:
            f = self.fuse(up)

        f = f + self.res1(f)
        f_shift, f_scale = self.film(c).chunk(2, dim=1)
        f = f * (1.0 + f_scale[:, :, None]) + f_shift[:, :, None]
        f = f + self.res2(f)
        return self.out_conv(f).squeeze(1)


class SpectralCalibrationAdapter(nn.Module):
    def __init__(self, length: int, hidden: int = 32, is_output: bool = False):
        super().__init__()
        self.is_output = is_output
        self.gain_knots = nn.Parameter(torch.zeros(1, 1, 32))
        self.bias_knots = nn.Parameter(torch.zeros(1, 1, 32))
        self.nl_logits = nn.Parameter(torch.tensor([3.0, 0.0, 0.0]))
        self.log_beta = nn.Parameter(torch.tensor(math.log(3.0)))
        self.alpha_logit = nn.Parameter(torch.tensor(1.5))
        self.conv = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=7, padding=3),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(hidden, 1, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.conv[-1].weight)
        nn.init.zeros_(self.conv[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[-1]
        xc = x.clamp(0.0, 1.0)
        beta = self.log_beta.exp().clamp(0.2, 20.0)
        sat = (1.0 - torch.exp(-beta * xc)) / (1.0 - torch.exp(-beta) + 1e-6)
        alpha = torch.sigmoid(self.alpha_logit) * 0.96
        unsat = -torch.log1p(-alpha * xc) / (-torch.log1p(-alpha) + 1e-6)
        w = torch.softmax(self.nl_logits, dim=0)
        y = w[0] * x + w[1] * sat + w[2] * unsat
        gain = F.interpolate(self.gain_knots, size=L, mode="linear", align_corners=True).squeeze(1)
        bias = F.interpolate(self.bias_knots, size=L, mode="linear", align_corners=True).squeeze(1)
        y = y * (1.0 + 0.5 * torch.tanh(gain)) + 0.25 * torch.tanh(bias)
        return y + self.conv(y.unsqueeze(1)).squeeze(1)


class VibraTransV3(nn.Module):
    """VibraTrans-v3 (SF-DiT): Physical Wavenumber-Aware Spectral-Fourier DiT (~22.5M params at default dims)."""

    def __init__(
        self,
        source_length: int,
        target_length: Optional[int] = None,
        src_wavenumbers: Optional[np.ndarray] = None,
        tgt_wavenumbers: Optional[np.ndarray] = None,
        width: int = 384,
        depth: int = 8,
        heads: int = 6,
        patch_size: int = 8,
        stem_dim: int = 64,
        ffn_hidden: int = 800,
        spec_dim: int = 192,
        spec_groups: int = 6,
        spec_modes: int = 32,
        adaln_rank: int = 64,
        dropout: float = 0.0,
        num_modes: int = 3,
        num_domains: int = 2,
        use_mask_channel: bool = False,
        use_spec_branch: bool = True,
        use_phys_wn: bool = True,
        use_overlap_prior: bool = True,
    ):
        super().__init__()
        self.use_spec_branch = use_spec_branch
        self.use_phys_wn = use_phys_wn
        self.use_overlap_prior = use_overlap_prior
        self.source_length = int(source_length)
        self.target_length = int(target_length if target_length is not None else source_length)

        wn_s = default_wavenumbers(self.source_length) if src_wavenumbers is None else np.asarray(src_wavenumbers, dtype=np.float32)
        wn_t = (wn_s.copy() if tgt_wavenumbers is None and self.source_length == self.target_length
                else (default_wavenumbers(self.target_length) if tgt_wavenumbers is None else np.asarray(tgt_wavenumbers, dtype=np.float32)))
        assert len(wn_s) == self.source_length and len(wn_t) == self.target_length

        # True physical grid equivalence check (handles SpectroGen 576 vs 576 different cm^-1 ranges!)
        self.same_physical_grid = (self.source_length == self.target_length) and bool(np.allclose(wn_s, wn_t, atol=5.0))
        self.same_grid = self.same_physical_grid  # backward-compatible attribute name
        self.width = width
        self.depth = depth
        self.heads = heads
        self.patch_size = patch_size
        self.use_mask_channel = use_mask_channel

        # Register physical wavenumber buffers & precomputed exact overlap resampling indices for asymmetric grids
        self.register_buffer("src_wn", torch.from_numpy(wn_s), persistent=True)
        self.register_buffer("tgt_wn", torch.from_numpy(wn_t), persistent=True)
        self.register_buffer("src_tok_wn", compute_token_wavenumbers(wn_s, patch_size), persistent=True)
        self.register_buffer("tgt_tok_wn", compute_token_wavenumbers(wn_t, patch_size), persistent=True)

        if not self.same_physical_grid:
            # Precompute exact linear interpolation grid mapping target cm^-1 onto source cm^-1 [-1, 1]
            s_min, s_max = float(wn_s[0]), float(wn_s[-1])
            # Works for monotonically increasing wavenumber axes
            u_norm = 2.0 * (wn_t - s_min) / max(s_max - s_min, 1e-6) - 1.0
            in_overlap = ((wn_t >= s_min - 1e-3) & (wn_t <= s_max + 1e-3)).astype(np.float32)
            self.register_buffer("overlap_grid_u", torch.from_numpy(np.clip(u_norm, -1.0, 1.0).astype(np.float32)), persistent=True)
            self.register_buffer("overlap_mask_tgt", torch.from_numpy(in_overlap), persistent=True)

        in_chans = (2 if self.same_physical_grid else 1) + (1 if use_mask_channel else 0)
        self.stem = MultiScaleSpectralStem(in_chans, stem_dim, width, patch_size)
        self.source_encoder = MultiScaleSourceEncoder(width, in_chans=1 + (1 if use_mask_channel else 0))
        self.wn_embed = WavenumberFourierEmbed(width, num_freqs=32)

        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.mode_embed = nn.Embedding(num_modes, width)
        self.domain_embed = nn.Embedding(num_domains, width)
        self.cond_fuse = nn.Sequential(nn.SiLU(), nn.Linear(width, width))

        # Shared PixArt-style base conditioning projection (zero-initialized -> exact adaLN-Zero start!)
        self.adaLN_global = nn.Sequential(nn.SiLU(), nn.Linear(width, 7 * width))
        nn.init.zeros_(self.adaLN_global[-1].weight)
        nn.init.zeros_(self.adaLN_global[-1].bias)

        if self.same_physical_grid:
            self.blocks = nn.ModuleList([
                SFDiTBlock(
                    width, heads, ffn_hidden=ffn_hidden, spec_dim=spec_dim,
                    spec_groups=spec_groups, spec_modes=spec_modes, adaln_rank=adaln_rank, dropout=dropout,
                    use_spec_branch=use_spec_branch,
                )
                for _ in range(depth)
            ])
            self.cross_blocks = None
            self.tgt_overlap_stem = None
            self.refiner = MultiScaleSpectralRefiner(width, stem_dim, patch_size, use_hi_skip=True)
            self.skip_gate = nn.Sequential(nn.SiLU(), nn.Linear(width, 1))
            nn.init.zeros_(self.skip_gate[-1].weight)
            nn.init.constant_(self.skip_gate[-1].bias, -2.0)
        else:
            # Asymmetric physical grids: encoder SF-DiT on source + physical overlap target stem + Cross-Grid Decoder!
            n_dec = 2 if depth >= 4 else 1
            n_enc = max(1, depth - n_dec)
            self.blocks = nn.ModuleList([
                SFDiTBlock(
                    width, heads, ffn_hidden=ffn_hidden, spec_dim=spec_dim,
                    spec_groups=spec_groups, spec_modes=spec_modes, adaln_rank=adaln_rank, dropout=dropout,
                    use_spec_branch=use_spec_branch,
                )
                for _ in range(n_enc)
            ])
            # Target-grid physical overlap stem takes [resampled_src * overlap_mask, overlap_mask] (+ resampled src_mask if used)
            ov_chans = 2 + (1 if use_mask_channel else 0)
            self.tgt_overlap_stem = MultiScaleSpectralStem(ov_chans, stem_dim, width, patch_size)
            self.cross_blocks = nn.ModuleList([
                CrossGridDecoderBlock(
                    width, heads, ffn_hidden=ffn_hidden, spec_dim=spec_dim,
                    spec_groups=spec_groups, spec_modes=min(spec_modes, 24), adaln_rank=adaln_rank, dropout=dropout,
                    use_spec_branch=use_spec_branch,
                )
                for _ in range(n_dec)
            ])
            # Use full-res overlap stem skip directly inside target-grid refiner!
            self.refiner = MultiScaleSpectralRefiner(width, stem_dim, patch_size, use_hi_skip=True)

        self.in_adapter: Optional[SpectralCalibrationAdapter] = None
        self.out_adapter: Optional[SpectralCalibrationAdapter] = None

    def attach_spec_adapt(self, lora_rank: int = 16, lora_alpha: float = 32.0, lora_dropout: float = 0.05):
        device = next(self.parameters()).device
        self.in_adapter = SpectralCalibrationAdapter(self.source_length, is_output=False).to(device)
        self.out_adapter = SpectralCalibrationAdapter(self.target_length, is_output=True).to(device)
        for blk in self.blocks:
            blk.attn.qkv = LoRALinear(blk.attn.qkv, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout).to(device)
            blk.attn.proj = LoRALinear(blk.attn.proj, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout).to(device)
            blk.spec.in_proj = LoRALinear(blk.spec.in_proj, rank=lora_rank // 2, alpha=lora_alpha / 2, dropout=lora_dropout).to(device)
            blk.spec.out_proj = LoRALinear(blk.spec.out_proj, rank=lora_rank // 2, alpha=lora_alpha / 2, dropout=lora_dropout).to(device)
        self.adaLN_global[1] = LoRALinear(self.adaLN_global[1], rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout).to(device)

    def _resample_src_to_tgt_overlap(self, src: torch.Tensor, src_mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Exact physical interpolation of source spectrum onto target cm^-1 grid (masked strictly to overlap)."""
        B = src.shape[0]
        Lt = self.target_length
        grid = torch.stack([self.overlap_grid_u, torch.zeros_like(self.overlap_grid_u)], dim=-1)
        grid = grid.view(1, 1, Lt, 2).expand(B, 1, Lt, 2).to(src.dtype)
        ov_m = self.overlap_mask_tgt.view(1, Lt).expand(B, Lt).to(src.dtype)
        src_res = F.grid_sample(src.view(B, 1, 1, self.source_length), grid, mode="bilinear", padding_mode="border", align_corners=True).view(B, Lt)
        if src_mask is not None:
            m_res = F.grid_sample(src_mask.view(B, 1, 1, self.source_length), grid, mode="bilinear", padding_mode="border", align_corners=True).view(B, Lt)
            eff_m = ov_m * (m_res > 0.5).to(src.dtype)
            return torch.stack([src_res * eff_m, ov_m, eff_m], dim=1)
        return torch.stack([src_res * ov_m, ov_m], dim=1)

    def forward_velocity(
        self,
        x_tau: torch.Tensor,
        t: torch.Tensor,
        source: torch.Tensor,
        target_mode: int = 2,
        domain_id: Optional[torch.Tensor] = None,
        source_mask: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ):
        B = source.shape[0]
        device = source.device
        src = self.in_adapter(source) if self.in_adapter is not None else source
        tau_in = self.in_adapter(x_tau) if (self.in_adapter is not None and self.same_physical_grid) else x_tau

        if self.same_physical_grid:
            chans = [tau_in, src]
        else:
            chans = [src]
        if self.use_mask_channel:
            m = source_mask if source_mask is not None else torch.ones_like(src)
            chans.append(m)
            src_enc_in = torch.stack([src, m], dim=1)
        else:
            m = None
            src_enc_in = src.unsqueeze(1)

        tokens, hi_skip, _ = self.stem(torch.stack(chans, dim=1))
        if self.use_phys_wn:
            src_wn_pos = self.wn_embed(self.src_tok_wn[: tokens.shape[1]]).to(tokens.dtype)
            h = tokens + src_wn_pos[None, :, :]
        else:
            h = tokens

        mode_t = torch.full((B,), int(target_mode), dtype=torch.long, device=device)
        dom_t = torch.zeros((B,), dtype=torch.long, device=device) if domain_id is None else domain_id.long().to(device)
        c = self.cond_fuse(self.time_embed(t) + self.mode_embed(mode_t) + self.domain_embed(dom_t) + self.source_encoder(src_enc_in))
        c_base_7 = self.adaLN_global(c)

        head_dim = self.width // self.heads
        if self.use_phys_wn:
            src_cos, src_sin = build_physical_rope_cache(self.src_tok_wn[: tokens.shape[1]], head_dim)
        else:
            idx_pos = torch.arange(tokens.shape[1], device=device, dtype=torch.float32) * PHYS_ROPE_SCALE_CM1
            src_cos, src_sin = build_physical_rope_cache(idx_pos, head_dim)

        for blk in self.blocks:
            h = blk(h, c, c_base_7, src_cos, src_sin)

        if self.same_physical_grid:
            vel = self.refiner(h, c, hi_skip, self.target_length)
            feat = h.mean(dim=1)
        else:
            ov_in = self._resample_src_to_tgt_overlap(src, m if self.use_mask_channel else None)
            if not self.use_overlap_prior:
                ov_in = torch.zeros_like(ov_in)
            q_tok, tgt_hi_skip, _ = self.tgt_overlap_stem(ov_in)
            if not self.use_overlap_prior:
                tgt_hi_skip = torch.zeros_like(tgt_hi_skip)
            if self.use_phys_wn:
                tgt_wn_pos = self.wn_embed(self.tgt_tok_wn[: q_tok.shape[1]]).to(q_tok.dtype)
                q = q_tok + tgt_wn_pos[None, :, :]
                tgt_cos, tgt_sin = build_physical_rope_cache(self.tgt_tok_wn[: q_tok.shape[1]], head_dim)
            else:
                q = q_tok
                idx_t = torch.arange(q_tok.shape[1], device=device, dtype=torch.float32) * PHYS_ROPE_SCALE_CM1
                tgt_cos, tgt_sin = build_physical_rope_cache(idx_t, head_dim)
            for cblk in self.cross_blocks:
                q = cblk(q, h, c, c_base_7, tgt_cos, tgt_sin, src_cos, src_sin)
            vel = self.refiner(q, c, tgt_hi_skip, self.target_length)
            # Combine source and target semantic representations for downstream mineral/molecule probes!
            feat = 0.5 * (h.mean(dim=1) + q.mean(dim=1))

        if return_features:
            return vel, feat, c
        return vel, c

    def predict(
        self,
        source: torch.Tensor,
        target_mode: int = 2,
        domain_id: Optional[torch.Tensor] = None,
        source_mask: Optional[torch.Tensor] = None,
        clamp_output: bool = True,
        return_features: bool = False,
    ):
        B = source.shape[0]
        t0 = torch.zeros(B, device=source.device, dtype=torch.float32)
        if return_features:
            vel, feat, c = self.forward_velocity(
                source, t0, source, target_mode=target_mode, domain_id=domain_id,
                source_mask=source_mask, return_features=True,
            )
        else:
            vel, c = self.forward_velocity(
                source, t0, source, target_mode=target_mode, domain_id=domain_id,
                source_mask=source_mask, return_features=False,
            )
            feat = None

        if self.same_physical_grid:
            gate = torch.sigmoid(self.skip_gate(c))
            pred = gate * source.float() + vel.float().clamp(-2.0, 2.0)
        else:
            pred = vel.float()

        if self.out_adapter is not None:
            pred = self.out_adapter(pred)
        if clamp_output:
            pred = pred.clamp(0.0, 1.0)
        if return_features:
            return pred, feat
        return pred


def composite_spectral_loss_v3(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    l1_frac: float = 0.6,
    r2_weight: float = 0.005,
    shape_weight: float = 0.02,
    corr_weight: float = 0.02,
    ms_weight: float = 0.04,
    fft_weight: float = 0.025,
    ms_sigmas: tuple = (2.0, 5.0),
) -> torch.Tensor:
    """MSSpecLoss-v3: Multi-scale time/wavenumber + complex & log-amplitude 1D rFFT spectral loss."""
    from .physics_aug import composite_spectral_loss

    base = composite_spectral_loss(
        pred, target, mask=mask, l1_frac=l1_frac, r2_weight=r2_weight,
        shape_weight=shape_weight, corr_weight=corr_weight, ms_weight=ms_weight, ms_sigmas=ms_sigmas,
    )
    if fft_weight > 0.0:
        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            p = pred.float()
            y = target.float()
            if mask is not None:
                m = mask.float()
                p = p * m
                y = y * m
            pf = torch.fft.rfft(p, dim=-1, norm="ortho")
            yf = torch.fft.rfft(y, dim=-1, norm="ortho")
            fft_amp = (torch.log1p(pf.abs()) - torch.log1p(yf.abs())).abs().mean(dim=-1)
            fft_cmp = (pf - yf).abs().mean(dim=-1)
            base = base + fft_weight * (0.5 * fft_amp + 0.5 * fft_cmp).mean()
    return base


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# Public release alias matching manuscript naming (checkpoint-compatible with VibraTransV3)
VibraFM = VibraTransV3
