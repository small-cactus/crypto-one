#!/usr/bin/env python3
"""
Hierarchical Evidence-Accumulator Transformer for crypto EXIT "soon" probability on 15m bars.

Aligned to the NEW GOAL:

- Input window: rolling 60 bars (M=60). Windows overlap by 59/60 steps.
- Single main output: exit_soon_prob (0..1), where "soon" is implicitly captured via:
    * discrete-time hazard over a horizon (H steps),
    * predicted severity over that horizon,
    * a learned monotone time-discount.
  Together they produce a single probability-like score that can jump sharply when the newest bar
  adds decisive evidence, while remaining stable when windows are nearly identical.

Key architecture changes vs prior:
- Two-scale encoding:
    * Fine stream over minutes (captures 5–10 step micro-shapes) using LOCAL self-attention + depthwise conv.
    * Coarse stream over patches (captures 20–55 step macro-shapes) using GLOBAL self-attention over patch tokens.
- Explicit "innovation gate":
    * compares newest-minute embedding vs an attentive pool over the previous minutes,
    * gates an additive update into the decision state so 1 new bar can cause a large, calibrated change.
- Decision state is a [CLS] token fused via cross-attention to coarse then fine streams.
- Retains the RL-only head (exit_confidence_rl_head) with detached features, so RL loss does not backprop into backbone.

Input shape:
- x: [B, M, S, F_total]
  * M = bars (default 60)
  * S = feature-group tokens per bar (if S==1, we split dynamic features into groups internally)
  * F_total = dynamic + setup (setup is last setup_dim dims)

Static setup features:
- Extracted ONCE from x[:, 0, 0, -setup_dim:], encoded to setup_latent and used for FiLM modulation.

Outputs:
- predictions["exit_soon_prob"] : [B]
- predictions["exit_soon_logit"]: [B] (safe logit of the prob)
- debug outputs for hazard/severity/time distribution (optional but useful)
- RL outputs:
    * predictions["exit_confidence_rl_logit"], predictions["exit_confidence_rl"]
    * plus the existing ROIOptimizedHead outputs (kept for compatibility)
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple, Union, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint


# ---------------------------------------------------------------------------
# Precision handling
# ---------------------------------------------------------------------------

_PRECISION_ALIASES = {
    "fp16": ("fp16", torch.float16),
    "half": ("fp16", torch.float16),
    "float16": ("fp16", torch.float16),
    "fp32": ("fp32", torch.float32),
    "float32": ("fp32", torch.float32),
    "float": ("fp32", torch.float32),
    "fp64": ("fp64", torch.float64),
    "float64": ("fp64", torch.float64),
    "double": ("fp64", torch.float64),
}


def _resolve_precision(
    precision: Optional[Union[str, torch.dtype]] = None,
    use_double_precision: bool = False,
) -> Tuple[str, torch.dtype]:
    if use_double_precision:
        return "fp64", torch.float64

    if isinstance(precision, torch.dtype):
        inverse = {
            torch.float16: "fp16",
            torch.float32: "fp32",
            torch.float64: "fp64",
        }
        tag = inverse.get(precision, "custom")
        return tag, precision

    tag = (precision or "fp32").lower()
    resolved = _PRECISION_ALIASES.get(tag)
    if resolved is None:
        raise ValueError(f"Unsupported precision '{precision}'. Use one of: fp16, fp32, fp64.")
    return resolved


# ---------------------------------------------------------------------------
# Setup encoder (static per-sequence context)
# ---------------------------------------------------------------------------

class SetupEncoder(nn.Module):
    """
    Encodes the per-sequence static setup vector into hidden_dim.
    Used for FiLM modulation across layers and optional conditioning to heads.
    """
    def __init__(self, setup_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(setup_dim),
            nn.Linear(setup_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, setup_vec: torch.Tensor) -> torch.Tensor:
        return self.net(setup_vec)  # [B, hidden_dim]


# ---------------------------------------------------------------------------
# Feature-group mixing + pooling (within each minute)
# ---------------------------------------------------------------------------

class FeatureGroupMixer(nn.Module):
    """
    Mixes feature-group tokens within each minute (S tokens) using self-attention.
    Groups are treated as unordered (no positional encoding along S).
    """
    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.05, eps: float = 1e-8):
        super().__init__()
        self.mha = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim, eps=eps)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=eps)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, M, S, H]
        Returns:
            x: [B, M, S, H] mixed within each minute
        """
        B, M, S, H = x.shape
        x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)

        y = self.norm1(x).reshape(B * M, S, H)
        attn_out, _ = self.mha(y, y, y, need_weights=False)
        attn_out = attn_out.reshape(B, M, S, H)
        x = x + self.drop(attn_out)

        f = self.ff(self.norm2(x))
        x = x + self.drop(f)
        return x


class AttnPoolOverTokens(nn.Module):
    """
    Attentive pooling over the token axis (e.g., over S feature-groups, or over T time tokens).
    """
    def __init__(self, hidden_dim: int, eps: float = 1e-8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.query = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.eps = eps

    def forward(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        """
        Args:
            x: [..., N, H]
            dim: axis to pool over (must be the token axis right before last dim)
        Returns:
            pooled: x with axis 'dim' removed, shape [..., H]
        """
        x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)

        # Move dim to second-last position for convenience
        if dim != x.dim() - 2:
            x = x.movedim(dim, x.dim() - 2)

        # x: [..., N, H]
        scores = (x * self.query.view(*([1] * (x.dim() - 1)), -1)).sum(dim=-1)  # [..., N]
        scores = scores / (math.sqrt(self.hidden_dim) + self.eps)
        w = torch.softmax(scores, dim=-1)
        pooled = (w.unsqueeze(-1) * x).sum(dim=-2)  # [..., H]
        return pooled


# ---------------------------------------------------------------------------
# Positional encodings (minutes + patches)
# ---------------------------------------------------------------------------

class LearnedPositionalEncoding(nn.Module):
    def __init__(self, max_len: int, hidden_dim: int):
        super().__init__()
        self.emb = nn.Embedding(max_len, hidden_dim)

    def forward(self, length: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos = torch.arange(length, device=device)
        return self.emb(pos).to(dtype=dtype)  # [T, H]


# ---------------------------------------------------------------------------
# Transformer blocks (local / global self-attn)
# ---------------------------------------------------------------------------

class _FiLM(nn.Module):
    """
    Produces (gamma, beta) from setup latent. Applied as:
        x -> x * (1 + s_g * tanh(gamma)) + s_b * tanh(beta)
    so identity is easy and stable.
    """
    def __init__(self, hidden_dim: int, scale_gamma: float = 0.2, scale_beta: float = 0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.scale_gamma = float(scale_gamma)
        self.scale_beta = float(scale_beta)
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim * 2),
        )

    def forward(self, setup_latent: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        film = self.net(setup_latent)  # [B, 2H]
        gamma, beta = torch.chunk(film, 2, dim=-1)
        return gamma, beta

    def apply(self, x: torch.Tensor, gamma: Optional[torch.Tensor], beta: Optional[torch.Tensor]) -> torch.Tensor:
        if gamma is None or beta is None:
            return x
        g = 1.0 + self.scale_gamma * torch.tanh(gamma)
        b = self.scale_beta * torch.tanh(beta)
        # Broadcast across time axis (and any additional leading axes)
        while g.dim() < x.dim():
            g = g.unsqueeze(1)
            b = b.unsqueeze(1)
        return x * g + b


def _build_local_attn_mask(T: int, window: int, device: torch.device) -> torch.Tensor:
    """
    Boolean mask for nn.MultiheadAttention(attn_mask=...):
    True = disallowed attention.
    Allows attention within +/- window around each position.
    """
    idx = torch.arange(T, device=device)
    dist = (idx[:, None] - idx[None, :]).abs()
    return dist > window  # [T, T] bool


class LocalSelfAttentionBlock(nn.Module):
    """
    Pre-LN block: local self-attn + depthwise conv residual + FFN.
    """
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        local_window: int = 8,
        dropout: float = 0.05,
        use_checkpointing: bool = True,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.local_window = int(local_window)
        self.use_checkpointing = bool(use_checkpointing)

        self.mha = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim, eps=eps)

        self.conv_norm = nn.LayerNorm(hidden_dim, eps=eps)
        self.dw_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2, groups=hidden_dim)
        self.pw_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)

        self.norm2 = nn.LayerNorm(hidden_dim, eps=eps)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

        self.drop = nn.Dropout(dropout)

    def _forward_impl(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        gamma: Optional[torch.Tensor],
        beta: Optional[torch.Tensor],
        film: Optional[_FiLM],
    ) -> torch.Tensor:
        # Local self-attention
        y = self.norm1(x)
        if film is not None:
            y = film.apply(y, gamma, beta)
        attn_out, _ = self.mha(y, y, y, attn_mask=attn_mask, need_weights=False)
        x = x + self.drop(attn_out)

        # Depthwise conv residual (shape bias)
        z = self.conv_norm(x)
        if film is not None:
            z = film.apply(z, gamma, beta)
        z = z.transpose(1, 2)  # [B, H, T]
        z = self.pw_conv(self.dw_conv(z)).transpose(1, 2)  # [B, T, H]
        x = x + self.drop(z)

        # FFN
        f = self.norm2(x)
        if film is not None:
            f = film.apply(f, gamma, beta)
        x = x + self.drop(self.ff(f))
        return x

    def forward(
        self,
        x: torch.Tensor,                 # [B, T, H]
        attn_mask: torch.Tensor,         # [T, T] bool
        gamma: Optional[torch.Tensor] = None,
        beta: Optional[torch.Tensor] = None,
        film: Optional[_FiLM] = None,
    ) -> torch.Tensor:
        if self.use_checkpointing and x.requires_grad:
            return checkpoint.checkpoint(
                self._forward_impl,
                x,
                attn_mask,
                gamma if gamma is not None else torch.zeros(1, device=x.device, dtype=x.dtype),
                beta if beta is not None else torch.zeros(1, device=x.device, dtype=x.dtype),
                film if film is not None else _NoOpFiLM(),
                use_reentrant=False,
            )
        return self._forward_impl(x, attn_mask, gamma, beta, film)


class GlobalSelfAttentionBlock(nn.Module):
    """
    Pre-LN block: global self-attn + FFN.
    """
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float = 0.05,
        use_checkpointing: bool = True,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.use_checkpointing = bool(use_checkpointing)
        self.mha = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim, eps=eps)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=eps)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.drop = nn.Dropout(dropout)

    def _forward_impl(
        self,
        x: torch.Tensor,
        gamma: Optional[torch.Tensor],
        beta: Optional[torch.Tensor],
        film: Optional[_FiLM],
    ) -> torch.Tensor:
        y = self.norm1(x)
        if film is not None:
            y = film.apply(y, gamma, beta)
        attn_out, _ = self.mha(y, y, y, need_weights=False)
        x = x + self.drop(attn_out)

        f = self.norm2(x)
        if film is not None:
            f = film.apply(f, gamma, beta)
        x = x + self.drop(self.ff(f))
        return x

    def forward(
        self,
        x: torch.Tensor,  # [B, T, H]
        gamma: Optional[torch.Tensor] = None,
        beta: Optional[torch.Tensor] = None,
        film: Optional[_FiLM] = None,
    ) -> torch.Tensor:
        if self.use_checkpointing and x.requires_grad:
            return checkpoint.checkpoint(
                self._forward_impl,
                x,
                gamma if gamma is not None else torch.zeros(1, device=x.device, dtype=x.dtype),
                beta if beta is not None else torch.zeros(1, device=x.device, dtype=x.dtype),
                film if film is not None else _NoOpFiLM(),
                use_reentrant=False,
            )
        return self._forward_impl(x, gamma, beta, film)


class CLSCrossAttentionBlock(nn.Module):
    """
    Cross-attention block: [CLS] attends to a token sequence (coarse or fine), then FFN.
    """
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float = 0.05,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.mha = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(hidden_dim, eps=eps)
        self.norm_kv = nn.LayerNorm(hidden_dim, eps=eps)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=eps)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        cls: torch.Tensor,    # [B, 1, H]
        tokens: torch.Tensor, # [B, T, H]
    ) -> torch.Tensor:
        q = self.norm_q(cls)
        kv = self.norm_kv(tokens)
        attn_out, _ = self.mha(q, kv, kv, need_weights=False)  # [B, 1, H]
        cls = cls + self.drop(attn_out)

        f = self.norm2(cls)
        cls = cls + self.drop(self.ff(f))
        return cls


class _NoOpFiLM(_FiLM):
    """Used only to satisfy checkpoint signature when FiLM is absent."""
    def __init__(self):
        super().__init__(hidden_dim=1)

    def forward(self, setup_latent: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raise RuntimeError("NoOpFiLM.forward() should never be called.")

    def apply(self, x: torch.Tensor, gamma: Optional[torch.Tensor], beta: Optional[torch.Tensor]) -> torch.Tensor:
        return x


# ---------------------------------------------------------------------------
# Main hazard+severity->single "soon" score head
# ---------------------------------------------------------------------------

class HazardSeveritySoonHead(nn.Module):
    """
    Produces a discrete-time hazard curve and severity curve over horizon H,
    then collapses them to a single exit_soon_prob in [0,1].

    - hazard[t] in (0,1): P(event at t | not yet happened)
    - severity[t] in (0,1): model's severity weighting at t
    - weights w[t] > 0, monotone decreasing: learned time discount
    - event-time probability:
        P(T=t) = hazard[t] * Π_{k<t} (1-hazard[k])
    - score:
        score = Σ_t w_norm[t] * P(T=t) * severity[t]
    """
    def __init__(self, hidden_dim: int, horizon: int = 30, eps: float = 1e-8):
        super().__init__()
        self.H = int(horizon)
        self.eps = eps

        self.hazard_head = nn.Sequential(
            nn.LayerNorm(hidden_dim, eps=eps),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim // 2, self.H),
        )
        self.severity_head = nn.Sequential(
            nn.LayerNorm(hidden_dim, eps=eps),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim // 2, self.H),
        )

        # Learn monotone decreasing discount via exp(-cumsum(softplus(raw))).
        # Initialize raw below 0 => small increments => gentle discount.
        self.raw_discount = nn.Parameter(torch.full((self.H,), -4.0))

        # Temperature for calibration; keep at 1.0 by default so prior inits hold.
        # (Training can still learn a different temp if useful.)
        self.temperature = nn.Parameter(torch.tensor(1.0))

    def forward(self, decision: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            decision: [B, HIDDEN] decision state (typically CLS after fusion+innovation)
        Returns dict with:
            exit_soon_prob: [B]
            hazard_logits: [B, H]
            hazard: [B, H]
            severity_logits: [B, H]
            severity: [B, H]
            p_time: [B, H] -- P(T=t) discretized over horizon
            censor_prob: [B] -- P(no event in horizon)
            w: [H] -- normalized discount weights
        """
        B = decision.shape[0]
        dtype = decision.dtype
        device = decision.device

        # Hazard / severity logits
        hazard_logits = self.hazard_head(decision) / (self.temperature.clamp_min(0.05))
        severity_logits = self.severity_head(decision)

        hazard = torch.sigmoid(hazard_logits).clamp(1e-6, 1.0 - 1e-6)     # [B, H]
        severity = torch.sigmoid(severity_logits).clamp(0.0, 1.0)         # [B, H]

        # Monotone decreasing discount weights, normalized
        d = F.softplus(self.raw_discount).to(dtype=dtype, device=device)  # [H] positive
        discount = torch.exp(-torch.cumsum(d, dim=0)).clamp_min(self.eps) # [H] decreasing
        # Scale weights so they sum to H (not 1), keeping score in a 0..1-ish range
        w = self.H * discount / (discount.sum() + self.eps)               # [H]

        # Discrete survival and event time probs
        one_minus = (1.0 - hazard).clamp(self.eps, 1.0)   # [B, H]
        survival = torch.cumprod(
            torch.cat([torch.ones(B, 1, device=device, dtype=dtype), one_minus[:, :-1]], dim=-1),
            dim=-1,
        )  # [B, H] with survival[t] = Π_{k<t} (1-hazard[k])
        p_time = hazard * survival  # [B, H]
        censor_prob = torch.cumprod(one_minus, dim=-1)[:, -1]  # [B]

        # Collapse to a single probability-like score in [0,1]
        score = (p_time * severity * w.view(1, -1)).sum(dim=-1).clamp(0.0, 1.0)   # [B]

        return {
            "exit_soon_prob": score,
            "hazard_logits": hazard_logits,
            "hazard": hazard,
            "severity_logits": severity_logits,
            "severity": severity,
            "p_time": p_time,
            "censor_prob": censor_prob,
            "w": w,
        }


# ---------------------------------------------------------------------------
# RL / ROI head (retained as requested)
# ---------------------------------------------------------------------------

class ROIOptimizedHead(nn.Module):
    """
    Direct ROI prediction head (kept for compatibility).
    Retains a dedicated RL-only exit confidence head with detached backbone features.
    """
    def __init__(
        self,
        hidden_dim: int,
        horizon_minutes: int = 10,
        num_exit_steps: int = 60,
        setup_latent_dim: int = 0,
    ):
        super().__init__()
        self.horizon = int(horizon_minutes)
        self.num_exit_steps = max(1, int(num_exit_steps))
        self.exit_classes = self.num_exit_steps + 1  # 0 = no exit, 1..N = step index
        self.setup_latent_dim = int(setup_latent_dim)

        self.pre_head_norm = nn.LayerNorm(hidden_dim)

        self.exit_timing_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, self.exit_classes),
        )

        # Dedicated RL-only exit confidence head (keeps backbone gradients off via detach)
        self.exit_confidence_rl_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.exit_positive_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim // 2, self.num_exit_steps),
        )

        self.expected_roi_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
        )

        self.risk_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 3),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim // 3, 1),
        )

        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 3),
            nn.GELU(),
            nn.Linear(hidden_dim // 3, 1),
            nn.Sigmoid(),
        )

        self.roi_scale = nn.Parameter(torch.tensor(1.0))
        self.roi_bias = nn.Parameter(torch.tensor(0.0))

        if self.setup_latent_dim > 0:
            self.setup_proj = nn.Sequential(
                nn.Linear(self.setup_latent_dim, hidden_dim),
                nn.GELU(),
            )
        else:
            self.setup_proj = None

    def forward(
        self,
        h_seq: torch.Tensor,        # [B, T, H]
        setup_latent: torch.Tensor | None = None,  # [B, setup_latent_dim]
    ) -> Dict[str, torch.Tensor]:
        last = torch.nan_to_num(h_seq[:, -1, :], nan=0.0)
        sequence_summary = torch.mean(h_seq, dim=1)
        combined = last * 0.7 + sequence_summary * 0.3

        if self.setup_proj is not None and setup_latent is not None:
            combined = combined + 0.2 * self.setup_proj(setup_latent)

        u = self.pre_head_norm(combined)

        exit_logits = self.exit_timing_head(u)
        exit_probs = F.softmax(exit_logits, dim=-1)
        positive_logits = self.exit_positive_head(u)

        # RL-only head uses detached features so RL loss does not change the backbone
        u_detached = u.detach()
        exit_confidence_rl_logit = self.exit_confidence_rl_head(u_detached).squeeze(-1)
        exit_confidence_rl = torch.sigmoid(exit_confidence_rl_logit)

        raw_roi = self.expected_roi_head(u).squeeze(-1)
        expected_roi = self.roi_scale * raw_roi + self.roi_bias

        risk_prob = self.risk_head(u).squeeze(-1)
        prediction_confidence = self.confidence_head(u).squeeze(-1)

        exit_within_prob = torch.clamp(1.0 - exit_probs[:, 0], 1e-6, 1.0 - 1e-6)
        exit_confidence_logit = torch.log(exit_within_prob) - torch.log(1.0 - exit_within_prob)

        return {
            "exit_step_logits": exit_logits,
            "exit_step_probs": exit_probs,
            "exit_step_positive_logits": positive_logits,
            "exit_confidence_rl_logit": exit_confidence_rl_logit,
            "exit_confidence_rl": exit_confidence_rl,
            "exit_confidence": exit_confidence_logit,
            "expected_roi": expected_roi,
            "risk_probability": risk_prob,
            "prediction_confidence": prediction_confidence,
        }


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class HierarchicalBuySignalTransformer(nn.Module):
    """
    Evidence-Accumulator Transformer producing exit_soon_prob from a rolling 60-bar window.

    - Keeps the original input conventions and setup factoring.
    - Replaces hierarchical MxS attention trunk with:
        (1) within-minute group mixing,
        (2) fine local-time encoder,
        (3) coarse patch encoder,
        (4) CLS cross-fusion,
        (5) explicit innovation gate,
        (6) hazard+severity->single score head.
    - Retains the RL head via ROIOptimizedHead.
    """
    def __init__(
        self,
        input_dim: int = 76,
        hidden_dim: int = 64,
        fine_layers: int = 4,
        coarse_layers: int = 3,
        num_heads: int = 4,
        group_mixer_heads: int = 4,
        local_window: int = 8,
        patch_size: int = 5,
        hazard_horizon: int = 30,
        roi_horizon: int = 10,
        num_groups: int = 64,  # (unused in new trunk, kept for signature compatibility)
        use_double_precision: bool = False,
        use_checkpointing: bool = True,
        max_minutes: int = 60,
        setup_bin_dim: int = 11,   # kept for compatibility; not used for prediction
        setup_cont_dim: int = 41,  # kept for compatibility; not used for prediction
        precision: Optional[Union[str, torch.dtype]] = None,
        setup_dim: Optional[int] = None,
        dynamic_dim: Optional[int] = None,
        feature_group_dims: Optional[List[int]] = None,
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.fine_layers = int(fine_layers)
        self.coarse_layers = int(coarse_layers)
        self.num_heads = int(num_heads)
        self.group_mixer_heads = int(group_mixer_heads)
        self.local_window = int(local_window)
        self.patch_size = int(patch_size)
        self.hazard_horizon = int(hazard_horizon)
        self.roi_horizon = int(roi_horizon)
        self.use_checkpointing = bool(use_checkpointing)
        self.max_minutes = int(max_minutes)

        self.precision_tag, self.model_dtype = _resolve_precision(
            precision,
            bool(use_double_precision),
        )
        self.use_double_precision = self.model_dtype == torch.float64

        # Setup vs dynamic splits
        if setup_dim is None:
            self.setup_dim = 52 if self.input_dim > 52 else 0
        else:
            self.setup_dim = int(setup_dim)

        if dynamic_dim is None:
            self.dynamic_dim = max(1, self.input_dim - self.setup_dim)
        else:
            self.dynamic_dim = int(dynamic_dim)

        # Feature-group splits (only used when S==1 on input)
        if feature_group_dims is not None:
            splits: List[Tuple[int, int]] = []
            start = 0
            for d in feature_group_dims:
                end = start + int(d)
                splits.append((start, end))
                start = end
            self.feature_group_splits = splits
        else:
            # Contiguous thirds (remainder in last group)
            base = self.dynamic_dim // 3
            rem = self.dynamic_dim - base * 3
            a = base
            b = base * 2
            self.feature_group_splits = [
                (0, a),
                (a, b),
                (b, b + base + rem),
            ]

        # Per-group projections to hidden_dim (used when S==1)
        self.group_projs = nn.ModuleList(
            [nn.Linear(end - start, hidden_dim) for start, end in self.feature_group_splits]
        )

        # Setup encoder (static) + FiLM producers
        self.setup_encoder = SetupEncoder(self.setup_dim, hidden_dim) if self.setup_dim > 0 else None

        self.film = _FiLM(hidden_dim)
        self.film_fine = nn.ModuleList([_FiLM(hidden_dim) for _ in range(self.fine_layers)])
        self.film_coarse = nn.ModuleList([_FiLM(hidden_dim) for _ in range(self.coarse_layers)])

        # Feature-group mixer + pooling to minute tokens
        self.group_mixer = FeatureGroupMixer(hidden_dim, num_heads=self.group_mixer_heads, dropout=0.05)
        self.group_pool = AttnPoolOverTokens(hidden_dim)
        self.prev_pool = AttnPoolOverTokens(hidden_dim)

        # Positional encodings
        self.minute_pos = LearnedPositionalEncoding(max_len=self.max_minutes, hidden_dim=hidden_dim)
        self.patch_pos = LearnedPositionalEncoding(max_len=max(1, (self.max_minutes + self.patch_size - 1) // self.patch_size),
                                                  hidden_dim=hidden_dim)

        # Fine (local) encoder
        self.fine_blocks = nn.ModuleList(
            [
                LocalSelfAttentionBlock(
                    hidden_dim=hidden_dim,
                    num_heads=self.num_heads,
                    local_window=self.local_window,
                    dropout=0.05,
                    use_checkpointing=self.use_checkpointing,
                )
                for _ in range(self.fine_layers)
            ]
        )

        # Coarse (patch) encoder
        self.coarse_blocks = nn.ModuleList(
            [
                GlobalSelfAttentionBlock(
                    hidden_dim=hidden_dim,
                    num_heads=self.num_heads,
                    dropout=0.05,
                    use_checkpointing=self.use_checkpointing,
                )
                for _ in range(self.coarse_layers)
            ]
        )

        # Fusion + innovation
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.fuse_coarse = CLSCrossAttentionBlock(hidden_dim, num_heads=self.num_heads)
        self.fuse_fine = CLSCrossAttentionBlock(hidden_dim, num_heads=self.num_heads)

        self.delta_norm = nn.LayerNorm(hidden_dim, eps=1e-8)
        self.innovation_gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.innovation_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Main "soon" head
        self.soon_head = HazardSeveritySoonHead(hidden_dim, horizon=self.hazard_horizon)

        # RL/ROI head (retained)
        setup_latent_dim_for_roi = hidden_dim if self.setup_encoder is not None else 0
        self.roi_head = ROIOptimizedHead(
            hidden_dim=hidden_dim,
            horizon_minutes=self.roi_horizon,
            num_exit_steps=max(1, self.roi_horizon),
            setup_latent_dim=setup_latent_dim_for_roi,
        )

        # Shared projection for S>1 tokenised dynamic inputs (lazy init)
        self._shared_proj: Optional[nn.Linear] = None

        # Make sure modules use requested dtype
        self.to(dtype=self.model_dtype)

    def _maybe_build_shared_proj(self, in_dim: int, device: torch.device) -> nn.Linear:
        if self._shared_proj is None or self._shared_proj.in_features != int(in_dim):
            self._shared_proj = nn.Linear(int(in_dim), self.hidden_dim).to(
                dtype=self.model_dtype,
                device=device,
            )
        return self._shared_proj

    def _make_patches(self, x: torch.Tensor, patch_size: int) -> torch.Tensor:
        """
        Args:
            x: [B, M, H]
        Returns:
            patches: [B, P, H]
        Notes:
            P = ceil(M / patch_size). Padding is added to the *front* so the last patch always ends at newest bar.
        """
        B, M, H = x.shape
        p = int(patch_size)
        if p <= 1:
            return x

        P = (M + p - 1) // p
        pad_len = P * p - M
        if pad_len > 0:
            pad = torch.zeros((B, pad_len, H), dtype=x.dtype, device=x.device)
            x = torch.cat([pad, x], dim=1)  # pad at the front (older side)

        x = x.reshape(B, P, p, H).mean(dim=2)  # [B, P, H]
        return x

    @staticmethod
    def _safe_logit(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        p = p.clamp(eps, 1.0 - eps)
        return torch.log(p) - torch.log(1.0 - p)

    def forward(
        self,
        x: torch.Tensor,                                  # [B, M, S, F_total]
        attention_weights: Optional[torch.Tensor] = None,  # (unused in new trunk; kept for signature compatibility)
        token_ids: Optional[torch.Tensor] = None,          # (unused; kept)
        cross_token_bank: Optional[torch.Tensor] = None,   # (unused; kept)
    ) -> Dict[str, torch.Tensor]:
        B, M, S, n_features = x.shape

        # Truncate overly long sequences if needed
        if M > self.max_minutes:
            x = x[:, : self.max_minutes, :, :]
            M = self.max_minutes

        # Align dtype
        if x.dtype != self.model_dtype:
            x = x.to(self.model_dtype)
        x = torch.nan_to_num(x, nan=0.0, posinf=1e12, neginf=-1e12)

        # ---- Factor static setup out of token stream ----
        setup_vec: Optional[torch.Tensor] = None
        dynamic_x = x
        if self.setup_dim > 0:
            available_setup = n_features - self.dynamic_dim
            if available_setup >= self.setup_dim:
                setup_vec = x[:, 0, 0, -self.setup_dim :].to(self.model_dtype)  # [B, setup_dim]
                dynamic_x = x[..., : self.dynamic_dim]  # [B, M, S, dynamic_dim]
            elif available_setup > 0:
                setup_part = x[:, 0, 0, -available_setup:].to(self.model_dtype)
                pad_setup = torch.zeros(
                    (B, self.setup_dim - available_setup),
                    dtype=self.model_dtype,
                    device=x.device,
                )
                setup_vec = torch.cat([pad_setup, setup_part], dim=-1)
                dyn_len = max(0, n_features - available_setup)
                dyn_part = x[..., : dyn_len]
                if dyn_part.shape[-1] < self.dynamic_dim:
                    pad_dyn = torch.zeros(
                        (*dyn_part.shape[:3], self.dynamic_dim - dyn_part.shape[-1]),
                        dtype=self.model_dtype,
                        device=x.device,
                    )
                    dyn_part = torch.cat([dyn_part, pad_dyn], dim=-1)
                dynamic_x = dyn_part
            else:
                setup_vec = torch.zeros((B, self.setup_dim), dtype=self.model_dtype, device=x.device)
                dyn_part = x
                if dyn_part.shape[-1] < self.dynamic_dim:
                    pad_dyn = torch.zeros(
                        (*dyn_part.shape[:3], self.dynamic_dim - dyn_part.shape[-1]),
                        dtype=self.model_dtype,
                        device=x.device,
                    )
                    dyn_part = torch.cat([dyn_part, pad_dyn], dim=-1)
                dynamic_x = dyn_part

        # ---- Tokenise into feature-group tokens per minute ----
        if S == 1:
            # Split dynamic features into feature groups (tokens)
            dynamic_x = dynamic_x.reshape(B, M, self.dynamic_dim)  # [B, M, dynamic_dim]
            grouped: List[torch.Tensor] = []
            for (start, end), proj in zip(self.feature_group_splits, self.group_projs):
                slice_feat = dynamic_x[..., start:end]  # [B, M, d_group]
                grouped.append(proj(slice_feat))        # [B, M, H]
            x_tokens = torch.stack(grouped, dim=2)      # [B, M, Sg, H]
        else:
            # Already tokenised along S => shared projection
            x_flat = dynamic_x.reshape(B * M * S, dynamic_x.shape[-1])
            proj = self._maybe_build_shared_proj(dynamic_x.shape[-1], device=x.device)
            x_tokens = proj(x_flat).reshape(B, M, S, self.hidden_dim)  # [B,M,S,H]

        # ---- Setup latent ----
        setup_latent: Optional[torch.Tensor]
        if self.setup_encoder is not None and setup_vec is not None:
            setup_latent = self.setup_encoder(setup_vec)  # [B, H]
        else:
            setup_latent = None

        # ---- Within-minute feature-group mixing ----
        x_tokens = self.group_mixer(x_tokens)  # [B, M, S, H]

        # ---- Pool groups -> minute tokens ----
        minute_tokens = self.group_pool(x_tokens, dim=2)  # [B, M, H]

        # ---- Add minute positional encoding ----
        pos_min = self.minute_pos(M, device=minute_tokens.device, dtype=minute_tokens.dtype)  # [M, H]
        minute_tokens = minute_tokens + pos_min.unsqueeze(0)  # [B, M, H]

        # ---- Fine encoder (local attention) ----
        local_mask = _build_local_attn_mask(M, self.local_window, device=minute_tokens.device)  # [M, M] bool
        fine = minute_tokens
        for i, blk in enumerate(self.fine_blocks):
            gamma = beta = None
            film = None
            if setup_latent is not None:
                gamma, beta = self.film_fine[i](setup_latent)
                film = self.film_fine[i]
            fine = blk(fine, attn_mask=local_mask, gamma=gamma, beta=beta, film=film)  # [B, M, H]

        # ---- Coarse encoder (patch tokens) ----
        coarse = self._make_patches(fine, self.patch_size)  # [B, P, H]
        P = coarse.shape[1]
        pos_patch = self.patch_pos(P, device=coarse.device, dtype=coarse.dtype)  # [P, H]
        coarse = coarse + pos_patch.unsqueeze(0)

        for i, blk in enumerate(self.coarse_blocks):
            gamma = beta = None
            film = None
            if setup_latent is not None:
                gamma, beta = self.film_coarse[i](setup_latent)
                film = self.film_coarse[i]
            coarse = blk(coarse, gamma=gamma, beta=beta, film=film)  # [B, P, H]

        # ---- CLS fusion: coarse then fine ----
        cls = self.cls_token.expand(B, 1, self.hidden_dim).to(dtype=fine.dtype, device=fine.device)  # [B,1,H]
        cls = self.fuse_coarse(cls, coarse)  # [B,1,H]
        cls = self.fuse_fine(cls, fine)      # [B,1,H]

        # ---- Innovation gate: newest minute vs pooled previous minutes ----
        h_new = fine[:, -1, :]  # [B, H]
        if M >= 2:
            h_prev = self.prev_pool(fine[:, :-1, :], dim=1)  # [B, H]
        else:
            h_prev = torch.zeros_like(h_new)

        delta = self.delta_norm(h_new - h_prev)  # [B, H]

        gate_in = torch.cat([cls.squeeze(1), delta, h_new], dim=-1)  # [B, 3H]
        g = self.innovation_gate(gate_in)                             # [B, H]
        cls = cls + (g.unsqueeze(1) * self.innovation_proj(delta).unsqueeze(1))  # [B,1,H]

        decision = cls.squeeze(1)  # [B, H]

        # ---- Main soon score head ----
        soon = self.soon_head(decision)

        # ---- RL/ROI head (retained) ----
        roi = self.roi_head(fine, setup_latent=setup_latent)

        preds: Dict[str, torch.Tensor] = {}

        # Main output (aligned to new goal)
        preds["exit_soon_prob"] = soon["exit_soon_prob"]                          # [B]
        preds["exit_soon_logit"] = self._safe_logit(soon["exit_soon_prob"])       # [B]

        # Debug/aux (kept because they are often essential for diagnosing calibrations)
        preds["hazard_logits"] = soon["hazard_logits"]                            # [B, H]
        preds["hazard"] = soon["hazard"]                                          # [B, H]
        preds["severity_logits"] = soon["severity_logits"]                        # [B, H]
        preds["severity"] = soon["severity"]                                      # [B, H]
        preds["event_time_probs"] = soon["p_time"]                                # [B, H]
        preds["censor_prob"] = soon["censor_prob"]                                # [B]
        preds["time_discount_w"] = soon["w"].to(dtype=fine.dtype, device=fine.device)  # [H]

        # RL outputs (explicit + full roi dict for compatibility)
        preds["exit_confidence_rl_logit"] = roi["exit_confidence_rl_logit"]
        preds["exit_confidence_rl"] = roi["exit_confidence_rl"]

        # Keep the rest of ROI head outputs in case downstream code expects them
        preds["roi_exit_confidence"] = roi["exit_confidence"]
        preds["roi_expected_return"] = roi["expected_roi"]
        preds["roi_risk_probability"] = roi["risk_probability"]
        preds["roi_prediction_confidence"] = roi["prediction_confidence"]
        preds["exit_step_logits"] = roi["exit_step_logits"]
        preds["exit_step_probs"] = roi["exit_step_probs"]
        preds["exit_step_positive_logits"] = roi["exit_step_positive_logits"]

        return {
            "predictions": preds,
            "hidden_states": fine,     # [B, M, H] fine sequence representation
            "coarse_states": coarse,   # [B, P, H] coarse patch representation
            "decision_state": decision # [B, H] CLS after fusion+innovation
        }


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_model(
    input_dim: int = 76,
    hidden_dim: int = 64,
    fine_layers: int = 4,
    coarse_layers: int = 3,
    num_heads: int = 4,
    group_mixer_heads: int = 4,
    local_window: int = 8,
    patch_size: int = 5,
    hazard_horizon: int = 30,
    roi_horizon: int = 10,
    use_checkpointing: bool = True,
    max_minutes: int = 60,
    precision: Optional[Union[str, torch.dtype]] = None,
    setup_dim: Optional[int] = None,
    dynamic_dim: Optional[int] = None,
    feature_group_dims: Optional[List[int]] = None,
) -> HierarchicalBuySignalTransformer:
    """
    Create evidence-accumulator transformer model.

    Defaults aligned with typical 15m SELL configuration:
    - input_dim=76 (24 dynamic + 52 setup),
    - max_minutes=60 bars in the rolling window,
    - patch_size=5 => 12 patch tokens for coarse stream,
    - hazard_horizon=30 steps for "soon" aggregation.
    """
    if setup_dim is None:
        setup_dim = 52 if input_dim > 52 else 0
    if dynamic_dim is None:
        dynamic_dim = max(1, input_dim - setup_dim)

    model = HierarchicalBuySignalTransformer(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        fine_layers=fine_layers,
        coarse_layers=coarse_layers,
        num_heads=num_heads,
        group_mixer_heads=group_mixer_heads,
        local_window=local_window,
        patch_size=patch_size,
        hazard_horizon=hazard_horizon,
        roi_horizon=roi_horizon,
        use_double_precision=False,
        use_checkpointing=use_checkpointing,
        max_minutes=max_minutes,
        precision=precision,
        setup_dim=setup_dim,
        dynamic_dim=dynamic_dim,
        feature_group_dims=feature_group_dims,
    )

    # Initialization
    def init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, gain=0.05)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.005)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0.0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    # Avoid nn.Module.apply because _FiLM overrides apply(gamma,beta), which clashes
    for m in model.modules():
        init_weights(m)

    # Special init for ROI head (kept)
    def init_roi_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, gain=0.01)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    if getattr(model, "roi_head", None) is not None:
        print("[INIT] Applying special small-weight initialization to ROI head")
        for m in model.roi_head.modules():
            init_roi_weights(m)

        pos_rate = 0.05
        b = math.log(pos_rate / (1 - pos_rate))
        with torch.no_grad():
            for layer in getattr(model.roi_head, "exit_timing_head", []):
                if isinstance(layer, nn.Linear) and layer.bias is not None:
                    layer.bias.fill_(b)
                    print(f"[INIT] Set exit head bias to {b:.3f} (base rate {pos_rate:.3f})")
                    break

            for layer in getattr(model.roi_head, "expected_roi_head", []):
                if isinstance(layer, nn.Linear) and layer.bias is not None:
                    layer.bias.fill_(0.2)
                    print("[INIT] Set expected ROI head bias to 0.2 (optimistic init)")
                    break

            risk_rate = 0.35
            risk_b = math.log(risk_rate / (1 - risk_rate))
            for layer in model.roi_head.risk_head:
                if isinstance(layer, nn.Linear) and layer.bias is not None:
                    layer.bias.fill_(risk_b)
                    print(f"[INIT] Set risk head bias to {risk_b:.3f} (base rate {risk_rate:.3f})")
                    break

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    P = (max_minutes + patch_size - 1) // patch_size
    print("\n" + "=" * 60)
    print("Evidence-Accumulator Transformer Model Created")
    print("=" * 60)
    print(f"Input: {input_dim} features per bar (dynamic+setup)")
    print(f"Window: {max_minutes} bars (rolling)")
    print(f"Fine stream: {fine_layers} local-attn layers (±{local_window}) @ {hidden_dim}D")
    print(f"Coarse stream: {coarse_layers} global-attn layers over {P} patch tokens (patch={patch_size})")
    print(f"Soon horizon: {hazard_horizon} steps (hazard×severity→score)")
    print(f"Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"Trainable parameters: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
    precision_tag = getattr(model, "precision_tag", str(precision or "fp32"))
    print(f"Memory optimizations: {'Enabled' if use_checkpointing else 'Disabled'}")
    print(f"Numeric precision: {precision_tag}")
    print("=" * 60 + "\n")

    return model


# ---------------------------------------------------------------------------
# Sanity test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Evidence-Accumulator Transformer Sanity Test")
    print("===========================================")

    # 15m SELL-style test: 60 bars, 1 sub-step, 76 features (24 dynamic + 52 setup)
    m = create_model(
        input_dim=76,
        hidden_dim=64,
        fine_layers=2,
        coarse_layers=2,
        num_heads=2,
        group_mixer_heads=2,
        local_window=8,
        patch_size=5,
        hazard_horizon=30,
        max_minutes=60,
        precision="fp32",
    )

    B, M, S, n_features = 2, 60, 1, 76
    x = torch.randn(B, M, S, n_features, dtype=torch.float32)

    print(f"Input shape: {x.shape}")

    with torch.no_grad():
        out = m(x)

    preds = out["predictions"]
    print("\nPrediction keys:", list(preds.keys()))

    print("\nKey prediction shapes:")
    for key in ["exit_soon_prob", "exit_soon_logit", "hazard", "severity", "event_time_probs", "exit_confidence_rl"]:
        if key in preds:
            print(f"  {key}: {preds[key].shape}")

    print(f"\nFine hidden states shape: {out['hidden_states'].shape}")
    print(f"Coarse states shape: {out['coarse_states'].shape}")
    print(f"Decision state shape: {out['decision_state'].shape}")

    print("\n✅ Sanity test completed successfully!")
