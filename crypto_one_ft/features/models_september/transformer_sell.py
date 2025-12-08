#!/usr/bin/env python3
"""
Hierarchical Transformer for crypto EXIT timing on 15m bars.

Key design points in this variant:

- Input: [B, M, S, F]
  * B = batch
  * M = minutes / bars (for 15m sell: M=60)
  * S = feature-group tokens per bar
      - If raw input has S=1 "fat" token, we split its dynamic features into
        S groups (e.g. price / volume / structure) inside the model.
  * F = total feature width at input (dynamic + setup, with setup last)

- Static setup features (52 dims) are *not* tiled across time. We:
  * Extract them once from x[:, 0, 0, -setup_dim:].
  * Encode via SetupEncoder(setup_dim -> hidden_dim).
  * Use this latent for FiLM modulation in each transformer layer.
  * Optionally pass it into ROIOptimizedHead.

- Dynamic per-bar features are split into feature groups when S==1:
  * dynamic_dim = F - setup_dim
  * feature_group_splits partition [0, dynamic_dim) into contiguous groups.
  * Each group is projected to hidden_dim independently.
  * Resulting tensor: [B, M, S_groups, hidden_dim].

- S is interpreted as "feature groups" rather than time:
  * Within-minute attention correlates feature-group tokens at each bar.
  * Across-minute attention correlates bars across history for each group.
  * Recency prior only acts over minutes (M), not over S.

- Positional encoding:
  * HierarchicalPositionalEncoding builds minute + group embeddings.
  * We use it as a pure positional term and add it to the grouped encodings.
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
# Token grouping encoder (works on hidden_dim features)
# ---------------------------------------------------------------------------

class HierarchicalTokenGroupingEncoder(nn.Module):
    """
    Hierarchical token grouping over [B, M, S, H].

    Intended semantics in this design:
    - M = bars (minutes).
    - S = feature-group tokens within each bar.
    - Input features are already in hidden_dim space (post projection).
    """
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_groups: int = 128):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_groups = num_groups
        self.eps = 1e-8

        # Stage 1: encode each sub-token independently
        self.second_encoder_pre = nn.Sequential(
            nn.Linear(input_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim // 4, hidden_dim // 2),
        )
        self.second_encoder_norm = nn.LayerNorm(hidden_dim // 2, eps=self.eps)

        # Content-based scorer (on pre-norm activations)
        self.second_score = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
        )

        # Projection up to hidden_dim for fusion
        self.second_up = nn.Linear(hidden_dim // 2, hidden_dim)

        # Gated fusion of minute + sub-token reps
        self.fuse_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fuse_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.fuse_norm = nn.LayerNorm(hidden_dim, eps=self.eps)

        # Minute-level aggregator
        self.minute_aggregator = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim, eps=self.eps),
        )

        # Group assignment and embeddings
        self.group_assignment = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_groups),
            nn.Softmax(dim=-1),
        )
        self.group_embeddings = nn.Embedding(num_groups, hidden_dim)

        # Attentive pooling over minutes for sequence summary
        self.minute_pool = nn.Linear(hidden_dim, 1)

        # Optional contrastive projection
        self.contrastive_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 64),
        )

    def forward(
        self,
        x: torch.Tensor,
        token_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, M, S, H]   (H == input_dim)
        Returns:
            enhanced: [B, M, S, hidden_dim]
            group_probs: [B, num_groups]
            contrastive_features: [B, 64]
        """
        B, M, S, n_features = x.shape
        x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)

        # Encode sub-tokens
        x_flat = x.reshape(B * M * S, n_features)
        second_encodings_pre = self.second_encoder_pre(x_flat)  # [B*M*S, H//2]
        second_encodings = self.second_encoder_norm(second_encodings_pre)

        second_encodings_pre = second_encodings_pre.reshape(B, M, S, -1)
        second_encodings = second_encodings.reshape(B, M, S, -1)

        # Aggregate within each minute across S (feature groups)
        # NOTE: no recency bias along S; groups are unordered.
        scores = self.second_score(second_encodings_pre).squeeze(-1)  # [B, M, S]
        second_weights = torch.softmax(scores, dim=-1)  # [B, M, S]

        minute_summaries = torch.sum(
            second_encodings * second_weights.unsqueeze(-1),
            dim=2,
        )  # [B, M, H//2]

        # Minute-level encoding
        minute_reps = self.minute_aggregator(minute_summaries)  # [B, M, H]

        # Sequence-level group assignment
        w = torch.softmax(self.minute_pool(minute_reps).squeeze(-1), dim=-1)  # [B, M]
        seq_summary = (w.unsqueeze(-1) * minute_reps).sum(dim=1)  # [B, H]

        group_probs = self.group_assignment(seq_summary)          # [B, G]
        group_mix = group_probs @ self.group_embeddings.weight    # [B, H]

        minute_enhanced = minute_reps + group_mix.unsqueeze(1)    # [B, M, H]

        # Gated fusion per sub-token
        s = self.second_up(second_encodings)                      # [B, M, S, H]
        m = minute_enhanced.unsqueeze(2).expand(-1, -1, S, -1)    # [B, M, S, H]

        fusion = torch.cat([s, m], dim=-1)                        # [B, M, S, 2H]
        gate = self.fuse_gate(fusion)                             # [B, M, S, H]
        mix = gate * s + (1.0 - gate) * m                         # [B, M, S, H]

        enhanced = self.fuse_norm(self.fuse_proj(torch.cat([mix, m], dim=-1)))  # [B, M, S, H]

        # Contrastive features (optional usage)
        contrastive_features = self.contrastive_proj(seq_summary)  # [B, 64]

        if token_ids is not None:
            # Hook to add token-specific contrastive weighting if desired
            pass

        return enhanced, group_probs, contrastive_features


# ---------------------------------------------------------------------------
# Setup encoder (static per-sequence context)
# ---------------------------------------------------------------------------

class SetupEncoder(nn.Module):
    """
    Encodes the per-sequence static setup vector into hidden_dim.

    This latent is used:
    - For FiLM modulation across transformer layers.
    - As optional conditioning input to prediction heads.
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
# Hierarchical attention over [M, S]
# ---------------------------------------------------------------------------

class HierarchicalPatternAwareAttention(nn.Module):
    """
    True hierarchical attention for [periods, sub_steps, features] structure:

    - Within-period attention: correlates sub-steps (here: feature-group tokens)
      within each period.
    - Across-period attention: correlates patterns across the historical window,
      for each feature group.
    - Recency prior acts over minutes (M), not within-group index S.
    """
    def __init__(self, hidden_dim: int, num_heads: int = 8, eps: float = 1e-8):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.eps = eps

        # Within-minute attention over S
        self.within_q = nn.Linear(hidden_dim, hidden_dim)
        self.within_k = nn.Linear(hidden_dim, hidden_dim)
        self.within_v = nn.Linear(hidden_dim, hidden_dim)

        # Across-minute attention over M
        self.across_q = nn.Linear(hidden_dim, hidden_dim)
        self.across_k = nn.Linear(hidden_dim, hidden_dim)
        self.across_v = nn.Linear(hidden_dim, hidden_dim)

        # Output projection combining both attention types
        self.out_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        self.scale = math.sqrt(self.head_dim) + eps
        self.alpha = nn.Parameter(torch.zeros(num_heads))

        # (Optionally usable) scalar weights if you ever want to blend within/across explicitly.
        self.within_weight = nn.Parameter(torch.tensor(0.5))
        self.across_weight = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        x: torch.Tensor,
        prior_weights: Optional[torch.Tensor] = None,
        *,
        bidir_minutes: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, M, S, H]
            prior_weights: optional recency prior over minutes
                - Shape [B, M] or [B, M, 1].
        Returns:
            output: [B, M, S, H]
            compact_attn: representative within-minute attention
                [B, num_heads, S, S] from the last minute.
        """
        B, M, S, H = x.shape
        x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)

        if prior_weights is not None:
            if prior_weights.dim() == 3:  # [B, M, 1] or [B, M, S]
                prior_weights = prior_weights.mean(dim=-1)
            # Clamp to avoid log(0)
            prior_weights = torch.nan_to_num(prior_weights, nan=0.1).clamp_(1e-6, 1.0)

        # ========== WITHIN-MINUTE ATTENTION (over S) ==========
        within_outputs: List[torch.Tensor] = []

        # One minute at a time to keep shape handling simple
        for m in range(M):
            minute_data = x[:, m, :, :]  # [B, S, H]

            q = self.within_q(minute_data).reshape(B, S, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.within_k(minute_data).reshape(B, S, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.within_v(minute_data).reshape(B, S, self.num_heads, self.head_dim).transpose(1, 2)

            # Features within a minute are unordered: allow full attention over S
            scores = (q @ k.transpose(-2, -1)) / self.scale  # [B, heads, S, S]

            attn = F.softmax(scores, dim=-1)
            attn = torch.nan_to_num(attn, nan=1.0 / S)

            out = (attn @ v).transpose(1, 2).reshape(B, S, H)  # [B, S, H]

            if m == M - 1:
                self._last_within_attn = attn.detach()  # [B, heads, S, S]

            within_outputs.append(out)

        within_attended = torch.stack(within_outputs, dim=1)  # [B, M, S, H]

        # ========== ACROSS-MINUTE ATTENTION (over M) ==========
        across_outputs: List[torch.Tensor] = []

        for s in range(S):
            seq = x[:, :, s, :]  # [B, M, H]

            q = self.across_q(seq).reshape(B, M, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.across_k(seq).reshape(B, M, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.across_v(seq).reshape(B, M, self.num_heads, self.head_dim).transpose(1, 2)

            scores = (q @ k.transpose(-2, -1)) / self.scale  # [B, heads, M, M]

            if not bidir_minutes:
                # Causal mask over minutes
                causal_mask = torch.triu(
                    torch.ones(M, M, device=x.device, dtype=torch.bool),
                    diagonal=1,
                )
                scores = scores.masked_fill(causal_mask, float("-inf"))

            # Apply recency prior only over minutes (keys)
            if prior_weights is not None:
                logp = torch.log(prior_weights)  # [B, M]
                bias = self.alpha.view(1, -1, 1, 1) * logp.view(B, 1, 1, M)
                scores = scores + bias

            attn = F.softmax(scores, dim=-1)
            attn = torch.nan_to_num(attn, nan=1.0 / M)

            out = (attn @ v).transpose(1, 2).reshape(B, M, H)  # [B, M, H]
            across_outputs.append(out)

        across_attended = torch.stack(across_outputs, dim=2)  # [B, M, S, H]

        # ========== COMBINE WITHIN & ACROSS ==========
        combined = torch.cat([within_attended, across_attended], dim=-1)  # [B, M, S, 2H]
        output = self.out_proj(combined)  # [B, M, S, H]

        if hasattr(self, "_last_within_attn") and self._last_within_attn is not None:
            compact_attn = self._last_within_attn
        else:
            compact_attn = torch.zeros(B, self.num_heads, S, S, device=x.device)

        return output, compact_attn


# ---------------------------------------------------------------------------
# Transformer block with FiLM from setup latent
# ---------------------------------------------------------------------------

class HierarchicalTransformerLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, use_checkpointing: bool = True):
        super().__init__()
        self.use_checkpointing = use_checkpointing
        self.attn = HierarchicalPatternAwareAttention(hidden_dim, num_heads)

        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.norm1 = nn.LayerNorm(hidden_dim, eps=1e-8)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=1e-8)
        self.dropout = nn.Dropout(0.05)

    @staticmethod
    def _apply_film(x: torch.Tensor, gamma: Optional[torch.Tensor], beta: Optional[torch.Tensor]) -> torch.Tensor:
        if gamma is None or beta is None:
            return x
        return gamma.unsqueeze(1).unsqueeze(2) * x + beta.unsqueeze(1).unsqueeze(2)

    def _attention_block(
        self,
        x: torch.Tensor,
        prior_weights: Optional[torch.Tensor],
        gamma: Optional[torch.Tensor],
        beta: Optional[torch.Tensor],
        bidir_minutes: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        y, attn_weights = self.attn(
            self.norm1(self._apply_film(x, gamma, beta)),
            prior_weights,
            bidir_minutes=bidir_minutes,
        )
        return x + self.dropout(y), attn_weights

    def _feedforward_block(
        self,
        x: torch.Tensor,
        gamma: Optional[torch.Tensor],
        beta: Optional[torch.Tensor],
    ) -> torch.Tensor:
        f = self.ff(self.norm2(self._apply_film(x, gamma, beta)))
        return x + self.dropout(f)

    def forward(
        self,
        x: torch.Tensor,
        prior_weights: Optional[torch.Tensor] = None,
        gamma: Optional[torch.Tensor] = None,
        beta: Optional[torch.Tensor] = None,
        *,
        bidir_minutes: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_checkpointing and x.requires_grad:
            x_attn, attn_weights = checkpoint.checkpoint(
                self._attention_block,
                x,
                prior_weights,
                gamma,
                beta,
                bidir_minutes,
                use_reentrant=False,
            )
            x_out = checkpoint.checkpoint(
                self._feedforward_block,
                x_attn,
                gamma,
                beta,
                use_reentrant=False,
            )
        else:
            x_attn, attn_weights = self._attention_block(
                x, prior_weights, gamma, beta, bidir_minutes
            )
            x_out = self._feedforward_block(x_attn, gamma, beta)

        return x_out, attn_weights


# ---------------------------------------------------------------------------
# Prediction heads
# ---------------------------------------------------------------------------

class PredictionHead(nn.Module):
    def __init__(self, hidden_dim: int, horizon_minutes: int):
        super().__init__()
        self.agg = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.LayerNorm(hidden_dim // 2, eps=1e-8),
        )
        if horizon_minutes <= 5:
            rh, eh = hidden_dim // 3, hidden_dim // 4
        elif horizon_minutes <= 15:
            rh, eh = hidden_dim // 2, hidden_dim // 3
        else:
            rh, eh = hidden_dim // 2, hidden_dim // 2

        self.rank_head = nn.Sequential(
            nn.Linear(hidden_dim // 2, rh),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(rh, rh // 2),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(rh // 2, 1),
        )
        self.return_head = nn.Sequential(
            nn.Linear(hidden_dim // 2, eh),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(eh, 1),
        )

    def forward(self, h_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # h_seq: [B, T, H]
        last = torch.nan_to_num(h_seq[:, -1, :], nan=0.0)
        z = self.agg(last)
        return self.rank_head(z).squeeze(-1), self.return_head(z).squeeze(-1)


class ROIOptimizedHead(nn.Module):
    """
    Direct ROI prediction head that learns to identify optimal exit points across a horizon.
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
        self.exit_classes = self.num_exit_steps + 1  # 0 = no profitable exit, 1..N = step index
        self.setup_latent_dim = int(setup_latent_dim)

        self.pre_head_norm = nn.LayerNorm(hidden_dim)

        self.exit_timing_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, self.exit_classes),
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
            "exit_confidence": exit_confidence_logit,
            "expected_roi": expected_roi,
            "risk_probability": risk_prob,
            "prediction_confidence": prediction_confidence,
        }


class SetupPredictionHead(nn.Module):
    def __init__(self, hidden_dim: int, bin_dim: int, cont_dim: int):
        super().__init__()
        self.bin_dim = int(bin_dim)
        self.cont_dim = int(cont_dim)
        self.latent = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.bin_head = nn.Linear(hidden_dim, self.bin_dim) if self.bin_dim > 0 else None
        self.cont_head = nn.Linear(hidden_dim, self.cont_dim) if self.cont_dim > 0 else None

    def forward(self, h_seq: torch.Tensor) -> Dict[str, torch.Tensor]:
        last = torch.nan_to_num(h_seq[:, -1, :], nan=0.0)
        latent = self.latent(last)
        out: Dict[str, torch.Tensor] = {"latent": latent}
        if self.bin_head is not None:
            logits = self.bin_head(latent)
            out["logits"] = logits
            out["probs"] = torch.sigmoid(logits)
        if self.cont_head is not None:
            out["cont"] = self.cont_head(latent)
        return out


class QuantileRiskHead(nn.Module):
    def __init__(self, hidden_dim: int, num_quantiles: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_quantiles),
        )

    def forward(self, h_seq: torch.Tensor) -> torch.Tensor:
        last = torch.nan_to_num(h_seq[:, -1, :], nan=0.0)
        return self.net(last)


class EventTimeHead(nn.Module):
    """
    Event-time head.

    Logits order: [censor, t=1, ..., t=H].
    """
    def __init__(self, hidden_dim: int, horizon_minutes: int = 30):
        super().__init__()
        self.H = int(horizon_minutes)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim // 2, self.H + 1),
        )

    def forward(
        self,
        h_seq: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        last = torch.nan_to_num(h_seq[:, -1, :], nan=0.0)
        logits = self.net(last)              # [B, H+1]
        probs = F.softmax(logits, dim=-1)
        censor = probs[:, 0]
        p1m = probs[:, 1]
        p5m = probs[:, 1:6].sum(dim=-1)
        return logits, probs, p1m, p5m, censor


# ---------------------------------------------------------------------------
# Positional encoding (minute + feature-group)
# ---------------------------------------------------------------------------

class HierarchicalPositionalEncoding(nn.Module):
    """
    Hierarchical positional encoding for [B, M, S, H].

    - Minute embeddings over M.
    - "Second" embeddings reused as feature-group embeddings over S.
    - Adds a learned recency decay over both axes.
    """
    def __init__(self, d_model: int, max_minutes: int = 60, seconds_per_minute: int = 3):
        super().__init__()
        self.d_model = d_model
        self.max_minutes = max_minutes
        self.seconds_per_minute = seconds_per_minute

        self.minute_embeddings = nn.Embedding(max_minutes, d_model // 2)
        self.second_embeddings = nn.Embedding(seconds_per_minute, d_model // 2)

        self.combine_proj = nn.Linear(d_model, d_model)

        self.minute_decay = nn.Parameter(torch.tensor(0.01))
        self.second_decay = nn.Parameter(torch.tensor(0.001))

        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, M, S, H] (only shape is used; x itself is ignored except shape)
        Returns:
            positional_encoding: [B, M, S, H]
        """
        B, M, S, H = x.shape
        device = x.device
        dtype = x.dtype

        minute_positions = torch.arange(M, device=device).unsqueeze(1).expand(-1, S)  # [M, S]
        second_positions = torch.arange(S, device=device).unsqueeze(0).expand(M, -1)  # [M, S]

        minute_emb = self.minute_embeddings(minute_positions)  # [M, S, H//2]
        second_emb = self.second_embeddings(
            torch.clamp(second_positions, max=self.seconds_per_minute - 1)
        )  # [M, S, H//2]

        combined_emb = torch.cat([minute_emb, second_emb], dim=-1)  # [M, S, H]

        minute_weights = torch.exp(
            -self.minute_decay * (M - 1 - torch.arange(M, device=device, dtype=dtype))
        )
        second_weights = torch.exp(
            -self.second_decay * (S - 1 - torch.arange(S, device=device, dtype=dtype))
        )

        recency_bias = (
            minute_weights.unsqueeze(1).unsqueeze(-1)
            + second_weights.unsqueeze(0).unsqueeze(-1)
        )  # [M, S, 1]

        weighted_emb = combined_emb * recency_bias
        final_pos_emb = self.combine_proj(weighted_emb)  # [M, S, H]

        final_pos_emb = final_pos_emb.unsqueeze(0).expand(B, -1, -1, -1)  # [B, M, S, H]

        return self.scale * final_pos_emb


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class HierarchicalBuySignalTransformer(nn.Module):
    """
    Hierarchical Transformer with feature-group tokens and static setup context.

    Intended 15m SELL usage:
    - Input dim: 24 dynamic + 52 setup = 76.
    - History: 60 bars (M=60).
    - S (sub_steps) will be 1 on-disk and expanded to S=3 feature-group tokens in forward().
    """
    def __init__(
        self,
        input_dim: int = 76,
        hidden_dim: int = 64,
        num_layers: int = 4,
        num_heads: int = 4,
        num_groups: int = 64,
        target_horizons: Optional[List[int]] = None,
        hazard_horizon: int = 60,
        roi_horizon: int = 10,
        use_double_precision: bool = False,
        use_checkpointing: bool = True,
        max_minutes: int = 60,
        seconds_per_minute: int = 60,       # embed size; forward() may expand S
        setup_bin_dim: int = 11,
        setup_cont_dim: int = 41,
        quantile_levels: Optional[List[float]] = None,
        precision: Optional[Union[str, torch.dtype]] = None,
        setup_dim: Optional[int] = None,
        dynamic_dim: Optional[int] = None,
        feature_group_dims: Optional[List[int]] = None,
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.target_horizons = target_horizons or [1, 5, 15, 25]
        self.hazard_horizon = int(hazard_horizon)
        self.roi_horizon = int(roi_horizon)
        self.use_checkpointing = use_checkpointing
        self.max_minutes = int(max_minutes)
        self.seconds_per_minute = int(seconds_per_minute)
        self.setup_bin_dim = int(setup_bin_dim)
        self.setup_cont_dim = int(setup_cont_dim)
        self.quantile_levels = quantile_levels or [0.05, 0.25, 0.5, 0.75]

        self.precision_tag, self.model_dtype = _resolve_precision(
            precision,
            bool(use_double_precision),
        )
        self.use_double_precision = self.model_dtype == torch.float64

        # Setup vs dynamic splits
        if setup_dim is None:
            # Default: last 52 columns are setup if input_dim > 52
            self.setup_dim = 52 if self.input_dim > 52 else 0
        else:
            self.setup_dim = int(setup_dim)

        if dynamic_dim is None:
            self.dynamic_dim = max(1, self.input_dim - self.setup_dim)
        else:
            self.dynamic_dim = int(dynamic_dim)

        # Feature-group splits
        if feature_group_dims is not None:
            splits: List[Tuple[int, int]] = []
            start = 0
            for d in feature_group_dims:
                end = start + int(d)
                splits.append((start, end))
                start = end
            self.feature_group_splits = splits
        else:
            # Contiguous thirds of dynamic_dim (remainder in last group)
            base = self.dynamic_dim // 3
            rem = self.dynamic_dim - base * 3
            a = base
            b = base * 2
            self.feature_group_splits = [
                (0, a),
                (a, b),
                (b, b + base + rem),
            ]

        # Per-group projections to hidden_dim
        self.group_projs = nn.ModuleList(
            [nn.Linear(end - start, hidden_dim) for start, end in self.feature_group_splits]
        )

        # Setup encoder + FiLM
        self.setup_encoder = SetupEncoder(self.setup_dim, hidden_dim) if self.setup_dim > 0 else None
        self.film_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim * 2),
                )
                for _ in range(num_layers)
            ]
        )

        # Positional encoding and token grouping encoder
        self.pos_encoding = HierarchicalPositionalEncoding(
            hidden_dim,
            max_minutes,
            seconds_per_minute,
        )
        self.encoder = HierarchicalTokenGroupingEncoder(hidden_dim, hidden_dim, num_groups)

        # Transformer layers
        self.layers = nn.ModuleList(
            [
                HierarchicalTransformerLayer(
                    hidden_dim,
                    num_heads,
                    use_checkpointing=use_checkpointing,
                )
                for _ in range(num_layers)
            ]
        )

        # Prediction heads
        self.prediction_heads = nn.ModuleDict(
            {f"horizon_{h}": PredictionHead(hidden_dim, h) for h in self.target_horizons}
        )
        self.event_head = EventTimeHead(hidden_dim, self.hazard_horizon)

        num_exit_steps = len(self.target_horizons) if self.target_horizons else int(self.roi_horizon)
        setup_latent_dim_for_roi = hidden_dim if self.setup_encoder is not None else 0
        self.roi_head = ROIOptimizedHead(
            hidden_dim,
            self.roi_horizon,
            num_exit_steps,
            setup_latent_dim=setup_latent_dim_for_roi,
        )

        total_setup_targets = self.setup_bin_dim + self.setup_cont_dim
        self.setup_head = (
            SetupPredictionHead(hidden_dim, self.setup_bin_dim, self.setup_cont_dim)
            if total_setup_targets > 0
            else None
        )
        self.quantile_head = (
            QuantileRiskHead(hidden_dim, len(self.quantile_levels))
            if self.quantile_levels
            else None
        )

        self.temperature = 0.07

        # Make sure modules use requested dtype
        self.to(dtype=self.model_dtype)

        # Shared projection for arbitrary S>1 dynamic inputs (optional path)
        self._shared_proj: Optional[nn.Linear] = None

    def forward(
        self,
        x: torch.Tensor,                               # [B, M, S, F_total]
        x_future: Optional[torch.Tensor] = None,       # [B, horizon, S, F_total] (optional)
        attention_weights: Optional[torch.Tensor] = None,  # [B, M] or [B, M, 1]
        token_ids: Optional[torch.Tensor] = None,
        cross_token_bank: Optional[torch.Tensor] = None,
        *,
        context_bars: Optional[int] = None,
        bidir_minutes: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, M, S, n_features = x.shape

        # Adjust precision tag if external casting has occurred
        current_dtype = next(self.parameters()).dtype
        if current_dtype != getattr(self, "model_dtype", current_dtype):
            self.model_dtype = current_dtype
            try:
                self.precision_tag = _resolve_precision(current_dtype)[0]
            except Exception:
                self.precision_tag = str(current_dtype)

        # Truncate overly long sequences if needed
        if M > self.max_minutes:
            x = x[:, : self.max_minutes, :, :]
            M = self.max_minutes
            if attention_weights is not None and attention_weights.shape[1] > self.max_minutes:
                attention_weights = attention_weights[:, : self.max_minutes, ...]

        if x.dtype != self.model_dtype:
            x = x.to(self.model_dtype)
        if attention_weights is not None and attention_weights.dtype != self.model_dtype:
            attention_weights = attention_weights.to(self.model_dtype)

        x = torch.nan_to_num(x, nan=0.0, posinf=1e12, neginf=-1e12)
        if x_future is not None:
            x_future = torch.nan_to_num(x_future.to(self.model_dtype), nan=0.0, posinf=1e12, neginf=-1e12)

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

        # ---- Feature-group tokens: split when S == 1 ----
        if S == 1:
            dynamic_x = dynamic_x.reshape(B, M, self.dynamic_dim)  # [B, M, dynamic_dim]
            grouped = []
            for (start, end), proj in zip(self.feature_group_splits, self.group_projs):
                slice_feat = dynamic_x[..., start:end]  # [B, M, d_group]
                grouped.append(proj(slice_feat))       # [B, M, H]
            x_proj = torch.stack(grouped, dim=2)        # [B, M, S_groups, H]
            S = x_proj.shape[2]
        else:
            # Assume already tokenised along S => apply shared projection
            x_flat = dynamic_x.reshape(B * M * S, dynamic_x.shape[-1])
            if self._shared_proj is None:
                self._shared_proj = nn.Linear(dynamic_x.shape[-1], self.hidden_dim).to(
                    dtype=self.model_dtype,
                    device=x.device,
                )
            x_proj = self._shared_proj(x_flat).reshape(B, M, S, self.hidden_dim)

        # ---- Positional encoding (pure positional term) ----
        pos = self.pos_encoding(torch.zeros_like(x_proj))  # [B, M, S, H]

        # ---- Token grouping encoder on projected tokens ----
        enc, group_probs, contrastive_features = self.encoder(x_proj, token_ids)  # [B, M, S, H]

        # Combine encoder output with position
        h = enc + pos  # [B, M, S, H]

        # ---- Setup FiLM latent ----
        if self.setup_encoder is not None and setup_vec is not None:
            setup_latent = self.setup_encoder(setup_vec)  # [B, H]
        else:
            setup_latent = None

        # Prepare recency prior over minutes only
        prior_minutes: Optional[torch.Tensor] = None
        if attention_weights is not None:
            if attention_weights.dim() == 3:
                prior_minutes = attention_weights.mean(dim=-1)  # [B, M]
            else:
                prior_minutes = attention_weights  # [B, M]

        # ---- Hierarchical transformer trunk ----
        for idx, layer in enumerate(self.layers):
            gamma = beta = None
            if setup_latent is not None:
                film_out = self.film_mlps[idx](setup_latent)  # [B, 2H]
                gamma, beta = torch.chunk(film_out, chunks=2, dim=-1)
            h, _ = layer(
                h,
                prior_weights=prior_minutes,
                gamma=gamma,
                beta=beta,
                bidir_minutes=bidir_minutes,
            )  # [B, M, S, H]

        # ---- Aggregate over feature-group tokens -> per-minute sequence ----
        h_bar = h.mean(dim=2)  # [B, M, H]
        h_seq_full = h_bar     # [B, T=M, H]

        # Context slicing (training may include extra future bars)
        ctx_bars = context_bars if context_bars is not None else M
        ctx_bars = max(1, min(ctx_bars, M))
        h_seq = h_seq_full[:, :ctx_bars, :]

        # ---- Setup prediction head (optional) ----
        preds: Dict[str, torch.Tensor] = {}
        if self.setup_head is not None:
            setup_out = self.setup_head(h_seq)
            if "logits" in setup_out:
                preds["setup_bin_logits"] = setup_out["logits"]
                preds["setup_bin"] = setup_out["probs"]
            if "cont" in setup_out:
                preds["setup_cont"] = setup_out["cont"]

        # ---- Multi-horizon ranking/return heads ----
        for hzn in self.target_horizons:
            head = self.prediction_heads[f"horizon_{hzn}"]
            rank_s, ret = head(h_seq)
            preds[f"ranking_score_{hzn}m"] = rank_s
            preds[f"return_{hzn}m"] = ret
            preds[f"graded_relevance_{hzn}m"] = torch.clamp(rank_s, 0.0, 1.0)

        # ---- Event-time (hazard) head ----
        haz_logits, haz_probs, p1m, p5m, censor = self.event_head(h_seq)
        preds["hazard_logits_30m"] = haz_logits
        preds["hazard_probs_30m"] = haz_probs
        preds["hazard_1m"] = p1m
        preds["hazard_5m"] = p5m
        preds["hazard_censor"] = censor

        # ---- ROI-optimized head ----
        roi_preds = self.roi_head(h_seq, setup_latent=setup_latent)
        preds["roi_exit_confidence"] = roi_preds["exit_confidence"]
        preds["roi_expected_return"] = roi_preds["expected_roi"]
        preds["roi_risk_probability"] = roi_preds["risk_probability"]
        preds["roi_prediction_confidence"] = roi_preds["prediction_confidence"]

        if self.quantile_head is not None:
            preds["roi_quantiles"] = self.quantile_head(h_seq)

        return {
            "predictions": preds,
            "group_probs": group_probs,
            "contrastive_features": contrastive_features,
            "hidden_states": h_seq,          # Context-only sequence representation
            "hidden_states_full": h_seq_full,  # Includes future bars (if provided)
        }


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_model(
    input_dim: int = 76,
    hidden_dim: int = 64,
    num_layers: int = 4,
    num_heads: int = 4,
    num_groups: int = 64,
    hazard_horizon: int = 60,
    roi_horizon: int = 10,
    use_checkpointing: bool = True,
    max_minutes: int = 60,
    seconds_per_minute: int = 60,
    target_horizons: Optional[List[int]] = None,
    setup_bin_dim: int = 11,
    setup_cont_dim: int = 41,
    quantile_levels: Optional[List[float]] = None,
    precision: Optional[Union[str, torch.dtype]] = None,
    setup_dim: Optional[int] = None,
    dynamic_dim: Optional[int] = None,
    feature_group_dims: Optional[List[int]] = None,
) -> HierarchicalBuySignalTransformer:
    """
    Create hierarchical transformer model.

    Defaults are aligned with the 15m SELL configuration:
    - input_dim=76 (24 dynamic + 52 setup),
    - max_minutes=60,
    - seconds_per_minute=3 (feature groups).
    """
    if setup_dim is None:
        setup_dim = setup_bin_dim + setup_cont_dim
    if dynamic_dim is None:
        if setup_dim < input_dim:
            dynamic_dim = input_dim - setup_dim
        else:
            dynamic_dim = input_dim

    model = HierarchicalBuySignalTransformer(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        num_groups=num_groups,
        target_horizons=target_horizons,
        hazard_horizon=hazard_horizon,
        roi_horizon=roi_horizon,
        use_double_precision=False,
        use_checkpointing=use_checkpointing,
        max_minutes=max_minutes,
        seconds_per_minute=seconds_per_minute,
        setup_bin_dim=setup_bin_dim,
        setup_cont_dim=setup_cont_dim,
        quantile_levels=quantile_levels,
        precision=precision,
        setup_dim=setup_dim,
        dynamic_dim=dynamic_dim,
        feature_group_dims=feature_group_dims,
    )

    # Initialisation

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

    model.apply(init_weights)

    # Special init for ROI head
    def init_roi_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, gain=0.01)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    if hasattr(model, "roi_head"):
        print("[INIT] Applying special small-weight initialization to ROI head")
        model.roi_head.apply(init_roi_weights)

        pos_rate = 0.05
        b = math.log(pos_rate / (1 - pos_rate))
        with torch.no_grad():
            for layer in model.roi_head.exit_timing_head:
                if isinstance(layer, nn.Linear) and layer.bias is not None:
                    layer.bias.fill_(b)
                    print(f"[INIT] Set exit head bias to {b:.3f} (base rate {pos_rate:.3f})")
                    break

            for layer in model.roi_head.expected_roi_head:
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

    print("\n" + "=" * 60)
    print("Hierarchical Transformer Model Created")
    print("=" * 60)
    print(f"Input: {input_dim} features per timestep (dynamic+setup)")
    print(f"Max structure: {max_minutes} periods × {seconds_per_minute} feature-group tokens")
    print(f"Architecture: {num_layers} layers, {num_heads} heads, {hidden_dim}D hidden")
    print(f"Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"Trainable parameters: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
    precision_tag = getattr(model, "precision_tag", str(precision or "fp32"))
    print(f"Memory optimizations: {'Enabled' if use_checkpointing else 'Disabled'}")
    print(f"Numeric precision: {precision_tag}")
    print(f"Hierarchical attention: Within-period (S groups) + Across-period ({max_minutes} steps)")
    print("=" * 60 + "\n")

    return model


# ---------------------------------------------------------------------------
# Sanity test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Hierarchical Transformer Sanity Test")
    print("=====================================")

    # 15m SELL-style test: 60 bars, 1 sub-step, 76 features (24 dynamic + 52 setup)
    m = create_model(
        input_dim=76,
        hidden_dim=64,
        num_layers=2,
        num_heads=2,
        max_minutes=60,
        seconds_per_minute=3,  # feature groups
        precision="fp32",
    )

    B, M, S, n_features = 2, 60, 1, 76
    x = torch.randn(B, M, S, n_features, dtype=torch.float32)

    # Recency prior: base 0.2, last 5 bars weight 1.0
    attention_weights = torch.full((B, M, 1), 0.2, dtype=torch.float32)
    attention_weights[:, -5:, 0] = 1.0

    print(f"Input shape: {x.shape}")
    print(f"Attention weights shape: {attention_weights.shape}")

    with torch.no_grad():
        out = m(x, attention_weights=attention_weights, token_ids=torch.tensor([1, 2]))

    print("\nOutput structure:")
    predictions = out["predictions"]
    pred_keys = list(predictions.keys())
    print(f"Prediction keys ({len(pred_keys)}): {pred_keys}")

    print("\nKey prediction shapes:")
    for key in ["roi_exit_confidence", "roi_expected_return", "return_5m", "hazard_1m"]:
        if key in predictions:
            print(f"  {key}: {predictions[key].shape}")

    print(f"\nHidden states shape: {out['hidden_states'].shape}")
    print(f"Group probabilities shape: {out['group_probs'].shape}")

    print("\n✅ Hierarchical transformer test completed successfully!")
    print(f"   Model handles {M} bars × {S} sub-steps with {n_features} features per bar.")
