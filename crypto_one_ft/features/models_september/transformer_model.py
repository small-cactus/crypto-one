#!/usr/bin/env python3
"""
Hierarchical Transformer for crypto sequence analysis:
- Processes hierarchical sequences [N, periods, sub_steps, features]
- Hierarchical attention: within-period (sub-steps) + across-period (history)
- Spotlight-biased causal attention (additive log-prior)
- Event-time head aligned to labels: logits order is [censor, t=1, ..., t=H]
- Multi-horizon auxiliary heads for ranking / returns
- Configurable numerical precision (defaults to fp32 for stability and CPU friendliness)

Input structure: [batch, periods, sub_steps, features]
- Works with arbitrary resolutions (1-second ticks, 15-minute aggregates, etc.)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
import math
import numpy as np
from typing import Optional, Tuple, Union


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
    """Map user-friendly precision tags to torch dtypes (defaults to fp32)."""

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


class HierarchicalTokenGroupingEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_groups=64):
        super().__init__()
        self.input_dim = input_dim  # Features per sub-step (supports 15m aggregates or denser data)
        self.hidden_dim = hidden_dim
        self.num_groups = num_groups
        self.eps = 1e-8

        # Hierarchical encoding: seconds -> minutes -> sequence
        # Stage 1: Encode individual seconds within each minute
        self.second_encoder_pre = nn.Sequential(
            nn.Linear(input_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim // 4, hidden_dim // 2)
        )
        self.second_encoder_norm = nn.LayerNorm(hidden_dim // 2, eps=self.eps)
        
        # Separate scorer for content-based attention (uses pre-norm activations)
        self.second_score = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1)
        )
        
        # Learned projection to expand from hidden_dim//2 to hidden_dim
        self.second_up = nn.Linear(hidden_dim // 2, hidden_dim)
        
        # Gated fusion to replace tiny residual scaling
        self.fuse_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fuse_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
        self.fuse_norm = nn.LayerNorm(hidden_dim, eps=self.eps)
        
        # Stage 2: Aggregate seconds to minute-level representation
        self.minute_aggregator = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim, eps=self.eps)
        )
        
        # Group assignment based on minute-level patterns
        self.group_assignment = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_groups),
            nn.Softmax(dim=-1)
        )
        self.group_embeddings = nn.Embedding(num_groups, hidden_dim)
        
        # Attentive pooling for sequence-level summary
        self.minute_pool = nn.Linear(hidden_dim, 1)  # content score per minute
        
        # Contrastive learning projection
        self.contrastive_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 64)
        )

    def forward(self, x, token_ids=None):
        """
        Input: x [B, M, S, F] where M=minutes, S=seconds_per_minute, F=features
        Output: enhanced [B, M, S, hidden_dim] - maintains hierarchical structure for attention
        """
        B, M, S, n_features = x.shape  # [batch, periods, sub_steps, features]
        x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # Stage 1: Encode each second independently
        # Reshape to [B*M*S, F] for batch processing
        x_flat = x.reshape(B * M * S, n_features)
        second_encodings_pre = self.second_encoder_pre(x_flat)  # [B*M*S, hidden_dim//2] pre-norm
        second_encodings = self.second_encoder_norm(second_encodings_pre)  # [B*M*S, hidden_dim//2] normalized
        
        second_encodings_pre = second_encodings_pre.reshape(B, M, S, -1)  # [B, M, S, hidden_dim//2]
        second_encodings = second_encodings.reshape(B, M, S, -1)  # [B, M, S, hidden_dim//2]
        
        # Stage 2: Aggregate sub-steps within each period using attention-weighted pooling
        # CRITICAL FIX: Use pre-norm activations for scoring to avoid post-LayerNorm effects
        scores = self.second_score(second_encodings_pre).squeeze(-1)  # [B, M, S] - scoring pre-norm
        recency_bias = -0.01 * torch.arange(S, device=x.device, dtype=second_encodings.dtype)
        scores = scores + recency_bias  # Content + recency
        second_weights = torch.softmax(scores, dim=-1)  # [B, M, S]
        
        # Weighted aggregation of sub-steps to get period representations
        minute_summaries = torch.sum(
            second_encodings * second_weights.unsqueeze(-1), dim=2
        )  # [B, M, hidden_dim//2]
        
        # Apply minute-level encoding
        minute_reps = self.minute_aggregator(minute_summaries)  # [B, M, hidden_dim]
        
        # Stage 3: Sequence-level group assignment with attentive pooling
        # CRITICAL FIX: Use attentive pooling over all minutes instead of just [-1]
        w = torch.softmax(self.minute_pool(minute_reps).squeeze(-1), dim=-1)  # [B, M] attention weights
        seq_summary = (w.unsqueeze(-1) * minute_reps).sum(dim=1)  # [B, hidden_dim] weighted sum
        
        group_probs = self.group_assignment(seq_summary)  # [B, num_groups]
        group_mix = group_probs @ self.group_embeddings.weight  # [B, hidden_dim]
        
        # Broadcast group information back to all minutes
        minute_enhanced = minute_reps + group_mix.unsqueeze(1).expand(-1, M, -1)  # [B, M, hidden_dim]
        
        # Gated fusion instead of tiny residual to prevent information collapse
        s = self.second_up(second_encodings)                           # [B, M, S, H]
        m = minute_enhanced.unsqueeze(2).expand(-1, -1, S, -1)        # [B, M, S, H]

        fusion = torch.cat([s, m], dim=-1)                            # [B, M, S, 2H]
        gate  = self.fuse_gate(fusion)                                # [B, M, S, H]
        mix   = gate * s + (1.0 - gate) * m                           # elementwise gate

        enhanced = self.fuse_norm(self.fuse_proj(torch.cat([mix, m], dim=-1)))
        
        # Contrastive features - ENABLED for better representation learning
        contrastive_features = self.contrastive_proj(seq_summary)  # Always compute contrastive features
        if token_ids is not None:
            # Apply contrastive loss weighting based on token similarity
            pass  # Token-specific contrastive weighting can be added here
            
        return enhanced, group_probs, contrastive_features


class HierarchicalPatternAwareAttention(nn.Module):
    """
    True hierarchical attention for [periods, sub_steps, features] structure:
    - Within-period attention: correlates sub-steps within each period
    - Across-period attention: correlates patterns across periods in the window
    - Maintains hierarchical structure throughout
    """
    def __init__(self, hidden_dim, num_heads=8, eps=1e-8):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.eps = eps
        
        # Within-period attention over sub-steps
        self.within_minute_q = nn.Linear(hidden_dim, hidden_dim)
        self.within_minute_k = nn.Linear(hidden_dim, hidden_dim)
        self.within_minute_v = nn.Linear(hidden_dim, hidden_dim)
        
        # Across-minute attention (30 minutes per sequence)
        self.across_minute_q = nn.Linear(hidden_dim, hidden_dim)
        self.across_minute_k = nn.Linear(hidden_dim, hidden_dim) 
        self.across_minute_v = nn.Linear(hidden_dim, hidden_dim)
        
        # Output projection combining both attention types
        self.out_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        
        self.scale = math.sqrt(self.head_dim) + eps
        self.alpha = nn.Parameter(torch.zeros(num_heads))
        
        # Learnable combination of within/across minute attention
        self.within_weight = nn.Parameter(torch.tensor(0.6))  # 60% within-minute
        self.across_weight = nn.Parameter(torch.tensor(0.4))  # 40% across-minute

    def forward(
        self,
        x,
        prior_weights=None,
        *,
        bidir_minutes: bool = False,
        bidir_seconds: bool = False,
        attn_mask_flat: Optional[torch.Tensor] = None,
    ):
        """
        Input: x [B, M, S, hidden_dim] where M=periods, S=sub-steps
        Output: [B, M, S, hidden_dim] maintaining hierarchical structure
        """
        B, M, S, hidden_dim = x.shape  # [batch, periods, sub_steps, hidden_dim]
        x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)

        # Optional flattened global attention path for training with future tokens
        if attn_mask_flat is not None:
            L = M * S
            x_flat = x.reshape(B, L, hidden_dim)

            q = self.within_minute_q(x_flat).reshape(B, L, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.within_minute_k(x_flat).reshape(B, L, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.within_minute_v(x_flat).reshape(B, L, self.num_heads, self.head_dim).transpose(1, 2)

            mask = attn_mask_flat
            if mask.dim() == 3:  # [B, L, L]
                mask = mask.unsqueeze(1)  # [B, 1, L, L]
            if mask.shape[1] == 1:
                mask = mask.expand(-1, self.num_heads, -1, -1)  # [B, H, L, L]

            scores = (q @ k.transpose(-2, -1)) / self.scale  # [B, H, L, L]
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, float("-inf"))
            else:
                scores = scores + mask

            attn = F.softmax(scores, dim=-1)
            attn = torch.nan_to_num(attn, nan=1.0 / max(L, 1))
            out = (attn @ v).transpose(1, 2).reshape(B, L, hidden_dim)
            output = out.reshape(B, M, S, hidden_dim)

            # Compact attention: keep last context minute's seconds block if possible
            if L >= S:
                compact_attn = attn[:, :, -S:, -S:].detach()
            else:
                compact_attn = attn.detach()

            return output, compact_attn
        
        # === WITHIN-MINUTE ATTENTION ===
        # Process each period independently, attending across its sub-steps
        within_outputs = []

        for m in range(M):
            minute_data = x[:, m, :, :]  # [B, S, hidden_dim]
            
            # Multi-head attention within this minute
            q = self.within_minute_q(minute_data).reshape(B, S, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.within_minute_k(minute_data).reshape(B, S, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.within_minute_v(minute_data).reshape(B, S, self.num_heads, self.head_dim).transpose(1, 2)
            
            # Attention scores
            scores = (q @ k.transpose(-2, -1)) / self.scale  # [B, num_heads, S, S]
            
            if not bidir_seconds:
                # Causal mask (current and previous seconds only)
                causal_mask = torch.triu(torch.ones(S, S, device=x.device, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(causal_mask, float('-inf'))
            
            # Apply prior weights if available
            if prior_weights is not None and prior_weights.dim() == 3:  # [B, M, S]
                pw = torch.nan_to_num(prior_weights[:, m, :], nan=0.1).clamp_(1e-6, 1.0)  # [B, S'] maybe
                if pw.shape[-1] != S:
                    pw = pw.mean(dim=-1, keepdim=True).expand(-1, S)
                logp = torch.log(pw)  # [B, S]
                bias = self.alpha.view(1, -1, 1, 1) * logp.view(B, 1, 1, S)
                scores = scores + bias
            
            # Softmax and apply attention
            attn = F.softmax(scores, dim=-1)
            attn = torch.nan_to_num(attn, nan=1.0 / S)
            out = (attn @ v).transpose(1, 2).reshape(B, S, hidden_dim)  # [B, S, hidden_dim]
            
            # Store the last minute's attention for return (avoids massive dummy tensor)
            if m == M - 1:
                self._last_within_attn = attn.detach()  # [B, num_heads, S, S]
            
            within_outputs.append(out)
        
        # Stack within-minute outputs: [B, M, S, hidden_dim] 
        within_attended = torch.stack(within_outputs, dim=1)
        
        # === ACROSS-MINUTE ATTENTION ===
        # For each second position (0-59), attend across all 30 minutes
        across_outputs = []
        
        for s in range(S):
            # Extract this second position across all minutes: [B, M, hidden_dim]
            second_across_minutes = x[:, :, s, :]  # [B, M, hidden_dim]
            
            # Multi-head attention across minutes
            q = self.across_minute_q(second_across_minutes).reshape(B, M, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.across_minute_k(second_across_minutes).reshape(B, M, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.across_minute_v(second_across_minutes).reshape(B, M, self.num_heads, self.head_dim).transpose(1, 2)
            
            # Attention scores
            scores = (q @ k.transpose(-2, -1)) / self.scale  # [B, num_heads, M, M]
            
            if not bidir_minutes:
                # Causal mask (current and previous minutes only)
                causal_mask = torch.triu(torch.ones(M, M, device=x.device, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(causal_mask, float('-inf'))
            
            # Softmax and apply attention
            attn = F.softmax(scores, dim=-1)
            attn = torch.nan_to_num(attn, nan=1.0 / M)
            out = (attn @ v).transpose(1, 2).reshape(B, M, hidden_dim)  # [B, M, hidden_dim]
            
            across_outputs.append(out)
        
        # Stack across-minute outputs and transpose to [B, M, S, hidden_dim]
        across_attended = torch.stack(across_outputs, dim=2)  # [B, M, S, hidden_dim]
        
        # === COMBINE BOTH ATTENTION TYPES ===
        # Learnable weighted combination
        combined = torch.cat([within_attended, across_attended], dim=-1)  # [B, M, S, 2*hidden_dim]
        output = self.out_proj(combined)  # [B, M, S, hidden_dim]
        
        # Return compact attention weights instead of massive dummy tensor
        # Use the last minute's within-minute attention as representative
        if hasattr(self, '_last_within_attn') and self._last_within_attn is not None:
            # Return just the within-minute attention for the last minute [B, num_heads, S, S]
            compact_attn = self._last_within_attn
        else:
            # Create small representative attention tensor
            compact_attn = torch.zeros(B, self.num_heads, S, S, device=x.device)
        
        return output, compact_attn


class HierarchicalTransformerLayer(nn.Module):
    def __init__(self, hidden_dim, num_heads, use_checkpointing=True):
        super().__init__()
        self.use_checkpointing = use_checkpointing
        self.attn = HierarchicalPatternAwareAttention(hidden_dim, num_heads)
        
        # More efficient feedforward for long sequences
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),  # 1x expansion for memory efficiency
            nn.GELU(),
            nn.Dropout(0.05),  # Reduced dropout
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        self.norm1 = nn.LayerNorm(hidden_dim, eps=1e-8)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=1e-8)
        self.dropout = nn.Dropout(0.05)

    def _attention_block(self, x, prior_weights, bidir_minutes, bidir_seconds, attn_mask_flat):
        y, attn_weights = self.attn(
            self.norm1(x),
            prior_weights,
            bidir_minutes=bidir_minutes,
            bidir_seconds=bidir_seconds,
            attn_mask_flat=attn_mask_flat,
        )
        return x + self.dropout(y), attn_weights
    
    def _feedforward_block(self, x):
        f = self.ff(self.norm2(x))
        return x + self.dropout(f)

    def forward(
        self,
        x,
        prior_weights=None,
        *,
        bidir_minutes: bool = False,
        bidir_seconds: bool = False,
        attn_mask_flat: Optional[torch.Tensor] = None,
    ):
        if self.use_checkpointing and x.requires_grad:
            # Use gradient checkpointing to save memory
            x_attn, attn_weights = checkpoint.checkpoint(
                self._attention_block,
                x,
                prior_weights,
                bidir_minutes,
                bidir_seconds,
                attn_mask_flat,
                use_reentrant=False,
            )
            x_out = checkpoint.checkpoint(self._feedforward_block, x_attn, use_reentrant=False)
        else:
            x_attn, attn_weights = self._attention_block(
                x, prior_weights, bidir_minutes, bidir_seconds, attn_mask_flat
            )
            x_out = self._feedforward_block(x_attn)
        
        return x_out, attn_weights


class PredictionHead(nn.Module):
    def __init__(self, hidden_dim, horizon_minutes):
        super().__init__()
        self.agg = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.LayerNorm(hidden_dim // 2, eps=1e-8)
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
            nn.Linear(rh // 2, 1)
        )
        self.return_head = nn.Sequential(
            nn.Linear(hidden_dim // 2, eh),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(eh, 1)
        )

    def forward(self, h):
        last = torch.nan_to_num(h[:, -1, :], nan=0.0)
        z = self.agg(last)
        return self.rank_head(z).squeeze(-1), self.return_head(z).squeeze(-1)


class ROIOptimizedHead(nn.Module):
    """
    Direct ROI prediction head that learns to identify optimal entry points
    """
    def __init__(self, hidden_dim, horizon_minutes=10, setup_latent_dim=0):
        super().__init__()
        self.horizon = int(horizon_minutes)
        self.setup_latent_dim = int(setup_latent_dim)
        
        # Add LayerNorm before heads to prevent saturation
        self.pre_head_norm = nn.LayerNorm(hidden_dim)
        
        # REMOVED: Scale parameter to allow full confidence range learning
        
        # Multi-head approach for different aspects of ROI prediction
        self.entry_timing_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim // 2, 1)
            # No Sigmoid - use logits for better gradient flow
        )
        
        self.expected_roi_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1)
            # No activation - let model predict raw ROI percentage values
        )
        
        # Risk assessment head (predicts probability of loss)
        self.risk_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 3),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim // 3, 1)
            # No Sigmoid - use logits for better gradient flow
        )
        
        # Confidence head (how sure are we about this prediction)
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 3),
            nn.GELU(),
            nn.Linear(hidden_dim // 3, 1),
            nn.Sigmoid()  # 0-1 confidence in prediction
        )
        
        # Learnable scale and bias for ROI head to combat collapse
        self.roi_scale = nn.Parameter(torch.tensor(1.0))
        self.roi_bias = nn.Parameter(torch.tensor(0.0))

        if self.setup_latent_dim > 0:
            self.setup_proj = nn.Sequential(
                nn.Linear(self.setup_latent_dim, hidden_dim),
                nn.GELU(),
            )
        else:
            self.setup_proj = None

    def forward(self, h, setup_latent=None):
        # Use the last timestep for final decision
        last = torch.nan_to_num(h[:, -1, :], nan=0.0)
        
        # Also consider the full sequence for pattern recognition
        sequence_summary = torch.mean(h, dim=1)  # Average over time
        combined = last + 0.3 * sequence_summary  # Weighted combination

        if self.setup_proj is not None and setup_latent is not None:
            combined = combined + 0.2 * self.setup_proj(setup_latent)
        
        # Normalize before heads to prevent saturation
        u = self.pre_head_norm(combined)
        
        raw_entry = self.entry_timing_head(u).squeeze(-1)
        # REMOVED: Scale limiting to allow full 0-1 confidence range
        # Let the model learn its own optimal range without artificial constraints
        entry_confidence = raw_entry  # Full logit range available
        
        # Apply learnable scale and bias to ROI head output to prevent collapse
        raw_roi = self.expected_roi_head(u).squeeze(-1)
        expected_roi = self.roi_scale * raw_roi + self.roi_bias
        
        risk_prob = self.risk_head(u).squeeze(-1)
        prediction_confidence = self.confidence_head(u).squeeze(-1)
        
        return {
            'entry_confidence': entry_confidence,
            'expected_roi': expected_roi,
            'risk_probability': risk_prob,
            'prediction_confidence': prediction_confidence
        }


class SetupPredictionHead(nn.Module):
    def __init__(self, hidden_dim, bin_dim, cont_dim):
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

    def forward(self, h_seq):
        last = torch.nan_to_num(h_seq[:, -1, :], nan=0.0)
        latent = self.latent(last)
        out = {}
        if self.bin_head is not None:
            logits = self.bin_head(latent)
            out['logits'] = logits
            out['probs'] = torch.sigmoid(logits)
        if self.cont_head is not None:
            out['cont'] = self.cont_head(latent)
        out['latent'] = latent
        return out


class QuantileRiskHead(nn.Module):
    def __init__(self, hidden_dim, num_quantiles):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_quantiles)
        )

    def forward(self, h_seq):
        last = torch.nan_to_num(h_seq[:, -1, :], nan=0.0)
        return self.net(last)


class EventTimeHead(nn.Module):
    """
    Logits order: [censor, t=1, t=2, ..., t=H] - keeping for backward compatibility
    """
    def __init__(self, hidden_dim, horizon_minutes=30):
        super().__init__()
        self.H = int(horizon_minutes)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim // 2, self.H + 1)  # +1 for censor at index 0
        )

    def forward(self, h):
        last = torch.nan_to_num(h[:, -1, :], nan=0.0)
        logits = self.net(last)               # [B, H+1]
        probs  = F.softmax(logits, dim=-1)
        censor = probs[:, 0]                  # index 0 = censor
        p1m    = probs[:, 1]                  # t=1
        p5m    = probs[:, 1:6].sum(dim=-1)    # t=1..5
        return logits, probs, p1m, p5m, censor


class RelativePositionalEncoding(nn.Module):
    """
    1-second optimized positional encoding:
    - Hierarchical position encoding: second-within-minute + minute-within-window
    - Pattern-focused encoding for identifying optimal entry points
    - Memory-efficient for long sequences (1800 timesteps)
    """
    def __init__(self, d_model, max_len=2000, max_minutes=60):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len  # 2000 seconds (~33 minutes)
        self.max_minutes = max_minutes
        
        # Hierarchical position embeddings
        self.second_embeddings = nn.Embedding(60, d_model // 4)  # 0-59 seconds within minute
        self.minute_embeddings = nn.Embedding(max_minutes, d_model // 4)  # minute index
        
        # Pattern-focused encodings (reduced dimension for efficiency)
        self.recency_encoding = nn.Linear(1, d_model // 8)
        self.trend_encoding = nn.Linear(1, d_model // 8)
        self.volatility_encoding = nn.Linear(1, d_model // 8)
        self.momentum_encoding = nn.Linear(1, d_model // 8)
        
        # Combine all encodings
        self.combine_proj = nn.Linear(d_model // 2 + d_model // 2, d_model)  # second+minute + pattern features
        
        # Learnable time decay for recency bias
        self.time_decay = nn.Parameter(torch.tensor(0.001))
        
    def forward(self, x):
        B, T, D = x.shape  # T = 1800 for 30-minute windows
        
        # Hierarchical position embeddings
        seconds_in_minute = torch.arange(T, device=x.device) % 60  # 0-59 for each second within minute
        minutes_elapsed = torch.arange(T, device=x.device) // 60   # 0-29 for minute index
        
        # Clamp to valid ranges
        seconds_in_minute = torch.clamp(seconds_in_minute, 0, 59)
        minutes_elapsed = torch.clamp(minutes_elapsed, 0, self.max_minutes - 1)
        
        second_emb = self.second_embeddings(seconds_in_minute)  # [T, d_model//4]
        minute_emb = self.minute_embeddings(minutes_elapsed)    # [T, d_model//4]
        
        # Combine hierarchical position info
        hierarchical_emb = torch.cat([second_emb, minute_emb], dim=-1)  # [T, d_model//2]
        hierarchical_emb = hierarchical_emb.unsqueeze(0).expand(B, -1, -1)  # [B, T, d_model//2]
        
        # Pattern-aware features for 1-second data
        time_positions = torch.arange(T, dtype=torch.float32, device=x.device)
        
        # Ensure all computations use the same dtype as the model
        model_dtype = next(self.parameters()).dtype
        time_positions = time_positions.to(dtype=model_dtype)
        
        # Exponential recency bias (recent seconds more important)
        recency_weights = torch.exp(-self.time_decay * (T - 1 - time_positions))
        recency_weights = recency_weights / recency_weights.max()  # Normalize
        
        # Linear trend encoding (captures direction of price movement)
        trend_slope = (time_positions - T / 2) / (T / 2)  # -1 to 1
        
        # Volatility pattern (emphasizes middle of window where patterns develop)
        volatility_curve = torch.exp(-0.5 * ((time_positions - T/2) / (T/4))**2)  # Gaussian centered at middle
        
        # Momentum buildup (cumulative pattern strength)
        momentum_acc = time_positions / T  # 0 to 1
        
        # Encode pattern features
        pattern_features = torch.stack([
            recency_weights, trend_slope, volatility_curve, momentum_acc
        ], dim=-1)  # [T, 4]
        
        recency_emb = self.recency_encoding(recency_weights.unsqueeze(-1))     # [T, d_model//8]
        trend_emb = self.trend_encoding(trend_slope.unsqueeze(-1))             # [T, d_model//8]
        volatility_emb = self.volatility_encoding(volatility_curve.unsqueeze(-1))  # [T, d_model//8]
        momentum_emb = self.momentum_encoding(momentum_acc.unsqueeze(-1))      # [T, d_model//8]
        
        pattern_emb = torch.cat([recency_emb, trend_emb, volatility_emb, momentum_emb], dim=-1)  # [T, d_model//2]
        pattern_emb = pattern_emb.unsqueeze(0).expand(B, -1, -1)  # [B, T, d_model//2]
        
        # Combine hierarchical and pattern encodings
        combined_pos_emb = torch.cat([hierarchical_emb, pattern_emb], dim=-1)  # [B, T, d_model]
        final_pos_emb = self.combine_proj(combined_pos_emb)  # [B, T, d_model]
        
        return x + final_pos_emb


class HierarchicalPositionalEncoding(nn.Module):
    """
    Hierarchical positional encoding for [minutes, seconds, features] structure:
    - Minute-level position embeddings (0-29 minutes)
    - Second-level position embeddings (0-59 seconds within minute)
    - Combined hierarchical encoding
    """
    def __init__(self, d_model, max_minutes=30, seconds_per_minute=60):
        super().__init__()
        self.d_model = d_model
        self.max_minutes = max_minutes
        self.seconds_per_minute = seconds_per_minute
        
        # Separate embeddings for minute and second positions
        self.minute_embeddings = nn.Embedding(max_minutes, d_model // 2)
        self.second_embeddings = nn.Embedding(seconds_per_minute, d_model // 2)
        
        # Combine minute and second positional information
        self.combine_proj = nn.Linear(d_model, d_model)
        
        # Learnable time decay for recency bias
        self.minute_decay = nn.Parameter(torch.tensor(0.01))
        self.second_decay = nn.Parameter(torch.tensor(0.001))
        
        # Learnable scale to tame positional encoding dominance
        self.scale = nn.Parameter(torch.tensor(0.1))
        
    def forward(self, x):
        """
        Input: x [B, M, S, D] where M=minutes, S=seconds, D=hidden_dim
        Output: x + positional_encoding [B, M, S, D]
        """
        B, M, S, D = x.shape
        device = x.device
        dtype = x.dtype
        
        # Create position indices
        minute_positions = torch.arange(M, device=device).unsqueeze(1).expand(-1, S)  # [M, S]
        second_positions = torch.arange(S, device=device).unsqueeze(0).expand(M, -1)  # [M, S]
        
        # Get embeddings
        minute_emb = self.minute_embeddings(minute_positions)  # [M, S, d_model//2]
        second_emb = self.second_embeddings(second_positions)  # [M, S, d_model//2]
        
        # Combine minute and second embeddings
        combined_emb = torch.cat([minute_emb, second_emb], dim=-1)  # [M, S, d_model]
        
        # Add recency bias (more recent positions get stronger encoding)
        minute_weights = torch.exp(-self.minute_decay * (M - 1 - torch.arange(M, device=device, dtype=dtype)))
        second_weights = torch.exp(-self.second_decay * (S - 1 - torch.arange(S, device=device, dtype=dtype)))
        
        # Broadcast recency weights to match embedding shape
        recency_bias = (minute_weights.unsqueeze(1).unsqueeze(-1) + 
                       second_weights.unsqueeze(0).unsqueeze(-1))  # [M, S, 1]
        
        # Apply recency weighting and projection
        weighted_emb = combined_emb * recency_bias
        final_pos_emb = self.combine_proj(weighted_emb)  # [M, S, d_model]
        
        # Expand for batch dimension and add to input
        final_pos_emb = final_pos_emb.unsqueeze(0).expand(B, -1, -1, -1)  # [B, M, S, d_model]
        
        return x + self.scale * final_pos_emb


class HierarchicalBuySignalTransformer(nn.Module):
    def __init__(
        self,
        input_dim=5,
        hidden_dim=64,
        num_layers=3,
        num_heads=4,
        num_groups=64,
        target_horizons=[1, 5, 15, 25],
        hazard_horizon=30,
        roi_horizon=10,
        use_double_precision=False,
        use_checkpointing=True,
        max_minutes=30,
        seconds_per_minute=60,
        setup_bin_dim=0,
        setup_cont_dim=0,
        quantile_levels=None,
        precision: Optional[Union[str, torch.dtype]] = None,
    ):
        super().__init__()
        self.input_dim = input_dim  # 32 features per second (all normalized numeric features)
        self.hidden_dim = hidden_dim
        self.target_horizons = target_horizons
        self.hazard_horizon = int(hazard_horizon)
        self.roi_horizon = int(roi_horizon)
        self.use_checkpointing = use_checkpointing
        self.max_minutes = max_minutes
        self.seconds_per_minute = seconds_per_minute
        self.setup_bin_dim = int(setup_bin_dim)
        self.setup_cont_dim = int(setup_cont_dim)
        self.setup_latent_dim = self.setup_bin_dim + self.setup_cont_dim
        self.quantile_levels = quantile_levels or [0.05, 0.25, 0.5, 0.75]
        self.precision_tag, self.model_dtype = _resolve_precision(precision, bool(use_double_precision))
        self.use_double_precision = self.model_dtype == torch.float64

        # Input projection for hierarchical features [periods, steps, features] -> [periods, steps, hidden_dim]
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Hierarchical positional encoding for [periods, steps] structure
        self.pos_encoding = HierarchicalPositionalEncoding(hidden_dim, max_minutes, seconds_per_minute)

        # Hierarchical token grouping encoder
        self.encoder = HierarchicalTokenGroupingEncoder(input_dim, hidden_dim, num_groups)
        
        # Hierarchical transformer layers
        self.layers = nn.ModuleList([
            HierarchicalTransformerLayer(hidden_dim, num_heads, use_checkpointing=use_checkpointing) 
            for _ in range(num_layers)
        ])

        # Original prediction heads (for backward compatibility)
        self.prediction_heads = nn.ModuleDict({
            f'horizon_{h}': PredictionHead(hidden_dim, h) for h in target_horizons
        })
        self.event_head = EventTimeHead(hidden_dim, self.hazard_horizon)
        
        # New ROI-optimized head for direct ROI prediction
        self.roi_head = ROIOptimizedHead(hidden_dim, self.roi_horizon, setup_latent_dim=self.setup_latent_dim)

        self.setup_head = (
            SetupPredictionHead(hidden_dim, self.setup_bin_dim, self.setup_cont_dim)
            if self.setup_latent_dim > 0 else None
        )
        self.quantile_head = (
            QuantileRiskHead(hidden_dim, len(self.quantile_levels))
            if self.quantile_levels else None
        )
        
        self.temperature = 0.07

        # Ensure module parameters/buffers honor requested precision (defaults to fp32).
        self.to(dtype=self.model_dtype)

    def forward(
        self,
        x,
        x_future=None,
        attention_weights=None,
        token_ids=None,
        cross_token_bank=None,
        *,
        context_minutes: Optional[int] = None,
        bidir_minutes: bool = False,
        bidir_seconds: bool = False,
        attn_mask_flat: Optional[torch.Tensor] = None,
    ):
        """
        Forward pass for hierarchical transformer
        Input: x [B, M_ctx, S, F] where B=batch, M_ctx=context minutes, S=seconds_per_minute, F=features
        Optional: x_future [B, horizon, S, F] appended to the token stream during training for bidirectional pretraining.
        """
        # Keep track of context length before adding any future tokens
        B, M_context, S, n_features = x.shape  # [batch, periods, sub_steps, features]

        # Sync stored precision metadata with actual parameter dtype (covers external casts like .half()).
        current_dtype = next(self.parameters()).dtype
        if current_dtype != getattr(self, "model_dtype", current_dtype):
            self.model_dtype = current_dtype
            try:
                self.precision_tag = _resolve_precision(current_dtype)[0]
            except Exception:  # noqa: BLE001
                self.precision_tag = str(current_dtype)

        # Ensure input precision matches model precision
        if x.dtype != self.model_dtype:
            x = x.to(self.model_dtype)
        if attention_weights is not None and attention_weights.dtype != self.model_dtype:
            attention_weights = attention_weights.to(self.model_dtype)

        # Use higher precision limits for financial data
        x = torch.nan_to_num(x, nan=0.0, posinf=1e12, neginf=-1e12)

        future_minutes = 0
        if x_future is not None and x_future.numel() > 0:
            x_future = torch.nan_to_num(x_future.to(self.model_dtype), nan=0.0, posinf=1e12, neginf=-1e12)

            # Align seconds dimension; if future has a single step, broadcast to match S
            if x_future.shape[2] != S:
                x_future = x_future.mean(dim=2, keepdim=True).expand(-1, -1, S, -1)

            # Align feature dimension (pad zeros or truncate to match context features)
            fut_f = x_future.shape[-1]
            if fut_f < n_features:
                pad = torch.zeros(
                    (*x_future.shape[:3], n_features - fut_f),
                    device=x_future.device,
                    dtype=x_future.dtype,
                )
                x_future = torch.cat([x_future, pad], dim=-1)
            elif fut_f > n_features:
                x_future = x_future[..., :n_features]

            future_minutes = int(x_future.shape[1])
            x = torch.cat([x, x_future], dim=1)  # Append future tokens for bidirectional pretraining

            if attention_weights is not None:
                att = attention_weights
                if att.dim() == 2:
                    att = att.unsqueeze(-1)
                if att.shape[2] != S:
                    att = att.mean(dim=-1, keepdim=True).expand(-1, -1, S)
                pad = att[:, -1:, :].expand(-1, future_minutes, -1)
                attention_weights = torch.cat([att, pad], dim=1)
        else:
            # Harmonise attention weight shape for downstream logic
            if attention_weights is not None and attention_weights.dim() == 2:
                attention_weights = attention_weights.unsqueeze(-1).expand(-1, -1, S)

        # Recompute shapes after optional concatenation
        B, M_total, S, n_features = x.shape

        # Validate input shape (truncate if still beyond configured capacity)
        if M_total > self.max_minutes:
            print(f"[WARNING] Input minute length {M_total} exceeds max {self.max_minutes}, truncating")
            x = x[:, :self.max_minutes, :, :]
            M_total = self.max_minutes
            if attention_weights is not None:
                attention_weights = attention_weights[:, :self.max_minutes, : self.seconds_per_minute]
        if S > self.seconds_per_minute:
            print(f"[WARNING] Input second length {S} exceeds max {self.seconds_per_minute}, truncating")
            x = x[:, :, :self.seconds_per_minute, :]
            S = self.seconds_per_minute
            if attention_weights is not None:
                attention_weights = attention_weights[:, :, :self.seconds_per_minute]

        # Project input features to hidden dimension for each second
        # Reshape to [B*M*S, F] for batch processing
        x_flat = x.reshape(B * M_total * S, n_features)
        x_proj_flat = self.input_proj(x_flat)  # [B*M_total*S, hidden_dim]
        x_proj = x_proj_flat.reshape(B, M_total, S, self.hidden_dim)  # [B, M_total, S, hidden_dim]
        
        # Add hierarchical positional encoding
        x_pos = self.pos_encoding(x_proj)  # [B, M_total, S, hidden_dim]

        # Token grouping encoding (handles hierarchical structure)
        enc, group_probs, contrastive_features = self.encoder(x, token_ids)  # [B, M_total, S, hidden_dim]
        
        # Combine encoding with positional info
        h = enc + x_pos  # [B, M_total, S, hidden_dim]
        
        # Apply hierarchical transformer layers (switchable causal/bidirectional)
        for lyr in self.layers:
            h, _ = lyr(
                h,
                attention_weights,
                bidir_minutes=bidir_minutes,
                bidir_seconds=bidir_seconds,
                attn_mask_flat=attn_mask_flat,
            )  # [B, M_total, S, hidden_dim]

        # Aggregate hierarchical representation for prediction heads
        # Determine context slice (minutes that remain at inference)
        ctx_minutes = context_minutes if context_minutes is not None else M_context
        ctx_minutes = max(1, min(ctx_minutes, M_context, M_total))
        ctx_tokens = ctx_minutes * S

        # Use last second of last context minute as final representation
        final_repr = h[:, ctx_minutes - 1, -1, :]  # [B, hidden_dim]
        
        # Sequence representations
        h_seq_full = h.reshape(B, M_total * S, self.hidden_dim)      # [B, M_total*S, hidden_dim]
        h_seq_ctx = h_seq_full[:, :ctx_tokens, :]              # [B, ctx_tokens, hidden_dim]

        # Multi-horizon predictions (backward compatibility)
        preds = {}
        setup_latent = None
        if self.setup_head is not None:
            setup_out = self.setup_head(h_seq_ctx)
            setup_components = []
            if 'logits' in setup_out:
                preds['setup_bin_logits'] = setup_out['logits']
                preds['setup_bin'] = torch.sigmoid(setup_out['logits'])
                setup_components.append(setup_out['logits'])
            if 'cont' in setup_out:
                preds['setup_cont'] = setup_out['cont']
                setup_components.append(setup_out['cont'])
            if setup_components:
                setup_latent = torch.cat(setup_components, dim=-1).detach()

        for hzn in self.target_horizons:
            head = self.prediction_heads[f'horizon_{hzn}']
            # Use reshaped sequence representation
            rank_s, ret = head(h_seq_ctx)
            preds[f'ranking_score_{hzn}m'] = rank_s
            preds[f'return_{hzn}m'] = ret
            preds[f'graded_relevance_{hzn}m'] = torch.clamp(rank_s, 0.0, 1.0)

        # Hazard predictions - use reshaped sequence representation
        haz_logits, haz_probs, p1m, p5m, censor = self.event_head(h_seq_ctx)
        preds['hazard_logits_30m'] = haz_logits
        preds['hazard_probs_30m'] = haz_probs
        preds['hazard_1m'] = p1m
        preds['hazard_5m'] = p5m
        preds['hazard_censor'] = censor

        # ROI-optimized predictions - use reshaped sequence representation
        roi_preds = self.roi_head(h_seq_ctx, setup_latent=setup_latent)
        preds['roi_entry_confidence'] = roi_preds['entry_confidence']
        preds['roi_expected_return'] = roi_preds['expected_roi']
        preds['roi_risk_probability'] = roi_preds['risk_probability']
        preds['roi_prediction_confidence'] = roi_preds['prediction_confidence']

        if self.quantile_head is not None:
            preds['roi_quantiles'] = self.quantile_head(h_seq_ctx)

        return {
            'predictions': preds, 
            'group_probs': group_probs,
            'contrastive_features': contrastive_features, 
            'hidden_states': h_seq_ctx,          # Context-only states for heads
            'hidden_states_full': h_seq_full,    # Full (context + future) for debugging
        }


def create_model(
    input_dim=32,
    hidden_dim=64,
    num_layers=3,
    num_heads=4,
    num_groups=64,
    hazard_horizon=60,
    roi_horizon=10,
    use_checkpointing=True,
    max_minutes=60,
    seconds_per_minute=60,
    target_horizons=None,
    setup_bin_dim=0,
    setup_cont_dim=0,
    quantile_levels=None,
    precision: Optional[Union[str, torch.dtype]] = None,
):
    """
    Create hierarchical transformer model for crypto token analysis.
    
    Args:
        input_dim: Number of features per timestep (32 features per second)
        hidden_dim: Hidden dimension of the transformer
        num_layers: Number of transformer layers
        num_heads: Number of attention heads
        num_groups: Number of token behavioral groups
        hazard_horizon: Hazard prediction horizon in minutes
        roi_horizon: ROI prediction horizon in minutes
        use_checkpointing: Enable gradient checkpointing for memory efficiency
        max_minutes: Maximum number of minutes (30 = 30 minutes)
        seconds_per_minute: Sub-steps per period (e.g. 60 for per-second, 1 for per-period)
    """
    model = HierarchicalBuySignalTransformer(
        input_dim=input_dim, 
        hidden_dim=hidden_dim, 
        num_layers=num_layers, 
        num_heads=num_heads, 
        num_groups=num_groups,
        target_horizons=target_horizons or [1, 5, 15, 25],
        hazard_horizon=hazard_horizon, 
        roi_horizon=roi_horizon,
        use_checkpointing=use_checkpointing,
        max_minutes=max_minutes,
        seconds_per_minute=seconds_per_minute,
        setup_bin_dim=setup_bin_dim,
        setup_cont_dim=setup_cont_dim,
        quantile_levels=quantile_levels,
        precision=precision,
    )
    
    def init_weights(m):
        if isinstance(m, nn.Linear):
            # Use smaller initialization for financial stability
            nn.init.xavier_uniform_(m.weight, gain=0.05)  # Reduced gain for 1-second data
            if m.bias is not None: 
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0, 0.005)  # Smaller std for embeddings
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
            
    # Apply general initialization
    model.apply(init_weights)
    
    # CRITICAL FIX: Special initialization for ROI prediction heads
    # Use much smaller weights for ROI heads to prevent large initial predictions
    def init_roi_heads(m):
        if isinstance(m, nn.Linear):
            # Very small initialization for ROI heads to prevent initial predictions >> 100%
            nn.init.xavier_uniform_(m.weight, gain=0.01)  # Much smaller gain for ROI stability
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
                
    # Apply special initialization to ROI head if it exists
    if hasattr(model, 'roi_head'):
        print("[INIT] Applying special small-weight initialization to ROI head")
        model.roi_head.apply(init_roi_heads)
        
        # FIXED: Set entry head bias to be less pessimistic - use actual dataset base rate
        pos_rate = 0.05  # Actual base rate from our 1m return analysis (5% profitable at 0.5% threshold)
        b = math.log(pos_rate / (1 - pos_rate))
        with torch.no_grad():
            # Find the final linear layer with bias in entry_timing_head
            for layer in model.roi_head.entry_timing_head:
                if isinstance(layer, nn.Linear) and layer.bias is not None:
                    layer.bias.fill_(b)
                    print(f"[INIT] Set entry head bias to {b:.3f} (base rate {pos_rate:.3f})")
                    break
                    
            # CRITICAL FIX: Initialize expected ROI head to predict small positive returns initially
            # Instead of starting at 0, start at a small positive value to encourage confidence
            for layer in model.roi_head.expected_roi_head:
                if isinstance(layer, nn.Linear) and layer.bias is not None:
                    layer.bias.fill_(0.2)  # Start with expectation of 0.2% return
                    print(f"[INIT] Set expected ROI head bias to 0.2% (optimistic initialization)")
                    break
            
            # Set risk head bias (inverse of entry - most trades are not risky)
            risk_rate = 0.35  # Typical base rate for negative ROI
            risk_b = math.log(risk_rate / (1 - risk_rate))
            for layer in model.roi_head.risk_head:
                if isinstance(layer, nn.Linear) and layer.bias is not None:
                    layer.bias.fill_(risk_b)
                    print(f"[INIT] Set risk head bias to {risk_b:.3f} (base rate {risk_rate:.3f})")
                    break
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n{'='*60}")
    print(f"Hierarchical Transformer Model Created")
    print(f"{'='*60}")
    print(f"Input: {input_dim} features per sub-step")
    print(f"Max structure: {max_minutes} periods × {seconds_per_minute} sub-steps")
    print(f"Architecture: {num_layers} layers, {num_heads} heads, {hidden_dim}D hidden")
    print(f"Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"Trainable parameters: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
    precision_tag = getattr(model, 'precision_tag', str(precision or 'fp16'))
    print(f"Memory optimizations: {'Enabled' if use_checkpointing else 'Disabled'}")
    print(f"Numeric precision: {precision_tag}")
    print(f"Hierarchical attention: Within-period ({seconds_per_minute} steps) + Across-period ({max_minutes} steps)")
    print(f"{'='*60}\n")
    
    return model


if __name__ == "__main__":
    print("Hierarchical Transformer Sanity Test")
    print("=====================================")
    
    # Create model with hierarchical specifications
    m = create_model(
        input_dim=5,              # [price, volume_rate, trade_intensity, buy_sell_imbalance, liquidity]
        hidden_dim=32,            # Smaller for testing
        num_layers=2,             # Fewer layers for testing
        num_heads=2,              # Fewer heads for testing
        max_minutes=10,           # 10 minutes for testing
        seconds_per_minute=60,    # Example: 60 sub-steps per period
        precision='fp32',         # CPU-friendly default for local sanity test
    )
    
    # Test with hierarchical data: [batch_size, minutes, seconds_per_minute, features]
    print(f"Testing with sample hierarchical sequences...")
    B, M, S, n_features = 2, 10, 60, 5  # Match the 5-feature test model created above
    x = torch.randn(B, M, S, n_features, dtype=torch.float64)  # Use float64 like real data
    
    # Create realistic hierarchical attention weights with recency bias
    attention_weights = torch.zeros(B, M, S, dtype=torch.float64)
    for batch_idx in range(B):
        for min_idx in range(M):
            for sec_idx in range(S):
                # Recent bias - more recent times get higher weights
                minute_weight = torch.exp(torch.tensor(-0.1 * (M - 1 - min_idx), dtype=torch.float64))
                second_weight = torch.exp(torch.tensor(-0.01 * (S - 1 - sec_idx), dtype=torch.float64))
                attention_weights[batch_idx, min_idx, sec_idx] = minute_weight * second_weight
    
    print(f"Input shape: {x.shape}")
    print(f"Attention weights shape: {attention_weights.shape}")
    
    # Forward pass
    with torch.no_grad():  # No gradients for testing
        out = m(x, attention_weights=attention_weights, token_ids=torch.tensor([1,2]))
    
    print(f"\nOutput structure:")
    predictions = out['predictions']
    pred_keys = list(predictions.keys())
    print(f"Prediction keys ({len(pred_keys)}): {pred_keys}")
    
    print(f"\nKey prediction shapes:")
    for key in ['roi_entry_confidence', 'roi_expected_return', 'return_5m', 'hazard_1m']:
        if key in predictions:
            print(f"  {key}: {predictions[key].shape}")
    
    print(f"\nHidden states shape: {out['hidden_states'].shape}")
    print(f"Group probabilities shape: {out['group_probs'].shape}")
    
    print(f"\n✅ Hierarchical transformer test completed successfully!")
    print(f"   Model handles {M} minutes × {S} seconds ({M*S} total timesteps) with {n_features} features per second")
