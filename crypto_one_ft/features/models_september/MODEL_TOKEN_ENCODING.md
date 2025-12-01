# 15m Sell Model – Tokens, Encoding, and Attention Reference

This note is a single place to see how the current 15 m SELL pipeline turns candles into model tokens, how many tokens/params we run, and how the transformer encodes/attends to them. Use it as a launchpad when brainstorming alternative tokenisation or encoders.

## Data scale and tokens-per-param
- Dataset in use: `sequence_features_15m_sell.npy` (augmented).
- Shape: 118,467 sequences × 60 bars × 1 step × 24 base features.
- Setup vectors (11 bin + 41 cont = 52) are tiled across time in `evaluation_core._append_setup_features`.
- Final feature width at inference: 24 + 52 = **76**.
- Tokens per sample: 60 (bars). Total tokens ≈ 118,467 × 60 = **7,108,020**.
- Current sell model defaults: hidden_dim=128, num_groups=128, num_layers=4 → params ≈ **1,006,753**.
- Tokens per param: **~7.1** (7.11 tokens / 1 parameter).
- For comparison:
  - hidden 96 / groups 96 / 4 layers → ~0.57 M params ⇒ ~12.5 tokens/param.
  - hidden 64 / groups 64 / 4 layers → ~0.26 M params ⇒ ~27 tokens/param.

## Feature pipeline (15 m sell)
1. `feature_builder_15m_sell.prepare_new_kline_dataframe`  
   - Loads 15 m OHLCV, backfills raw Coinbase OHLCV where possible.  
   - Engineers structure/resistance/trend/predictive features; keeps raw copies for later.  
2. `normalize_new_kline_features`  
   - Per-column robust scaling (median/MAD, log1p for volumes), clip to [-10, 10].  
3. Sequence cut: `extract_sequences_from_new_kline`  
   - History = 60 bars, horizon = 60 bars.  
   - Adds `entry_indicator` (shape 60×1) with 1 on the last bar.  
   - Builds simple recency prior `A`: base weight 0.2, last 5 bars weight 1.0.  
   - Produces tensors `X: [N, 60, 1, 24]`, `A: [N, 60, 1]` + rich metadata.  
4. Setup vectors  
   - `evaluation_core._append_setup_features` standardises bin/cont setup columns and concatenates them to the feature channel, tiled across time, making the live feature width 76.

## Encoding path inside the sell transformer
1. **Input projection** (`input_proj`): `76 → hidden_dim` (currently 128).  
2. **Positional encoding** (`HierarchicalPositionalEncoding`): minute + “second” embeddings (S=1 in 15 m case), recency-scaled and projected, added to the stream.  
3. **Token grouping encoder** (`HierarchicalTokenGroupingEncoder`):  
   - With S=1, “second” stage is trivial but still runs feedforward + LayerNorm.  
   - Minute summaries are attentive-pooled; a sequence summary is softmaxed over **num_groups** (128).  
   - Group embedding (128-D) mixed back into every bar via a gated fuse; adds global regime context to each token.  
   - Outputs `enhanced [B, 60, 1, hidden_dim]` + group_probs + contrastive features.  
4. **Positional + grouping fusion**: `h = enc + pos`.  
5. **Transformer trunk** (`num_layers` blocks of `HierarchicalTransformerLayer`):  
   - **Within-minute attention**: causal MHA over S; with S=1 it’s effectively an identity.  
   - **Across-minute attention**: causal MHA over the 60 bars, per second position; combines within/across outputs and projects back to hidden_dim.  
   - Residual + GELU feedforward + LayerNorm.  
6. **Sequence flattening**: reshape to `[B, 60, hidden_dim]` for heads; `final_repr = last bar`.  
7. **Heads**:  
   - ROIOptimizedHead → exit_confidence logit, expected_roi, risk, per-step exit logits, TP logits.  
   - EventTimeHead → hazard logits/probs over drawdown timing.  
   - Multi-horizon ranking/return heads.  
   - Optional setup + quantile heads (setup enabled because setup features are present).

## Attention specifics (sell, 15 m)
- Causal in time: both across-bar attention and the (degenerate) within-bar attention mask future tokens.  
- Recency prior from the dataset (`A`) can be passed through to bias attention (shape [B, 60, 1]); in practice, inference feeds this to `model(seq, attention_weights=att)`.  
- Group attention is soft; every window is a mixture over 128 groups, not a hard assignment.

## How features are represented per token
- Each token = one 15 m bar. Channel order (before setup append): normalized OHLCV + engineered columns (recent lows, support/resistance distances, linfit, directional volume ratio, predictive factors) + `entry_indicator`.  
- After setup append: the 52 setup features are duplicated across all 60 bars, giving the model per-bar price/structure context plus static setup context.

## Pointers for redesigning tokenisation/encoding
- Tokens: currently 1 token per 15 m bar; S=1 keeps the hierarchical blocks but they operate only across bars.  
- Recency: positional encodings provide decayed minute/second embeddings; dataset prior `A` adds another recency bias.  
- Groups: soft mixture over 128 groups supplies a global regime vector to every token; if you change grouping, ensure the fuse path still projects to hidden_dim.  
- Capacity vs data: with ~7.1 M tokens and ~1.0 M params, tokens/param ≈7. Scaling up width/groups lowers this ratio; scaling down increases it. Pick based on validation, not size alone.  
- If you introduce new tokenisation (e.g., sub-bar slices or multi-resolution tokens), revisit positional encoding, the across/within attention shapes, and the attention prior `A` so they match the new [B, M, S, F] layout.
