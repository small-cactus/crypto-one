# Crypto-One (active 15m SOL stack)

Only the code under `crypto_one_ft/features/models_september` is used today. Everything else is legacy and can be ignored unless you are doing archaeology. The current stack is a paired 15‑minute BUY/SELL transformer system trained on ~2.5 years of SOL candles.

## Snapshot
- **Live trading entrypoint:** `crypto_one_ft/features/models_september/trading.py`
- **Training:** `train_model.py` (BUY) and `train_model_sell.py` (SELL) in the same folder.
- **Evaluation & sweeps:** `test_model_performance_both.py`
- **Feature building (15m):** `feature_builder_15m_buy.py`, `feature_builder_15m_sell.py`
- **Model definitions:** `transformer_model.py` (entries) and `transformer_sell.py` (exits)
- **Data:** 15m SOL dataset (~2.5 years), primary file `SOLUSDT_15m_Aug-Sep_2025.csv` (plus equivalent Parquet variants).

## How the system fits together
1) **Raw data → features**  
   The 15m builders ingest the SOL dataset, engineer the same indicators used in training, normalise them, and emit tensors/metadata:
   - `X.npy` / `attention_weights.npy` / `metadata.parquet` (augmented)  
   - `X_base.npy` / `attention_weights_base.npy` / `metadata_base.parquet` (deduped natural distribution)  
   Shapes: `[N, minutes, 1, features]` with `minutes = 60` (15 hours of history).

2) **Training (buy / sell)**  
   - Models: hierarchical transformers with spotlight-biased attention, hazard (event-time) head, and auxiliary return/ranking heads.  
   - Train scripts rebuild features automatically if missing (respecting `TRAIN_BUY_DATASET` / `TRAIN_SELL_DATASET` env overrides).  
   - Split: forward-time with purge (~60/20/20 with a 5% gap) to avoid leakage.  
   - Outputs: checkpoints every `TRAIN_SAVE_EVERY` epochs, best weights (`best_model.pt`, `best_model_sell.pt`), and setup vector stats.

3) **Offline evaluation**  
   `test_model_performance_both.py` loads the saved bundles, runs BUY+SELL inference over the dataset, grid-searches thresholds, and can emit candle markers for visual overlays. It shares the same normalisation code as training.

4) **Live trading**  
   `trading.py` polls Coinbase 15m candles, rebuilds the latest context with the *same* feature logic (via the 15m builders’ helpers), scores with the trained transformers, applies threshold logic, and prints a Rich dashboard; optional pygame visual overlay. Thresholds can be fixed or adaptive.

## Quick start (minimal happy path)
```bash
cd crypto_one_ft/features/models_september

# 1) Build 15m features from the SOL dataset (CSV or Parquet)
python3 feature_builder_15m_buy.py  --src SOLUSDT_15m_Aug-Sep_2025.csv --out .
python3 feature_builder_15m_sell.py --src SOLUSDT_15m_Aug-Sep_2025.csv --out .

# 2) Train (defaults: fp32, entry label = trough_safe)
python3 train_model.py        --precision fp32   # BUY
python3 train_model_sell.py   --precision fp32   # SELL
# Env knobs: TRAIN_BUY_DATASET / TRAIN_SELL_DATASET to point at custom data,
# TRAIN_EPOCHS (default 100), TRAIN_SAVE_EVERY (default 3).

# 3) Evaluate combined BUY+SELL
python3 test_model_performance_both.py --device auto --precision fp32 --dataset-percent 100 \
    --output buy_sell_combined_evaluation.json

# 4) Run live loop (Coinbase SOL-USD 15m)
python3 trading.py --device auto --batch-size 1 --poll-seconds 905 --oneshot
# Drop --oneshot for continuous mode; add --pygame to launch the visualiser.
```

## Files you actually need (and what they do)
- `trading.py` — Real-time loop: fetch Coinbase 15m bars, normalise via builder helpers, run BUY+SELL inference, manage open trades, render Rich dashboard, optionally push frames to pygame. Thresholds support fixed values, adaptive quantiles, and multi-pass experiments.
- `train_model.py` — BUY training. Rebuilds features if missing, applies augmentation/balancing, trains the entry transformer (`transformer_model.py`) with hazard + ranking + ROI losses. Key CLI: `--precision {fp16|fp32|fp64}`, `--entry-target {trough_safe|auto|legacy|should_enter}`; env overrides for dataset and epochs.
- `train_model_sell.py` — SELL training. Mirrors BUY flow but uses exit labels and `transformer_sell.py`.
- `feature_builder_15m_buy.py` / `feature_builder_15m_sell.py` — Deterministic feature engineering for 15m SOL. CLI: `--src <csv/parquet>`, `--out <dir>`, `--hist 60`, `--horizon 60`, `--hold 2`, `--bps 50`, `--augment / --no-augment`. Produces X/A/metadata (base + augmented) and setup vector stats.
- `test_model_performance_both.py` — Combined evaluation & grid search. CLI highlights: `--precision`, `--batch-size`, `--dataset-percent`, `--data <path>`, `--buy-threshold`, `--sell-threshold`, `--feature-zero-scan`, `--chart-count`, `--open-images`. Exports JSON with metrics and optional overlay markers.
- `transformer_model.py` / `transformer_sell.py` — Hierarchical Transformer definitions: minute/second encoders, spotlight causal attention, hazard event-time head (`[censor, t=1..H]`), and multi-horizon ranking/return heads. Inputs: `[B, minutes, sub_steps, features]`.

## Data & feature details
- **Source:** 15m SOL candles (~2.5 years). Primary file `SOLUSDT_15m_Aug-Sep_2025.csv` (Parquet equivalents accepted).  
- **Context:** 60 past candles (15 hours). **Horizon:** 60 future candles (15 hours).  
- **Features:** raw OHLCV + engineered indicators from `analyze.engineer_features` (RSI, ADX, MACD, ATR/Keltner/BB positions, candle patterns, log returns, volatility stats) plus predictive features (`predictive_features.py`).  
- **Normalisation:** Same scaling as training; live path reuses `prepare_new_kline_dataframe` and `normalize_new_kline_features` to match training distribution.  
- **Targets:** hazard labels for entry/exit timing, multi-horizon returns, ranking scores, setup vectors (binary patterns + continuous descriptors).

## Training notes
- Default precision is fp32; fp16 is only enabled when CUDA is present.  
- Augmentation & balancing are driven by `augmentation_config.ACTIVE_CONFIG` (already imported in the train scripts).  
- Data split is chronological with a purge gap to avoid lookahead leakage.  
- Batch sizes: 256 train / 128 val (hierarchical tensors). Adjust if GPU RAM is tight.  
- Checkpoints land in the working directory every `TRAIN_SAVE_EVERY` epochs; best weights are also written.

## Evaluation notes
- Uses the stored bundles (`sequence_features_15m_*.npy`, attention weights, metadata) and the same `evaluation_core` utilities as live trading.  
- Grid search sweeps thresholds; you can override with `--buy-threshold` / `--sell-threshold`.  
- `--feature-zero-scan` zeroes random feature subsets to gauge sensitivity.  
- Outputs JSON plus optional chart overlays; pass `--open-images` to auto-open.

## Live trading notes
- Polls Coinbase SOL-USD 15m; default `--poll-seconds 905` waits just after each bar closes.  
- Auto-deduces context length & feature width from the saved bundle (no hard-coded 60×F).  
- Thresholds: can load from evaluation JSON, use explicit flags, or run adaptive quantile search.  
- Dashboard shows candle snapshot, confidences/ROI, open-trade status, timing metadata, and experiments; optional HTTP status server for multi-pass mode.  
- Pygame overlay (`--pygame`) reuses indicators from `analyze.py`; viewer can be kept in a separate window.

## Environment & deps
- Python 3.11+ recommended. Core libs used: `torch`, `numpy`, `pandas`, `scipy`, `requests`, `rich`, `psutil` (optional), `solders` / `solana` (for on-chain ops inside trading), `pygame` (optional viewer).  
- Suggested quick setup:
```bash
python3 -m venv .venv
. .venv/bin/activate
pip install torch numpy pandas scipy requests rich psutil solders solana pygame
```
- GPU is optional but speeds training/inference; fp16 only when CUDA is present.

## Tips & troubleshooting
- If the repo still refuses to push because of large files, ensure `.gitignore` excludes newly generated bundles and remove any already-tracked blobs with `git rm --cached <file>`.  
- For live trading sync issues, ensure system clock is correct and allow `--poll-seconds` to be a few seconds past the 15m boundary.  
- If feature builders complain about missing `analyze.py`, ensure it’s on `PYTHONPATH` (the scripts already search common `Documents` paths).  
- To inspect model input shape quickly: `python3 - <<'PY'\nimport numpy as np; X=np.load('sequence_features_15m_buy.npy', mmap_mode='r'); print(X.shape)\nPY`

## Minimal mental model
- We trade one asset (SOL) on 15m bars.  
- Two transformers: one proposes entries, one proposes exits. Both see the last 60 bars of engineered features.  
- Training uses the same normalisation and targets as live inference; evaluation and live trading share the same `evaluation_core` helpers to avoid drift.  
- Everything outside `crypto_one_ft/features/models_september` is legacy; keep work confined here.
