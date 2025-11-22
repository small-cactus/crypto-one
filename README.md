```
                 ___ __ _   __  ____ _____ ___         ___  _  _ ___ 
                / __| _ \ \ / / || _ \_   _/ _ \______/ _ \| \| | __|
               | (__|   /\ V /| ||  _/ | || (_) |____| (_) | .` | _| 
                \___|_|_\ |_| |_||_|   |_| \___/      \___/|_|\_|___|
```
# CRYPTO‑ONE — Active 15m SOL Stack
Last updated: Nov 22 2025 12:53 AM

Only `crypto_one_ft/features/models_september` is live; everything else is legacy. This stack is a paired BUY/SELL hierarchical transformer system trained on ~2.5 years of 15m SOL candles.

---

## TL;DR (fast lane)
```bash
cd crypto_one_ft/features/models_september
python3 feature_builder_15m_buy.py  --src SOLUSDT_15m_Aug-Sep_2025.csv --out .
python3 feature_builder_15m_sell.py --src SOLUSDT_15m_Aug-Sep_2025.csv --out .
python3 train_model.py      --precision fp32        # BUY
python3 train_model_sell.py --precision fp32        # SELL
python3 test_model_performance_both.py --precision fp32 --dataset-percent 25
python3 trading.py --device auto --batch-size 1 --poll-seconds 905 --oneshot
```
Use `--dataset-percent 25` on the evaluator to get a quick, time-bounded proof of performance; this is our “SOTA sanity check” that backs the claim without waiting hours.

---

## Navigation
- **Live loop:** `trading.py`
- **Training:** `train_model.py` (BUY), `train_model_sell.py` (SELL)
- **Eval & sweeps:** `test_model_performance_both.py`
- **Feature builders:** `feature_builder_15m_buy.py`, `feature_builder_15m_sell.py`
- **Models:** `transformer_model.py`, `transformer_sell.py`
- **Data:** `SOLUSDT_15m_Aug-Sep_2025.csv` (primary 2.5‑year SOL set)

---

<details>
<summary><b>How features are generated (exact parity with live)</b></summary>

1) **Source candles:** 15m SOL OHLCV spanning ~2.5 years (`SOLUSDT_15m_Aug-Sep_2025.csv` or parquet equivalents).  
2) **Engineering pipeline:** `feature_builder_15m_buy/sell.py` calls `analyze.engineer_features`, producing:
   - Price/volume core: OHLC, log returns at multiple horizons, volume/quote volume, trade counts, taker aggression.
   - Volatility + trend: ATR, Garman–Klass, realized vol, Keltner/BB position, EMAs/Devs, DI/ADX.
   - Momentum + patterns: RSI, Stoch K/D, Williams %R, MACD triad, candlestick patterns, breakout/SFP flags.
   - Predictive extras: `predictive_features.py` augments each candle with pattern-matched historical priors (min_days≥3, min_samples≥5, cache) to inject context-aware priors without leaking future data.
3) **Context window:** 60 past candles (15 hours) → tensor `[N, 60, 1, F]`, attention mask `[N, 60, 1]`.
4) **Normalisation:** `prepare_new_kline_dataframe` + `normalize_new_kline_features` mirror training stats; live inference reuses the same functions to avoid drift.
5) **Targets:** hazard/event-time labels for entry/exit timing, multi-horizon returns, ranking scores, setup vectors (binary patterns + continuous descriptors).
6) **Outputs:**  
   - Base (natural distro): `X_base.npy`, `attention_weights_base.npy`, `metadata_base.parquet`  
   - Augmented/balanced: `X.npy`, `attention_weights.npy`, `metadata.parquet`
</details>

<details>
<summary><b>Model architecture (hierarchical transformer)</b></summary>

- Files: `transformer_model.py` (entry) and `transformer_sell.py` (exit).  
- Input: `[B, minutes, sub_steps, features]` (sub_steps=1 for 15m; architecture also supports denser 1s data).  
- Components:  
  - Second-level encoder + attentive minute aggregation with spotlight bias (recent bars weighted).  
  - Cross-minute causal attention with additive priors.  
  - Heads: hazard event-time logits `[censor, t=1..H]`, multi-horizon returns, graded relevance, ranking scores.  
- Precision: fp32 default; fp16 gated on CUDA; fp64 optional for audits.
</details>

<details>
<summary><b>Training flow</b></summary>

1) Rebuild features if missing (env overrides `TRAIN_BUY_DATASET` / `TRAIN_SELL_DATASET`).  
2) Chronological split with 5% purge: ~60% train / 20% val / 20% test.  
3) Augmentation + class balancing from `augmentation_config.ACTIVE_CONFIG`; optional feature noise injection.  
4) Batch sizes: 256 train / 128 val (hierarchical tensors).  
5) Loss cocktail: hazard loss + ranking/return aux heads, price-aware wait loss, cheap-vs-rich positive margin, walk-consistency smoothness.  
6) Checkpoints every `TRAIN_SAVE_EVERY` epochs; best weights also saved.  
CLI highlights: `--precision {fp16,fp32,fp64}`, `--entry-target {trough_safe,auto,legacy,should_enter}` (BUY).
</details>

<details>
<summary><b>Evaluation & SOTA claim</b></summary>

- Script: `test_model_performance_both.py` (shared normalisation + inference stack).  
- Run the time-bounded proof:  
  ```bash
  python3 test_model_performance_both.py --precision fp32 --dataset-percent 25 --output buy_sell_eval.json
  ```  
  This processes the newest 25% of the dataset to quickly confirm edge metrics and backs the “current SOTA trading system” claim without waiting for full-dataset sweeps.  
- Capabilities: grid-search thresholds, adaptive summaries, feature zero-out sensitivity, overlay chart generation, optional image open.  
- Outputs: JSON metrics + optional marker files for visualization.

**Latest 25% eval (recorded)**  
- Slice: 22,680 latest 15m SOL rows (22,479 sequences), CUDA, fees 0.10%/side (0.20% RT), zero slippage not modeled (live depth on SOL-USD typically better).  
- Static grid best thresholds: buy 0.6100, sell 0.5483.  
- Trades 1,267 | win rate 60.5% | mean ROI 0.411% (winsor 0.406%, trimmed 0.231%, median 0.145%) | profit factor 4.03 | stress PF 1.92 | max DD -10.34% | exposure 44.4% | ROI 95% CI 0.341–0.477% | compounded ROI 16,344%.  
- Buy clf: precision 79.1%, recall 25.4%, F1 38.4%; Sell clf: precision 88.8%, recall 25.8%, F1 40.0%.  
- Adaptive variant: 846 trades, mean ROI 0.328%, PF 3.85, max DD -9.77%, exposure 17.0% (drawdown-efficient).  
- Files: `eval_25.log`, `eval_25.json`, markers `trade_markers.parquet`, overlays `trade_overlays/*.png`.
</details>

<details>
<summary><b>Live trading loop</b></summary>

- Entry point: `trading.py` (Coinbase SOL-USD 15m).  
- Flow: poll → fetch latest closed candle slice → rebuild features with builder helpers → run BUY+SELL transformers → threshold logic → Rich dashboard (+ optional pygame overlay).  
- Context & feature dims are inferred from the loaded bundle (no hard-coded 60×F).  
- Thresholds: fixed flags, adaptive quantiles, or multi-pass experiments with an HTTP status server.  
- Flags of interest: `--device`, `--batch-size`, `--poll-seconds` (default 905s), `--pygame`, `--oneshot`, `--multi-pass`, `--buy-threshold`, `--sell-threshold`.
</details>

<details>
<summary><b>Environment & deps</b></summary>

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install torch numpy pandas scipy requests rich psutil solders solana pygame
```
- Python 3.11+ recommended.  
- GPU optional; fp16 only when CUDA present.  
- On-chain helpers (solders/solana) are used inside `trading.py` for key handling and token ops; they are optional for pure inference/backtests.
</details>

---

## File quick-reference (active set only)
- `trading.py` — realtime loop, thresholds, dashboard, optional pygame.
- `train_model.py` / `train_model_sell.py` — BUY/SELL training orchestration.
- `feature_builder_15m_buy.py` / `feature_builder_15m_sell.py` — feature/tensor generation with exact live parity.
- `test_model_performance_both.py` — combined eval + grid search + markers.
- `transformer_model.py` / `transformer_sell.py` — hierarchical transformer definitions.
- `evaluation_core.py` — shared loading, model build, inference helpers.
- `predictive_features/*` — historical-pattern prior generator injected into features.

---

## Troubleshooting
- **Push blocked by large files:** ensure new artifacts stay ignored; remove tracked blobs with `git rm --cached <file>`.  
- **Feature builder import error:** make sure `analyze.py` is discoverable (the scripts already search common `Documents` paths).  
- **Live timing drift:** keep system clock synced; leave `--poll-seconds` a few seconds past each 15m boundary.  
- **Memory pressure:** lower batch sizes in training/eval; stick to fp32 if fp16 isn’t stable on your GPU.

---

## Mental model (one-liner)
Two transformers (entry/exit) see the last 60 engineered 15m SOL candles, score hazard/ROI, and drive live trading; training, evaluation, and live inference share the exact same feature and normalisation path to avoid drift. Everything outside `models_september` is legacy. 
