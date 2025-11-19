#!/usr/bin/env python3
"""
Generate buy-side labels by simulating: buy now, then exit using the frozen sell policy π_s.

For each slot t in each trade sequence:
 - Build a sell-model input where buy_* context reflects the state at t.
 - Progress forward from t and run π_s until it fires (or force-exit at horizon H).
 - Compute ROI(t) = price[e]/price[t] - 1 - fees; label y_t = 1 if ROI(t) >= margin.

Outputs a label shard per input shard, aligned 1:1 with `seq_*.npy` rows.
Also writes a compact metadata file capturing margin, fees, horizon, and any
features missing from the sequences that are reinserted as zeros for π_s.

Usage (example; confirm paths in your repo):
  python3 tools/generate_buy_labels.py \
    --features-dir crypto_one_ft/features/sell_vN \
    --sell-model   crypto_one_ft/models/ft_sell.pt \
    --horizon 256 --margin 0.002 --fees 0.002 --max-trades 500 \
    --out crypto_one_ft/features/buy_labels_v1
"""

from __future__ import annotations

import os
import json
import argparse
from typing import Dict, List, Tuple
import time

import numpy as np
import torch

# Local imports relative to project root
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)
MODELS_DIR = os.path.join(PROJECT_ROOT, "crypto_one_ft", "models")

# Import sell model class and feature defs
import sys
sys.path.append(os.path.join(PROJECT_ROOT, "crypto_one_ft"))
from models.ft_transformer_sell import FTSellModel
from models.feature_defs import DYNAMIC_FEATURES, CONTEXT_FEATURES, NUMERIC_FEATURES, SEQ_LEN


def load_features(features_dir: str) -> Dict:
    meta_path = os.path.join(features_dir, "meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"meta.json not found in {features_dir}")
    with open(meta_path) as f:
        meta = json.load(f)

    seq_dir = os.path.join(features_dir, "sequences")
    shard_files = sorted([f for f in os.listdir(seq_dir) if f.startswith("seq_") and f.endswith(".npy")])
    if not shard_files:
        raise RuntimeError(f"No seq_*.npy shards in {seq_dir}")

    # Load aligned auxiliary arrays
    def _load_array(prefix: str) -> List[np.ndarray]:
        out = []
        for f in shard_files:
            tag = f.split("seq_")[-1].split(".npy")[0]
            path = os.path.join(seq_dir, f"{prefix}_{tag}.npy")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing shard array: {path}")
            out.append(np.load(path))
        return out

    # Use memmap-style loads to avoid long stalls and reduce memory pressure
    sequences = [np.load(os.path.join(seq_dir, f), mmap_mode='r') for f in shard_files]
    trade_id = _load_array("trade_id")
    elapsed = _load_array("elapsed")
    trade_roi = _load_array("trade_roi")

    # Concatenate (view) — this still creates a view-stack but avoids early full materialization
    sequences_all = np.concatenate(sequences, axis=0)
    trade_id_all = np.concatenate(trade_id, axis=0).astype(np.int64)
    elapsed_all = np.concatenate(elapsed, axis=0).astype(np.float32)
    trade_roi_all = np.concatenate(trade_roi, axis=0).astype(np.float32)

    return {
        "meta": meta,
        "seq_dir": seq_dir,
        "shards": shard_files,
        "sequences": sequences_all,
        "trade_id": trade_id_all,
        "elapsed": elapsed_all,
        "trade_roi": trade_roi_all,
        "feature_names": meta.get("feature_names", []),
    }


def build_sell_model(sell_model_path: str, device: torch.device) -> Tuple[FTSellModel, Dict[str, int]]:
    ckpt = torch.load(sell_model_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)

    # Infer architecture from weights
    d_token = state_dict['enc.num_linear.weight'].shape[0]
    n_layers = max([int(k.split('.')[3]) for k in state_dict.keys() if k.startswith('enc.encoder.layers.')]) + 1
    if 'ctx_mlp.0.weight' in state_dict:
        num_context = int(state_dict['ctx_mlp.0.weight'].shape[1])
        num_dynamic = int(state_dict['enc.num_linear.weight'].shape[1])
    else:
        num_context = 0
        num_dynamic = int(state_dict['enc.num_linear.weight'].shape[1])

    model = FTSellModel(
        num_dynamic=num_dynamic,
        num_context=num_context,
        d_token=d_token,
        n_layers=n_layers,
        seq_len=SEQ_LEN,
    ).to(device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    arch = {"num_dynamic": num_dynamic, "num_context": num_context, "d_token": d_token, "n_layers": n_layers}
    return model, arch


def build_feature_index_maps(feature_names: List[str]) -> Dict[str, int]:
    return {n: i for i, n in enumerate(feature_names)}


def reassemble_sell_input(
    sequences: np.ndarray,
    seq_indices: List[int],
    device: torch.device,
    sell_arch: Dict[str, int],
) -> torch.Tensor:
    """Assemble sell input with exact tensor order expected by π_s.

    - Take the last row of each sequence snapshot (current timestep features).
    - Overwrite the last num_context columns with the buy-time context (from the first snapshot).
    - Clip/pad to model_feature_dim = num_dynamic + num_context.
    """
    S = len(seq_indices)
    num_dynamic = sell_arch["num_dynamic"]
    num_context = sell_arch["num_context"]
    model_F = num_dynamic + num_context

    # Get buy-time context from the first snapshot's last row
    start_vec = sequences[seq_indices[0]][-1]
    if start_vec.shape[-1] >= model_F:
        buy_ctx = start_vec[-num_context:].astype(np.float32) if num_context > 0 else np.zeros((0,), np.float32)
    else:
        pad = np.zeros((model_F - start_vec.shape[-1],), dtype=np.float32)
        start_full = np.concatenate([start_vec.astype(np.float32), pad], axis=-1)
        buy_ctx = start_full[-num_context:] if num_context > 0 else np.zeros((0,), np.float32)

    rows = np.zeros((S, model_F), dtype=np.float32)
    for t, idx in enumerate(seq_indices):
        vec = sequences[idx][-1]
        if vec.shape[-1] >= model_F:
            row = vec[:model_F].astype(np.float32)
        else:
            pad = np.zeros((model_F - vec.shape[-1],), dtype=np.float32)
            row = np.concatenate([vec.astype(np.float32), pad], axis=-1)
        if num_context > 0:
            row[-num_context:] = buy_ctx  # lock context to buy-time
        rows[t] = row
    return torch.tensor(rows, dtype=torch.float32, device=device).unsqueeze(0)


def compute_roi(price_now: float, price_exit: float, fees: float) -> float:
    if price_now <= 0 or price_exit <= 0:
        return -fees
    return (price_exit / price_now) - 1.0 - fees


def main():
    ap = argparse.ArgumentParser(description="Generate buy labels by simulating sell policy π_s")
    ap.add_argument("--features-dir", required=True, help="Path to features dir (sell_vN)")
    ap.add_argument("--sell-model", required=False, help="Path to ft_sell.pt (defaults to <features-dir>/ft_sell.pt)")
    ap.add_argument("--margin", type=float, default=0.002, help="ROI margin threshold (e.g., 0.002 = 0.2%)")
    ap.add_argument("--fees", type=float, default=0.002, help="Net fees/slippage as fraction (default 0.2%)")
    ap.add_argument("--horizon", type=int, default=256, help="Max steps to scan for sell fire")
    ap.add_argument("--max-trades", type=int, default=500, help="Cap number of trades to process (approx)")
    ap.add_argument("--slot-stride", type=int, default=2, help="Process every Nth slot per trade for speed")
    ap.add_argument("--max-starts-per-trade", type=int, default=256, help="Limit number of start slots per trade")
    ap.add_argument("--out", required=True, help="Output directory for labels")
    # Performance knobs
    ap.add_argument("--batch-size-labels", type=int, default=256, help="Starts per batch for GPU batched simulation")
    args = ap.parse_args()

    # Prefer Apple MPS on Mac, then CUDA, then CPU
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    try:
        # Keep CPU busy for PyTorch ops
        torch.set_num_threads(max(1, (os.cpu_count() or 8) - 1))
    except Exception:
        pass

    # Load features
    print(f"[labels] Loading features from: {args.features_dir}")
    data = load_features(args.features_dir)
    print(f"[labels] Loaded sequences: {data['sequences'].shape}, trades arrays: {data['trade_id'].shape}")
    sequences = data["sequences"]
    trade_id = data["trade_id"]
    elapsed = data["elapsed"]
    feature_names = data["feature_names"]

    # Build feature index maps
    name_to_idx = build_feature_index_maps(feature_names)

    # Important: identify price index in current features
    price_idx = feature_names.index("price") if "price" in feature_names else None
    if price_idx is None:
        raise RuntimeError("'price' feature not found in feature_names")

    # Resolve sell model path
    sell_path = args.sell_model
    if not sell_path:
        cand = os.path.join(args.features_dir, "ft_sell.pt")
        if os.path.exists(cand):
            sell_path = cand
    if not sell_path or not os.path.exists(sell_path):
        raise FileNotFoundError(f"Sell model checkpoint not found (tried: {sell_path})")
    print(f"[labels] Using sell model: {sell_path}")
    # Build sell model
    model, arch = build_sell_model(sell_path, device)
    print(f"[labels] Sell arch: dyn={arch['num_dynamic']} ctx={arch['num_context']} d_token={arch['d_token']} layers={arch['n_layers']}")
    num_dynamic, num_context = arch["num_dynamic"], arch["num_context"]

    # Group indices by trade and sort by time (earliest -> latest)
    unique_trades = np.unique(trade_id)
    if args.max_trades is not None and len(unique_trades) > args.max_trades:
        unique_trades = unique_trades[: args.max_trades]
    print(f"[labels] Unique trades to process: {len(unique_trades)} (cap={args.max_trades})")

    trade_to_indices: Dict[int, np.ndarray] = {}
    for tid in unique_trades:
        mask = (trade_id == tid)
        idxs = np.where(mask)[0]
        # elapsed appears to be time remaining (negative to 0). Order earliest to latest
        order = np.argsort(-elapsed[idxs])
        trade_to_indices[int(tid)] = idxs[order]

    # Prepare output directory
    os.makedirs(args.out, exist_ok=True)
    meta_out = {
        "features_dir": os.path.abspath(args.features_dir),
        "sell_model": os.path.abspath(sell_path),
        "margin": args.margin,
        "fees": args.fees,
        "horizon": args.horizon,
        "sell_arch": arch,
        "missing_features": [n for n in NUMERIC_FEATURES if n not in feature_names],
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta_out, f, indent=2)

    # Allocate label array aligned to all sequences
    y = np.zeros((sequences.shape[0],), dtype=np.int8)
    roi_vals = np.zeros((sequences.shape[0],), dtype=np.float32)
    fired_steps = np.full((sequences.shape[0],), fill_value=-1, dtype=np.int32)

    # Iterate trades
    processed = 0
    processed_trades = 0
    t_start_all = time.perf_counter()
    for tid, idxs in trade_to_indices.items():
        t_trade = time.perf_counter()
        processed += 1
        if processed % 10 == 0:
            dt = time.perf_counter() - t_start_all
            print(f"[labels] progress: trades {processed}/{len(trade_to_indices)}; last trade slots={len(idxs)} • elapsed {dt:.1f}s")

        # For each starting slot s in this trade (sample/stride for speed)
        n = len(idxs)
        starts = list(range(0, n, max(1, args.slot_stride)))
        if len(starts) > args.max_starts_per_trade:
            # Uniformly subsample
            step = max(1, len(starts) // args.max_starts_per_trade)
            starts = starts[::step][:args.max_starts_per_trade]
        for s_local in starts:
            start_pos = idxs[s_local]
            # Build progressive forward sequence from s to s+H (inclusive)
            end_local = min(n - 1, s_local + max(1, args.horizon) - 1)
            seq_span = idxs[s_local : end_local + 1].tolist()

            # Assemble sell input with buy_* context anchored at start slot
            x = reassemble_sell_input(sequences, seq_span, device, arch)

            # Simulate step-by-step firing
            fire_rel = None
            with torch.no_grad():
                for rel_t in range(len(seq_span)):
                    # Slice up to current step
                    x_t = x[:, : rel_t + 1, :]
                    elapsed_t = float(elapsed[seq_span[rel_t]])
                    p, thr, *_ = model(x_t, elapsed_seconds=torch.tensor([elapsed_t], device=device), apply_confirmation=True)
                    p_val = float(p.item())
                    thr_val = float(thr.item())
                    if p_val >= thr_val:
                        fire_rel = rel_t
                        break
        t_trade_done = time.perf_counter() - t_trade
        if processed % 5 == 0:
            print(f"[labels] trade {processed}: {len(idxs)} slots • {len(starts)} starts • {t_trade_done:.2f}s")

            # Determine exit index within seq_span (force horizon if no fire)
            exit_rel = fire_rel if fire_rel is not None else (len(seq_span) - 1)
            exit_idx = seq_span[exit_rel]

            # Price at buy-now and at exit
            start_idx = start_pos
            p_now = float(sequences[start_idx][-1, price_idx])
            p_exit = float(sequences[exit_idx][-1, price_idx])
            roi = compute_roi(p_now, p_exit, fees=args.fees)

            # Record
            y[start_pos] = 1 if roi >= args.margin else 0
            roi_vals[start_pos] = roi
            fired_steps[start_pos] = exit_rel if fire_rel is not None else -1

    # Save flat arrays aligned to original shard ordering: split back by shard sizes
    sizes = [np.load(os.path.join(data["seq_dir"], f)).shape[0] for f in data["shards"]]
    cursor = 0
    for i, (fname, sz) in enumerate(zip(data["shards"], sizes)):
        tag = fname.split("seq_")[-1].split(".npy")[0]
        y_chunk = y[cursor: cursor + sz]
        roi_chunk = roi_vals[cursor: cursor + sz]
        fired_chunk = fired_steps[cursor: cursor + sz]
        np.save(os.path.join(args.out, f"y_buy_{tag}.npy"), y_chunk)
        np.save(os.path.join(args.out, f"roi_buy_{tag}.npy"), roi_chunk)
        np.save(os.path.join(args.out, f"fire_rel_{tag}.npy"), fired_chunk)
        cursor += sz

    print(f"[labels] Wrote labels for {sequences.shape[0]:,} slots across {len(sizes)} shards → {args.out}")


if __name__ == "__main__":
    main()
