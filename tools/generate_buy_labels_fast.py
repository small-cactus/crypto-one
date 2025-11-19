#!/usr/bin/env python3
"""
Fast batched generator for buy-side labels using the frozen sell policy.

Key accelerations:
- Batches many start slots per trade on the GPU.
- Uploads a single [B, T_max, F] tensor per batch, then scans prefixes in-GPU.
- Computes first fire step for each start in parallel.

Outputs per shard: y_buy_*.npy, roi_buy_*.npy, fire_rel_*.npy
"""
from __future__ import annotations

import os
import sys
import json
import argparse
import time
from typing import Dict, List

# Ensure repository root is on sys.path for imports like crypto_one_ft.models.*
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch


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
            out.append(np.load(path, mmap_mode='r'))
        return out

    sequences = [np.load(os.path.join(seq_dir, f), mmap_mode='r') for f in shard_files]
    trade_id = _load_array("trade_id")
    elapsed = _load_array("elapsed")

    sequences_all = np.concatenate(sequences, axis=0)
    trade_id_all = np.concatenate(trade_id, axis=0).astype(np.int64)
    elapsed_all = np.concatenate(elapsed, axis=0).astype(np.float32)

    return {
        "meta": meta,
        "seq_dir": seq_dir,
        "shards": shard_files,
        "sequences": sequences_all,
        "trade_id": trade_id_all,
        "elapsed": elapsed_all,
        "feature_names": meta.get("feature_names", []),
    }


def build_sell_model(sell_path: str, device: torch.device):
    from crypto_one_ft.models.ft_transformer_sell import FTSellModel
    ckpt = torch.load(sell_path, map_location=device, weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    d_token = state['enc.num_linear.weight'].shape[0]
    n_layers = max([int(k.split('.')[3]) for k in state.keys() if k.startswith('enc.encoder.layers.')]) + 1
    num_context = int(state['ctx_mlp.0.weight'].shape[1]) if 'ctx_mlp.0.weight' in state else 0
    num_dynamic = int(state['enc.num_linear.weight'].shape[1])
    model = FTSellModel(num_dynamic=num_dynamic, num_context=num_context, d_token=d_token, n_layers=n_layers, seq_len=256).to(device)
    model.load_state_dict(state, strict=False)
    model.eval()
    return model, {"num_dynamic": num_dynamic, "num_context": num_context}


def reassemble_sell_input_batch(sequences: np.ndarray, spans: List[List[int]], arch: Dict[str, int]) -> np.ndarray:
    B = len(spans)
    num_dynamic = arch["num_dynamic"]
    num_context = arch["num_context"]
    F = num_dynamic + num_context
    max_T = max(len(sp) for sp in spans)
    x = np.zeros((B, max_T, F), dtype=np.float32)
    lengths = np.zeros((B,), dtype=np.int32)
    for i, sp in enumerate(spans):
        S = len(sp)
        lengths[i] = S
        # buy-time context from first snapshot's last row
        start_vec = sequences[sp[0]][-1]
        start_full = np.concatenate([start_vec.astype(np.float32), np.zeros((max(0, F - start_vec.shape[-1]),), np.float32)], axis=-1)
        buy_ctx = start_full[-num_context:] if num_context > 0 else np.zeros((0,), np.float32)
        # fill rows
        for t, idx in enumerate(sp):
            vec = sequences[idx][-1]
            row = np.concatenate([vec.astype(np.float32), np.zeros((max(0, F - vec.shape[-1]),), np.float32)], axis=-1)[:F]
            if num_context > 0:
                row[-num_context:] = buy_ctx
            x[i, t, :] = row
    return x, lengths


def compute_roi(price_now: float, price_exit: float, fees: float) -> float:
    if price_now <= 0 or price_exit <= 0:
        return -fees
    return (price_exit / price_now) - 1.0 - fees


def main():
    ap = argparse.ArgumentParser(description="Fast batched buy label generation using sell policy")
    ap.add_argument("--features-dir", required=True)
    ap.add_argument("--sell-model", required=False)
    ap.add_argument("--margin", type=float, default=0.002)
    ap.add_argument("--fees", type=float, default=0.002)
    ap.add_argument("--horizon", type=int, default=256)
    ap.add_argument("--slot-stride", type=int, default=1)
    ap.add_argument("--max-starts-per-trade", type=int, default=0, help="0=no cap; otherwise limit starts per trade")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--pos-weight-scale", type=float, default=1.0, help="w += scale*max(0, roi)")
    ap.add_argument("--neg-weight-scale", type=float, default=0.0, help="w += scale*max(0, -roi)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))

    print(f"[fast] Loading features: {args.features_dir}")
    data = load_features(args.features_dir)
    sequences = data["sequences"]; trade_id = data["trade_id"]; elapsed = data["elapsed"]
    fnames = data["feature_names"]
    if "price" not in fnames:
        raise RuntimeError("price feature not found in meta")
    price_idx = fnames.index("price")

    sell_path = args.sell_model or os.path.join(args.features_dir, "ft_sell.pt")
    if not os.path.exists(sell_path):
        raise FileNotFoundError(f"Sell model not found: {sell_path}")
    print(f"[fast] Loading sell model: {sell_path}")
    model, arch = build_sell_model(sell_path, device)

    y = np.zeros((sequences.shape[0],), dtype=np.int8)
    roi_vals = np.zeros((sequences.shape[0],), dtype=np.float32)
    fired_steps = np.full((sequences.shape[0],), fill_value=-1, dtype=np.int32)

    unique_trades = np.unique(trade_id)
    print(f"[fast] Trades: {len(unique_trades)}")
    t0 = time.perf_counter()
    for ti, tid in enumerate(unique_trades, 1):
        mask = (trade_id == tid)
        idxs = np.where(mask)[0]
        order = np.argsort(elapsed[idxs])  # earliest -> latest
        idxs = idxs[order]
        n = len(idxs)
        starts = list(range(0, n, max(1, args.slot_stride)))
        if args.max_starts_per_trade and args.max_starts_per_trade > 0 and len(starts) > args.max_starts_per_trade:
            step = max(1, len(starts) // int(args.max_starts_per_trade))
            starts = starts[::step][:int(args.max_starts_per_trade)]

        B = int(args.batch_size)
        t_trade = time.perf_counter()
        for b0 in range(0, len(starts), B):
            chunk = starts[b0:b0+B]
            spans = []
            start_positions = []
            for s_local in chunk:
                start_pos = int(idxs[s_local])
                end_local = int(min(n - 1, s_local + max(1, args.horizon) - 1))
                spans.append(idxs[s_local : end_local + 1].tolist())
                start_positions.append(start_pos)

            x_cpu, lengths = reassemble_sell_input_batch(sequences, spans, arch)
            max_T = int(x_cpu.shape[1])
            x_tens = torch.tensor(x_cpu, dtype=torch.float32, device=device)
            elapsed_full = np.zeros((len(spans), max_T), dtype=np.float32)
            for i, sp in enumerate(spans):
                el = elapsed[sp].astype(np.float32)
                elapsed_full[i, :len(sp)] = el
            elapsed_t = torch.tensor(elapsed_full, dtype=torch.float32, device=device)

            fire_rel = -np.ones((len(spans),), dtype=np.int32)
            active = np.ones((len(spans),), dtype=bool)
            with torch.no_grad():
                for rel_t in range(max_T):
                    if not active.any():
                        break
                    preds_mask = np.where(active)[0]
                    if preds_mask.size == 0:
                        break
                    x_slice = x_tens[preds_mask, : rel_t + 1, :]
                    el_slice = elapsed_t[preds_mask, rel_t]
                    p, thr, *_ = model(x_slice, elapsed_seconds=el_slice, apply_confirmation=True)
                    fired_now = (p >= thr).detach().bool().cpu().numpy()
                    for j, idx in enumerate(preds_mask):
                        if rel_t < lengths[idx] and fired_now[j]:
                            fire_rel[idx] = rel_t
                            active[idx] = False

            for i, start_pos in enumerate(start_positions):
                sp = spans[i]
                exit_rel = int(fire_rel[i]) if fire_rel[i] >= 0 else (len(sp) - 1)
                exit_idx = int(sp[exit_rel])
                p_now = float(sequences[start_pos][-1, price_idx])
                p_exit = float(sequences[exit_idx][-1, price_idx])
                roi = compute_roi(p_now, p_exit, fees=args.fees)
                y[start_pos] = 1 if roi >= args.margin else 0
                roi_vals[start_pos] = roi
                fired_steps[start_pos] = exit_rel if fire_rel[i] >= 0 else -1

        dt = time.perf_counter() - t_trade
        if ti % 10 == 0:
            print(f"[fast] trade {ti}/{len(unique_trades)} starts={len(starts)} time={dt:.2f}s")

    # Save per shard
    sizes = [np.load(os.path.join(data["seq_dir"], f)).shape[0] for f in data["shards"]]
    cursor = 0
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    # Write meta
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({
            "features_dir": os.path.abspath(args.features_dir),
            "sell_model": os.path.abspath(sell_path),
            "margin": args.margin,
            "fees": args.fees,
            "horizon": args.horizon,
            "sell_arch": arch,
            "missing_features": [],
            "slot_stride": int(args.slot_stride),
            "max_starts_per_trade": int(args.max_starts_per_trade),
            "pos_weight_scale": float(args.pos_weight_scale),
            "neg_weight_scale": float(args.neg_weight_scale),
        }, f, indent=2)

    for fname, sz in zip(data["shards"], sizes):
        tag = fname.split("seq_")[-1].split(".npy")[0]
        y_chunk = y[cursor: cursor + sz]
        roi_chunk = roi_vals[cursor: cursor + sz]
        fired_chunk = fired_steps[cursor: cursor + sz]
        np.save(os.path.join(out_dir, f"y_buy_{tag}.npy"), y_chunk)
        np.save(os.path.join(out_dir, f"roi_buy_{tag}.npy"), roi_chunk)
        np.save(os.path.join(out_dir, f"fire_rel_{tag}.npy"), fired_chunk)
        # Optional sample weights array
        if (args.pos_weight_scale and args.pos_weight_scale != 0.0) or (args.neg_weight_scale and args.neg_weight_scale != 0.0):
            w_chunk = np.ones_like(roi_chunk, dtype=np.float32)
            if args.pos_weight_scale:
                w_chunk = w_chunk + float(args.pos_weight_scale) * np.maximum(0.0, roi_chunk)
            if args.neg_weight_scale:
                w_chunk = w_chunk + float(args.neg_weight_scale) * np.maximum(0.0, -roi_chunk)
            np.save(os.path.join(out_dir, f"w_buy_{tag}.npy"), w_chunk)
        cursor += sz

    total = time.perf_counter() - t0
    # Summary distribution
    pos = int((y > 0).sum())
    neg = int((y <= 0).sum())
    pos_rate = (pos / max(1, (pos + neg))) * 100.0
    try:
        import numpy as _np
        roi_pos = roi_vals[y > 0]
        roi_all = roi_vals
        def _pct(arr, q):
            return float(_np.percentile(arr, q)) if arr.size else float('nan')
        summary = (
            f"[fast][summary] pos={pos} ({pos_rate:.2f}%), neg={neg}; "
            f"roi_all: p25={_pct(roi_all,25):+.4f} p50={_pct(roi_all,50):+.4f} p75={_pct(roi_all,75):+.4f}; "
            f"roi_pos: p25={_pct(roi_pos,25):+.4f} p50={_pct(roi_pos,50):+.4f} p75={_pct(roi_pos,75):+.4f}"
        )
        print(summary)
        # Coarse histogram for ROI
        bins = _np.array([-1.0, -0.05, -0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02, 0.05, 1.0])
        hist, edges = _np.histogram(roi_all, bins=bins)
        bucket_str = ", ".join([f"[{edges[i]:+.3f},{edges[i+1]:+.3f}):{int(hist[i])}" for i in range(len(hist))])
        print(f"[fast][roi_hist] {bucket_str}")
    except Exception:
        pass
    print(f"[fast] Done. Slots={sequences.shape[0]:,} shards={len(sizes)} time={total/60:.1f}min out={out_dir}")


if __name__ == "__main__":
    main()
