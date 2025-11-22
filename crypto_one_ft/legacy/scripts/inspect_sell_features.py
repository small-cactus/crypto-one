"""
Diagnostics for sell feature shards.

Computes:
- meta.json confirmation (seq_len, stride, feature_dim, num_sequences)
- y_peak prevalence overall and per-trade clustering
- unique trade_ids and sequences per trade stats
- JSONL checks: sell_slot presence, rows per trade distribution, slot_ms distribution
- scaler std near-zeros and feature name alignment check

Usage:
  python -m crypto_one_ft.scripts.inspect_sell_features \
      --dir /abs/path/to/crypto_one_ft/features/sell_vN
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from statistics import median
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


def read_meta(version_dir: str) -> Dict:
    meta_path = os.path.join(version_dir, "meta.json")
    with open(meta_path, "r") as f:
        return json.load(f)


def list_shards(seq_dir: str) -> List[str]:
    tags = []
    for name in os.listdir(seq_dir):
        if name.startswith("seq_") and name.endswith(".npy"):
            tags.append(name[4:-4])
    return sorted(tags)


def load_shard_arrays(seq_dir: str, tag: str):
    y_peak = np.load(os.path.join(seq_dir, f"y_peak_{tag}.npy"), mmap_mode="r")
    trade_id = np.load(os.path.join(seq_dir, f"trade_id_{tag}.npy"), mmap_mode="r")
    # Optional arrays
    y_sell = np.load(os.path.join(seq_dir, f"y_sell_{tag}.npy"), mmap_mode="r")
    y_roi = np.load(os.path.join(seq_dir, f"y_roi_{tag}.npy"), mmap_mode="r")
    return y_peak, trade_id, y_sell, y_roi


def summarize_shards(version_dir: str) -> None:
    seq_dir = os.path.join(version_dir, "sequences")
    tags = list_shards(seq_dir)
    if not tags:
        print("No shards found in sequences dir.")
        return

    total = 0
    pos = 0.0
    trade_counts: Dict[int, int] = defaultdict(int)
    trade_pos: Dict[int, float] = defaultdict(float)
    for tag in tags:
        y_peak, trade_id, y_sell, _ = load_shard_arrays(seq_dir, tag)
        y_peak_np = np.asarray(y_peak)
        trade_np = np.asarray(trade_id)
        total += y_peak_np.size
        pos += float(y_peak_np.sum())
        # per-trade accumulation
        for tid, cnt in zip(*np.unique(trade_np, return_counts=True)):
            trade_counts[int(tid)] += int(cnt)
        # positive counts per trade
        # gather using boolean mask
        # Note: y_peak is 0/1 floats
        for tid in np.unique(trade_np):
            mask = (trade_np == tid)
            trade_pos[int(tid)] += float(y_peak_np[mask].sum())

    unique_trades = len(trade_counts)
    pos_rate = pos / max(1, total)
    counts = np.array(list(trade_counts.values()), dtype=np.int64)
    pos_per_trade = np.array(list(trade_pos.values()), dtype=np.float64)

    def pct(x: float) -> str:
        return f"{x*100:.2f}%"

    print("[shards] sequences=", total)
    print("[shards] unique_trades=", unique_trades)
    if counts.size:
        print(
            "[shards] seqs_per_trade: mean=", float(counts.mean()),
            "median=", float(np.median(counts)),
            "p10=", int(np.percentile(counts, 10)),
            "p90=", int(np.percentile(counts, 90)),
        )
    print("[shards] y_peak_pos_rate=", pct(pos_rate), f"({pos:.0f}/{total})")
    if pos_per_trade.size:
        nonzero_trades = int((pos_per_trade > 0).sum())
        print("[shards] trades_with_any_peak=", nonzero_trades, 
              f"({nonzero_trades/max(1,unique_trades):.2%})")
        # concentration: share of positives in top 10% trades
        k = max(1, unique_trades // 10)
        topk = np.sort(pos_per_trade)[-k:].sum()
        share_topk = topk / max(1e-9, pos_per_trade.sum())
        print("[shards] positive_concentration_top10%_trades=", f"{share_topk:.2%}")


def check_jsonl(version_dir: str, seq_len: int) -> None:
    jsonl_path = os.path.join(version_dir, "sell_snapshots.jsonl")
    if not os.path.exists(jsonl_path):
        print("[jsonl] sell_snapshots.jsonl missing – skipping JSONL checks")
        return
    # Streaming scan
    def iter_rows() -> Iterable[Dict]:
        import json as _json
        with open(jsonl_path, "r") as f:
            for line in f:
                try:
                    yield _json.loads(line)
                except Exception:
                    continue

    by_key_slots: Dict[str, set] = defaultdict(set)
    by_key_times: Dict[str, List[int]] = defaultdict(list)
    by_key_sell: Dict[str, Optional[int]] = {}
    row_counts: Counter[str] = Counter()

    for r in iter_rows():
        user = str(r.get("user", ""))
        mint = str(r.get("mint", ""))
        buy_tx = str(r.get("buy_tx", ""))
        key = f"{user}|{mint}|{buy_tx}"
        row_counts[key] += 1
        s = r.get("slot")
        if s is not None:
            try:
                by_key_slots[key].add(int(s))
            except Exception:
                pass
        bt = r.get("block_time_ms")
        if bt is not None:
            try:
                by_key_times[key].append(int(bt))
            except Exception:
                pass
        if key not in by_key_sell:
            ss = r.get("sell_slot")
            try:
                by_key_sell[key] = int(ss) if ss is not None else None
            except Exception:
                by_key_sell[key] = None

    keys = list(row_counts.keys())
    nkeys = len(keys)
    if nkeys == 0:
        print("[jsonl] No keys found – JSONL empty?")
        return

    # sell row presence
    present = 0
    for k in keys:
        ss = by_key_sell.get(k)
        if ss is None:
            continue
        if ss in by_key_slots.get(k, set()):
            present += 1
    frac_present = present / max(1, nkeys)
    print(
        f"[jsonl] exact_sell_slot_present_in_group: {present}/{nkeys} ({frac_present:.2%})"
    )

    # rows per key distribution and >= seq_len
    counts = np.array([row_counts[k] for k in keys], dtype=np.int64)
    ge_seq = int((counts >= seq_len).sum())
    print(
        "[jsonl] rows_per_trade: mean=", float(counts.mean()),
        "median=", float(np.median(counts)),
        "p10=", int(np.percentile(counts, 10)),
        "p90=", int(np.percentile(counts, 90)),
        f" trades_with_rows>=SEQ_LEN({seq_len})= {ge_seq}/{nkeys}"
    )

    # slot_ms estimation per trade (median positive diff)
    diffs_ms: List[float] = []
    for k in keys:
        times = sorted(set(by_key_times.get(k, [])))
        if len(times) >= 2:
            d = np.diff(times)
            d = d[d > 0]
            if d.size:
                diffs_ms.append(float(np.median(d)))
    if diffs_ms:
        arr = np.array(diffs_ms)
        print(
            "[jsonl] slot_ms_median=", float(np.median(arr)),
            "p10=", float(np.percentile(arr, 10)),
            "p90=", float(np.percentile(arr, 90)),
            "frac_gt_500ms=", float((arr > 500).mean()),
            "frac_gt_1000ms=", float((arr > 1000).mean()),
        )
    else:
        print("[jsonl] Could not estimate slot_ms – insufficient timing data")


def check_scaler_and_features(version_dir: str) -> None:
    std_path = os.path.join(version_dir, "scaler_std.npy")
    mean_path = os.path.join(version_dir, "scaler_mean.npy")
    std = None
    if os.path.exists(std_path):
        std = np.load(std_path)
        near_zero = int((std < 1e-6).sum())
        print(
            f"[scaler] std shape={std.shape} near_zero(<1e-6)={near_zero}"
        )
    else:
        print("[scaler] scaler_std.npy missing")

    try:
        # Import feature_defs to compare names/order
        from crypto_one_ft.models.feature_defs import NUMERIC_FEATURES
        meta = read_meta(version_dir)
        feats_meta = meta.get("feature_names", [])
        mismatch = [i for i, (a, b) in enumerate(zip(NUMERIC_FEATURES, feats_meta)) if a != b]
        if mismatch:
            print("[features] WARNING: feature name/order mismatch at indices:", mismatch[:10], "…")
        else:
            print("[features] feature_names aligned with feature_defs.NUMERIC_FEATURES")
        if std is not None and feats_meta:
            if len(std) != len(feats_meta):
                print(
                    f"[features] WARNING: scaler_std length {len(std)} != feature_dim {len(feats_meta)}"
                )
    except Exception as e:
        print(f"[features] Could not import/compare NUMERIC_FEATURES: {e}")


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect sell feature shards")
    p.add_argument("--dir", required=True, help="Absolute path to sell_vN directory")
    args = p.parse_args()
    version_dir = args.dir
    meta = read_meta(version_dir)
    print("[meta] seq_len=", meta.get("seq_len"),
          "stride=", meta.get("stride"),
          "feature_dim=", meta.get("feature_dim"),
          "num_sequences=", meta.get("num_sequences"))
    summarize_shards(version_dir)
    check_jsonl(version_dir, seq_len=int(meta.get("seq_len", 64)))
    check_scaler_and_features(version_dir)


if __name__ == "__main__":
    main()


