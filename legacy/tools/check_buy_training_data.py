#!/usr/bin/env python3
"""
Quick integrity checker for buy-model training data.

It verifies that features and labels align per-shard, reports positive rate,
scans for NaNs/Infs, and flags if the feature set looks like a sell-style
sequence (i.e., includes many buy_* context columns) instead of pure dynamic
buy features.

Usage (examples):
  python tools/check_buy_training_data.py \
    --features-dir E:\\crypto-one\\crypto_one_ft\\features\\sell_v89 \
    --labels-dir   E:\\crypto-one\\crypto_one_ft\\features\\buy_labels_fast2 \
    --max-rows 5000

  python tools/check_buy_training_data.py \
    --features-dir E:\\crypto-one\\crypto_one_ft\\features\\buy_v24 \
    --labels-dir   E:\\crypto-one\\crypto_one_ft\\features\\buy_labels_fast2

Exit code is 0 on success, non-zero on critical alignment failures.
"""
from __future__ import annotations

import os
import sys
import json
import argparse
import numpy as np


def load_meta_features(features_dir: str):
    meta_path = os.path.join(features_dir, "meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"meta.json not found in {features_dir}")
    meta = json.load(open(meta_path, "r"))
    seq_dir = os.path.join(features_dir, "sequences")
    shards = sorted([f for f in os.listdir(seq_dir) if f.startswith("seq_") and f.endswith('.npy')])
    if not shards:
        raise RuntimeError(f"No seq_*.npy found under {seq_dir}")
    return meta, seq_dir, shards


def check_alignment(features_dir: str, labels_dir: str, max_rows: int | None):
    meta, seq_dir, shards = load_meta_features(features_dir)
    fnames = meta.get("feature_names", [])
    print(f"[meta] features_dim={meta.get('feature_dim', 'n/a')} seq_len={meta.get('seq_len', 'n/a')} stride={meta.get('stride', 'n/a')} num_sequences={meta.get('num_sequences', 'n/a')}")
    print(f"[meta] feature_names[0:10]={fnames[:10]}")
    has_buy_ctx = any(n.startswith('buy_') for n in fnames)
    if has_buy_ctx:
        print("[warn] Feature set includes buy_* context columns; this looks like a SELL-style sequence set (dynamic+context), not a pure BUY dynamic set.")
    else:
        print("[info] Feature set appears to be dynamic-only (no buy_* context columns detected).")

    sizes_feat = []
    sizes_lbl = []
    pos_total = 0
    n_total = 0
    nan_counts = None
    inf_counts = None
    feature_dim = None
    checked = 0
    for f in shards:
        tag = f.split('seq_')[-1].split('.npy')[0]
        seq_path = os.path.join(seq_dir, f)
        y_path = os.path.join(labels_dir, f"y_buy_{tag}.npy")
        if not os.path.exists(y_path):
            print(f"[fail] Missing labels for shard {tag}: {y_path}")
            return 2
        x = np.load(seq_path, mmap_mode='r')
        y = np.load(y_path, mmap_mode='r')
        sizes_feat.append(int(x.shape[0]))
        sizes_lbl.append(int(y.shape[0]))
        if x.shape[0] != y.shape[0]:
            print(f"[fail] Size mismatch shard {tag}: X={x.shape[0]} vs y={y.shape[0]}")
            return 3
        # accumulate pos rate
        y_chunk = y
        if max_rows:
            y_chunk = y[: int(max_rows)]
        pos_total += float(np.sum(y_chunk > 0.5))
        n_total += float(y_chunk.shape[0])
        # NaN/Inf scan on features (limited rows for speed)
        rows = x[: int(min(max_rows or x.shape[0], x.shape[0]))]
        # If meta feature_dim provided, trust it; otherwise from array
        if feature_dim is None:
            feature_dim = int(rows.shape[-1])
            nan_counts = np.zeros((feature_dim,), dtype=np.int64)
            inf_counts = np.zeros((feature_dim,), dtype=np.int64)
        # compute per-feature counts at t=0 and last step (quick proxy)
        for step_idx in (0, rows.shape[1] - 1):
            slice2d = rows[:, step_idx, :]
            nan_counts += np.sum(np.isnan(slice2d), axis=0)
            inf_counts += np.sum(~np.isfinite(slice2d), axis=0)
        checked += 1
        # Only scan a few shards if many exist
        if checked >= 3:
            break

    print(f"[ok] All checked shards align: total_shards={len(shards)} sizes_match={sizes_feat[:3]} vs {sizes_lbl[:3]}")
    pos_rate = (pos_total / max(1.0, n_total)) if n_total > 0 else float('nan')
    print(f"[labels] pos_rate (first {int(n_total)} rows across first shards) = {pos_rate:.4f}")
    if nan_counts is not None:
        nan_any = int(np.sum(nan_counts > 0))
        inf_any = int(np.sum(inf_counts > 0))
        print(f"[features] feature_dim={feature_dim} NaN_cols={nan_any} Inf_cols={inf_any}")
        if nan_any or inf_any:
            bad = [i for i in range(feature_dim) if nan_counts[i] > 0 or inf_counts[i] > 0]
            names = [fnames[i] if i < len(fnames) else f"col{i}" for i in bad]
            print(f"[warn] Non-finite values detected in columns: {names[:10]}{'...' if len(names)>10 else ''}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Inspect buy training features+labels alignment and sanity.")
    ap.add_argument('--features-dir', required=True)
    ap.add_argument('--labels-dir', required=True)
    ap.add_argument('--max-rows', type=int, default=5000)
    args = ap.parse_args()

    rc = check_alignment(args.features_dir, args.labels_dir, args.max_rows)
    if rc != 0:
        sys.exit(rc)


if __name__ == '__main__':
    main()
