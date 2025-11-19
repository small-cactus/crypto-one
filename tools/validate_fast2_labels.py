#!/usr/bin/env python3
"""
Validate fast2 buy labels by replaying the sell-model decision/ROI on a
small random subset and checking consistency with y_buy labels.

Usage:
  python tools/validate_fast2_labels.py \
    --features-dir E:\\crypto-one\\crypto_one_ft\\features\\sell_v89 \
    --labels-dir   E:\\crypto-one\\crypto_one_ft\\features\\buy_labels_fast2 \
    --samples 100 --device cpu
"""
from __future__ import annotations

import os
import json
import argparse
import random
import numpy as np
import torch


def build_sell_model(sell_path: str, device: torch.device):
    from crypto_one_ft.models.ft_transformer_sell import FTSellModel
    ckpt = torch.load(sell_path, map_location=device)
    state = ckpt.get("state_dict", ckpt)
    d_token = state['enc.num_linear.weight'].shape[0]
    n_layers = max([int(k.split('.')[3]) for k in state.keys() if k.startswith('enc.encoder.layers.')]) + 1
    num_context = int(state['ctx_mlp.0.weight'].shape[1]) if 'ctx_mlp.0.weight' in state else 0
    num_dynamic = int(state['enc.num_linear.weight'].shape[1])
    model = FTSellModel(num_dynamic=num_dynamic, num_context=num_context, d_token=d_token, n_layers=n_layers, seq_len=256).to(device)
    model.load_state_dict(state, strict=False)
    model.eval()
    return model, {"num_dynamic": num_dynamic, "num_context": num_context}


def reconstruct_span_indices(trade_id_arr: np.ndarray, elapsed_arr: np.ndarray, start_index: int, horizon: int):
    tid = trade_id_arr[start_index]
    mask = (trade_id_arr == tid)
    idxs = np.where(mask)[0]
    order = np.argsort(-elapsed_arr[idxs])  # earliest->latest
    idxs = idxs[order]
    # find local position of start_index in idxs
    loc = int(np.where(idxs == start_index)[0][0])
    end_loc = min(len(idxs) - 1, loc + max(1, horizon) - 1)
    return idxs[loc: end_loc + 1]


def assemble_sell_input(sequence_array: np.ndarray, indices: np.ndarray, arch: dict) -> np.ndarray:
    num_dynamic = arch["num_dynamic"]
    num_context = arch["num_context"]
    F = num_dynamic + num_context
    max_T = len(indices)
    x = np.zeros((1, max_T, F), dtype=np.float32)
    # buy context from first row's last elements (context lives at tail)
    first_vec = sequence_array[indices[0]][-1]
    # Dynamic assumed to be at head, context at tail
    for t, idx in enumerate(indices):
        vec = sequence_array[idx][-1]
        row = np.zeros((F,), dtype=np.float32)
        row[:min(num_dynamic, vec.shape[-1])] = vec[:num_dynamic]
        if num_context > 0:
            row[-num_context:] = first_vec[-num_context:]
        x[0, t, :] = row
    return x


def validate_subset(features_dir: str, labels_dir: str, samples: int, device_str: str = 'cpu'):
    device = torch.device(device_str)
    meta = json.load(open(os.path.join(features_dir, 'meta.json'), 'r'))
    seq_dir = os.path.join(features_dir, 'sequences')
    shards = sorted([f for f in os.listdir(seq_dir) if f.startswith('seq_') and f.endswith('.npy')])
    # Assume one shard for fast2
    shard = shards[0]
    tag = shard.split('seq_')[-1].split('.npy')[0]
    seq = np.load(os.path.join(seq_dir, shard), mmap_mode='r')
    trade_id = np.load(os.path.join(seq_dir, f'trade_id_{tag}.npy'), mmap_mode='r')
    elapsed = np.load(os.path.join(seq_dir, f'elapsed_{tag}.npy'), mmap_mode='r')
    y = np.load(os.path.join(labels_dir, f'y_buy_{tag}.npy'), mmap_mode='r')
    # Sell model path
    labels_meta = json.load(open(os.path.join(labels_dir, 'meta.json'), 'r'))
    sell_path = labels_meta.get('sell_model') or os.path.join(features_dir, 'ft_sell.pt')
    margin = float(labels_meta.get('margin', 0.0))
    fees = float(labels_meta.get('fees', 0.0))
    horizon = int(labels_meta.get('horizon', 128))
    model, arch = build_sell_model(sell_path, device)

    N = seq.shape[0]
    rnd = random.Random(123)
    idxs = [rnd.randrange(0, N) for _ in range(min(samples, N))]

    mismatches = 0
    checked = 0
    with torch.no_grad():
        for i in idxs:
            span_idx = reconstruct_span_indices(trade_id, elapsed, i, horizon)
            x = assemble_sell_input(seq, span_idx, arch)
            x_t = torch.tensor(x, dtype=torch.float32, device=device)
            # scan until fire
            fire_rel = -1
            for rel_t in range(x_t.shape[1]):
                p, thr, *_ = model(x_t[:, :rel_t+1, :], elapsed_seconds=None, apply_confirmation=True)
                if (p >= thr).item():
                    fire_rel = rel_t
                    break
            # compute ROI from prices
            price_idx = meta["feature_names"].index('price') if 'price' in meta.get('feature_names', []) else 0
            start_price = float(seq[i][-1, price_idx])
            exit_idx = int(span_idx[fire_rel]) if fire_rel >= 0 else int(span_idx[-1])
            exit_price = float(seq[exit_idx][-1, price_idx])
            roi = (exit_price / start_price) - 1.0 - fees if start_price > 0 and exit_price > 0 else -fees
            y_pred = 1 if roi >= margin else 0
            y_true = int(y[i] > 0.5)
            if y_pred != y_true:
                mismatches += 1
            checked += 1
    rate = mismatches / max(1, checked)
    print(f"[validate] checked={checked} mismatches={mismatches} mismatch_rate={rate:.3f} margin={margin} fees={fees} horizon={horizon}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features-dir', required=True)
    ap.add_argument('--labels-dir', required=True)
    ap.add_argument('--samples', type=int, default=100)
    ap.add_argument('--device', type=str, default='cpu')
    args = ap.parse_args()
    validate_subset(args.features_dir, args.labels_dir, args.samples, args.device)


if __name__ == '__main__':
    main()
