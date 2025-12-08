"""
Shared utilities for 15-minute buy/sell evaluation scripts.

Provides helpers to load feature bundles, construct the updated transformers,
and run batched inference while normalising the output keys across buy/sell
models.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional

from contextlib import redirect_stdout
from io import StringIO

import json
import numpy as np
import pandas as pd
import torch
import os

BUY_PREFIX = "sequence_features_15m_buy"
SELL_PREFIX = "sequence_features_15m_sell"
ATTN_PREFIX_BUY = "attention_weights_15m_buy"
ATTN_PREFIX_SELL = "attention_weights_15m_sell"
META_PREFIX_BUY = "sequence_metadata_15m_buy"
META_PREFIX_SELL = "sequence_metadata_15m_sell"
SETUP_INFO_BUY = Path("setup_vector_info_buy.json")
SETUP_INFO_SELL = Path("setup_vector_info_sell.json")

BUY_MODEL_DEFAULTS = {
    "hidden_dim": 96,
    "num_layers": 5,
    "num_heads": 4,
    "num_groups": 64,
}

SELL_MODEL_DEFAULTS = {
    "hidden_dim": 64,
    "num_layers": 4,
    "num_heads": 4,
    "num_groups": 64,
}


@dataclass
class Bundle:
    mode: str
    X: np.ndarray
    A: np.ndarray
    metadata: pd.DataFrame
    setup_info: Dict[str, object]

    @property
    def quantile_levels(self) -> Iterable[float]:
        if self.mode == "buy":
            return self.setup_info.get("quantile_levels", [0.05, 0.25, 0.5, 0.75])
        return self.setup_info.get("drawdown_quantile_levels", [0.05, 0.25, 0.5, 0.75])

    @property
    def bin_columns(self) -> Iterable[str]:
        return self.setup_info.get("bin_columns", [])

    @property
    def cont_columns(self) -> Iterable[str]:
        return self.setup_info.get("cont_columns", [])


def _load_setup_info(path: Path) -> Dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"Missing setup info json at {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _append_setup_features(bundle: Bundle, setup_info: Dict[str, object]) -> None:
    """
    Append setup features to X.
    - SELL: append bin + cont (both normalised), matching setup_dim = bin+cont.
    - BUY: append only cont (original behavior), bins stay as targets only.
    """
    bin_cols = setup_info.get("bin_columns") or []
    cont_cols = setup_info.get("cont_columns") or []
    mean = setup_info.get("cont_mean")
    std = setup_info.get("cont_std")

    if bundle.mode == "sell":
        use_bin, use_cont = True, True
    else:
        use_bin, use_cont = False, True

    if not cont_cols and (not bin_cols or not use_bin):
        return

    needed = []
    if use_bin:
        needed += bin_cols
    if use_cont:
        needed += cont_cols
    missing = [c for c in needed if c not in bundle.metadata]
    if missing:
        print(f"⚠️  Missing setup columns for {bundle.mode} bundle: {missing} — filling zeros.")
        for col in missing:
            bundle.metadata[col] = 0.0

    bin_vals = (
        bundle.metadata[bin_cols].copy().fillna(0.0).to_numpy(dtype=np.float64)
        if (use_bin and bin_cols)
        else None
    )
    cont_vals = (
        bundle.metadata[cont_cols].copy().fillna(0.0).to_numpy(dtype=np.float64)
        if (use_cont and cont_cols)
        else None
    )

    if cont_vals is not None:
        if mean is None or std is None:
            mean_arr = np.mean(cont_vals, axis=0)
            std_arr = np.std(cont_vals, axis=0)
        else:
            mean_arr = np.asarray(mean, dtype=np.float64)
            std_arr = np.asarray(std, dtype=np.float64)
        std_arr = np.where(np.abs(std_arr) < 1e-6, 1.0, std_arr)
        cont_vals = (cont_vals - mean_arr) / std_arr
        np.clip(cont_vals, -10.0, 10.0, out=cont_vals)

    if bin_vals is not None and cont_vals is not None:
        values = np.concatenate([bin_vals, cont_vals], axis=1)
    elif bin_vals is not None:
        values = bin_vals
    else:
        values = cont_vals

    setup_feat = values[:, None, None, :]
    setup_feat = np.repeat(setup_feat, bundle.X.shape[1], axis=1)
    if bundle.X.shape[2] > 1:
        setup_feat = np.repeat(setup_feat, bundle.X.shape[2], axis=2)
    bundle.X = np.concatenate([bundle.X, setup_feat.astype(bundle.X.dtype)], axis=-1)


def _bundle_paths(mode: str, variant: str = "base") -> tuple[Path, Path, Path, Path]:
    suffix = "_base" if variant == "base" else ""
    if mode == "buy":
        feat = Path(f"{BUY_PREFIX}{suffix}.npy")
        attn = Path(f"{ATTN_PREFIX_BUY}{suffix}.npy")
        meta = Path(f"{META_PREFIX_BUY}{suffix}.parquet")
        setup = SETUP_INFO_BUY
    elif mode == "sell":
        feat = Path(f"{SELL_PREFIX}{suffix}.npy")
        attn = Path(f"{ATTN_PREFIX_SELL}{suffix}.npy")
        meta = Path(f"{META_PREFIX_SELL}{suffix}.parquet")
        setup = SETUP_INFO_SELL
    else:
        raise ValueError(f"Unknown mode '{mode}' (expected 'buy' or 'sell')")
    return feat, attn, meta, setup


def load_bundle(mode: str, variant: str = "base") -> Bundle:
    feat_path, attn_path, meta_path, setup_path = _bundle_paths(mode, variant)

    if not feat_path.exists() or not attn_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Feature bundle missing for mode '{mode}' (expected {feat_path}, {attn_path}, {meta_path})"
        )

    X = np.load(feat_path).astype(np.float32)
    A = np.load(attn_path).astype(np.float32)
    metadata = pd.read_parquet(meta_path)

    if X.ndim == 3:
        X = X[:, :, np.newaxis, :]
    if A.ndim == 2:
        A = A[:, :, np.newaxis]

    if X.ndim != 4 or A.ndim != 3:
        raise ValueError(f"Unexpected tensor shapes for {mode}: X{X.shape}, A{A.shape}")

    setup_info = _load_setup_info(setup_path)
    bundle = Bundle(mode=mode, X=X, A=A, metadata=metadata, setup_info=setup_info)
    _append_setup_features(bundle, setup_info)
    return bundle


def build_model(
    bundle: Bundle,
    device: torch.device,
    checkpoint: Optional[Path] = None,
    *,
    quiet: bool = False,
    log_callback: Optional[Callable[[str], None]] = None,
) -> torch.nn.Module:
    def _emit(message: str) -> None:
        if not message:
            return
        if log_callback is not None:
            log_callback(message)
        elif not quiet:
            print(message)

    mode = bundle.mode
    X = bundle.X
    metadata = bundle.metadata
    quant_levels = list(bundle.quantile_levels)

    if mode == "buy":
        from transformer_model import create_model as factory  # pylint: disable=import-outside-toplevel

        ckpt_path = checkpoint or Path("best_model.pt")
    else:
        from transformer_sell import create_model as factory  # pylint: disable=import-outside-toplevel

        # Prefer the newest 128D checkpoint, but automatically fall back to legacy
        # 64D checkpoints so inference works regardless of which file is present.
        candidate_paths = [
            checkpoint,
            Path("best_model_sell.pt"),
            Path("last_model_sell.pt"),
            Path("best_model_sell_legacy.pt"),
        ]
        ckpt_path = next((p for p in candidate_paths if p is not None and p.exists()), Path("best_model_sell.pt"))
        if ckpt_path != checkpoint and checkpoint is not None and not checkpoint.exists():
            _emit(f"ℹ️  Requested checkpoint {checkpoint} not found; using {ckpt_path.name} instead.")

    target_horizons = sorted(
        {
            int(col.split("_")[1].rstrip("m"))
            for col in metadata.columns
            if col.startswith("return_")
        }
    )

    state = None
    arch_defaults = BUY_MODEL_DEFAULTS if mode == "buy" else SELL_MODEL_DEFAULTS
    arch_config = arch_defaults.copy()
    expected_input_dim = X.shape[-1]
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        if isinstance(state, dict):
            weight = state.get("input_proj.weight")
            if weight is not None:
                expected_input_dim = weight.shape[1]
                arch_config["hidden_dim"] = weight.shape[0]
            # If using grouped-token checkpoint, infer from group_projs and setup_encoder
            if "group_projs.0.weight" in state:
                gp_w = state["group_projs.0.weight"]
                arch_config["hidden_dim"] = int(gp_w.shape[0])
                feature_group_dims = []
                i = 0
                while f"group_projs.{i}.weight" in state:
                    feature_group_dims.append(int(state[f"group_projs.{i}.weight"].shape[1]))
                    i += 1
                setup_dim_state = state.get("setup_encoder.net.0.weight")
                if setup_dim_state is not None and setup_dim_state.ndim >= 2:
                    setup_dim = int(setup_dim_state.shape[1])
                    expected_input_dim = setup_dim + sum(feature_group_dims)
                group_weight = state.get("encoder.group_embeddings.weight")
                if isinstance(group_weight, torch.Tensor):
                    arch_config["num_groups"] = int(group_weight.shape[0])
            layer_indices = []
            for key in state.keys():
                if key.startswith("layers."):
                    parts = key.split(".")
                    if len(parts) > 1 and parts[1].isdigit():
                        layer_indices.append(int(parts[1]))
            if layer_indices:
                arch_config["num_layers"] = max(layer_indices) + 1
            alpha_key = next((k for k in state.keys() if k.endswith("attn.alpha")), None)
            if alpha_key is not None:
                alpha_tensor = state[alpha_key]
                if isinstance(alpha_tensor, torch.Tensor):
                    arch_config["num_heads"] = int(alpha_tensor.shape[0])
            group_weight = state.get("encoder.group_embeddings.weight")
            if isinstance(group_weight, torch.Tensor):
                arch_config["num_groups"] = int(group_weight.shape[0])
    else:
        _emit(f"⚠️  Checkpoint {ckpt_path} not found. Using freshly initialised model.")

    if state is None:
        # fall back to defaults when no checkpoint is available
        arch_config = arch_defaults.copy()

    actual_input_dim = bundle.X.shape[-1]
    if expected_input_dim > actual_input_dim:
        pad = expected_input_dim - bundle.X.shape[-1]
        pad_arr = np.zeros((*bundle.X.shape[:3], pad), dtype=bundle.X.dtype)
        bundle.X = np.concatenate([bundle.X, pad_arr], axis=-1)
        X = bundle.X
    elif expected_input_dim < actual_input_dim and state is not None:
        feature_gap = actual_input_dim - expected_input_dim
        updated = False
        for key, tensor in list(state.items()):
            if not isinstance(tensor, torch.Tensor):
                continue
            if tensor.ndim >= 2 and tensor.shape[-1] == expected_input_dim:
                pad_shape = (*tensor.shape[:-1], feature_gap)
                pad_tensor = torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
                state[key] = torch.cat([tensor, pad_tensor], dim=-1)
                updated = True
        if updated:
            expected_input_dim = actual_input_dim
            _emit(
                f"⚠️  Expanded checkpoint input projection from {expected_input_dim - feature_gap} to {expected_input_dim} features;"
                " newly added features start with zero weights."
            )
        else:
            bundle.X = bundle.X[..., :expected_input_dim]
            X = bundle.X

    _emit(
        f"{mode.upper()} model architecture → hidden_dim={arch_config['hidden_dim']}, "
        f"layers={arch_config['num_layers']}, heads={arch_config['num_heads']}, "
        f"groups={arch_config['num_groups']}"
    )

    seconds = X.shape[2]
    # Allow checkpoint to dictate seconds_per_minute/max_minutes for sell
    if mode == "sell" and isinstance(state, dict):
        sec_emb = state.get("pos_encoding.second_embeddings.weight")
        min_emb = state.get("pos_encoding.minute_embeddings.weight")
        if isinstance(sec_emb, torch.Tensor):
            seconds = int(sec_emb.shape[0])
        if isinstance(min_emb, torch.Tensor):
            arch_config["max_minutes"] = int(min_emb.shape[0])

        # Infer setup/dynamic dims and feature-group dims directly from checkpoint
        setup_dim_state = state.get("setup_encoder.net.0.weight")
        fg_dims = []
        i = 0
        while f"group_projs.{i}.weight" in state:
            fg_dims.append(int(state[f"group_projs.{i}.weight"].shape[1]))
            i += 1
        inferred_setup_dim = int(setup_dim_state.shape[1]) if isinstance(setup_dim_state, torch.Tensor) and setup_dim_state.ndim >= 2 else len(bundle.bin_columns) + len(bundle.cont_columns)
        inferred_dynamic_dim = int(sum(fg_dims)) if fg_dims else max(1, X.shape[-1] - inferred_setup_dim)
        expected_input_dim = inferred_setup_dim + inferred_dynamic_dim

        # Force bundle.X to [dynamic_trim | setup_tail] to match checkpoint
        dyn_full = bundle.X.shape[-1] - inferred_setup_dim
        dyn_trim = bundle.X[..., : inferred_dynamic_dim] if dyn_full >= inferred_dynamic_dim else np.pad(
            bundle.X[..., :dyn_full],
            ((0, 0), (0, 0), (0, 0), (0, inferred_dynamic_dim - dyn_full)),
            mode="constant",
        )
        setup_tail = bundle.X[..., -inferred_setup_dim:] if inferred_setup_dim > 0 else np.empty((*bundle.X.shape[:3], 0), dtype=bundle.X.dtype)
        bundle.X = np.concatenate([dyn_trim, setup_tail], axis=-1)
        X = bundle.X

        # Reorder features: take first dynamic part up to target_dynamic_dim, then last setup_dim as setup.
        actual_setup_dim = inferred_setup_dim
        dynamic_full = bundle.X.shape[-1] - actual_setup_dim
        target_dynamic_dim = inferred_dynamic_dim

        dyn_slice = bundle.X[..., : dynamic_full]
        setup_slice = bundle.X[..., -actual_setup_dim:] if actual_setup_dim > 0 else np.empty((*bundle.X.shape[:3], 0), dtype=bundle.X.dtype)
        dyn_trim = dyn_slice[..., :target_dynamic_dim]
        combined = np.concatenate([dyn_trim, setup_slice], axis=-1)

        # Pad if needed
        if combined.shape[-1] < expected_input_dim:
            pad = expected_input_dim - combined.shape[-1]
            pad_arr = np.zeros((*combined.shape[:3], pad), dtype=combined.dtype)
            combined = np.concatenate([combined, pad_arr], axis=-1)
        bundle.X = combined
        X = bundle.X

    kwargs = dict(
        input_dim=expected_input_dim,
        hidden_dim=arch_config["hidden_dim"],
        num_layers=arch_config["num_layers"],
        num_heads=arch_config["num_heads"],
        num_groups=arch_config["num_groups"],
        hazard_horizon=60,
        roi_horizon=10,
        use_checkpointing=False,
        max_minutes=X.shape[1],
        seconds_per_minute=seconds,
        target_horizons=target_horizons,
        setup_bin_dim=len(bundle.bin_columns),
        setup_cont_dim=len(bundle.cont_columns),
        quantile_levels=quant_levels,
    )
    if mode == "sell":
        # Infer feature-group dims from checkpoint if present
        fg_dims = []
        if isinstance(state, dict):
            i = 0
            while f"group_projs.{i}.weight" in state:
                fg_dims.append(int(state[f"group_projs.{i}.weight"].shape[1]))
                i += 1
        setup_dim = int(len(bundle.bin_columns) + len(bundle.cont_columns))
        if isinstance(state, dict):
            setup_dim_state = state.get("setup_encoder.net.0.weight")
            if isinstance(setup_dim_state, torch.Tensor) and setup_dim_state.ndim >= 2:
                setup_dim = int(setup_dim_state.shape[1])
        dynamic_dim = expected_input_dim - setup_dim
        kwargs["setup_dim"] = setup_dim
        kwargs["dynamic_dim"] = dynamic_dim
        if fg_dims:
            kwargs["feature_group_dims"] = fg_dims
    if quiet:
        buf = StringIO()
        with redirect_stdout(buf):
            model = factory(**kwargs).to(device)
        captured = buf.getvalue().strip()
        if captured:
            for line in captured.splitlines():
                _emit(line)
    else:
        model = factory(**kwargs).to(device)

    if state is not None:
        if isinstance(state, dict):
            model_sd = model.state_dict()

            def _resize_embed(weight: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
                # target_shape: [new_vocab, dim], weight: [old_vocab, dim]
                old_vocab, dim = weight.shape
                new_vocab = target_shape[0]
                if dim != target_shape[1]:
                    return weight  # fallback; let drop logic handle
                if new_vocab == old_vocab:
                    return weight
                if new_vocab < old_vocab:
                    return weight[:new_vocab, :]
                # pad by repeating last row
                pad_rows = new_vocab - old_vocab
                pad = weight[-1:, :].expand(pad_rows, -1)
                return torch.cat([weight, pad], dim=0)

            dropped = []
            for k, v in list(state.items()):
                if k in model_sd and model_sd[k].shape != v.shape:
                    if "pos_encoding.second_embeddings.weight" in k or "pos_encoding.minute_embeddings.weight" in k:
                        resized = _resize_embed(v, model_sd[k].shape)
                        if resized.shape == model_sd[k].shape:
                            state[k] = resized
                            continue
                    dropped.append(k)
                    del state[k]
            if dropped:
                _emit(f"⚠️  Dropped {len(dropped)} incompatible keys (e.g., {dropped[:5]}) before loading {ckpt_path.name}.")
        try:
            missing = model.load_state_dict(state, strict=False)
            if hasattr(missing, "missing_keys") and missing.missing_keys:
                _emit(f"⚠️  Missing {len(missing.missing_keys)} keys when loading {ckpt_path.name}; kept initialised values.")
        except RuntimeError as exc:
            _emit(f"⚠️  Failed to load checkpoint {ckpt_path.name} due to shape mismatch: {exc}. Using fresh weights for {mode} model.")

    model.eval()
    setattr(model, "_arch_summary", arch_config.copy())
    return model


def run_inference(
    mode: str,
    model: torch.nn.Module,
    X: np.ndarray,
    A: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
    progress_fn: Optional[Callable[[int, int], None]] = None,
    dtype: torch.dtype = torch.float32,
    *,
    sell_tp_weight: float = None,
    sell_hazard_weight: float = None,
) -> Dict[str, np.ndarray]:
    logits_key = "roi_entry_confidence" if mode == "buy" else "roi_exit_confidence"

    outputs: Dict[str, list[np.ndarray]] = {
        "logits": [],
        "expected_roi": [],
        "risk_logit": [],
    }
    optional_keys = {
        "setup_bin_logits": "setup_bin_logits",
        "setup_cont": "setup_cont",
        "quantiles": "roi_quantiles",
        "hazard_logits": "hazard_logits_30m",
        "tp_logits": "tp_exit_logits",
        "tp_probs": "tp_exit_probs",
        "exit_probs": "exit_step_probs",
        "hazard_probs": "hazard_probs_30m",
    }

    total = len(X)
    tp_w = float(os.environ.get("SELL_TP_WEIGHT", 0.7)) if sell_tp_weight is None else float(sell_tp_weight)
    hz_w = float(os.environ.get("SELL_HAZARD_WEIGHT", 0.3)) if sell_hazard_weight is None else float(sell_hazard_weight)
    denom = max(tp_w + hz_w, 1e-6)
    tp_w = tp_w / denom
    hz_w = hz_w / denom

    with torch.no_grad():
        for start in range(0, total, batch_size):
            end = min(start + batch_size, len(X))
            seq = torch.from_numpy(X[start:end]).to(device=device, dtype=dtype)
            att = torch.from_numpy(A[start:end]).to(device=device, dtype=dtype)
            out = model(seq, attention_weights=att)
            preds = out["predictions"]

            if mode == "sell":
                base_exit = preds.get(logits_key, preds.get("tp_exit_confidence"))
                base_prob = torch.sigmoid(base_exit).cpu().numpy() if base_exit is not None else np.zeros((len(seq),), dtype=np.float32)

                tp_logit = preds.get("tp_exit_confidence", base_exit)
                tp_prob = torch.sigmoid(tp_logit).cpu().numpy() if tp_logit is not None else base_prob

                if "hazard_probs_30m" in preds:
                    hz_prob = (1.0 - preds["hazard_probs_30m"][:, 0]).cpu().numpy()
                elif "hazard_5m" in preds:
                    hz_prob = preds["hazard_5m"].cpu().numpy()
                else:
                    hz_prob = np.zeros((len(seq),), dtype=np.float32)

                combined = np.clip(tp_w * tp_prob + hz_w * hz_prob, 1e-6, 1 - 1e-6)
                combined_logit = np.log(combined / (1.0 - combined))

                outputs["logits"].append(combined_logit)
                outputs.setdefault("tp_prob", []).append(tp_prob)
                outputs.setdefault("hazard_prob", []).append(hz_prob)
                outputs.setdefault("exit_prob", []).append(base_prob)
                outputs.setdefault("combined_prob", []).append(combined)
            else:
                outputs["logits"].append(preds[logits_key].cpu().numpy())
            outputs["expected_roi"].append(preds["roi_expected_return"].cpu().numpy())
            outputs["risk_logit"].append(preds["roi_risk_probability"].cpu().numpy())

            for out_key, pred_key in optional_keys.items():
                if pred_key in preds:
                    outputs.setdefault(out_key, []).append(preds[pred_key].cpu().numpy())

            if progress_fn is not None:
                progress_fn(end, total)

    result: Dict[str, np.ndarray] = {}
    for key, chunks in outputs.items():
        if not chunks:
            continue
        result[key] = np.concatenate(chunks, axis=0)

    return result


def ensure_device(preferred: Optional[str] = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
