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
import math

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
    "hidden_dim": 32,
    "fine_layers": 2,
    "coarse_layers": 2,
    "num_heads": 2,
    "group_mixer_heads": 2,
    "local_window": 8,
    "patch_size": 5,
    "hazard_horizon": 30,
    "roi_horizon": 10,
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
    feature_group_dims: List[int] = []
    setup_dim = None
    hazard_horizon = arch_config.get("hazard_horizon", 30)
    roi_horizon = arch_config.get("roi_horizon", 10)
    fine_layers = arch_config.get("fine_layers", None)
    coarse_layers = arch_config.get("coarse_layers", None)
    patch_size = arch_config.get("patch_size", 5)
    max_minutes_override = None

    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        if isinstance(state, dict):
            if mode == "buy":
                weight = state.get("input_proj.weight")
                if weight is not None:
                    expected_input_dim = weight.shape[1]
                    arch_config["hidden_dim"] = weight.shape[0]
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
                # SELL: infer grouped-token architecture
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
                fine_idx = [int(k.split(".")[1]) for k in state.keys() if k.startswith("fine_blocks.") and k.split(".")[1].isdigit()]
                coarse_idx = [int(k.split(".")[1]) for k in state.keys() if k.startswith("coarse_blocks.") and k.split(".")[1].isdigit()]
                if fine_idx:
                    fine_layers = max(fine_idx) + 1
                if coarse_idx:
                    coarse_layers = max(coarse_idx) + 1
                hh = state.get("soon_head.hazard_head.4.weight")
                if not isinstance(hh, torch.Tensor):
                    hh = state.get("soon_head.hazard_head.3.weight")
                if isinstance(hh, torch.Tensor):
                    hazard_horizon = int(hh.shape[0])
                rh = state.get("roi_head.exit_timing_head.3.weight")
                if isinstance(rh, torch.Tensor):
                    roi_horizon = max(1, int(rh.shape[0]) - 1)
                min_pos = state.get("minute_pos.emb.weight")
                patch_pos = state.get("patch_pos.emb.weight")
                if isinstance(min_pos, torch.Tensor):
                    max_minutes_override = int(min_pos.shape[0])
                if isinstance(patch_pos, torch.Tensor) and isinstance(min_pos, torch.Tensor):
                    P = int(patch_pos.shape[0])
                    if P > 0 and max_minutes_override:
                        patch_size = max(1, int(math.ceil(max_minutes_override / P)))
                if "input_proj.weight" in state:
                    arch_config["hidden_dim"] = state["input_proj.weight"].shape[0]
    else:
        _emit(f"⚠️  Checkpoint {ckpt_path} not found. Using freshly initialised model.")

    if state is None:
        # fall back to defaults when no checkpoint is available
        arch_config = arch_defaults.copy()

    actual_input_dim = bundle.X.shape[-1]
    # Default setup/dynamic dims if not inferred from checkpoint
    if setup_dim is None:
        setup_dim = int(len(bundle.bin_columns) + len(bundle.cont_columns))
    dynamic_dim = max(1, actual_input_dim - setup_dim)
    if not feature_group_dims:
        feature_group_dims = [1] * dynamic_dim
    expected_input_dim = setup_dim + dynamic_dim

    # Trim/pad bundle to expected_input_dim
    if bundle.X.shape[-1] > expected_input_dim:
        bundle.X = bundle.X[..., :expected_input_dim]
    elif bundle.X.shape[-1] < expected_input_dim:
        pad = expected_input_dim - bundle.X.shape[-1]
        pad_arr = np.zeros((*bundle.X.shape[:3], pad), dtype=bundle.X.dtype)
        bundle.X = np.concatenate([bundle.X, pad_arr], axis=-1)
    X = bundle.X

    if mode == "sell" and max_minutes_override is not None:
        arch_config["max_minutes"] = max_minutes_override

    _emit(
        f"{str(mode).upper()} model architecture → "
        f"hidden_dim={arch_config.get('hidden_dim')} fine_layers={fine_layers} coarse_layers={coarse_layers} "
        f"heads={arch_config.get('num_heads')} gm_heads={arch_config.get('group_mixer_heads')}"
    )

    if mode == "buy":
        kwargs = dict(
            input_dim=expected_input_dim,
            hidden_dim=arch_config["hidden_dim"],
            num_layers=arch_config.get("num_layers", BUY_MODEL_DEFAULTS["num_layers"]),
            num_heads=arch_config.get("num_heads", BUY_MODEL_DEFAULTS["num_heads"]),
            num_groups=arch_config.get("num_groups", BUY_MODEL_DEFAULTS["num_groups"]),
            hazard_horizon=60,
            roi_horizon=10,
            use_checkpointing=False,
            max_minutes=X.shape[1],
            seconds_per_minute=X.shape[2],
            target_horizons=target_horizons,
            setup_bin_dim=len(bundle.bin_columns),
            setup_cont_dim=len(bundle.cont_columns),
            quantile_levels=quant_levels,
        )
    else:
        kwargs = dict(
            input_dim=expected_input_dim,
            hidden_dim=arch_config["hidden_dim"],
            fine_layers=fine_layers or arch_config.get("fine_layers", 2),
            coarse_layers=coarse_layers or arch_config.get("coarse_layers", 2),
            num_heads=arch_config.get("num_heads", 2),
            group_mixer_heads=arch_config.get("group_mixer_heads", arch_config.get("num_heads", 2)),
            local_window=arch_config.get("local_window", 8),
            patch_size=patch_size,
            hazard_horizon=hazard_horizon,
            roi_horizon=roi_horizon,
            use_checkpointing=False,
            max_minutes=X.shape[1],
            precision="fp32",
            setup_dim=setup_dim,
            dynamic_dim=dynamic_dim,
            feature_group_dims=feature_group_dims,
        )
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
        try:
            missing = model.load_state_dict(state, strict=False)
            if missing.missing_keys:
                _emit(f"⚠️  Missing {len(missing.missing_keys)} keys when loading {ckpt_path.name}; kept initialised values.")
        except RuntimeError as exc:
            # Size mismatch (e.g., legacy checkpoints with new grouped-token arch). Fall back to randomly
            # initialised weights so inference can proceed; user should retrain with the new architecture.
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
    sell_exit_weight: float = None,
    sell_rl_weight: float = None,
    # Legacy args kept for CLI backward-compat; mapped to exit weight when provided
    sell_tp_weight: float = None,
    sell_hazard_weight: float = None,
) -> Dict[str, np.ndarray]:
    logits_key = "roi_entry_confidence" if mode == "buy" else "exit_confidence_rl_logit"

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
        "hazard_1m": "hazard_1m",
        "hazard_5m": "hazard_5m",
        "hazard_censor": "hazard_censor",
        "exit_confidence_rl": "exit_confidence_rl",
        "exit_soon_prob": "exit_soon_prob",
        "exit_soon_logit": "exit_soon_logit",
    }

    total = len(X)
    # Resolve weights: prefer new exit/rl weights, fallback to legacy tp/hazard sum
    legacy_sum = 0.0
    if sell_tp_weight is not None:
        legacy_sum += float(sell_tp_weight)
    if sell_hazard_weight is not None:
        legacy_sum += float(sell_hazard_weight)
    exit_w = float(sell_exit_weight) if sell_exit_weight is not None else (legacy_sum if legacy_sum > 0 else 1.0)
    rl_w = float(sell_rl_weight) if sell_rl_weight is not None else 0.0
    denom = max(exit_w + rl_w, 1e-6)
    exit_w = exit_w / denom
    rl_w = rl_w / denom

    with torch.no_grad():
        for start in range(0, total, batch_size):
            end = min(start + batch_size, len(X))
            seq = torch.from_numpy(X[start:end]).to(device=device, dtype=dtype)
            att = torch.from_numpy(A[start:end]).to(device=device, dtype=dtype)
            out = model(seq, attention_weights=att)
            preds = out["predictions"]

            # ---- Compatibility for new "soon" head outputs ----
            # Derive hazard-style keys if missing (needed by evaluation & RL pipelines)
            if "hazard_probs_30m" not in preds:
                et = preds.get("event_time_probs")
                cp = preds.get("censor_prob")
                hz = preds.get("hazard")
                if et is not None and cp is not None:
                    preds["hazard_probs_30m"] = torch.cat([cp.unsqueeze(1), et], dim=1)
                elif hz is not None and cp is not None:
                    h = hz.clamp(1e-6, 1.0 - 1e-6)
                    one_minus = (1.0 - h).clamp(1e-6, 1.0)
                    survival = torch.cumprod(
                        torch.cat(
                            [torch.ones((h.shape[0], 1), device=h.device, dtype=h.dtype), one_minus[:, :-1]],
                            dim=1,
                        ),
                        dim=1,
                    )
                    p_time = h * survival
                    preds["hazard_probs_30m"] = torch.cat([cp.unsqueeze(1), p_time], dim=1)

            # Map small-horizon conveniences
            if "hazard_1m" not in preds:
                et = preds.get("event_time_probs")
                if et is not None and et.shape[1] >= 1:
                    preds["hazard_1m"] = et[:, 0]
                elif "hazard_probs_30m" in preds and preds["hazard_probs_30m"].shape[1] >= 2:
                    preds["hazard_1m"] = preds["hazard_probs_30m"][:, 1]
            if "hazard_5m" not in preds:
                et = preds.get("event_time_probs")
                if et is not None and et.shape[1] >= 5:
                    preds["hazard_5m"] = et[:, :5].sum(dim=1)
                elif "hazard_probs_30m" in preds and preds["hazard_probs_30m"].shape[1] >= 6:
                    preds["hazard_5m"] = preds["hazard_probs_30m"][:, 1:6].sum(dim=1)
            if "hazard_censor" not in preds and "hazard_probs_30m" in preds:
                preds["hazard_censor"] = preds["hazard_probs_30m"][:, 0]

            if mode == "sell":
                # Two heads exist on the sell model:
                #   - primary exit head → exit_confidence (logit of P(exit within window))
                #   - RL head          → exit_confidence_rl_logit
                # Historically we mistakenly fed the RL head into both paths, making the
                # “hazard/exit” confidence identical to the RL confidence. Prefer the
                # dedicated exit head when present, and only fall back to the RL logit
                # when the exit head is missing (legacy checkpoints).
                rl_logit = preds.get("exit_confidence_rl_logit")
                rl_prob = torch.sigmoid(rl_logit).cpu().numpy() if rl_logit is not None else np.zeros((len(seq),), dtype=np.float32)

                exit_logit = None
                exit_prob_tensor = None
                if "exit_confidence" in preds:
                    exit_logit = preds["exit_confidence"]
                elif "exit_confidence_logit" in preds:
                    exit_logit = preds["exit_confidence_logit"]
                elif "exit_soon_logit" in preds:
                    exit_logit = preds["exit_soon_logit"]
                elif "exit_soon_prob" in preds:
                    exit_prob_tensor = preds["exit_soon_prob"]
                elif "hazard_5m" in preds:
                    exit_prob_tensor = preds["hazard_5m"]
                elif "hazard_probs_30m" in preds:
                    exit_prob_tensor = 1.0 - preds["hazard_probs_30m"][:, 0]

                if exit_prob_tensor is None:
                    if exit_logit is not None:
                        exit_prob_tensor = torch.sigmoid(exit_logit)
                    elif rl_logit is not None:
                        exit_prob_tensor = torch.sigmoid(rl_logit)
                    else:
                        exit_prob_tensor = torch.zeros(len(seq), device=device, dtype=dtype)

                exit_prob = torch.clamp(exit_prob_tensor, 1e-6, 1 - 1e-6).cpu().numpy()
                combined = np.clip(exit_w * exit_prob + rl_w * rl_prob, 1e-6, 1 - 1e-6)
                combined_logit = np.log(combined / (1.0 - combined))

                outputs["logits"].append(combined_logit)
                outputs.setdefault("exit_prob", []).append(exit_prob)
                outputs.setdefault("rl_prob", []).append(rl_prob)
                outputs.setdefault("hazard_prob", []).append(exit_prob)  # compatibility for downstream code
                outputs.setdefault("combined_prob", []).append(combined)
                if exit_logit is not None:
                    outputs.setdefault("exit_logit", []).append(exit_logit.detach().cpu().numpy())
            else:
                outputs["logits"].append(preds[logits_key].cpu().numpy())

            expected_roi = preds.get("roi_expected_return")
            if expected_roi is None:
                expected_roi = torch.zeros(len(seq), device=device, dtype=dtype)
            outputs["expected_roi"].append(expected_roi.cpu().numpy())

            risk_logit = preds.get("roi_risk_probability")
            if risk_logit is None:
                risk_logit = torch.zeros(len(seq), device=device, dtype=dtype)
            outputs["risk_logit"].append(risk_logit.cpu().numpy())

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
