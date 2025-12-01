#!/usr/bin/env python3
"""Utility to sweep the predictive intraday forecaster across a dataset.

This module trains (or loads) the lightweight ridge forecaster defined in
``predictive_features/main_predictive.py`` and emits the eight engineered
features described in ``predictive_features/HOW_TO.md`` for every candle in a
historical dataframe.  The resulting features are point-in-time aligned and can
be appended to the existing 15‑minute feature tensors before training.

Example
-------
>>> generator = PredictiveFeatureGenerator()
>>> enriched_df, artifacts = generator.generate(candles_df)
>>> enriched_df.columns[-8:]
Index([
    'feat_pred_regime_bias', 'feat_pred_volatility_context',
    'feat_pred_inverse_time_to_low', 'feat_pred_inverse_time_to_peak',
    'feat_pred_low_band_z', 'feat_pred_peak_band_z',
    'feat_pred_confidence', 'feat_pred_stability_delta'
], dtype='object')

The ``artifacts`` object contains the trained weights and statistics and can be
persisted for live inference in a follow-up change.
"""

from __future__ import annotations

import logging
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import main_predictive as mp

LOGGER = logging.getLogger(__name__)

DEFAULT_EVAL_FRACTIONS: Tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)

PREDICTIVE_COLUMNS: Tuple[str, ...] = (
    "feat_pred_regime_bias",
    "feat_pred_volatility_context",
    "feat_pred_inverse_time_to_low",
    "feat_pred_inverse_time_to_peak",
    "feat_pred_low_band_z",
    "feat_pred_peak_band_z",
    "feat_pred_confidence",
    "feat_pred_stability_delta",
)


@dataclass
class PredictiveArtifacts:
    """Container for trained ridge weights and calibration metadata."""

    eval_fractions: Sequence[float]
    feature_stats: List[Tuple[float, float]]
    weights_low: List[float]
    resid_std_low: float
    band_k_low: float
    width_scales_low: Dict[float, float]
    regime_width_scales_low: Dict[str, float]
    train_buckets_low: Dict[float, Dict]
    weights_reb: List[float]
    resid_std_reb: float
    band_k_reb: float
    width_scales_reb: Dict[float, float]
    regime_priors: Dict[str, Dict]
    calib_w: List[float]


class RunningDropStats:
    """Rolling mean/std tracker for drop/rebound percentages (point-in-time safe)."""

    def __init__(self) -> None:
        self._drop: List[float] = []
        self._reb: List[float] = []

    def update(self, candles: List[Dict]) -> None:
        if not candles:
            return
        try:
            open_, high, low = mp.summarize_day_ohlc(candles)
            close = candles[-1]["close"]
        except ValueError:
            return
        if open_ > 0 and low > 0:
            self._drop.append(max(0.0, (open_ - low) / open_))
            self._reb.append(max(0.0, (close - low) / low))

    def stats(self) -> Tuple[float, float, float, float]:
        def _mean_std(values: List[float], default_mean: float) -> Tuple[float, float]:
            if not values:
                return default_mean, default_mean * 0.5
            mean = float(np.mean(values))
            std = float(np.std(values))
            return mean, std

        drop_mean, drop_std = _mean_std(self._drop, 0.02)
        reb_mean, reb_std = _mean_std(self._reb, 0.015)
        drop_std = max(drop_std, 1e-4)
        reb_std = max(reb_std, 1e-4)
        return drop_mean, drop_std, reb_mean, reb_std


class PredictiveFeatureGenerator:
    """High-level orchestrator to append predictive features to a dataframe."""

    def __init__(
        self,
        eval_fractions: Sequence[float] = DEFAULT_EVAL_FRACTIONS,
        lambda_grid: Sequence[float] = (0.0, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0),
        min_days: int = 4,
        min_samples: int = 30,
        dataset_path: Optional[str] = None,
        product_id: str = "SOL-USD",
        model_cache_dir: Optional[str] = None,
        history_limit: Optional[int] = None,
        allow_training: bool = True,
        cache_size: int = 4,
    ) -> None:
        self.eval_fractions = tuple(sorted(set(eval_fractions)))
        self.lambda_grid = tuple(lambda_grid)
        self.min_days = min_days
        self.min_samples = min_samples
        self.dataset_path = dataset_path
        self.product_id = product_id
        default_cache = Path(__file__).resolve().parent / "model_cache"
        self.model_cache_dir = model_cache_dir or str(default_cache)
        self.history_limit = history_limit
        self.allow_training = allow_training
        self.cache_size = cache_size
        self._artifact_cache: Dict[Tuple[int, int, int], PredictiveArtifacts] = {}
        self._persisted_artifacts: Optional[PredictiveArtifacts] = None
        self._persisted_key: Optional[Tuple[int, int]] = None

    def generate(
        self,
        candles_df: pd.DataFrame,
        *,
        product_id: str = "SOL-USD",
    ) -> Tuple[pd.DataFrame, Optional[PredictiveArtifacts]]:
        """Return dataframe with predictive feature columns appended.

        Parameters
        ----------
        candles_df: pd.DataFrame
            Prepared 15m dataframe (output of ``prepare_new_kline_dataframe``).
        product_id: str
            Currently unused but kept for parity with future per-asset caches.
        """

        if candles_df.empty:
            enriched = self._ensure_columns(candles_df.copy())
            return enriched, None

        base = candles_df.copy()
        if "timestamp_sec" not in base.columns:
            if "timestamp" not in base.columns:
                raise ValueError("Dataframe must include 'timestamp' column")
            base["timestamp_sec"] = (pd.to_datetime(base["timestamp"], utc=True).view("int64") // 1_000_000_000)

        candle_dicts = self._dataframe_to_candles(base)
        if len(candle_dicts) < self.min_days * 96:
            LOGGER.warning("Predictive features skipped: insufficient candles (%s rows)", len(candle_dicts))
            enriched = self._ensure_columns(base)
            return enriched, None

        by_day = mp.group_candles_by_day(candle_dicts)
        if len(by_day) < self.min_days:
            LOGGER.warning("Predictive features skipped: need >=%s days (got %s)", self.min_days, len(by_day))
            enriched = self._ensure_columns(base)
            return enriched, None

        day_ctx = mp.build_day_context(by_day)
        artifacts = self._persisted_artifacts or self._load_persisted_artifacts()
        key = self._fingerprint_dataframe(base)
        if artifacts is None:
            artifacts = self._artifact_cache.get(key)
        if artifacts is None:
            artifacts = self._train_artifacts(by_day, day_ctx)
            if artifacts is not None:
                self._store_artifacts(key, artifacts)
                if not self._persisted_artifacts and self.dataset_path:
                    self._persist_artifacts(artifacts)
        if artifacts is None:
            enriched = self._ensure_columns(base)
            return enriched, None

        feature_records = self._sweep_dataset(by_day, day_ctx, artifacts)
        feature_df = pd.DataFrame(feature_records)
        if feature_df.empty:
            LOGGER.warning("Predictive sweep produced no records; filling zeros")
            enriched = self._ensure_columns(base)
            return enriched, artifacts

        feature_df.set_index("timestamp_sec", inplace=True)
        merged = base.join(feature_df, on="timestamp_sec", how="left")
        merged = self._ensure_columns(merged)
        return merged, artifacts

    # ------------------------------------------------------------------
    # Training helpers
    # ------------------------------------------------------------------
    def _train_artifacts(
        self,
        by_day: Dict,
        day_ctx: Dict,
    ) -> Optional[PredictiveArtifacts]:
        samples = mp.build_ml_samples(by_day, list(self.eval_fractions), day_ctx)
        samples = self._drop_nonfinite_samples(samples)
        if len(samples) < self.min_samples:
            LOGGER.warning(
                "Predictive features skipped: insufficient ML samples (%s < %s)",
                len(samples),
                self.min_samples,
            )
            return None

        random.seed(0)
        days = sorted({s["day"] for s in samples})
        split_idx = max(1, int(len(days) * 0.8))
        train_days = set(days[:split_idx])
        val_days = set(days[split_idx:]) or train_days

        train_samples = [s for s in samples if s["day"] in train_days]
        val_samples = [s for s in samples if s["day"] in val_days]
        train_samples = self._drop_nonfinite_samples(train_samples)
        val_samples = self._drop_nonfinite_samples(val_samples)
        train_samples_aug = train_samples + mp.augment_samples(train_samples, factor=5, eps=0.02)
        train_samples_aug = self._drop_nonfinite_samples(train_samples_aug)

        if len(train_samples) < self.min_samples or len(val_samples) == 0:
            LOGGER.warning(
                "Predictive features skipped: insufficient clean samples after filtering (train=%s, val=%s)",
                len(train_samples),
                len(val_samples),
            )
            return None

        feature_stats = mp.compute_feature_stats(train_samples)
        train_low = mp.normalize_samples(mp.remap_target(train_samples_aug, "target"), feature_stats)
        val_low = mp.normalize_samples(mp.remap_target(val_samples, "target"), feature_stats)
        train_reb = mp.normalize_samples(mp.remap_target(train_samples_aug, "target_rebound_h"), feature_stats)
        val_reb = mp.normalize_samples(mp.remap_target(val_samples, "target_rebound_h"), feature_stats)

        if not train_low or not train_reb:
            LOGGER.warning("Predictive features skipped: ridge training sets empty")
            return None

        weights_low, resid_std_low, _, band_k_low = mp.fit_linear_model_ridge(
            train_low,
            val_low,
            list(self.lambda_grid),
        )
        weights_reb, resid_std_reb, _, band_k_reb = mp.fit_linear_model_ridge(
            train_reb,
            val_reb,
            list(self.lambda_grid),
        )
        if not weights_low or not weights_reb:
            LOGGER.warning("Predictive features skipped: ridge fit failed")
            return None

        train_buckets_low = mp.bucket_hit_stats(train_low, weights_low, resid_std_low, band_k_low)
        base_half_width_low = band_k_low * resid_std_low
        width_scales_low = mp.derive_width_scales(train_buckets_low, base_half_width_low)
        if width_scales_low:
            train_buckets_low = mp.bucket_hit_stats(
                train_low,
                weights_low,
                resid_std_low,
                band_k_low,
                width_scales_low,
            )

        train_records_low = mp.evaluate_samples(
            train_low,
            weights_low,
            resid_std_low,
            band_k_low,
            train_buckets_low,
            day_ctx,
            width_scales_low,
        )
        val_records_low = mp.evaluate_samples(
            val_low,
            weights_low,
            resid_std_low,
            band_k_low,
            train_buckets_low,
            day_ctx,
            width_scales_low,
        )
        regime_width_scales_low = mp.derive_regime_width_scales(
            train_records_low + val_records_low,
            base_half_width_low,
        )
        if regime_width_scales_low:
            train_buckets_low = mp.bucket_hit_stats(
                train_low,
                weights_low,
                resid_std_low,
                band_k_low,
                width_scales_low,
                regime_width_scales_low,
            )

        train_buckets_reb = mp.bucket_hit_stats(train_reb, weights_reb, resid_std_reb, band_k_reb)
        width_scales_reb = mp.derive_width_scales(
            train_buckets_reb,
            band_k_reb * resid_std_reb,
        )
        if width_scales_reb:
            train_buckets_reb = mp.bucket_hit_stats(
                train_reb,
                weights_reb,
                resid_std_reb,
                band_k_reb,
                width_scales_reb,
            )

        training_records = train_records_low + val_records_low
        regime_priors = mp.build_regime_priors(training_records)
        mp.attach_regime_priors(training_records, regime_priors)
        calib_w = mp.calibrate_hit_probability(training_records)

        return PredictiveArtifacts(
            eval_fractions=self.eval_fractions,
            feature_stats=feature_stats,
            weights_low=weights_low,
            resid_std_low=resid_std_low,
            band_k_low=band_k_low,
            width_scales_low=width_scales_low,
            regime_width_scales_low=regime_width_scales_low,
            train_buckets_low=train_buckets_low,
            weights_reb=weights_reb,
            resid_std_reb=resid_std_reb,
            band_k_reb=band_k_reb,
            width_scales_reb=width_scales_reb,
            regime_priors=regime_priors,
            calib_w=calib_w,
        )

    # ------------------------------------------------------------------
    # Feature sweep helpers
    # ------------------------------------------------------------------
    def _sweep_dataset(
        self,
        by_day: Dict,
        day_ctx: Dict,
        artifacts: PredictiveArtifacts,
    ) -> List[Dict]:
        day_keys = sorted(by_day.keys())
        drop_tracker = RunningDropStats()
        low_mid_history: Dict[int, float] = {}
        records: List[Dict] = []

        for idx, day in enumerate(day_keys):
            candles = by_day[day]
            if idx == 0:
                drop_tracker.update(candles)
                continue
            ref_candidates = day_keys[:idx]
            try:
                _, ref_candles = mp.pick_reference_day_from_candidates(by_day, ref_candidates)
            except RuntimeError:
                drop_tracker.update(candles)
                continue
            ref_stats = mp.summarize_day_stats(ref_candles)
            hist_ctx = {d: v for d, v in day_ctx.items() if d < day}
            drop_mean, drop_std, reb_mean, reb_std = drop_tracker.stats()
            total_len = len(candles)
            for cut in range(1, total_len + 1):
                partial = candles[:cut]
                if len(partial) < 4:
                    continue
                feature_row = self._compute_features_for_partial(
                    partial,
                    ref_stats,
                    total_len,
                    hist_ctx,
                    day,
                    drop_mean,
                    drop_std,
                    reb_mean,
                    reb_std,
                    artifacts,
                    low_mid_history,
                )
                if feature_row:
                    records.append(feature_row)
            drop_tracker.update(candles)

        return records

    def _compute_features_for_partial(
        self,
        partial: List[Dict],
        ref_stats: Dict,
        total_len: int,
        hist_ctx: Dict,
        day,
        drop_mean: float,
        drop_std: float,
        reb_mean: float,
        reb_std: float,
        artifacts: PredictiveArtifacts,
        low_mid_history: Dict[int, float],
    ) -> Optional[Dict]:
        eval_fraction = len(partial) / max(1, total_len)
        current = partial[-1]
        timestamp_sec = int(current["time"])
        now_dt = current["dt"]
        partial_ctx = mp.classify_partial_day(partial, hist_ctx, exclude_day=day)
        regime = partial_ctx.get("regime", "unknown")
        feats_raw = mp.build_features(ref_stats, partial, eval_fraction, total_len=total_len, partial_ctx=partial_ctx)
        feats_norm = mp.normalize_features(feats_raw, artifacts.feature_stats)

        try:
            pred_center_low = mp.dot(artifacts.weights_low, [1.0] + feats_norm)
            width_scale = mp.lookup_width_scale(artifacts.width_scales_low, eval_fraction)
            regime_scale = mp.lookup_regime_scale(artifacts.regime_width_scales_low, regime)
            half_width_low = artifacts.band_k_low * artifacts.resid_std_low * width_scale * regime_scale
            pred_center_reb = mp.dot(artifacts.weights_reb, [1.0] + feats_norm)
            half_width_reb = artifacts.band_k_reb * artifacts.resid_std_reb * mp.lookup_width_scale(
                artifacts.width_scales_reb,
                eval_fraction,
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("Predictive feature calc failed at %s: %s", now_dt, exc)
            return None

        bucket_rate = self._lookup_bucket_rate(artifacts.train_buckets_low, eval_fraction)
        regime_hit = artifacts.regime_priors.get(regime, {}).get(
            "hit_rate",
            artifacts.regime_priors.get("__overall__", {}).get("hit_rate", 0.0),
        )
        calibration_record = {
            "pred_conf_raw": 1.0 / (half_width_low + 1e-6) if half_width_low > 0 else 0.0,
            "eval_fraction": eval_fraction,
            "half_width": half_width_low,
            "vol_code": mp.regime_code(partial_ctx.get("vol_regime", "medium")),
            "day_type_code": mp.day_type_code(partial_ctx.get("day_type", "range")),
            "bucket_hit_rate": bucket_rate,
            "regime_hit_rate": regime_hit,
            "regime": regime,
        }
        if artifacts.calib_w:
            p_hit_raw = mp.apply_calibration(artifacts.calib_w, calibration_record)
        else:
            p_hit_raw = bucket_rate
        p_hit = mp.apply_probability_guards(p_hit_raw, calibration_record, artifacts.regime_priors)
        price_now = current["close"]

        low_pct_min = max(0.0, drop_mean - drop_std)
        low_pct_max = max(low_pct_min, drop_mean + drop_std)
        low_price_min = price_now * (1.0 - low_pct_max)
        low_price_max = price_now * (1.0 - low_pct_min)
        low_price_mid = 0.5 * (low_price_min + low_price_max)

        reb_pct_min = max(0.0, reb_mean - reb_std)
        reb_pct_max = max(reb_pct_min, reb_mean + reb_std)
        peak_price_min = low_price_mid * (1.0 + reb_pct_min)
        peak_price_max = low_price_mid * (1.0 + reb_pct_max)

        prev_mid = low_mid_history.get(timestamp_sec - 16 * 900)
        if prev_mid is None:
            stability_delta = 0.0
        else:
            pct_change = abs(low_price_mid - prev_mid) / max(price_now, 1e-6)
            stability_delta = min(5.0, max(0.0, pct_change * 100.0))
        low_mid_history[timestamp_sec] = low_price_mid

        inv_time_low = 1.0 / (1.0 + abs(pred_center_low))
        peak_center_rel = pred_center_low + pred_center_reb
        inv_time_peak = 1.0 / (1.0 + abs(peak_center_rel))

        low_band_z = self._band_z_score(price_now, low_price_min, low_price_max)
        peak_band_z = self._band_z_score(price_now, peak_price_min, peak_price_max)

        return {
            "timestamp_sec": timestamp_sec,
            PREDICTIVE_COLUMNS[0]: self._regime_bias(partial_ctx.get("day_type")),
            PREDICTIVE_COLUMNS[1]: float(np.clip(partial_ctx.get("vol_percentile", 0.5), 0.0, 1.0)),
            PREDICTIVE_COLUMNS[2]: inv_time_low,
            PREDICTIVE_COLUMNS[3]: inv_time_peak,
            PREDICTIVE_COLUMNS[4]: low_band_z,
            PREDICTIVE_COLUMNS[5]: peak_band_z,
            PREDICTIVE_COLUMNS[6]: max(0.0, min(1.0, p_hit if not math.isnan(p_hit) else 0.0)),
            PREDICTIVE_COLUMNS[7]: stability_delta,
        }

    # ------------------------------------------------------------------
    # Utility helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _lookup_bucket_rate(buckets: Dict[float, Dict], frac: float) -> float:
        if not buckets:
            return 0.0
        if frac in buckets:
            return buckets[frac].get("hit_rate", 0.0)
        closest = min(buckets.keys(), key=lambda f: abs(f - frac))
        return buckets.get(closest, {}).get("hit_rate", 0.0)

    @staticmethod
    def _regime_bias(day_type: Optional[str]) -> float:
        if not day_type:
            return 0.0
        if day_type.startswith("trend_up"):
            return 1.0
        if day_type.startswith("trend_down"):
            return -1.0
        if "range_high" in day_type:
            return 0.2
        if "range_low" in day_type:
            return -0.2
        return 0.0

    @staticmethod
    def _band_z_score(price_now: float, band_min: float, band_max: float) -> float:
        if not math.isfinite(price_now) or not math.isfinite(band_min) or not math.isfinite(band_max):
            return 0.0
        center = 0.5 * (band_min + band_max)
        radius = max(1e-8, 0.5 * (band_max - band_min))
        return (price_now - center) / radius

    @staticmethod
    def _drop_nonfinite_samples(samples: List[Dict]) -> List[Dict]:
        """Remove any sample whose features or targets contain non-finite values."""
        cleaned: List[Dict] = []
        dropped = 0
        for s in samples:
            feats = s.get("features")
            tgt = s.get("target")
            tgt_reb = s.get("target_rebound_h")
            if feats is None or tgt is None:
                dropped += 1
                continue
            if (not np.isfinite(tgt)) or (tgt_reb is not None and not np.isfinite(tgt_reb)):
                dropped += 1
                continue
            if any((not np.isfinite(f)) for f in feats):
                dropped += 1
                continue
            cleaned.append(s)
        if dropped and hasattr(LOGGER, "warning"):
            LOGGER.warning("Filtered %s non-finite ridge samples (kept %s)", dropped, len(cleaned))
        return cleaned

    @staticmethod
    def _dataframe_to_candles(df: pd.DataFrame) -> List[Dict]:
        rows: List[List[float]] = []
        timestamps = pd.to_datetime(df["timestamp"], utc=True)
        open_raw = df.get("open_raw", df["open"])
        high_raw = df.get("high_raw", df["high"])
        low_raw = df.get("low_raw", df["low"])
        close_raw = df.get("close_raw", df["close"])
        volume = df["volume"]
        for ts, low, high, open_, close, vol in zip(
            timestamps.view("int64") // 1_000_000_000,
            low_raw.astype(float),
            high_raw.astype(float),
            open_raw.astype(float),
            close_raw.astype(float),
            volume.astype(float),
        ):
            rows.append([int(ts), float(low), float(high), float(open_), float(close), float(vol)])
        return mp.candle_list_to_dicts(rows)

    @staticmethod
    def _ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
        for col in PREDICTIVE_COLUMNS:
            if col not in df.columns:
                df[col] = 0.0
        cols = list(PREDICTIVE_COLUMNS)
        df[cols] = df[cols].fillna(0.0).astype(np.float32)
        return df

    def _fingerprint_dataframe(self, df: pd.DataFrame) -> Tuple[int, int, int]:
        if df.empty:
            return (0, 0, 0)
        ts = df.get("timestamp_sec")
        if ts is None:
            ts = (pd.to_datetime(df["timestamp"], utc=True).view("int64") // 1_000_000_000)
        first = int(ts.iloc[0])
        last = int(ts.iloc[-1])
        return (len(df), first, last)

    def _store_artifacts(self, key: Tuple[int, int, int], artifacts: PredictiveArtifacts) -> None:
        if self.cache_size <= 0:
            return
        if key in self._artifact_cache:
            self._artifact_cache[key] = artifacts
            return
        if len(self._artifact_cache) >= self.cache_size:
            oldest_key = next(iter(self._artifact_cache))
            self._artifact_cache.pop(oldest_key, None)
        self._artifact_cache[key] = artifacts

    def _load_persisted_artifacts(self) -> Optional[PredictiveArtifacts]:
        if not self.dataset_path:
            return None
        dataset_fp = mp._dataset_fingerprint(self.dataset_path)
        if dataset_fp is None:
            return None
        cache_path = mp._model_cache_path(self.product_id, dataset_fp, self.model_cache_dir)
        payload = mp._load_model_cache(cache_path, dataset_fp, list(self.eval_fractions))
        if payload is None and self.allow_training:
            try:
                mp.compute_forecast_payload(
                    list(self.eval_fractions),
                    target_product=self.product_id,
                    train_product=self.product_id,
                    dataset_path=self.dataset_path,
                    history_limit=self.history_limit or mp.TOTAL_CANDLES,
                    use_live_today=False,
                    model_cache_dir=self.model_cache_dir,
                )
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("Predictive cache build failed (%s); falling back to inline training", exc)
            else:
                payload = mp._load_model_cache(cache_path, dataset_fp, list(self.eval_fractions))
        if payload:
            artifacts = self._artifacts_from_payload(payload)
            self._persisted_artifacts = artifacts
            self._persisted_key = (
                len(payload.get("feature_stats", [])),
                int(dataset_fp["hash"], 16) if dataset_fp and "hash" in dataset_fp else 0,
            )
            return artifacts
        return None

    @staticmethod
    def _artifacts_from_payload(payload: Dict) -> PredictiveArtifacts:
        return PredictiveArtifacts(
            eval_fractions=payload.get("eval_fractions", []),
            feature_stats=payload.get("feature_stats", []),
            weights_low=payload.get("weights_low", []),
            resid_std_low=payload.get("resid_std_low", float("nan")),
            band_k_low=payload.get("band_k_low", 1.0),
            width_scales_low=payload.get("width_scales_low", {}),
            regime_width_scales_low=payload.get("regime_width_scales_low", {}),
            train_buckets_low=payload.get("train_buckets_low", {}),
            weights_reb=payload.get("weights_reb", []),
            resid_std_reb=payload.get("resid_std_reb", float("nan")),
            band_k_reb=payload.get("band_k_reb", 1.0),
            width_scales_reb=payload.get("width_scales_reb", {}),
            regime_priors=payload.get("regime_priors", {}),
            calib_w=payload.get("calib_w", []),
        )


__all__ = [
    "PredictiveFeatureGenerator",
    "PredictiveArtifacts",
    "PREDICTIVE_COLUMNS",
]
