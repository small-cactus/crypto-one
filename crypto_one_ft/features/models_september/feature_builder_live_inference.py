#!/usr/bin/env python3
"""Live inference feature builder for Solana validator data.

This module consumes the 32-feature vector emitted once per second by the
validator API, constructs:

1. A per-second (60 second) micro-structure chart for the most recent minute
2. A rolling 30-minute chart composed of 1-minute candles
3. A hierarchical feature tensor with shape [30, 60, 32] suitable for inference

Key properties
--------------
- **Inference only**: no training side effects or augmentation
- **No synthetic data**: only real observations are used; incomplete minutes
  are skipped for model input rather than padded with placeholders
- **Normalization aligned with training**: optionally applies the exact
  normalization used during model training via ``FeatureExtractor``
- **API driven**: integrates with the live validator endpoint without
  interrupting or modifying the running validator process

Usage pattern
-------------

>>> builder = LiveInferenceFeatureBuilder(token_mint="<mint>")
>>> client = LiveValidatorAPIClient(base_url="https://.../tokens")
>>> collector = LiveFeatureCollector(builder, client)
>>> asyncio.run(collector.run_until_ready())

Once ``builder.is_ready`` is True, call ``builder.get_feature_tensor()`` to
obtain the latest [30, 60, 32] tensor for inference, and
``builder.get_minute_candles_df()`` for the 30-minute OHLCV history.

The module avoids generating placeholder data and therefore propagates `None`
when insufficient live data has been gathered yet.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Tuple, Union

import aiohttp
import numpy as np
import pandas as pd
import yaml

# Ensure trading_system/src is on the path so we can reuse FeatureExtractor
_THIS_DIR = Path(__file__).resolve().parent
_TRADING_SYSTEM_SRC = _THIS_DIR / "trading_system" / "src"
if _TRADING_SYSTEM_SRC.exists() and str(_TRADING_SYSTEM_SRC) not in sys.path:
    sys.path.append(str(_TRADING_SYSTEM_SRC))

from data.feature_extractor import FeatureExtractor  # type: ignore  # noqa: E402

LOGGER = logging.getLogger(__name__)
_FEATURE_TEMPLATE = FeatureExtractor()
FEATURE_NAMES = _FEATURE_TEMPLATE.feature_names


@dataclass
class SecondSnapshot:
    """Container for a single second of validator features."""

    timestamp: float
    features: np.ndarray  # Raw 32-feature vector (float64)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get(self, feature_index: Dict[str, int], name: str, default: float = 0.0) -> float:
        """Safely retrieve a feature by name."""
        idx = feature_index.get(name)
        if idx is None:
            return default
        value = self.features[idx]
        return float(value) if np.isfinite(value) else default


@dataclass
class MinuteCandle:
    """Aggregated 1-minute candle derived from 60 per-second snapshots."""

    mint: str
    minute_start: float
    minute_end: float
    open_price: float
    high_price: float
    low_price: float
    close_price: float
    volume: float
    buy_volume: float
    sell_volume: float
    swap_count: float
    avg_liquidity: float
    avg_slippage_bp: float
    second_count: int
    is_complete: bool
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Represent the candle as a serializable dictionary."""
        return {
            "mint": self.mint,
            "minute_start": self.minute_start,
            "minute_end": self.minute_end,
            "open": self.open_price,
            "high": self.high_price,
            "low": self.low_price,
            "close": self.close_price,
            "volume": self.volume,
            "buy_volume": self.buy_volume,
            "sell_volume": self.sell_volume,
            "swap_count": self.swap_count,
            "avg_liquidity": self.avg_liquidity,
            "avg_slippage_bp": self.avg_slippage_bp,
            "second_count": self.second_count,
            "is_complete": self.is_complete,
            **self.metadata,
        }


class LiveValidatorAPIClient:
    """Thin async client for the live validator feature endpoint."""

    def __init__(
        self,
        base_url: str,
        timeout: int = 10,
        max_retries: int = 3,
        session: Optional[aiohttp.ClientSession] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._session = session

    async def __aenter__(self) -> "LiveValidatorAPIClient":
        if self._session is None:
            timeout = aiohttp.ClientTimeout(total=self.timeout)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._session:
            await self._session.close()
            self._session = None

    @property
    def session(self) -> aiohttp.ClientSession:
        if self._session is None:
            timeout = aiohttp.ClientTimeout(total=self.timeout)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def fetch_features(self, mint: str) -> Optional[Tuple[np.ndarray, float, Dict[str, Any]]]:
        """Request the latest feature vector for `mint`.

        Returns (features, timestamp, raw_payload) or None on failure.
        The endpoint is expected to return JSON with either:
            {"features": {...}, "timestamp": 1234567890.0}
        or
            {"mid_price_sol": ..., ..., "timestamp": ...}
        """
        params = {"mint": mint}
        attempt = 0
        while attempt < self.max_retries:
            attempt += 1
            try:
                async with self.session.get(self.base_url, params=params) as resp:
                    if resp.status != 200:
                        LOGGER.warning("Validator API returned %s (%s)", resp.status, await resp.text())
                        await asyncio.sleep(0.5 * attempt)
                        continue
                    payload = await resp.json()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                LOGGER.error("Validator API request failed on attempt %s: %s", attempt, exc)
                await asyncio.sleep(0.5 * attempt)
                continue

            features_obj = payload.get("features", payload)
            timestamp = payload.get("timestamp") or payload.get("ts")
            if timestamp is None:
                # Use server-provided block_time if available
                timestamp = payload.get("block_time")
            if timestamp is None:
                # Fallback to local receipt time; this is an actual observation time
                timestamp = time.time()

            try:
                feature_vector = self._to_feature_vector(features_obj)
            except ValueError as exc:
                LOGGER.error("Malformed feature payload: %s", exc)
                return None

            return feature_vector, float(timestamp), payload

        LOGGER.error("Exceeded maximum retries fetching features for %s", mint)
        return None

    def _to_feature_vector(self, features_obj: Union[Dict[str, Any], Iterable[Any]]) -> np.ndarray:
        """Convert API payload into a float64 numpy vector."""
        if isinstance(features_obj, dict):
            # Preserve ordering to align with FeatureExtractor.feature_names
            try:
                values = [float(features_obj[name]) for name in FEATURE_NAMES]
            except KeyError as exc:
                raise ValueError(f"Feature {exc.args[0]} missing from API payload") from exc
            return np.asarray(values, dtype=np.float64)

        arr = np.asarray(list(features_obj), dtype=np.float64)
        if arr.shape != (32,):
            raise ValueError(f"Expected feature vector of length 32, got shape {arr.shape}")
        return arr


class LiveInferenceFeatureBuilder:
    """Maintain rolling 30-minute window of hierarchical features for inference."""

    def __init__(
        self,
        token_mint: str,
        window_minutes: int = 30,
        seconds_per_minute: int = 60,
        features_are_normalized: bool = False,
        min_seconds_per_minute: int = 50,
    ) -> None:
        self.token_mint = token_mint
        self.window_minutes = window_minutes
        self.seconds_per_minute = seconds_per_minute
        self.features_are_normalized = features_are_normalized
        self.min_seconds_per_minute = min_seconds_per_minute

        self.feature_extractor = FeatureExtractor() if not features_are_normalized else None
        self.feature_names = self.feature_extractor.feature_names if self.feature_extractor else FEATURE_NAMES
        self.feature_index = {name: idx for idx, name in enumerate(self.feature_names)}
        self.feature_dim = len(self.feature_names)

        self.minute_feature_window: Deque[np.ndarray] = deque(maxlen=self.window_minutes)
        self.minute_candles: Deque[MinuteCandle] = deque(maxlen=self.window_minutes)
        self.current_second_buffer: List[SecondSnapshot] = []
        self.current_minute_start: Optional[int] = None
        self.last_minute_seconds: List[SecondSnapshot] = []

    def ingest_second(
        self,
        features: Union[Dict[str, Any], Iterable[Any], np.ndarray],
        timestamp: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add a single second of data to the builder."""
        metadata = metadata or {}
        vector = self._vectorize(features)
        timestamp = float(timestamp if timestamp is not None else time.time())
        minute_start = int(timestamp // 60) * 60

        if self.current_minute_start is None:
            self.current_minute_start = minute_start

        if minute_start != self.current_minute_start:
            # Minute boundary crossed → finalize previous minute
            previous_minute_seconds = [snap for snap in self.current_second_buffer if int(snap.timestamp // 60) * 60 == self.current_minute_start]
            if previous_minute_seconds:
                self._finalize_minute(previous_minute_seconds)
            self.current_second_buffer = [snap for snap in self.current_second_buffer if int(snap.timestamp // 60) * 60 == minute_start]
            self.current_minute_start = minute_start

        self.current_second_buffer.append(SecondSnapshot(timestamp=timestamp, features=vector, metadata=metadata))

        # If we already accumulated more than a minute (e.g., clock skew), finalize proactively
        current_minute_seconds = [snap for snap in self.current_second_buffer if int(snap.timestamp // 60) * 60 == self.current_minute_start]
        if len(current_minute_seconds) >= self.seconds_per_minute + 5:  # allow small drift margin
            self._finalize_minute(current_minute_seconds[: self.seconds_per_minute])
            # Keep overflow seconds for next minute
            overflow = current_minute_seconds[self.seconds_per_minute :]
            self.current_second_buffer = overflow
            if overflow:
                self.current_minute_start = int(overflow[0].timestamp // 60) * 60
            else:
                self.current_minute_start = None

    def _vectorize(self, features: Union[Dict[str, Any], Iterable[Any], np.ndarray]) -> np.ndarray:
        if isinstance(features, np.ndarray):
            if features.shape != (self.feature_dim,):
                raise ValueError(f"Expected feature vector of shape (32,), got {features.shape}")
            return features.astype(np.float64, copy=False)
        if isinstance(features, dict):
            try:
                return np.array([float(features[name]) for name in self.feature_names], dtype=np.float64)
            except KeyError as exc:  # noqa: BLE001
                raise ValueError(f"Missing feature '{exc.args[0]}' in payload") from exc
        array = np.asarray(list(features), dtype=np.float64)
        if array.shape != (self.feature_dim,):
            raise ValueError(f"Expected iterable of length {self.feature_dim}, got {array.shape}")
        return array

    def _finalize_minute(self, seconds: List[SecondSnapshot]) -> None:
        if not seconds:
            return

        minute_start = int(seconds[0].timestamp // 60) * 60
        minute_end = minute_start + self.seconds_per_minute
        is_complete = len(seconds) >= self.seconds_per_minute

        if len(seconds) < self.min_seconds_per_minute:
            LOGGER.warning(
                "Skipping minute starting %s due to insufficient samples (%s / %s)",
                minute_start,
                len(seconds),
                self.seconds_per_minute,
            )
            self.last_minute_seconds = seconds
            return

        minute_candle = self._build_minute_candle(seconds, minute_start, minute_end)
        self.minute_candles.append(minute_candle)
        self.last_minute_seconds = seconds

        # Build hierarchical feature block and normalize if needed
        minute_block = np.vstack([snap.features for snap in seconds])
        if len(minute_block) > self.seconds_per_minute:
            minute_block = minute_block[: self.seconds_per_minute]
        if len(minute_block) < self.seconds_per_minute:
            # Use only actual data; do not pad.
            LOGGER.warning(
                "Minute %s has %s seconds; hierarchical tensor will wait for completeness",
                minute_start,
                len(minute_block),
            )
            return

        if not self.features_are_normalized and self.feature_extractor:
            normalized_block = self.feature_extractor._normalize_features(minute_block[np.newaxis, ...])[0]
        else:
            normalized_block = minute_block

        self.minute_feature_window.append(normalized_block)

    def _build_minute_candle(
        self,
        seconds: List[SecondSnapshot],
        minute_start: float,
        minute_end: float,
    ) -> MinuteCandle:
        price_idx = self.feature_index.get("mid_price_sol", 0)
        volume_idx = self.feature_index.get("vol_sol_1s", 4)
        buy_idx = self.feature_index.get("vol_buy_sol_1s", 5)
        sell_idx = self.feature_index.get("vol_sell_sol_1s", 6)
        swaps_idx = self.feature_index.get("swap_count_1s", 13)
        liq_idx = self.feature_index.get("tvl_sol", 9)
        slip_idx = self.feature_index.get("slip_bp_0_5sol", 11)

        prices = np.array([snap.features[price_idx] for snap in seconds], dtype=np.float64)
        volumes = np.array([snap.features[volume_idx] for snap in seconds], dtype=np.float64)
        buy_volumes = np.array([snap.features[buy_idx] for snap in seconds], dtype=np.float64)
        sell_volumes = np.array([snap.features[sell_idx] for snap in seconds], dtype=np.float64)
        swap_counts = np.array([snap.features[swaps_idx] for snap in seconds], dtype=np.float64)
        liquidities = np.array([snap.features[liq_idx] for snap in seconds], dtype=np.float64)
        slippages = np.array([snap.features[slip_idx] for snap in seconds], dtype=np.float64)

        valid_price_mask = np.isfinite(prices) & (prices > 0)
        if not valid_price_mask.any():
            raise ValueError("No valid price observations in minute window")
        valid_prices = prices[valid_price_mask]

        return MinuteCandle(
            mint=self.token_mint,
            minute_start=minute_start,
            minute_end=minute_end,
            open_price=float(valid_prices[0]),
            high_price=float(np.max(valid_prices)),
            low_price=float(np.min(valid_prices)),
            close_price=float(valid_prices[-1]),
            volume=float(np.nansum(volumes)),
            buy_volume=float(np.nansum(buy_volumes)),
            sell_volume=float(np.nansum(sell_volumes)),
            swap_count=float(np.nansum(swap_counts)),
            avg_liquidity=float(np.nanmean(liquidities)),
            avg_slippage_bp=float(np.nanmean(slippages)),
            second_count=len(seconds),
            is_complete=len(seconds) >= self.seconds_per_minute,
            metadata={"seconds_collected": len(seconds)},
        )

    @property
    def is_ready(self) -> bool:
        return len(self.minute_feature_window) >= self.window_minutes

    def get_feature_tensor(self) -> Optional[np.ndarray]:
        """Return the [30, 60, 32] tensor when fully populated."""
        if not self.is_ready:
            return None
        stacked = np.stack(list(self.minute_feature_window), axis=0)
        return stacked.astype(np.float64, copy=False)

    def get_minute_candles_df(self) -> pd.DataFrame:
        """Return the 30-minute OHLCV history as a DataFrame."""
        if not self.minute_candles:
            return pd.DataFrame()
        data = [candle.to_dict() for candle in self.minute_candles]
        df = pd.DataFrame(data)
        if not df.empty:
            df["datetime"] = pd.to_datetime(df["minute_start"], unit="s")
            df.set_index("datetime", inplace=True)
        return df

    def get_last_minute_dataframe(self) -> pd.DataFrame:
        """Return the raw per-second features for the most recent minute."""
        if not self.last_minute_seconds:
            return pd.DataFrame(columns=["timestamp", *self.feature_names])
        rows = []
        for snap in self.last_minute_seconds:
            row = {"timestamp": snap.timestamp}
            for idx, name in enumerate(self.feature_names):
                row[name] = snap.features[idx]
            rows.append(row)
        df = pd.DataFrame(rows)
        df.sort_values("timestamp", inplace=True)
        df.set_index("timestamp", inplace=True)
        return df


class LiveFeatureCollector:
    """Coordinates API polling and feature building."""

    def __init__(
        self,
        builder: LiveInferenceFeatureBuilder,
        client: LiveValidatorAPIClient,
        poll_interval: float = 1.0,
    ) -> None:
        self.builder = builder
        self.client = client
        self.poll_interval = poll_interval
        self._stop_event = asyncio.Event()

    async def run(self) -> None:
        """Continuously poll the validator API until stopped."""
        LOGGER.info("Starting live feature collection for %s", self.builder.token_mint)
        next_poll = time.perf_counter()
        while not self._stop_event.is_set():
            start = time.perf_counter()
            result = await self.client.fetch_features(self.builder.token_mint)
            if result is not None:
                features, timestamp, payload = result
                metadata = {k: v for k, v in payload.items() if k not in ("features",)}
                self.builder.ingest_second(features, timestamp=timestamp, metadata=metadata)
            else:
                LOGGER.debug("No new features received for %s", self.builder.token_mint)

            next_poll += self.poll_interval
            sleep_duration = max(0.0, next_poll - time.perf_counter())
            await asyncio.sleep(sleep_duration)

        LOGGER.info("Stopped live feature collection for %s", self.builder.token_mint)

    def stop(self) -> None:
        self._stop_event.set()

    async def run_until_ready(self, timeout: Optional[float] = None) -> Optional[np.ndarray]:
        """Run collection until the builder has a full 30-minute window."""
        task = asyncio.create_task(self.run())
        try:
            start_time = time.time()
            while not self.builder.is_ready:
                if timeout is not None and time.time() - start_time > timeout:
                    LOGGER.warning("Timed out waiting for full feature window")
                    return None
                await asyncio.sleep(1.0)
            return self.builder.get_feature_tensor()
        finally:
            self.stop()
            await task


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


async def _async_main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    config_path = os.environ.get("CRYPTO_TRADING_CONFIG", str(_THIS_DIR / "trading_system" / "config" / "trading_config.yml"))
    config = load_config(config_path)

    mint = os.environ.get("CRYPTO_TARGET_MINT")
    if not mint:
        LOGGER.error("Environment variable CRYPTO_TARGET_MINT is required for live collection")
        return

    api_config = config.get("api", {})
    endpoint = api_config.get("validator_endpoint")
    if not endpoint:
        LOGGER.error("validator_endpoint missing from configuration")
        return

    builder = LiveInferenceFeatureBuilder(
        token_mint=mint,
        window_minutes=config.get("candles", {}).get("window_size", 30),
        seconds_per_minute=config.get("candles", {}).get("seconds_per_minute", 60),
        features_are_normalized=False,
    )

    async with LiveValidatorAPIClient(
        base_url=endpoint,
        timeout=api_config.get("timeout", 10),
        max_retries=api_config.get("retry_attempts", 3),
    ) as client:
        collector = LiveFeatureCollector(builder, client, poll_interval=config.get("candles", {}).get("update_frequency", 1.0))
        await collector.run_until_ready(timeout=60 * builder.window_minutes * 2)

        feature_tensor = builder.get_feature_tensor()
        if feature_tensor is None:
            LOGGER.warning("Feature tensor not ready yet; collected %s minutes", len(builder.minute_feature_window))
            return

        LOGGER.info("Hierarchical feature tensor ready: %s", feature_tensor.shape)
        candles_df = builder.get_minute_candles_df()
        LOGGER.info("Collected %s minute candles covering %.1f minutes", len(candles_df), len(candles_df) * 1.0)
        LOGGER.info("Latest candle: %s", candles_df.tail(1).to_dict("records"))


if __name__ == "__main__":
    try:
        asyncio.run(_async_main())
    except KeyboardInterrupt:
        LOGGER.info("Interrupted by user")
