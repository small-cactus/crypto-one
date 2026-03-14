#!/usr/bin/env python3
"""
Real-time Coinbase execution harness for the 15-minute SOL buy/sell models.

The script fetches freshly closed 15 m candles, applies the same normalisation
as the offline feature builders, and scores them with the trained transformers.
Trade decisions are printed to the terminal and (optionally) visualised via the
pygame viewer provided by ``analyze.py``.
""" 

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import logging
import signal
import sys
import time
import warnings
import base64
from collections import deque, OrderedDict
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple
try:
    from zoneinfo import ZoneInfo  # Python 3.9+
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore

import numpy as np
import pandas as pd
import requests
import torch

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.spinner import Spinner
from scipy.special import expit

import threading
import http.server
import socketserver
import random
import os
try:
    import psutil  # type: ignore
except Exception:  # pragma: no cover
    psutil = None  # type: ignore

try:
    import base58  # type: ignore
except Exception:  # pragma: no cover
    base58 = None  # type: ignore

try:
    from solders.keypair import Keypair as SoldersKeypair  # type: ignore
    from solders.pubkey import Pubkey as SoldersPubkey  # type: ignore
    from solders.signature import Signature as SoldersSignature  # type: ignore
    from solders.transaction import VersionedTransaction as SoldersVersionedTx  # type: ignore
    from solders.hash import Hash as SoldersHash  # type: ignore
    from solders.message import MessageV0 as SoldersMessageV0  # type: ignore
except Exception:  # pragma: no cover
    SoldersKeypair = None  # type: ignore
    SoldersPubkey = None  # type: ignore
    SoldersSignature = None  # type: ignore
    SoldersVersionedTx = None  # type: ignore
    SoldersHash = None  # type: ignore
    SoldersMessageV0 = None  # type: ignore

try:
    from solana.rpc.api import Client as SolanaRPCClient  # type: ignore
    from solana.rpc.types import TxOpts, TokenAccountOpts  # type: ignore
    from solana.publickey import PublicKey as SolanaPublicKey  # type: ignore
    from solana.keypair import Keypair as SolanaKeypair  # type: ignore
    from solana.transaction import Transaction  # type: ignore
    from spl.token.instructions import (  # type: ignore
        create_associated_token_account,
        get_associated_token_address,
    )
except Exception:  # pragma: no cover
    SolanaRPCClient = None  # type: ignore
    TxOpts = None  # type: ignore
    TokenAccountOpts = None  # type: ignore
    SolanaPublicKey = None  # type: ignore
    SolanaKeypair = None  # type: ignore
    Transaction = None  # type: ignore

try:
    from solana.rpc.commitment import Confirmed, Processed  # type: ignore
except Exception:  # pragma: no cover
    Confirmed = "confirmed"  # type: ignore
    Processed = "processed"  # type: ignore

try:
    from spl.token.constants import TOKEN_PROGRAM_ID as SPL_TOKEN_PROGRAM_ID  # type: ignore
    from spl.token.constants import TOKEN_2022_PROGRAM_ID as SPL_TOKEN_2022_PROGRAM_ID  # type: ignore
except Exception:  # pragma: no cover
    SPL_TOKEN_PROGRAM_ID = None  # type: ignore
    SPL_TOKEN_2022_PROGRAM_ID = None  # type: ignore

import feature_builder_15m_buy as fb_buy
import feature_builder_15m_sell as fb_sell
from predictive_features import PredictiveFeatureGenerator
from evaluation_core import Bundle, build_model, ensure_device, load_bundle, run_inference
from test_model_performance_both import (  # type: ignore[import]
    Predictions as EvalPredictions,
    align_buy_sell as eval_align_buy_sell,
    _prepare_prediction_frame as eval_prepare_prediction_frame,
    _simulate_trades as eval_simulate_trades,
    grid_search as eval_grid_search,
    summarize_trades as eval_summarize_trades,
)

LOGGER = logging.getLogger("trading")
_SELL_EXIT_WARNING_EMITTED = False

# --------------------------------------------------------------------------------------
# ANSI colour helpers
# --------------------------------------------------------------------------------------

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
BLUE = "\033[34m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
MAGENTA = "\033[35m"
GRAY = "\033[90m"

LAMPORTS_PER_SOL = 1_000_000_000
USDC_DECIMALS = 1_000_000
SOL_MINT = "SOL_MINT_PLACEHOLDER"
USDC_MINT = "TOKEN_MINT_HERE"
JUP_API_KEY = os.getenv("JUP_API_KEY")
SPL_TOKEN_ACCOUNT_SIZE = 165  # bytes, rent-exempt size for token accounts


def _safe_solders_pubkey(value: Optional[str]) -> Optional["SoldersPubkey"]:
    if SoldersPubkey is None or not value:
        return None
    if "PLACEHOLDER" in value or value == "TOKEN_MINT_HERE":
        return None
    try:
        return SoldersPubkey.from_string(value)
    except Exception:
        return None


USDC_PUBKEY = _safe_solders_pubkey(USDC_MINT)

TOKEN_PROGRAM_IDS: List[SoldersPubkey] = []
TOKEN_PROGRAM_STRINGS: List[str] = []
for program in (SPL_TOKEN_PROGRAM_ID, SPL_TOKEN_2022_PROGRAM_ID):
    if program is None or SoldersPubkey is None:
        continue
    try:
        program_key = SoldersPubkey.from_string(str(program))
        TOKEN_PROGRAM_IDS.append(program_key)
        TOKEN_PROGRAM_STRINGS.append(str(program))
    except Exception:
        continue

if isinstance(Confirmed, str):
    COMMITMENT_PROCESSED = Confirmed
else:
    COMMITMENT_PROCESSED = getattr(Confirmed, "value", "confirmed") if Confirmed is not None else "confirmed"


def colour(text: str, code: str) -> str:
    return f"{code}{text}{RESET}"


def _log_timing(
    label: str,
    duration: float,
    *,
    rows: Optional[int] = None,
    warn_threshold: float = 5.0,
    logger: Optional[logging.Logger] = None,
) -> None:
    """Emit timing info, escalating to WARNING when a threshold is exceeded."""
    if logger is None:
        logger = LOGGER
    message_parts = [f"{label} took {duration:.2f}s"]
    if rows is not None:
        message_parts.append(f"rows={rows}")
    message = " | ".join(message_parts)
    if duration >= warn_threshold:
        logger.warning("%s (>=%.1fs threshold)", message, warn_threshold)
    else:
        logger.info(message)

COINBASE_PRODUCT_DEFAULT = "SOL-USD"
COINBASE_GRANULARITY = 900  # 15 minutes
COINBASE_MAX_POINTS = 300
COINBASE_TIMEOUT = 10
BITFINEX_TIMEOUT = 10
BINANCEUS_TIMEOUT = 10
DEFAULT_HISTORY_MULTIPLIER = 4  # fetch 4× the context length for robust normalisation
FEE_PERCENT_PER_SIDE = 0.10  # percent, matches evaluation script
COINBASE_POST_CLOSE_DELAY = 60  # seconds after candle boundary before data appears
COINBASE_POST_CLOSE_GRACE = 5   # additional seconds before polling

COINBASE_REPLACEMENT_ROWS = 350  # number of most recent candles sourced from Coinbase
BACKBONE_RETRY_DELAY = 5.0  # seconds before retrying backbone downloads
BACKBONE_RETRY_BACKOFF = 1.5  # multiplier for successive backbone retry sleeps
BACKBONE_RETRY_MAX_DELAY = 120.0  # cap on backbone retry sleep window
DEFAULT_THRESHOLD_VARIANT_COUNT = 100
DEFAULT_THRESHOLD_VARIANT_DELTA = 0.05

ADAPTIVE_DEFAULT_LOOKBACK = 1200  # candles (~12.5 days)
ADAPTIVE_DEFAULT_REFRESH = 240    # candles (~2.5 days)
ADAPTIVE_MIN_TRADES = 25
ADAPTIVE_BUY_OFFSETS = (-0.02, -0.01, -0.005, 0.0, 0.005, 0.01)
ADAPTIVE_SELL_OFFSETS = (-0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03)
ADAPTIVE_DRAWDOWN_PENALTY = 0.5
ADAPTIVE_APPLY_TOLERANCE = 5e-4

_PREDICTIVE_DATASET = Path(__file__).resolve().parent / "SOLUSDT_15m_Aug-Sep_2025.csv"
if _PREDICTIVE_DATASET.exists():
    _PREDICTIVE_GENERATOR = PredictiveFeatureGenerator(
        min_days=3,
        min_samples=5,
        cache_size=8,
        dataset_path=str(_PREDICTIVE_DATASET),
        product_id="SOL-USD",
    )
else:
    _PREDICTIVE_GENERATOR = PredictiveFeatureGenerator(min_days=3, min_samples=5, cache_size=8)

np.seterr(divide="ignore", invalid="ignore")
warnings.filterwarnings("ignore", message=".*invalid value encountered in log.*", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*divide by zero encountered in log.*", category=RuntimeWarning)


# --------------------------------------------------------------------------------------
# Precision helpers
# --------------------------------------------------------------------------------------


def load_bundle_fp32(mode: str, variant: str = "base") -> Bundle:
    """Load an evaluation bundle and ensure tensors are float32 for inference."""
    bundle = load_bundle(mode, variant=variant)
    bundle.X = bundle.X.astype(np.float32, copy=False)
    bundle.A = bundle.A.astype(np.float32, copy=False)
    return bundle


# --------------------------------------------------------------------------------------
# Terminal dashboard using Rich
# --------------------------------------------------------------------------------------


console = Console(force_interactive=True, force_terminal=True)


class _StdoutSilencer:
    """Temporarily silence stdout (print noise) while leaving stderr/logging intact."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self._orig: Optional[Any] = None

    def __enter__(self) -> None:
        if not self.enabled:
            return None
        self._orig = sys.stdout
        sys.stdout = io.StringIO()
        return None

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self.enabled:
            return
        if self._orig is not None:
            sys.stdout = self._orig


class StartupSpinner:
    """Lightweight CLI spinner for compact startup mode.

    When log level is above INFO (the default WARNING), we suppress the noisy
    startup logging and instead show a single in-place status line with a
    rotating square, similar to Expo CLI. The spinner is intentionally simple
    and stdout-based so it does not fight with Rich's Live dashboard that
    takes over afterwards.
    """

    _FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")

    def __init__(self, enabled: bool, interval: float = 0.12, stream: Any = None) -> None:
        self.enabled = enabled
        self.interval = interval
        self._message = ""
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_len = 0
        self._lock = threading.Lock()
        self._stream = stream or sys.stdout

    def start(self, message: str) -> None:
        if not self.enabled:
            return
        self._message = message
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def update(self, message: str) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._message = message

    def stop(self, final_message: Optional[str] = None, success: bool = True) -> None:
        if not self.enabled:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

        # Clear the spinner line
        self._stream.write("\r" + " " * self._last_len + "\r")
        if final_message is not None:
            colour_code = GREEN if success else RED
            self._stream.write(colour(final_message, colour_code) + "\n")
        self._stream.flush()

    def _run(self) -> None:
        frame_idx = 0
        while not self._stop.is_set():
            with self._lock:
                message = self._message
            frame = self._FRAMES[frame_idx % len(self._FRAMES)]
            line = f"{frame} {message}"
            pad = max(0, self._last_len - len(line))
            self._stream.write("\r" + line + " " * pad)
            self._stream.flush()
            self._last_len = len(line)
            frame_idx += 1
            time.sleep(self.interval)


class TerminalDashboard:
    def __init__(self) -> None:
        self._live: Optional[Live] = None
        self._info: Dict[str, Any] = {}
        self._prev_winch: Optional[Any] = None
        self._resize_handler: Optional[Callable[[int, Any], None]] = None
        self._refreshing: bool = False

    def __enter__(self) -> "TerminalDashboard":
        # Delay creating Live until first update so nothing is shown until ready.
        self._live = None
        self._prev_winch = signal.getsignal(signal.SIGWINCH)

        def _handle_resize(signum: int, frame: Any) -> None:  # noqa: ARG001
            self.refresh()

        self._resize_handler = _handle_resize
        signal.signal(signal.SIGWINCH, self._resize_handler)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._live is not None:
            self._live.__exit__(exc_type, exc, tb)
            self._live = None
        if self._prev_winch is not None:
            signal.signal(signal.SIGWINCH, self._prev_winch)
        self._resize_handler = None

    def update(self, info: Dict[str, Any]) -> None:
        if self._live is None:
            start_panel = Panel(Text(""), border_style="blue")
            self._live = Live(start_panel, console=console, refresh_per_second=8, screen=True)
            self._live.__enter__()
            self._prev_winch = signal.getsignal(signal.SIGWINCH)

            def _handle_resize(signum: int, frame: Any) -> None:  # noqa: ARG001
                self.refresh()

            self._resize_handler = _handle_resize
            signal.signal(signal.SIGWINCH, self._resize_handler)

        self._info = info
        self._refresh(info)

    def set_phase(self, message: str) -> None:
        if self._live is None:
            return
        phase_panel = Panel(
            Spinner("dots", text=message),
            title="Starting trading loop",
            border_style="blue",
        )
        self._live.update(phase_panel, refresh=True)

    def refresh(self) -> None:
        self._refresh(self._info)

    def _refresh(self, info: Dict[str, Any]) -> None:
        if self._live is None or self._refreshing:
            return
        self._refreshing = True
        try:
            self._live.update(self._render(info), refresh=True)
        finally:
            self._refreshing = False

    def _render(self, info: Dict[str, Any]) -> Panel:
        stage = info.get("stage")
        stage_suffix = f" | {stage}" if stage else ""
        header = f"[bold blue]LIVE UPDATE[/] [grey]{info.get('now','--')}[/]{stage_suffix}"
        context_line = info.get("context", "")
        candle_line = info.get("candle", "")
        signals_line = info.get("signals", "")
        chart_lines = info.get("chart_lines")

        events = info.get("events", []) or ["[dim]No trade actions in this period.[/dim]"]
        event_table = Table.grid(padding=(0, 1))
        event_table.add_column(justify="left")
        for event in events:
            event_table.add_row(event)

        trade_lines = info.get("trade_summary", [])
        trade_table = Table.grid(padding=(0, 1))
        trade_table.add_column(justify="left")
        for line in trade_lines:
            trade_table.add_row(line)

        meta_lines = info.get("meta", [])
        meta_table = Table.grid(padding=(0, 1))
        meta_table.add_column(justify="left")
        for line in meta_lines:
            meta_table.add_row(line)

        testflight_lines = info.get("testflight", [])

        info_table = Table.grid(padding=(0, 1))
        info_table.add_column(justify="left", overflow="fold")
        for line in (context_line, candle_line, signals_line):
            info_table.add_row(line)

        panels: List[Any] = [
            Panel(info_table, title="Snapshot", border_style="cyan"),
        ]

        if chart_lines:
            chart_table = Table.grid(padding=(0, 0), expand=True)
            chart_table.add_column(justify="left", overflow="fold")
            for line in chart_lines:
                chart_table.add_row(line)
            panels.append(Panel(chart_table, title="Price Window", border_style="blue"))

        panels.extend(
            [
                Panel(event_table, title="Trades", border_style="green"),
                Panel(trade_table, title="Status", border_style="cyan"),
                Panel(meta_table, title="Timing", border_style="magenta"),
            ]
        )
        if testflight_lines:
            tf_table = Table.grid(padding=(0, 1))
            tf_table.add_column(justify="left")
            for line in testflight_lines:
                tf_table.add_row(line)
            panels.append(Panel(tf_table, title="Testflight", border_style="yellow"))

        exp_lines = info.get("experiments", [])
        if exp_lines:
            exp_table = Table.grid(padding=(0, 1))
            exp_table.add_column(justify="left")
            for line in exp_lines:
                exp_table.add_row(line)
            panels.append(Panel(exp_table, title="Multi‑pass Experiments", border_style="yellow"))

        threshold_lines = info.get("thresholds", [])
        if threshold_lines:
            thr_table = Table.grid(padding=(0, 1))
            thr_table.add_column(justify="left")
            for line in threshold_lines:
                thr_table.add_row(line)
            panels.append(Panel(thr_table, title="Threshold Leaders", border_style="cyan"))

        adaptive_lines = info.get("adaptive", [])
        if adaptive_lines:
            adaptive_table = Table.grid(padding=(0, 1))
            adaptive_table.add_column(justify="left")
            for line in adaptive_lines:
                adaptive_table.add_row(line)
            panels.append(Panel(adaptive_table, title="Adaptive Thresholds", border_style="magenta"))

        body = Group(*panels)
        return Panel(body, title=header, border_style="blue")

# --------------------------------------------------------------------------------------
# Dataclasses
# --------------------------------------------------------------------------------------


@dataclass
class SignalSnapshot:
    timestamp: datetime
    open_price: float
    high_price: float
    low_price: float
    close_price: float
    volume: float
    buy_confidence: float
    buy_expected_roi: float
    sell_confidence: float
    sell_expected_roi: float
    risk_logit: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LiveTrade:
    index: int
    profile_id: str
    profile_label: str
    entry_time: datetime
    entry_price: float
    entry_confidence: float
    entry_expected_roi: float
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    exit_confidence: Optional[float] = None
    exit_expected_roi: Optional[float] = None
    net_return_pct: Optional[float] = None
    holding_minutes: Optional[float] = None
    status: str = "open"  # "open" | "closed"
    notes: List[str] = field(default_factory=list)
    entry_fill_price: Optional[float] = None
    exit_fill_price: Optional[float] = None
    entry_tx_id: Optional[str] = None
    exit_tx_id: Optional[str] = None
    entry_size_sol: Optional[float] = None
    exit_size_sol: Optional[float] = None
    entry_budget_usd: Optional[float] = None
    equity_at_entry_usd: Optional[float] = None
    available_usdc_at_entry: Optional[float] = None
    entry_notional_usd: Optional[float] = None  # actual USDC spent (post-fee) on entry
    exit_notional_usd: Optional[float] = None   # actual USDC received (post-fee) on exit
    realized_pnl_usd: Optional[float] = None
    realized_pnl_pct: Optional[float] = None
    realized_pnl_sol: Optional[float] = None
    simulated_real_diff_pct: Optional[float] = None
    stop_loss_triggered: bool = False
    entry_slippage_pct: Optional[float] = None
    exit_slippage_pct: Optional[float] = None
    entry_fee_pct: Optional[float] = None
    exit_fee_pct: Optional[float] = None
    entry_live_filled: bool = False
    entry_snapshot: Optional[SignalSnapshot] = None
    next_entry_retry_ts: Optional[float] = None
    exit_pending: bool = False
    exit_snapshot: Optional[SignalSnapshot] = None
    next_exit_retry_ts: Optional[float] = None
    entry_retry_count: int = 0
    exit_retry_count: int = 0
    entry_slippage_bps: float = 0.0
    exit_slippage_bps: float = 0.0

    def to_summary(self) -> Dict[str, Any]:
        return {
            "trade_index": self.index,
            "profile_id": self.profile_id,
            "profile_label": self.profile_label,
            "entry_time": self.entry_time.isoformat(),
            "exit_time": self.exit_time.isoformat() if self.exit_time else None,
            "entry_price": self.entry_price,
            "exit_price": self.exit_price,
            "entry_confidence": self.entry_confidence,
            "exit_confidence": self.exit_confidence,
            "entry_expected_roi": self.entry_expected_roi,
            "exit_expected_roi": self.exit_expected_roi,
            "net_return_pct": self.net_return_pct,
            "realized_pnl_pct": self.realized_pnl_pct,
            "realized_pnl_sol": self.realized_pnl_sol,
            "simulated_real_diff_pct": self.simulated_real_diff_pct,
            "holding_minutes": self.holding_minutes,
            "status": self.status,
            "entry_fill_price": self.entry_fill_price,
            "exit_fill_price": self.exit_fill_price,
            "entry_tx_id": self.entry_tx_id,
            "exit_tx_id": self.exit_tx_id,
            "entry_size_sol": self.entry_size_sol,
            "exit_size_sol": self.exit_size_sol,
            "entry_budget_usd": self.entry_budget_usd,
            "equity_at_entry_usd": self.equity_at_entry_usd,
            "available_usdc_at_entry": self.available_usdc_at_entry,
            "stop_loss_triggered": self.stop_loss_triggered,
            "notes": self.notes.copy(),
            "entry_slippage_pct": self.entry_slippage_pct,
            "exit_slippage_pct": self.exit_slippage_pct,
            "entry_fee_pct": self.entry_fee_pct,
            "exit_fee_pct": self.exit_fee_pct,
        }


@dataclass
class MarkerRecord:
    trade_index: int
    profile_id: str
    profile_label: str
    marker_type: str  # "buy" or "sell"
    timestamp: datetime
    price: float
    expected_roi: float
    confidence: float
    net_return: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trade_index": self.trade_index,
            "profile_id": self.profile_id,
            "profile_label": self.profile_label,
            "marker_type": self.marker_type,
            "timestamp": self.timestamp,
            "price": self.price,
            "expected_roi": self.expected_roi,
            "confidence": self.confidence,
            "net_return": self.net_return,
        }


@dataclass
class ThresholdConfig:
    identifier: str
    buy_threshold: float
    sell_threshold: float
    label: str
    offset: float = 0.0
    is_primary: bool = False
    trade_size_sol: Optional[float] = None
    slippage_bps: Optional[float] = None


# --------------------------------------------------------------------------------------
# Coinbase / Binance helpers
# --------------------------------------------------------------------------------------


def _fetch_coinbase_slice(
    *,
    product: str,
    limit: int,
    granularity: int,
    timeout: int = COINBASE_TIMEOUT,
) -> pd.DataFrame:
    if limit <= 0:
        raise ValueError("limit must be positive")

    end_time = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    earliest_time = end_time - timedelta(seconds=granularity * limit)
    url = f"https://api.exchange.coinbase.com/products/{product}/candles"
    record_map: Dict[int, Dict[str, Any]] = {}

    current_end = end_time
    while current_end > earliest_time and len(record_map) < limit + COINBASE_MAX_POINTS:
        chunk_start = max(earliest_time, current_end - timedelta(seconds=granularity * COINBASE_MAX_POINTS))
        params = {
            "granularity": granularity,
            "start": chunk_start.isoformat(),
            "end": current_end.isoformat(),
        }
        response = requests.get(url, params=params, timeout=timeout)
        if response.status_code != 200:
            raise RuntimeError(
                f"Coinbase API returned {response.status_code}: {response.text}"
            )

        payload = response.json()
        if not isinstance(payload, list):
            raise RuntimeError(f"Unexpected payload from Coinbase API: {payload}")
        if not payload:
            break

        payload.sort(key=lambda row: row[0])
        for raw in payload:
            if len(raw) < 6:
                continue
            epoch = int(raw[0])
            if epoch < int(earliest_time.timestamp()):
                continue
            ts = datetime.fromtimestamp(epoch, tz=timezone.utc)
            low, high, open_, close, volume = map(float, raw[1:6])
            quote_volume = close * volume
            record_map[epoch] = {
                "open_time": ts,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                "quote_asset_volume": quote_volume,
                "number_of_trades": 0.0,
                "taker_buy_base_asset_volume": 0.0,
                "taker_buy_quote_asset_volume": 0.0,
                "symbol": product,
            }

        if chunk_start == earliest_time:
            break
        current_end = chunk_start

    if not record_map:
        raise RuntimeError("Coinbase response contained no usable candles.")

    epochs = sorted(record_map.keys())
    if len(epochs) > limit:
        epochs = epochs[-limit:]

    df = pd.DataFrame([record_map[e] for e in epochs])
    df.sort_values("open_time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def _bitfinex_symbol(product: str) -> str:
    base = product.replace("-", "").upper()
    return f"t{base}"


def _binance_symbol(product: str) -> str:
    # Binance.US uses e.g., SOLUSD / SOLUSDT (no dash).
    return product.replace("-", "").upper()


def _fetch_binanceus_slice(
    *,
    product: str,
    limit: int,
    granularity: int,
    timeout: int = BINANCEUS_TIMEOUT,
) -> pd.DataFrame:
    """
    Fetch klines from Binance.US to obtain trade counts and taker-buy volumes.
    """
    if granularity != 900:
        raise ValueError("Binance.US fetch supports only 15m (900s) granularity.")
    symbol = _binance_symbol(product)
    url = "https://api.binance.us/api/v3/klines"
    params = {"symbol": symbol, "interval": "15m", "limit": int(limit)}
    resp = requests.get(url, params=params, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"Binance.US API returned {resp.status_code}: {resp.text}")
    payload = resp.json()
    if not isinstance(payload, list) or not payload:
        raise RuntimeError("Binance.US response contained no candles.")

    rows: List[Dict[str, Any]] = []
    for raw in payload:
        if len(raw) < 11:
            continue
        open_time_ms = int(raw[0])
        close_time_ms = int(raw[6]) if len(raw) > 6 else open_time_ms + granularity * 1000
        ts = datetime.fromtimestamp(open_time_ms / 1000, tz=timezone.utc)
        quote_volume = float(raw[7])
        rows.append(
            {
                "open_time": ts,
                "open": float(raw[1]),
                "high": float(raw[2]),
                "low": float(raw[3]),
                "close": float(raw[4]),
                "volume": float(raw[5]),
                "quote_asset_volume": quote_volume,
                "number_of_trades": float(raw[8]),
                "taker_buy_base_asset_volume": float(raw[9]),
                "taker_buy_quote_asset_volume": float(raw[10]),
                "close_time": datetime.fromtimestamp(close_time_ms / 1000, tz=timezone.utc),
                "symbol": product,
            }
        )

    if not rows:
        raise RuntimeError("Binance.US response contained no usable candles.")

    df = pd.DataFrame(rows)
    df.sort_values("open_time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def _fetch_binanceus_history(
    *,
    product: str,
    target: int,
    granularity: int,
    timeout: int = BINANCEUS_TIMEOUT,
) -> pd.DataFrame:
    """
    Fetch a longer contiguous history from Binance.US by paging backward.
    """
    if granularity != 900:
        raise ValueError("Binance.US fetch supports only 15m (900s) granularity.")
    symbol = _binance_symbol(product)
    interval = "15m"
    max_limit = 1500  # Binance.US hard limit
    rows: List[Dict[str, Any]] = []

    end_time = int(time.time() // granularity * granularity * 1000)  # ms aligned to granularity
    while len(rows) < target:
        start_time = end_time - granularity * max_limit * 1000
        params = {
            "symbol": symbol,
            "interval": interval,
            "limit": max_limit,
            "endTime": end_time,
            "startTime": max(start_time, 0),
        }
        resp = requests.get("https://api.binance.us/api/v3/klines", params=params, timeout=timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"Binance.US history fetch failed: {resp.status_code} {resp.text}")
        payload = resp.json()
        if not isinstance(payload, list) or not payload:
            break
        chunk: List[Dict[str, Any]] = []
        for raw in payload:
            if len(raw) < 11:
                continue
            ts = datetime.fromtimestamp(int(raw[0]) / 1000, tz=timezone.utc)
            quote_volume = float(raw[7])
            chunk.append(
                {
                    "open_time": ts,
                    "open": float(raw[1]),
                    "high": float(raw[2]),
                    "low": float(raw[3]),
                    "close": float(raw[4]),
                    "volume": float(raw[5]),
                    "quote_asset_volume": quote_volume,
                    "number_of_trades": float(raw[8]),
                    "taker_buy_base_asset_volume": float(raw[9]),
                    "taker_buy_quote_asset_volume": float(raw[10]),
                    "symbol": product,
                }
            )
        rows = chunk + rows
        if len(payload) < max_limit:
            break
        end_time = int(payload[0][0]) - granularity * 1000

    if not rows:
        raise RuntimeError("Binance.US response contained no usable candles for history fetch.")

    df = pd.DataFrame(rows)
    df.sort_values("open_time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def _fetch_bitfinex_slice(
    *,
    product: str,
    limit: int,
    granularity: int,
    timeout: int = BITFINEX_TIMEOUT,
    buffer: int = 600,
    context_required: int = 60,
) -> pd.DataFrame:
    """
    Fetch Bitfinex 15m candles with a small buffer and require only the final
    `context_required` bars to be perfectly contiguous. Earlier gaps are tolerated.
    """
    if granularity != 900:
        raise ValueError("Bitfinex fetch supports only 15m (900s) granularity.")
    req_limit = min(10000, limit + buffer)
    symbol = _bitfinex_symbol(product)
    url = f"https://api-pub.bitfinex.com/v2/candles/trade:15m:{symbol}/hist"
    # sort=-1 returns the newest candles; we reorder ascending after parsing.
    params = {"limit": req_limit, "sort": -1}
    resp = requests.get(url, params=params, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"Bitfinex API returned {resp.status_code}: {resp.text}")
    payload = resp.json()
    if not isinstance(payload, list) or not payload:
        raise RuntimeError("Bitfinex response contained no candles.")

    rows: List[Dict[str, Any]] = []
    for raw in payload:
        if len(raw) < 6:
            continue
        mts, open_, close, high, low, volume = raw[:6]
        ts = datetime.fromtimestamp(mts / 1000, tz=timezone.utc)
        rows.append(
            {
                "open_time": ts,
                "open": float(open_),
                "high": float(high),
                "low": float(low),
                "close": float(close),
                "volume": float(volume),
                "quote_asset_volume": float(volume) * float(close),
                "number_of_trades": 0.0,
                "taker_buy_base_asset_volume": 0.0,
                "taker_buy_quote_asset_volume": 0.0,
                "symbol": product,
            }
        )
    if not rows:
        raise RuntimeError("Bitfinex payload contained no usable candles.")
    df = pd.DataFrame(rows)
    df.sort_values("open_time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    if len(df) < limit:
        raise RuntimeError(f"Bitfinex returned only {len(df)} candles (expected at least {limit}).")

    df = df.tail(limit).reset_index(drop=True)
    return df


def _fetch_latest_coinbase_candle(
    *,
    product: str,
    granularity: int,
    timeout: int = COINBASE_TIMEOUT,
) -> Optional[pd.DataFrame]:
    url = f"https://api.exchange.coinbase.com/products/{product}/candles"
    params = {"granularity": granularity}
    try:
        resp = requests.get(url, params=params, timeout=timeout)
    except requests.RequestException:
        return None
    if resp.status_code != 200:
        return None
    payload = resp.json()
    if not isinstance(payload, list) or not payload:
        return None
    payload.sort(key=lambda row: row[0])
    latest = payload[-1]
    if len(latest) < 6:
        return None
    epoch = int(latest[0])
    ts = datetime.fromtimestamp(epoch, tz=timezone.utc)
    low, high, open_, close, volume = map(float, latest[1:6])
    quote_volume = close * volume
    df = pd.DataFrame(
        [
            {
                "open_time": ts,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                "quote_asset_volume": quote_volume,
                "number_of_trades": 0.0,
                "taker_buy_base_asset_volume": 0.0,
                "taker_buy_quote_asset_volume": 0.0,
                "symbol": product,
            }
        ]
    )
    return df


def _prepare_offline_slice(
    source: pd.DataFrame,
    *,
    target: int,
    product: str,
    granularity: int,
) -> pd.DataFrame:
    if source.empty:
        raise RuntimeError("Offline candle source is empty.")
    df = source.copy()
    if "open_time" not in df.columns:
        raise RuntimeError("Offline candle source must include an 'open_time' column.")
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    df.sort_values("open_time", inplace=True)
    if target < len(df):
        df = df.iloc[-target:]
    df = df.copy()
    df["symbol"] = product
    required_cols = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_asset_volume",
        "number_of_trades",
        "taker_buy_base_asset_volume",
        "taker_buy_quote_asset_volume",
        "symbol",
    ]
    for col in required_cols:
        if col not in df.columns:
            if col == "symbol":
                df[col] = product
            elif col == "open_time":
                continue
            else:
                df[col] = 0.0
    df.reset_index(drop=True, inplace=True)
    return df[required_cols]


def download_recent_candles(
    *,
    product: str,
    granularity: int,
    min_count: int,
    padding: int,
    recent_eval_window: int = 0,
    offline_source: Optional[pd.DataFrame] = None,
    prefer_offline: bool = False,
    logger: Optional[logging.Logger] = None,
) -> pd.DataFrame:
    overall_start = time.perf_counter()
    struct_support = fb_buy.STRUCT_SUPPORT_WINDOW
    extra_window = max(recent_eval_window, COINBASE_REPLACEMENT_ROWS, 0)
    # Need structural window + desired eval window to allow multiple sequences.
    target = max(
        min_count + padding,
        struct_support,
        struct_support + extra_window,
    )
    if prefer_offline and offline_source is not None:
        if logger:
            logger.debug(
                "Using offline candle source (%s rows requested, product=%s, granularity=%ss).",
                target,
                product,
                granularity,
            )
        df_off = _prepare_offline_slice(
            offline_source,
            target=target,
            product=product,
            granularity=granularity,
        )
        if len(df_off) < fb_buy.STRUCT_SUPPORT_WINDOW:
            raise RuntimeError("Offline source does not contain 5,000 candles required for structural features.")
        df_off = df_off.tail(fb_buy.STRUCT_SUPPORT_WINDOW).reset_index(drop=True)
        if logger:
            _log_timing(
                "download_recent_candles (offline source)",
                time.perf_counter() - overall_start,
                rows=len(df_off),
                warn_threshold=5.0,
                logger=logger,
            )
        return df_off

    attempt = 0
    retry_delay = BACKBONE_RETRY_DELAY
    while True:
        attempt += 1
        try:
            # Primary: Bitfinex 5k backbone (+ buffer)
            try:
                if logger:
                    logger.debug(
                        "Downloading %s candles (+buffer) from Bitfinex (%s) for structural context.",
                        fb_buy.STRUCT_SUPPORT_WINDOW,
                        product,
                    )
                bitfinex_start = time.perf_counter()
                raw = _fetch_bitfinex_slice(
                    product=product,
                    limit=max(fb_buy.STRUCT_SUPPORT_WINDOW + 1, target + 1),
                    granularity=granularity,
                )
                if logger:
                    _log_timing(
                        "Bitfinex backbone download",
                        time.perf_counter() - bitfinex_start,
                        rows=len(raw),
                        warn_threshold=8.0,
                        logger=logger,
                    )
            except Exception as exc:  # noqa: BLE001
                if logger:
                    logger.warning("Bitfinex backbone fetch failed: %s — falling back to Binance.US history.", exc)
                raw = _fetch_binanceus_history(
                    product=product,
                    target=max(fb_buy.STRUCT_SUPPORT_WINDOW + 1, target + 1),
                    granularity=granularity,
                )

            if len(raw) < fb_buy.STRUCT_SUPPORT_WINDOW:
                raise RuntimeError(
                    f"Backbone source returned only {len(raw)} candles (need {fb_buy.STRUCT_SUPPORT_WINDOW}). Aborting."
                )

            # Replace the most recent segment with Binance.US candles to capture trade-count/taker-buy fields.
            cb_slice_start = time.perf_counter()
            try:
                cb_recent = _fetch_binanceus_slice(
                    product=product,
                    limit=COINBASE_REPLACEMENT_ROWS,
                    granularity=granularity,
                    timeout=BINANCEUS_TIMEOUT,
                )
                source_label = "Binance.US"
            except Exception as exc:  # noqa: BLE001
                if logger:
                    logger.warning("Binance.US replacement slice failed: %s — falling back to Coinbase.", exc)
                cb_recent = _fetch_coinbase_slice(
                    product=product,
                    limit=COINBASE_REPLACEMENT_ROWS,
                    granularity=granularity,
                    timeout=COINBASE_TIMEOUT,
                )
                source_label = "Coinbase"
            _log_timing(
                f"{source_label} replacement slice (last {COINBASE_REPLACEMENT_ROWS})",
                time.perf_counter() - cb_slice_start,
                rows=len(cb_recent) if cb_recent is not None else None,
                warn_threshold=5.0,
                logger=logger,
            )
            # Drop the Bitfinex portion that overlaps the replacement window and append Coinbase.
            effective_repl = min(COINBASE_REPLACEMENT_ROWS, len(raw), len(cb_recent))
            cutoff_ts = raw["open_time"].iloc[-effective_repl]
            bitfinex_kept = len(raw) - effective_repl
            raw = raw[raw["open_time"] < cutoff_ts].copy()
            raw = pd.concat([raw, cb_recent.tail(effective_repl)], ignore_index=True)
            raw.sort_values("open_time", inplace=True)
            # If there is any accidental overlap on timestamps, keep Coinbase (last).
            raw.drop_duplicates(subset=["open_time"], keep="last", inplace=True)
            raw.reset_index(drop=True, inplace=True)
            if logger:
                logger.info(
                    "Applied Coinbase replacement slice: bitfinex_kept=%s coinbase_rows=%s total=%s",
                    bitfinex_kept,
                    effective_repl,
                    len(raw),
                )

            # Validate spacing on final context window
            if len(raw) < fb_buy.STRUCT_SUPPORT_WINDOW:
                raise RuntimeError("Final candle frame shorter than 5,000 after validation; aborting.")
            epochs = raw["open_time"].astype("int64") // 10**9
            # Optional warning if the newest 60 bars are not perfectly spaced; do not abort.
            diffs = np.diff(epochs.to_numpy())
            if len(diffs) >= 60:
                tail = diffs[-60:]
                if not np.all(tail == granularity) and logger:
                    logger.warning("Newest 60 bars show spacing irregularities; proceeding anyway.")
            if logger:
                _log_timing(
                    "download_recent_candles (total)",
                    time.perf_counter() - overall_start,
                    rows=len(raw),
                    warn_threshold=10.0,
                    logger=logger,
                )
                if attempt > 1:
                    logger.info("Backbone history fetch succeeded on attempt %s.", attempt)
            return raw
        except Exception as exc:  # noqa: BLE001
            wait_seconds = min(retry_delay, BACKBONE_RETRY_MAX_DELAY)
            if logger:
                logger.warning(
                    "Backbone download attempt %s failed: %s. Retrying in %.1fs.",
                    attempt,
                    exc,
                    wait_seconds,
                )
            time.sleep(wait_seconds)
            retry_delay = min(retry_delay * BACKBONE_RETRY_BACKOFF, BACKBONE_RETRY_MAX_DELAY)


# --------------------------------------------------------------------------------------
# Feature preparation
# --------------------------------------------------------------------------------------


def normalise_candles(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if raw_df.empty:
        raise ValueError("No candles provided for normalisation.")
    buy_prepared = fb_buy.prepare_new_kline_dataframe(
        raw_df.copy(),
        enable_predictive=True,
        predictive_generator=_PREDICTIVE_GENERATOR,
    )
    sell_prepared = fb_sell.prepare_new_kline_dataframe(
        raw_df.copy(),
        enable_predictive=True,
        predictive_generator=_PREDICTIVE_GENERATOR,
    )
    buy_norm = fb_buy.normalize_new_kline_features(buy_prepared)
    sell_norm = fb_sell.normalize_new_kline_features(sell_prepared)
    return buy_norm, sell_norm


def compute_indicator_frame(price_window: pd.DataFrame) -> pd.DataFrame:
    # Lazy import to avoid pulling pygame dependencies unless required later.
    from analyze import engineer_features  # pylint: disable=import-outside-toplevel

    df = price_window.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    feats = engineer_features(df)
    feats.reset_index(drop=True, inplace=True)
    return feats


def load_offline_candles(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Offline candle file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(path)
    elif suffix in {".csv", ".txt"}:
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported offline candle format for {path}")
    if df.empty:
        raise RuntimeError(f"Offline candle file {path} contains no rows.")
    return df


# --------------------------------------------------------------------------------------
# Trade management
# --------------------------------------------------------------------------------------


class TradeTracker:
    def __init__(
        self,
        buy_threshold: float,
        sell_threshold: float,
        max_hold_minutes: Optional[int] = None,
        *,
        profile_id: str = "default",
        label: Optional[str] = None,
        trade_size_sol: Optional[float] = None,
        slippage_bps: Optional[float] = None,
    ) -> None:
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold
        self.max_hold_minutes = max_hold_minutes
        self.active: Optional[LiveTrade] = None
        self.history: List[LiveTrade] = []
        self.markers: List[MarkerRecord] = []
        self._counter = 0
        self.profile_id = profile_id
        self.label = label or profile_id
        self.trade_size_sol = trade_size_sol
        if slippage_bps is None:
            slippage_bps = getattr(fb_buy, "SLIPPAGE_BPS", 50.0)
        self.base_slippage_bps = float(slippage_bps)

    @property
    def open_trade(self) -> Optional[LiveTrade]:
        return self.active

    def _fees_pct(self) -> float:
        return FEE_PERCENT_PER_SIDE * 2.0

    def _eligible_to_enter(self, signal: SignalSnapshot) -> Tuple[bool, str]:
        score = signal.buy_confidence
        if signal.sell_confidence >= self.sell_threshold:
            return False, (
                f"sell confidence {signal.sell_confidence:.4f} ≥ threshold {self.sell_threshold:.4f}; "
                "suppressing entry"
            )
        if score >= self.buy_threshold:
            return True, f"buy confidence {score:.4f} ≥ threshold {self.buy_threshold:.4f}"
        return False, f"buy confidence {score:.4f} < threshold {self.buy_threshold:.4f}"

    def _eligible_to_exit(self, signal: SignalSnapshot) -> Tuple[bool, str]:
        score = signal.sell_confidence
        if self.active and getattr(self.active, "exit_pending", False):
            return False, "exit already pending"
        if score >= self.sell_threshold:
            return True, f"sell confidence {score:.4f} ≥ threshold {self.sell_threshold:.4f}"
        if self.active and self.max_hold_minutes is not None:
            delta = signal.timestamp - self.active.entry_time
            minutes = delta.total_seconds() / 60.0
            if minutes >= self.max_hold_minutes:
                return True, f"max hold {self.max_hold_minutes}m reached"
        return False, f"sell confidence {score:.4f} < threshold {self.sell_threshold:.4f}"

    def on_signal(self, signal: SignalSnapshot) -> Optional[Dict[str, str]]:
        if self.active is None:
            eligible, reason = self._eligible_to_enter(signal)
            if eligible:
                return self._enter(signal, reason)
        else:
            eligible, reason = self._eligible_to_exit(signal)
            if eligible:
                return self._exit(signal, reason)
        return None

    def _enter(self, signal: SignalSnapshot, reason: str) -> Dict[str, str]:
        self._counter += 1
        entry_fill = signal.metadata.get("entry_price")
        try:
            entry_fill = float(entry_fill)
        except (TypeError, ValueError):
            entry_fill = float("nan")
        if not np.isfinite(entry_fill):
            entry_fill = signal.close_price
        trade = LiveTrade(
            index=self._counter,
            profile_id=self.profile_id,
            profile_label=self.label,
            entry_time=signal.timestamp,
            entry_price=entry_fill,
            entry_confidence=signal.buy_confidence,
            entry_expected_roi=signal.buy_expected_roi,
            notes=[],
            entry_snapshot=signal,
        )
        if self.trade_size_sol is not None:
            trade.entry_size_sol = self.trade_size_sol
        trade.entry_slippage_bps = self.base_slippage_bps
        trade.exit_slippage_bps = self.base_slippage_bps
        self.active = trade
        self.history.append(trade)
        self.markers.append(
            MarkerRecord(
                trade_index=trade.index,
                profile_id=self.profile_id,
                profile_label=self.label,
                marker_type="buy",
                timestamp=trade.entry_time,
                price=trade.entry_price,
                expected_roi=signal.buy_expected_roi,
                confidence=signal.buy_confidence,
            )
        )
        message = (
            f"[{self.label}] Opened trade #{trade.index} @ {trade.entry_price:.4f} | "
            f"conf {signal.buy_confidence:.3f}"
        )
        return {
            "kind": "open",
            "message": message,
            "reason": reason,
            "profile_id": self.profile_id,
            "profile_label": self.label,
            "trade": trade,
        }

    def _exit(self, signal: SignalSnapshot, reason: str) -> Dict[str, str]:
        trade = self.active
        assert trade is not None

        exit_fill = signal.metadata.get("exit_price")
        try:
            exit_fill = float(exit_fill)
        except (TypeError, ValueError):
            exit_fill = float("nan")
        if not np.isfinite(exit_fill):
            exit_fill = signal.close_price
        if not getattr(trade, "entry_live_filled", True):
            self.rollback_entry(trade, "cancelled_before_fill")
            LOGGER.info("[%s] Pending entry #%s cancelled before fill due to exit signal.", self.label, trade.index)
            return None

        trade.exit_time = signal.timestamp
        trade.exit_price = exit_fill
        trade.exit_confidence = signal.sell_confidence
        trade.exit_expected_roi = signal.sell_expected_roi
        trade.holding_minutes = (trade.exit_time - trade.entry_time).total_seconds() / 60.0

        gross = (trade.exit_price - trade.entry_price) / trade.entry_price * 100.0
        net = gross - self._fees_pct()
        trade.net_return_pct = net
        trade.status = "closed"

        self.markers.append(
            MarkerRecord(
                trade_index=trade.index,
                profile_id=self.profile_id,
                profile_label=self.label,
                marker_type="sell",
                timestamp=trade.exit_time,
                price=trade.exit_price,
                expected_roi=signal.sell_expected_roi,
                confidence=signal.sell_confidence,
                net_return=net,
            )
        )
        self.active = None
        message = (
            f"[{self.label}] Closed trade #{trade.index} @ {trade.exit_price:.4f} | "
            f"net {net:.3f}% | hold {trade.holding_minutes:.1f} min"
        )
        return {
            "kind": "close",
            "message": message,
            "reason": reason,
            "profile_id": self.profile_id,
            "profile_label": self.label,
            "trade": trade,
        }

    def rollback_entry(self, trade: LiveTrade, reason: str) -> None:
        if trade not in self.history:
            return
        if self.active is trade:
            self.active = None
        self.history = [t for t in self.history if t is not trade]
        self.markers = [
            marker
            for marker in self.markers
            if not (marker.trade_index == trade.index and marker.marker_type == "buy")
        ]
        trade.status = "cancelled"
        trade.notes.append(f"entry_cancelled:{reason}")
        trade.entry_snapshot = None
        trade.next_entry_retry_ts = None
        trade.realized_pnl_usd = None
        trade.realized_pnl_pct = None
        trade.realized_pnl_sol = None

    def reinstate_trade(self, trade: LiveTrade, reason: str) -> None:
        if trade not in self.history:
            self.history.append(trade)
        self.markers = [
            marker
            for marker in self.markers
            if not (marker.trade_index == trade.index and marker.marker_type == "sell")
        ]
        trade.exit_time = None
        trade.exit_price = None
        trade.exit_confidence = None
        trade.exit_expected_roi = None
        trade.exit_fill_price = None
        trade.exit_tx_id = None
        trade.exit_size_sol = None
        trade.exit_slippage_pct = None
        trade.exit_fee_pct = None
        trade.holding_minutes = None
        trade.net_return_pct = None
        trade.realized_pnl_usd = None
        trade.realized_pnl_pct = None
        trade.realized_pnl_sol = None
        trade.simulated_real_diff_pct = None
        trade.status = "open"
        trade.notes.append(f"exit_retry:{reason}")
        self.active = trade

    def summary(self) -> Dict[str, Any]:
        closed = [t for t in self.history if t.status == "closed" and t.net_return_pct is not None]
        open_count = 1 if self.active else 0
        sim_net = [t.net_return_pct for t in closed if t.net_return_pct is not None]
        real_net = [t.realized_pnl_pct for t in closed if t.realized_pnl_pct is not None]
        real_usd = [t.realized_pnl_usd for t in closed if t.realized_pnl_usd is not None]
        entry_usd = [t.entry_notional_usd for t in closed if t.entry_notional_usd is not None]
        total_sim = float(np.sum(sim_net)) if sim_net else 0.0
        total_real = float(np.sum(real_net)) if real_net else total_sim
        total_real_usd = float(np.sum(real_usd)) if real_usd else 0.0
        total_entry_usd = float(np.sum(entry_usd)) if entry_usd else 0.0
        avg_sim = float(total_sim / len(sim_net)) if sim_net else 0.0
        avg_real = float(total_real / len(real_net)) if real_net else avg_sim
        return_pct_usd = (total_real_usd / total_entry_usd * 100.0) if total_entry_usd > 0 else 0.0
        hold_minutes = [t.holding_minutes for t in closed if t.holding_minutes is not None]
        avg_hold = float(np.mean(hold_minutes)) if hold_minutes else 0.0
        wins = sum(
            1
            for t in closed
            if (t.realized_pnl_pct if t.realized_pnl_pct is not None else t.net_return_pct or 0) > 0
        )
        losses = sum(
            1
            for t in closed
            if (t.realized_pnl_pct if t.realized_pnl_pct is not None else t.net_return_pct or 0) <= 0
        )
        return {
            "profile_id": self.profile_id,
            "profile_label": self.label,
            "trades_total": len(self.history),
            "trades_closed": len(closed),
            "trades_open": open_count,
            "wins": wins,
            "losses": losses,
            "pnl_sum_pct": total_real,
            "pnl_sum_pct_sim": total_sim,
            "pnl_avg_pct": avg_real,
            "pnl_avg_pct_sim": avg_sim,
            "pnl_sum_usd": total_real_usd,
            "pnl_entry_usd": total_entry_usd,
            "pnl_return_pct_usd": return_pct_usd,
            "avg_hold_minutes": avg_hold,
        }

    def markers_dataframe(self) -> pd.DataFrame:
        if not self.markers:
            return pd.DataFrame(columns=["trade_index", "marker_type", "timestamp", "price"])
        df = pd.DataFrame([m.to_dict() for m in self.markers])
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df.sort_values(["timestamp", "marker_type"]).reset_index(drop=True)


class ThresholdManager:
    def __init__(self, max_hold_minutes: Optional[int] = None) -> None:
        self.max_hold_minutes = max_hold_minutes
        self.trackers: Dict[str, TradeTracker] = {}
        self.configs: Dict[str, ThresholdConfig] = {}
        self.order: List[str] = []
        # Optional back-references injected by LiveTradingSession/ExecutionManager so
        # emergency exits can reuse the full logging/ledger pipeline.
        self.session: Optional["LiveTradingSession"] = None
        self.executor: Optional["ExecutionManager"] = None
        self.trade_series_path: Optional[Path] = None
        self.ledger_path: Optional[Path] = None

    def bind_session(self, session: "LiveTradingSession") -> None:
        self.session = session

    def bind_executor(self, executor: "ExecutionManager") -> None:
        self.executor = executor
        # Reuse writer paths from the executor so forced exits persist like normal exits.
        self.trade_series_path = getattr(executor, "trade_series_path", None)
        self.ledger_path = getattr(executor, "ledger_path", None)

    def bootstrap(self, configs: Iterable[ThresholdConfig]) -> None:
        self.set_thresholds(list(configs))

    def set_thresholds(self, configs: Iterable[ThresholdConfig]) -> None:
        new_order: List[str] = []
        for cfg in configs:
            new_order.append(cfg.identifier)
            self.configs[cfg.identifier] = cfg
            if cfg.identifier in self.trackers:
                tracker = self.trackers[cfg.identifier]
                tracker.buy_threshold = cfg.buy_threshold
                tracker.sell_threshold = cfg.sell_threshold
                tracker.label = cfg.label
                tracker.trade_size_sol = cfg.trade_size_sol
                tracker.base_slippage_bps = getattr(cfg, "slippage_bps", tracker.base_slippage_bps)
            else:
                tracker = TradeTracker(
                    cfg.buy_threshold,
                    cfg.sell_threshold,
                    self.max_hold_minutes,
                    profile_id=cfg.identifier,
                    label=cfg.label,
                    trade_size_sol=cfg.trade_size_sol,
                    slippage_bps=getattr(cfg, "slippage_bps", None),
                )
                self.trackers[cfg.identifier] = tracker
        obsolete = [tid for tid in self.trackers.keys() if tid not in new_order]
        for tid in obsolete:
            LOGGER.info("Removing threshold profile %s", tid)
            self.trackers.pop(tid, None)
            self.configs.pop(tid, None)
        self.order = new_order

    def profiles(self) -> List[ThresholdConfig]:
        return [self.configs[tid] for tid in self.order if tid in self.configs]

    def primary(self) -> Optional[ThresholdConfig]:
        for tid in self.order:
            cfg = self.configs.get(tid)
            if cfg:
                return cfg
        return None

    def primary_tracker(self) -> Optional[TradeTracker]:
        """
        Return the tracker for the primary threshold profile (first in order).
        Falls back to any available tracker if order/config is missing so live
        calls remain resilient after dynamic reconfigurations.
        """
        for tid in self.order:
            tracker = self.trackers.get(tid)
            if tracker is not None:
                return tracker
        for tracker in self.trackers.values():
            if tracker is not None:
                return tracker
        return None

    def on_signal(self, signal: SignalSnapshot) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        for tid in self.order:
            tracker = self.trackers.get(tid)
            if tracker is None:
                continue
            event = tracker.on_signal(signal)
            if event:
                event["buy_threshold"] = tracker.buy_threshold
                event["sell_threshold"] = tracker.sell_threshold
                events.append(event)
        return events

    def force_exit(self, profile_id: str, price: float, snapshot: SignalSnapshot, reason: str) -> Optional[Dict[str, Any]]:
        tracker = self.trackers.get(profile_id)
        if tracker is None or tracker.active is None:
            return None
        synthetic = replace(snapshot, close_price=price)
        event = tracker._exit(synthetic, reason)
        if event:
            event["forced"] = True
        return event

    def cancel_trade_entry(self, profile_id: str, trade: LiveTrade, reason: str) -> None:
        tracker = self.trackers.get(profile_id)
        if tracker is None:
            return
        tracker.rollback_entry(trade, reason)

    def reinstate_trade(self, profile_id: str, trade: LiveTrade, reason: str) -> None:
        tracker = self.trackers.get(profile_id)
        if tracker is None:
            return
        tracker.reinstate_trade(trade, reason)

    def active_trades(self) -> List[LiveTrade]:
        trades: List[LiveTrade] = []
        for tid in self.order:
            tracker = self.trackers.get(tid)
            if tracker and tracker.active is not None:
                trades.append(tracker.active)
        return trades

    def force_close_open_trades(
        self,
        *,
        exit_price: Optional[float] = None,
        exit_tx: Optional[str] = None,
        reason: str = "shutdown",
    ) -> int:
        """
        Force-close any open trades and persist them to the ledger.

        This is invoked during emergency shutdown/KeyboardInterrupt paths. It reuses
        the ExecutionManager's accounting helpers so the forced exit is indistinguishable
        from a normal exit in the ledger and trade_series logs.
        """
        active = list(self.active_trades())
        if not active:
            return 0
        timestamp = datetime.now(timezone.utc)
        price_fallback = exit_price
        if price_fallback is None:
            last_snap = self.session.last_snapshot if self.session is not None else None
            price_fallback = last_snap.close_price if last_snap else 0.0

        class _Snapshot:
            def __init__(self, ts: datetime, price: float) -> None:
                self.timestamp = ts
                self.close_price = price

        snapshot = _Snapshot(timestamp, price_fallback)
        closed = 0
        exec_mgr = getattr(self, "executor", None)
        for trade in active:
            trade.exit_time = snapshot.timestamp
            trade.exit_price = exit_price or snapshot.close_price or trade.entry_price or 0.0
            trade.exit_fill_price = trade.exit_price
            trade.exit_tx_id = exit_tx or trade.exit_tx_id
            last_snap = self.session.last_snapshot if self.session is not None else None
            if last_snap:
                trade.exit_confidence = getattr(last_snap, "sell_confidence", None)
                trade.exit_expected_roi = getattr(last_snap, "sell_expected_roi", None)
            # Keep sizing consistent with the last known allocation.
            trade.exit_size_sol = trade.exit_size_sol or trade.entry_size_sol
            if exec_mgr is not None:
                trade.exit_size_sol = trade.exit_size_sol or getattr(exec_mgr, "trade_size_sol", None)
            trade.holding_minutes = (trade.exit_time - trade.entry_time).total_seconds() / 60.0
            trade.status = "closed"
            trade.notes.append(f"forced_exit:{reason}")
            if exec_mgr is not None:
                trade.realized_pnl_sol, trade.realized_pnl_pct = exec_mgr._compute_realized(trade)
                if trade.net_return_pct is None and trade.realized_pnl_pct is not None:
                    trade.net_return_pct = trade.realized_pnl_pct
                exec_mgr._write_legal_doc(trade, side="sell", snapshot=snapshot)
                exec_mgr._append_ledger_row(trade, snapshot)
                log_path = getattr(exec_mgr, "trade_series_path", None)
            else:
                entry_price = trade.entry_price or 0.0
                exit_ref = trade.exit_price or 0.0
                trade.realized_pnl_sol = 0.0
                trade.realized_pnl_pct = ((exit_ref - entry_price) / entry_price * 100.0) if entry_price else 0.0
                if trade.net_return_pct is None:
                    trade.net_return_pct = trade.realized_pnl_pct
                log_path = self.trade_series_path
            tracker = self.trackers.get(trade.profile_id)
            if tracker and tracker.active is trade:
                tracker.active = None
                tracker.markers.append(
                    MarkerRecord(
                        trade_index=trade.index,
                        profile_id=trade.profile_id,
                        profile_label=trade.profile_label,
                        marker_type="sell",
                        timestamp=trade.exit_time,
                        price=trade.exit_price,
                        expected_roi=trade.exit_expected_roi or 0.0,
                        confidence=trade.exit_confidence or 0.0,
                        net_return=trade.net_return_pct or 0.0,
                    )
                )
            target_log = log_path or self.trade_series_path
            if target_log:
                with target_log.open("a", encoding="utf-8") as handle:
                    handle.write(
                        f"{snapshot.timestamp.isoformat()} | FORCED EXIT {trade.profile_label} #{trade.index} | "
                        f"fill={(trade.exit_fill_price or 0.0):.6f} | size={(trade.exit_size_sol or 0.0):.6f} | "
                        f"tx={trade.exit_tx_id or exit_tx or 'forced'} | reason={reason}\n"
                    )
            closed += 1
        return closed

    def summary(self) -> Dict[str, Any]:
        aggregate: Dict[str, Any] = {
            "profiles": 0,
            "trades_total": 0,
            "trades_closed": 0,
            "trades_open": 0,
            "wins": 0,
            "losses": 0,
            "pnl_sum_pct": 0.0,
            "pnl_sum_pct_sim": 0.0,
            "pnl_avg_pct": 0.0,
            "pnl_avg_pct_sim": 0.0,
            "pnl_sum_usd": 0.0,
            "pnl_entry_usd": 0.0,
            "pnl_return_pct_usd": 0.0,
            "avg_hold_minutes": 0.0,
        }
        per_threshold: List[Dict[str, Any]] = []
        closed_count = 0
        hold_weight = 0.0
        for tid in self.order:
            tracker = self.trackers.get(tid)
            cfg = self.configs.get(tid)
            if tracker is None or cfg is None:
                continue
            stats = tracker.summary()
            stats.update(
                {
                    "buy_threshold": cfg.buy_threshold,
                    "sell_threshold": cfg.sell_threshold,
                    "is_primary": cfg.is_primary,
                }
            )
            per_threshold.append(stats)
            aggregate["profiles"] += 1
            aggregate["trades_total"] += stats["trades_total"]
            aggregate["trades_closed"] += stats["trades_closed"]
            aggregate["trades_open"] += stats["trades_open"]
            aggregate["wins"] += stats["wins"]
            aggregate["losses"] += stats["losses"]
            aggregate["pnl_sum_pct"] += stats["pnl_sum_pct"]
            aggregate["pnl_sum_pct_sim"] += stats.get("pnl_sum_pct_sim", stats["pnl_sum_pct"])
            aggregate["pnl_sum_usd"] += stats.get("pnl_sum_usd", 0.0)
            aggregate["pnl_entry_usd"] += stats.get("pnl_entry_usd", 0.0)
            closed_count += stats["trades_closed"]
            hold_weight += stats["avg_hold_minutes"] * stats["trades_closed"]
        if closed_count:
            aggregate["pnl_avg_pct"] = aggregate["pnl_sum_pct"] / closed_count
            aggregate["pnl_avg_pct_sim"] = aggregate["pnl_sum_pct_sim"] / closed_count
            aggregate["avg_hold_minutes"] = hold_weight / closed_count
        if aggregate["pnl_entry_usd"] > 0:
            aggregate["pnl_return_pct_usd"] = (aggregate["pnl_sum_usd"] / aggregate["pnl_entry_usd"]) * 100.0
        return {"aggregate": aggregate, "per_threshold": per_threshold}

    def markers_dataframe(self) -> pd.DataFrame:
        frames: List[pd.DataFrame] = []
        for tid in self.order:
            tracker = self.trackers.get(tid)
            if tracker is None:
                continue
            df = tracker.markers_dataframe()
            if not df.empty:
                frames.append(df)
        if not frames:
            return pd.DataFrame(
                columns=[
                    "trade_index",
                    "profile_id",
                    "profile_label",
                    "marker_type",
                    "timestamp",
                    "price",
                    "expected_roi",
                    "confidence",
                    "net_return",
                ]
            )
        combined = pd.concat(frames, ignore_index=True)
        combined.sort_values(["timestamp", "profile_id", "marker_type"], inplace=True)
        combined.reset_index(drop=True, inplace=True)
        return combined

    def threshold_span(self) -> Tuple[float, float, float, float]:
        buys = [cfg.buy_threshold for cfg in self.profiles()]
        sells = [cfg.sell_threshold for cfg in self.profiles()]
        if not buys or not sells:
            return (0.0, 0.0, 0.0, 0.0)
        return (min(buys), max(buys), min(sells), max(sells))

    def count(self) -> int:
        return len(self.order)


class JupiterClient:
    """
    Thin wrapper around Jupiter's swap API using versioned transactions.

    Jupiter fully migrated from the legacy ``/v6`` endpoints to ``/swap/v1`` in
    October 2025; this client now normalises any user‑provided base URL into a
    set of safe ``/swap/v1`` hosts while still keeping ``/v6`` as a final
    fallback for gasless/shared flows. The normalisation logic is kept inside a
    static helper so it can be unit‑tested without hitting the network.
    """

    PRIORITY_CONFIG = {
        "priorityLevelWithMaxLamports": {"priorityLevel": "high", "maxLamports": 7_000_000},
    }

    @staticmethod
    def _derive_hosts(api_url: str) -> Tuple[List[str], List[str]]:
        """
        Return (v1_hosts, v6_hosts) lists after scrubbing any trailing path
        fragments from the supplied URL. We try to be permissive: callers can
        pass ``https://api.jup.ag``, ``.../swap/v1``, or ``.../v6`` and we
        will generate the canonical host lists automatically.
        """

        base = (api_url or "").strip().rstrip("/") or "https://api.jup.ag"
        # Strip common suffixes so we can append both /swap/v1 and /v6 cleanly.
        for suffix in ("/swap/v1/quote", "/swap/v1/swap", "/swap/v1", "/v6/quote", "/v6/swap", "/v6", "/quote", "/swap"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break

        v1_hosts = [
            f"{base}/swap/v1",
            "https://api.jup.ag/swap/v1",
            "https://quote-api.jup.ag/swap/v1",
        ]
        v6_hosts = [
            base,
            "https://quote-api.jup.ag",
            "https://api.jup.ag",
        ]
        # Deduplicate while preserving order and trim trailing slashes
        v1_hosts = list(dict.fromkeys([h.rstrip("/") for h in v1_hosts]))
        v6_hosts = list(dict.fromkeys([h.rstrip("/") for h in v6_hosts]))
        return v1_hosts, v6_hosts

    def __init__(self, api_url: str, rpc_url: str, private_key: str, slippage_bps: float, api_key: Optional[str] = None) -> None:
        if (
            SoldersKeypair is None
            or SoldersVersionedTx is None
            or SoldersSignature is None
            or SolanaRPCClient is None
            or TxOpts is None
        ):
            raise RuntimeError("Solana runtime dependencies are unavailable; install 'solders' and 'solana'.")

        self.rpc_url = rpc_url
        self.slippage_bps = float(slippage_bps)

        # Build endpoint sets up‑front so we never double-append path segments.
        self.v1_hosts, self.v6_hosts = self._derive_hosts(api_url)
        self.quote_endpoints = [f"{host}/quote" for host in self.v1_hosts]
        self.swap_endpoints = [f"{host}/swap" for host in self.v1_hosts]
        LOGGER.debug("Jupiter hosts v1=%s | v6=%s", self.v1_hosts, self.v6_hosts)

        # Legacy helpers kept for compatibility with the existing method names.
        self.legacy_hosts = self.v1_hosts

        self.http = requests.Session()
        self.api_key: Optional[str] = api_key or JUP_API_KEY
        key_input = private_key.strip()
        try:
            self.keypair = SoldersKeypair.from_base58_string(key_input)
        except Exception as exc:  # noqa: BLE001
            if base58 is None:
                raise RuntimeError("base58 package missing; cannot decode private key.") from exc
            try:
                secret_bytes = base58.b58decode(key_input)
            except Exception as inner_exc:  # noqa: BLE001
                raise ValueError("Failed to decode provided Solana private key.") from inner_exc
            length = len(secret_bytes)
            if length == 64:
                self.keypair = SoldersKeypair.from_bytes(secret_bytes)
            elif length == 32 and hasattr(SoldersKeypair, "from_seed"):
                self.keypair = SoldersKeypair.from_seed(secret_bytes)
            else:
                raise ValueError(
                    f"Unexpected Solana private key length ({length} bytes); expected 32-byte seed or 64-byte keypair."
                ) from exc
        self.public_key: SoldersPubkey = self.keypair.pubkey()
        self.public_key_str = str(self.public_key)
        self.rpc = SolanaRPCClient(self.rpc_url)
        self._public_key_py: Optional[SolanaPublicKey] = None
        self._solana_keypair: Optional[SolanaKeypair] = None
        if SolanaPublicKey is not None:
            try:
                self._public_key_py = SolanaPublicKey(self.public_key_str)
            except Exception:
                self._public_key_py = None
        if SolanaKeypair is not None:
            try:
                secret_bytes = bytes(self.keypair.to_bytes())
                self._solana_keypair = SolanaKeypair.from_secret_key(secret_bytes)
            except Exception:
                self._solana_keypair = None
        self._ata_ready: Set[str] = set()
        self._min_rent_lamports: Optional[int] = None
        if TOKEN_PROGRAM_IDS:
            self.token_program_ids = TOKEN_PROGRAM_IDS
        else:
            fallback_program = _safe_solders_pubkey(os.getenv("SPL_TOKEN_PROGRAM_ID"))
            self.token_program_ids = [fallback_program] if fallback_program is not None else []

    def min_token_rent_lamports(self) -> int:
        """
        Return (cached) rent‑exempt threshold for a token account. Falls back to a static
        constant if the RPC call fails so we always have a conservative floor.
        """
        if self._min_rent_lamports is not None:
            return self._min_rent_lamports
        try:
            resp = self.rpc.get_minimum_balance_for_rent_exemption(SPL_TOKEN_ACCOUNT_SIZE)
            if isinstance(resp, dict):
                self._min_rent_lamports = int(resp.get("result", 0) or resp.get("value", 0) or 0)
            else:
                self._min_rent_lamports = int(getattr(resp, "value", 0) or 0)
        except Exception:  # noqa: BLE001
            self._min_rent_lamports = 2_100_000  # slightly above observed 2_039_280 rent value
        if self._min_rent_lamports <= 0:
            self._min_rent_lamports = 2_100_000
        return self._min_rent_lamports

    def get_balance_sol(self) -> float:
        resp = self.rpc.get_balance(self.public_key)
        lamports: Optional[int]
        if hasattr(resp, "value"):
            lamports = getattr(resp, "value", 0)
        elif isinstance(resp, dict):
            lamports = resp.get("result", {}).get("value", 0)  # type: ignore[arg-type]
        else:
            lamports = int(resp) if resp is not None else 0
        lamports = lamports or 0
        return float(lamports) / LAMPORTS_PER_SOL

    def get_token_balance(self, mint: str) -> float:
        if TokenAccountOpts is None or SolanaPublicKey is None:
            LOGGER.warning("TokenAccountOpts unavailable; cannot fetch SPL balance for %s.", mint)
            return 0.0
        try:
            owner_pk = self._public_key_py or SolanaPublicKey(self.public_key_str)
        except Exception:
            owner_pk = SolanaPublicKey(self.public_key_str)
        try:
            mint_pk = SolanaPublicKey(mint)
        except Exception:
            mint_pk = SolanaPublicKey(mint)
        opts = TokenAccountOpts(mint=mint_pk, encoding="jsonParsed")
        try:
            resp = self.rpc.get_token_accounts_by_owner(owner_pk, opts, commitment=COMMITMENT_PROCESSED)
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("Token balance query failed for mint %s: %s", mint, exc)
            resp = {}
        entries: Any = []
        if isinstance(resp, dict):
            result_block = resp.get("result", {})
            if isinstance(result_block, dict):
                entries = result_block.get("value", [])
        totals_by_account: Dict[str, float] = {}
        for entry in entries or []:
            data = None
            account_pubkey = None
            if hasattr(entry, "account"):
                account_pubkey = getattr(entry, "pubkey", None)
                try:
                    data = entry.account.data.parsed  # type: ignore[attr-defined]
                except Exception:
                    pass
            if data is None and isinstance(entry, dict):
                account_pubkey = entry.get("pubkey")
                account = entry.get("account", {})
                parsed = account.get("data", {}).get("parsed") if isinstance(account.get("data"), dict) else None
                data = parsed
            if not data:
                continue
            info = data.get("info", {})
            token_amount = info.get("tokenAmount", {})
            ui_amount = token_amount.get("uiAmount")
            if ui_amount is None:
                ui_amount_str = token_amount.get("uiAmountString")
                if ui_amount_str is not None:
                    try:
                        ui_amount = float(ui_amount_str)
                    except Exception:
                        ui_amount = None
            if ui_amount is None:
                amount_raw = token_amount.get("amount")
                decimals = token_amount.get("decimals")
                try:
                    amount_int = int(amount_raw)
                    decimals_int = int(decimals or 0)
                    ui_amount = amount_int / (10 ** decimals_int) if decimals_int >= 0 else float(amount_int)
                except Exception:
                    ui_amount = 0.0
            try:
                amount_value = float(ui_amount or 0.0)
            except Exception:
                continue
            if account_pubkey is None:
                totals_by_account[f"anon-{len(totals_by_account)}"] = amount_value
            else:
                totals_by_account[str(account_pubkey)] = amount_value
        total = float(sum(totals_by_account.values()))
        if total > 0:
            return total
        # Fallback: check associated token account directly
        try:
            ata = get_associated_token_address(owner_pk, mint_pk)
            ata_info = self.rpc.get_token_account_balance(ata, commitment=COMMITMENT_PROCESSED)
            if isinstance(ata_info, dict):
                val = ata_info.get("result", {}).get("value", {})
                ui_amount = val.get("uiAmount")
                if ui_amount is not None:
                    return float(ui_amount)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("ATA balance fallback failed for %s: %s", mint, exc)
        return 0.0

    def ensure_token_account(self, mint: str) -> Optional[str]:
        if mint in self._ata_ready:
            return None
        if self._public_key_py is None or self._solana_keypair is None or Transaction is None:
            return None
        mint_key = SolanaPublicKey(mint)
        ata = get_associated_token_address(self._public_key_py, mint_key)
        try:
            info = self.rpc.get_account_info(ata)
            value = info.get("result", {}).get("value") if isinstance(info, dict) else getattr(info, "value", None)
            if value is not None:
                self._ata_ready.add(mint)
                return str(ata)
        except Exception:  # noqa: BLE001
            pass
        tx = Transaction()
        tx.add(
            create_associated_token_account(
                payer=self._public_key_py,
                owner=self._public_key_py,
                mint=mint_key,
            )
        )
        LOGGER.info("Creating associated token account for %s.", mint)
        opts = TxOpts(skip_preflight=False, max_retries=3)
        resp = self.rpc.send_transaction(tx, self._solana_keypair, opts=opts)
        signature = resp.get("result") if isinstance(resp, dict) else resp
        try:
            self.rpc.confirm_transaction(signature, commitment="confirmed")
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("ATA confirmation pending (%s): %s", mint, exc)
        self._ata_ready.add(mint)
        LOGGER.info("Associated token account ready for %s (tx %s).", mint, signature)
        return str(ata)

    def ensure_wallet_ready(self) -> None:
        resp = self.rpc.get_account_info(self.public_key)
        account_info: Optional[Dict[str, Any]] = None
        if isinstance(resp, dict):
            account_info = resp.get("result", {}).get("value")  # type: ignore[arg-type]
        elif hasattr(resp, "value"):
            account_info = getattr(resp, "value")
        if account_info is None:
            raise RuntimeError(
                f"Wallet {self.public_key_str} does not exist on-chain yet. "
                "Fund it with SOL (for fees) and ensure associated token accounts are created before live trading."
            )
        lamports = 0
        if isinstance(account_info, dict):
            lamports = int(account_info.get("lamports", 0) or 0)
        elif hasattr(account_info, "lamports"):
            lamports = int(getattr(account_info, "lamports") or 0)
        if lamports <= 0:
            LOGGER.warning(
                "Wallet %s reports %.6f SOL; at least 0.01 SOL is recommended to cover rent/fees.",
                self.public_key_str,
                float(lamports) / LAMPORTS_PER_SOL,
            )

    def await_signature_confirmation(self, signature: str, *, timeout: float = 20.0) -> Optional[str]:
        """
        Poll signature status until confirmation or timeout. Returns a status string or None if unknown.
        """
        deadline = time.time() + max(timeout, 1.0)
        last_status: Optional[str] = None
        while time.time() < deadline:
            try:
                resp = self.rpc.get_signature_statuses([signature], search_transaction_history=True)
            except Exception as exc:  # noqa: BLE001
                LOGGER.debug("Signature status query failed for %s: %s", signature, exc)
                time.sleep(1.0)
                continue
            if isinstance(resp, dict):
                value = resp.get("result", {}).get("value", [])
            else:
                value = getattr(resp, "value", [])
            if value and isinstance(value[0], dict):
                status = value[0].get("confirmationStatus")
                err = value[0].get("err")
                if err:
                    return "error"
                if status in ("confirmed", "finalized"):
                    return status
                last_status = status or last_status
            time.sleep(1.5)
        return last_status

    def execute_swap(
        self,
        *,
        input_mint: str,
        output_mint: str,
        amount: int,
        swap_mode: str,
        priority_lamports: Optional[int] = None,
    ) -> Dict[str, Any]:
        quote = self._fetch_quote(
            input_mint=input_mint,
            output_mint=output_mint,
            amount=amount,
            swap_mode=swap_mode,
        )
        swap_resp = self._build_swap(quote, priority_lamports=priority_lamports)
        signature = self._sign_and_send(swap_resp)
        return {
            "signature": signature,
            "in_amount": self._extract_amount(quote, ("inAmount", "inputAmount")),
            "out_amount": self._extract_amount(quote, ("outAmount", "outputAmount")),
            "input_mint": input_mint,
            "output_mint": output_mint,
            "swap_mode": swap_mode,
            "last_valid_block_height": swap_resp.get("lastValidBlockHeight"),
        }

    def _fetch_quote(
        self,
        *,
        input_mint: str,
        output_mint: str,
        amount: int,
        swap_mode: str,
    ) -> Dict[str, Any]:
        params = {
            "inputMint": input_mint,
            "outputMint": output_mint,
            "amount": str(int(amount)),
            "slippageBps": str(int(self.slippage_bps)),
            "swapMode": swap_mode,
        }
        last_err: Optional[Exception] = None
        for url in self.quote_endpoints:
            try:
                response = self.http.get(url, params=params, timeout=15)
                response.raise_for_status()
                quote_json = response.json()
                if not isinstance(quote_json, dict):
                    raise RuntimeError(f"Unexpected Jupiter quote payload: {quote_json}")
                LOGGER.debug("Fetched Jupiter quote via %s", url)
                return quote_json
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                continue
        raise RuntimeError(f"Failed to fetch Jupiter quote from all /swap/v1 endpoints: {last_err}")

    def _fetch_quote_v6(
        self,
        *,
        input_mint: str,
        output_mint: str,
        amount: int,
        swap_mode: str,
        enable_auto_slippage: bool = False,
    ) -> Dict[str, Any]:
        params = {
            "inputMint": input_mint,
            "outputMint": output_mint,
            "amount": str(int(amount)),
            "swapMode": swap_mode,
        }
        # Gasless requires the "default" mode – omit manual slippage unless explicitly requested.
        if not enable_auto_slippage:
            params["slippageBps"] = str(int(self.slippage_bps))
        last_err: Optional[Exception] = None
        for host in self.v6_hosts:
            host = host.rstrip("/")
            # Try modern /swap/v1 first, then fall back to deprecated /v6 for backwards compatibility.
            candidates = [f"{host}/swap/v1/quote"]
            candidates.append(f"{host}/v6/quote")
            if host.endswith("/swap/v1"):
                candidates.insert(0, f"{host}/quote")
            for url in dict.fromkeys(candidates):  # deduplicate while preserving order
                try:
                    response = self.http.get(url, params=params, timeout=15)
                    response.raise_for_status()
                    quote_json = response.json()
                    if not isinstance(quote_json, dict):
                        raise RuntimeError(f"Unexpected Jupiter v6/v1 quote payload: {quote_json}")
                    LOGGER.debug("Fetched Jupiter v6/v1 quote via %s", url)
                    return quote_json
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    continue
        raise RuntimeError(
            f"Failed to fetch Jupiter v6/v1 quote from all hosts: {last_err}. "
            "Hint: set --jupiter-url to a base host like https://api.jup.ag"
        )

    def _build_swap(self, quote_json: Dict[str, Any], *, priority_lamports: Optional[int] = None) -> Dict[str, Any]:
        payload = {
            "userPublicKey": self.public_key_str,
            "quoteResponse": quote_json,
            "wrapAndUnwrapSol": True,
            "dynamicComputeUnitLimit": True,
            "prioritizationFeeLamports": (
                {"priorityLevelWithMaxLamports": {"priorityLevel": "medium", "maxLamports": int(priority_lamports)}}
                if priority_lamports is not None
                else self.PRIORITY_CONFIG
            ),
        }
        last_err: Optional[Exception] = None
        for url in self.swap_endpoints:
            try:
                response = self.http.post(url, json=payload, timeout=20)
                response.raise_for_status()
                swap_json = response.json()
                if not isinstance(swap_json, dict):
                    raise RuntimeError(f"Unexpected Jupiter swap payload: {swap_json}")
                if not swap_json.get("swapTransaction"):
                    raise RuntimeError(f"Jupiter swap response missing transaction payload: {swap_json}")
                LOGGER.debug("Built Jupiter swap via %s", url)
                return swap_json
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                continue
        raise RuntimeError(f"Failed to build Jupiter swap on all /swap/v1 endpoints: {last_err}")

    def _build_swap_v6(
        self,
        quote_json: Dict[str, Any],
        *,
        use_shared_accounts: bool = True,
        enable_gasless: bool = False,
    ) -> Dict[str, Any]:
        payload = {
            "userPublicKey": self.public_key_str,
            "quoteResponse": quote_json,
            "wrapAndUnwrapSol": True,
            "useSharedAccounts": use_shared_accounts,
            "dynamicComputeUnitLimit": True,
            "asLegacyTransaction": False,
        }
        # Gasless requires Jupiter's Ultra defaults: avoid manual priority / slippage overrides.
        if enable_gasless:
            payload["priorityFeeEstimateRules"] = "jito"  # let Jupiter decide; ignored if unsupported
        last_err: Optional[Exception] = None
        for host in self.v6_hosts:
            host = host.rstrip("/")
            candidates = [f"{host}/swap/v1/swap", f"{host}/v6/swap"]
            if host.endswith("/swap/v1"):
                candidates.insert(0, f"{host}/swap")
            for url in dict.fromkeys(candidates):
                try:
                    response = self.http.post(url, json=payload, timeout=25)
                    response.raise_for_status()
                    swap_json = response.json()
                    if not isinstance(swap_json, dict):
                        raise RuntimeError(f"Unexpected Jupiter v6/v1 swap payload: {swap_json}")
                    if not swap_json.get("swapTransaction"):
                        raise RuntimeError(f"Jupiter swap response missing transaction payload: {swap_json}")
                    LOGGER.debug("Built Jupiter v6/v1 swap via %s", url)
                    return swap_json
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    continue
        raise RuntimeError(
            f"Failed to build Jupiter v6/v1 swap on all hosts: {last_err}. "
            "Hint: use a base host (e.g., https://api.jup.ag) without /swap/v1 suffix."
        )

    def execute_swap_gasless(
        self,
        *,
        input_mint: str,
        output_mint: str,
        amount: int,
        swap_mode: str,
    ) -> Dict[str, Any]:
        """
        Attempt a Jupiter Ultra gasless swap when the wallet is short on SOL.
        Gasless covers fees/ATA rent when conditions allow (e.g., trade ≥ ~$10).
        """
        quote = self._fetch_quote_v6(
            input_mint=input_mint,
            output_mint=output_mint,
            amount=amount,
            swap_mode=swap_mode,
            enable_auto_slippage=True,
        )
        swap_resp = self._build_swap_v6(quote, use_shared_accounts=True, enable_gasless=True)
        signature = self._sign_and_send(swap_resp)
        return {
            "signature": signature,
            "in_amount": self._extract_amount(quote, ("inAmount", "inputAmount")),
            "out_amount": self._extract_amount(quote, ("outAmount", "outputAmount")),
            "input_mint": input_mint,
            "output_mint": output_mint,
            "swap_mode": swap_mode,
            "last_valid_block_height": swap_resp.get("lastValidBlockHeight"),
        }

    def execute_swap_shared_accounts(
        self,
        *,
        input_mint: str,
        output_mint: str,
        amount: int,
        swap_mode: str,
    ) -> Dict[str, Any]:
        """
        Use Jupiter v6 shared accounts (not gasless) to avoid paying ATA rent from the
        user's wallet when possible. Still signs locally but reuses Jupiter-owned ATAs.
        """
        quote = self._fetch_quote_v6(
            input_mint=input_mint,
            output_mint=output_mint,
            amount=amount,
            swap_mode=swap_mode,
            enable_auto_slippage=False,
        )
        swap_resp = self._build_swap_v6(quote, use_shared_accounts=True, enable_gasless=False)
        signature = self._sign_and_send(swap_resp)
        return {
            "signature": signature,
            "in_amount": self._extract_amount(quote, ("inAmount", "inputAmount")),
            "out_amount": self._extract_amount(quote, ("outAmount", "outputAmount")),
            "input_mint": input_mint,
            "output_mint": output_mint,
            "swap_mode": swap_mode,
            "last_valid_block_height": swap_resp.get("lastValidBlockHeight"),
        }

    def execute_swap_ultra(
        self,
        *,
        input_mint: str,
        output_mint: str,
        amount: int,
        swap_mode: str,
    ) -> Dict[str, Any]:
        """
        Ultra Swap API (order + execute). Requires API key. Uses the first v1 host base as the Ultra host.
        """
        if not self.api_key:
            raise RuntimeError("Ultra Swap requires an API key; provide via --jup-api-key or env.")
        # Derive base without trailing /swap/v1
        base_host = self.v1_hosts[0]
        if base_host.endswith("/swap/v1"):
            base_host = base_host[: -len("/swap/v1")]
        order_url = f"{base_host}/ultra/v1/order"
        execute_url = f"{base_host}/ultra/v1/execute"
        headers = {"x-api-key": self.api_key}
        params = {
            "inputMint": input_mint,
            "outputMint": output_mint,
            "amount": str(int(amount)),
            "swapMode": swap_mode,
            "slippageBps": int(self.slippage_bps),
            "taker": self.public_key_str,
        }
        resp = self.http.get(order_url, params=params, headers=headers, timeout=20)
        resp.raise_for_status()
        order_json = resp.json()
        tx_b64 = order_json.get("transaction") or order_json.get("swapTransaction")
        if not tx_b64:
            err_code = order_json.get("errorCode")
            err_msg = order_json.get("errorMessage") or order_json.get("error") or "missing transaction"
            raise RuntimeError(f"Ultra order missing transaction: code={err_code} msg={err_msg} resp={order_json}")
        tx_b64 = order_json.get("transaction") or order_json.get("swapTransaction")
        request_id = order_json.get("requestId")
        if not tx_b64:
            raise RuntimeError(f"Ultra order response missing transaction: {order_json}")
        # Sign locally (do not send via RPC; Ultra execute handles submission).
        raw_tx = base64.b64decode(tx_b64)
        unsigned = SoldersVersionedTx.from_bytes(raw_tx)
        try:
            signed = SoldersVersionedTx(unsigned.message, [self.keypair])
        except Exception:
            sign_method = getattr(unsigned, "sign", None)
            signed = sign_method([self.keypair]) if callable(sign_method) else SoldersVersionedTx(unsigned.message, [self.keypair])
        signed_b64 = base64.b64encode(bytes(signed)).decode("utf-8")
        exec_payload = {"signedTransaction": signed_b64}
        if request_id:
            exec_payload["requestId"] = request_id
        exec_resp = self.http.post(execute_url, json=exec_payload, headers=headers, timeout=20)
        exec_resp.raise_for_status()
        exec_json = exec_resp.json()
        signature = exec_json.get("signature") or exec_json.get("txid") or exec_json.get("txId")
        in_amt = order_json.get("inAmount") or order_json.get("inputAmount")
        out_amt = order_json.get("outAmount") or order_json.get("outputAmount")
        return {
            "signature": signature,
            "in_amount": in_amt,
            "out_amount": out_amt,
            "input_mint": input_mint,
            "output_mint": output_mint,
            "swap_mode": swap_mode,
        }

    def _sign_and_send(self, swap_json: Dict[str, Any]) -> str:
        tx_b64 = swap_json.get("swapTransaction")
        if not tx_b64:
            raise RuntimeError("Swap response missing base64 transaction.")
        raw_tx = base64.b64decode(tx_b64)
        unsigned = SoldersVersionedTx.from_bytes(raw_tx)
        message_attr = getattr(unsigned, "message")
        message = message_attr() if callable(message_attr) else message_attr

        # Jupiter occasionally returns stale blockhashes during peak load, which results in
        # "Transaction simulation failed: Blockhash not found". Rebuild the message with a
        # fresh blockhash from our RPC when possible before signing.
        blockhash_candidates: List[Any] = []
        if isinstance(swap_json.get("recentBlockhashes"), (list, tuple)):
            # Prefer the newest hash in the list (last element) instead of the first.
            for bh in reversed(swap_json.get("recentBlockhashes") or []):
                blockhash_candidates.append(bh)
        if swap_json.get("recentBlockhash"):
            blockhash_candidates.append(swap_json.get("recentBlockhash"))

        fresh_blockhash: Optional[str] = None
        fresh_last_valid: Optional[int] = None
        try:
            bh_resp = self.rpc.get_latest_blockhash()
            if isinstance(bh_resp, dict):
                value = bh_resp.get("result", {}).get("value", {})
                fresh_blockhash = value.get("blockhash")
                fresh_last_valid = value.get("lastValidBlockHeight")
            else:
                value = getattr(bh_resp, "value", None)
                if value is not None:
                    fresh_blockhash = getattr(value, "blockhash", None)
                    fresh_last_valid = getattr(value, "last_valid_block_height", None)
        except Exception:  # noqa: BLE001
            fresh_blockhash = None

        # Choose the best available blockhash: prefer freshest from RPC, else newest from Jupiter.
        use_fresh_blockhash = bool(fresh_blockhash)
        blockhash_str: Optional[str] = fresh_blockhash or next((bh for bh in blockhash_candidates if bh), None)
        if use_fresh_blockhash and fresh_last_valid:
            last_valid = fresh_last_valid
        else:
            last_valid = swap_json.get("lastValidBlockHeight") or fresh_last_valid

        message_to_sign = message
        if blockhash_str and SoldersHash is not None and isinstance(message, SoldersMessageV0):
            try:
                bh_obj = SoldersHash.from_string(str(blockhash_str))
                message_to_sign = SoldersMessageV0(
                    message.header,
                    message.account_keys,
                    bh_obj,
                    message.instructions,
                    message.address_table_lookups,
                )
                LOGGER.debug("Rebuilt swap message with refreshed blockhash.")
            except Exception as exc:  # noqa: BLE001
                LOGGER.debug("Unable to refresh blockhash on swap transaction: %s", exc)
                message_to_sign = message

        try:
            signed = SoldersVersionedTx(message_to_sign, [self.keypair])
        except Exception:
            sign_method = getattr(unsigned, "sign", None)
            if callable(sign_method):
                signed = sign_method([self.keypair])
            else:
                signed = SoldersVersionedTx(message, [self.keypair])
        raw_signed = bytes(signed)
        opts = TxOpts(
            skip_preflight=False,
            max_retries=10,
            last_valid_block_height=last_valid,
        )
        send_resp = self.rpc.send_raw_transaction(raw_signed, opts=opts)
        signature_obj = self._extract_signature(send_resp)
        try:
            self.rpc.confirm_transaction(signature_obj, last_valid_block_height=last_valid)
        except Exception:  # noqa: BLE001
            LOGGER.warning("Awaiting confirmation for transaction %s", signature_obj)
        return str(signature_obj)

    def _extract_signature(self, resp: Any) -> SoldersSignature:
        candidate: Any = None
        if hasattr(resp, "value"):
            candidate = resp.value
        elif isinstance(resp, dict):
            candidate = resp.get("result") or resp.get("value")
        else:
            candidate = resp
        if isinstance(candidate, SoldersSignature):
            return candidate
        if isinstance(candidate, str):
            return SoldersSignature.from_string(candidate)
        raise RuntimeError(f"Unable to parse transaction signature from response: {resp}")

    @staticmethod
    def _extract_amount(data: Dict[str, Any], keys: Tuple[str, ...]) -> int:
        for key in keys:
            value = data.get(key)
            if value is None:
                continue
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
        return 0


class ExecutionManager:
    def __init__(
        self,
        *,
        session: "LiveTradingSession",
        stop_loss_percent: Optional[float],
        trade_size_sol: float,
        slippage_bps: float,
        private_key: Optional[str],
        jupiter_url: str,
        rpc_url: str,
        swap_retry_seconds: float,
        compound_size: bool = False,
        jup_api_key: Optional[str] = None,
    ) -> None:
        self.session = session
        self.stop_loss_percent = stop_loss_percent
        self.trade_size_sol = float(trade_size_sol)
        if self.trade_size_sol <= 0:
            LOGGER.warning("trade_size_sol <= 0 provided; defaulting to 1 SOL.")
            self.trade_size_sol = 1.0
        self.compound_sizing = bool(compound_size)
        trade_size_usdc = getattr(session.args, "trade_size_usdc", None)
        self.trade_size_usdc = float(trade_size_usdc) if trade_size_usdc is not None else None
        if self.trade_size_usdc is not None and self.trade_size_usdc <= 0:
            LOGGER.warning("trade_size_usdc <= 0 provided; disabling USDC budget override.")
            self.trade_size_usdc = None
        self.slippage_bps = 20.0 if slippage_bps is None else float(slippage_bps)
        self.base_slippage_bps = self.slippage_bps  # 0.20% default
        self.slippage_step_bps = max(self.base_slippage_bps * 0.5, 25.0)
        self.max_slippage_bps = float(max(self.base_slippage_bps + 400.0, self.base_slippage_bps * 4.0))
        self.private_key = private_key
        self.jupiter_url = jupiter_url
        self.rpc_url = rpc_url
        self.real_trading_enabled = bool(private_key)
        self.swap_retry_seconds = max(float(swap_retry_seconds), 0.0)
        self.max_swap_attempts = 5
        self.fee_buffer_sol = 0.10  # leave ~0.10 SOL (~tx/rent buffer) during emergency liquidation and exits
        self.min_tx_fee_sol = 0.003  # minimum SOL required to submit any transaction
        self.max_exit_chunk_sol = float("inf")  # sell full size in one go for emergency exits
        self.entry_retry_interval = 30.0
        self.exit_retry_interval = 30.0
        self.jupiter: Optional[JupiterClient] = None
        if self.real_trading_enabled and private_key:
            try:
                self.jupiter = JupiterClient(jupiter_url, rpc_url, private_key, slippage_bps, api_key=jup_api_key)
            except Exception as exc:  # noqa: BLE001
                LOGGER.error("Failed to initialise Jupiter client: %s", exc)
                self.real_trading_enabled = False
        self.ledger_path = self.session.session_root / "ledger.csv"
        if not self.ledger_path.exists():
            with self.ledger_path.open("w", encoding="utf-8") as handle:
                handle.write(
                    "timestamp,profile_id,trade_index,side,entry_price,exit_price,"
                    "entry_fill,exit_fill,real_pnl_pct,sim_pnl_pct,tx_entry,tx_exit,notes\n"
                )
        self.trade_series_path = self.session.session_root / "trade_series.log"
        if not self.trade_series_path.exists():
            with self.trade_series_path.open("w", encoding="utf-8") as handle:
                handle.write("timestamp | action profile#index | fill | size | tx | meta\n")
        # Keep wallet balance cache fresh for UI/PNL readouts without spamming RPC.
        self.wallet_cache_ttl = 30.0
        self._wallet_cache: Optional[Dict[str, Any]] = None
        self._wallet_cache_ts: float = 0.0
        # Live spot price cache for fast unrealised PnL updates.
        self.spot_cache_ttl = 15.0
        self._spot_cache: Optional[Tuple[float, float]] = None
        self.sol_reserve_usd = 10.0
        self._pending_spend_usdc: float = 0.0
        self._pending_profile_allocations: Dict[str, float] = {}
        self._profile_allocations: Dict[str, float] = {}
        self._active_portfolio_snapshot: Optional[Dict[str, float]] = None
        self._active_snapshot_ts: Optional[datetime] = None
        # Wallet cache primed from Jupiter Ultra swap responses to avoid slow RPC balance reads.
        self._wallet_cache = {"sol_balance": 0.0, "wsol_balance": 0.0, "usdc_balance": 0.0}
        self._wallet_cache_ts: float = 0.0
        self._wallet_cache_dirty: bool = True
        # Live equity snapshots are delayed 30s after trades so RPC lag can settle.
        self.wallet_refresh_delay = 30.0
        self._next_wallet_refresh_ts: float = 0.0

    def initialise(self) -> None:
        if self.real_trading_enabled and self.jupiter:
            try:
                self.jupiter.ensure_wallet_ready()
                balance = self.jupiter.get_balance_sol()
                LOGGER.info("Wallet public key %s balance: %.6f SOL", self.jupiter.public_key, balance)
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"Unable to validate Solana wallet {self.jupiter.public_key_str}: {exc}"
                ) from exc
            try:
                self.jupiter.ensure_token_account(USDC_MINT)
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("Unable to pre-create USDC token account: %s", exc)

    def force_close_open_trades(
        self,
        *,
        exit_price: Optional[float] = None,
        exit_tx: Optional[str] = None,
        reason: str = "shutdown",
    ) -> int:
        """
        Force-close any open trades via the session's threshold manager without recursion.
        """
        tm = getattr(self.session, "thresholds", None)
        if tm is None or not hasattr(tm, "force_close_open_trades"):
            return 0
        closed = tm.force_close_open_trades(exit_price=exit_price, exit_tx=exit_tx, reason=reason)
        if closed:
            LOGGER.warning("Force-closed %s open trade(s) due to %s.", closed, reason)
        return closed

    def handle_events(self, events: List[Dict[str, Any]], snapshot: SignalSnapshot) -> None:
        self._reset_pending_budget_state(snapshot)
        for event in events:
            trade: Optional[LiveTrade] = event.get("trade")
            if trade is None:
                continue
            if event.get("kind") == "open":
                trade.entry_snapshot = snapshot
                success, note = self._handle_entry(trade, snapshot)
                if note:
                    base_msg = event.get("message", "")
                    event["message"] = f"{base_msg} | {note}" if base_msg else note
                if success:
                    fill = trade.entry_fill_price or trade.entry_price or snapshot.close_price or 0.0
                    candle_ref = trade.entry_price or snapshot.close_price or fill
                    msg_parts = [
                        f"[{trade.profile_label}] Opened trade #{trade.index} @ {fill:.4f}",
                        f"size {(trade.entry_size_sol or 0.0):.3f} SOL",
                        f"conf {trade.entry_confidence:.3f}",
                    ]
                    if candle_ref and abs(candle_ref - fill) > 1e-9:
                        msg_parts.append(f"candle {candle_ref:.4f}")
                    event["message"] = " | ".join(msg_parts)
                    if self.session is not None and hasattr(self.session, "profile_label_ts"):
                        try:
                            self.session.profile_label_ts[event["profile_id"]] = pd.to_datetime(
                                trade.entry_time, utc=True
                            ).to_pydatetime()
                        except Exception:
                            self.session.profile_label_ts[event["profile_id"]] = trade.entry_time
                if not success:
                    event["failed"] = True
                    fail_reason = note or "live entry failed"
                    failure_msg = f"[{trade.profile_label}] Entry for trade #{trade.index} failed — {fail_reason}"
                    LOGGER.warning(failure_msg)
                    event["message"] = failure_msg
                    event["kind"] = "open_retry"
            elif event.get("kind") == "close":
                success, note = self._handle_exit(trade, snapshot)
                if success:
                    message_parts: List[str] = []
                    exit_fill = trade.exit_fill_price or trade.exit_price or 0.0
                    message_parts.append(
                        f"[{trade.profile_label}] Closed trade #{trade.index} @ {exit_fill:.4f}"
                    )
                    if trade.exit_price and trade.exit_price != exit_fill:
                        message_parts.append(f"candle {trade.exit_price:.4f}")
                    if trade.holding_minutes is not None:
                        message_parts.append(f"hold {trade.holding_minutes:.1f} min")
                    real_pct = trade.realized_pnl_pct
                    real_usd = trade.realized_pnl_usd
                    sim_pct = trade.net_return_pct
                    if real_pct is not None:
                        message_parts.append(f"real {real_pct:+.3f}%")
                    if real_usd is not None:
                        message_parts.append(f"${real_usd:+.2f}")
                    if sim_pct is not None and (real_pct is None or abs(sim_pct - real_pct) > 1e-9):
                        message_parts.append(f"sim {sim_pct:+.3f}%")
                    base_msg = " | ".join(message_parts)
                    detail_msg = note or event.get("message")
                    event["message"] = f"{base_msg} | {detail_msg}" if detail_msg else base_msg
                else:
                    event["failed"] = True
                    fail_reason = note or "live exit failed"
                    self.session.thresholds.reinstate_trade(event["profile_id"], trade, fail_reason)
                    failure_msg = f"[{trade.profile_label}] Exit for trade #{trade.index} failed — {fail_reason}; position still open"
                    LOGGER.warning(failure_msg)
                    event["message"] = failure_msg
                    event["kind"] = "close_retry"
        self._pending_spend_usdc = 0.0
        self._pending_profile_allocations = {}
        self._active_portfolio_snapshot = None
        self._active_snapshot_ts = None

    @staticmethod
    def _is_fatal_swap_error(exc: Exception) -> bool:
        text = str(exc)
        fatal_indicators = (
            "AccountNotFound",
            "no record of a prior credit",
            "Token account not found",
            "custom program error",
            "insufficient lamports",
        )
        return any(token in text for token in fatal_indicators)

    @staticmethod
    def _is_insufficient_lamports_error(exc: Optional[Exception]) -> bool:
        if exc is None:
            return False
        text = str(exc).lower()
        return "insufficient lamports" in text or "custom program error: 0x1" in text

    def _usd_reserve_to_sol(self, price_usd: Optional[float]) -> float:
        if price_usd is None or price_usd <= 0:
            return 0.0
        return float(self.sol_reserve_usd / price_usd)

    def _apply_fee_buffer_to_exit_size(self, trade: LiveTrade, snapshot: SignalSnapshot) -> float:
        """
        Ensure exit size leaves a SOL buffer to pay fees/rent. In compound mode we also
        reserve ~$10 worth of SOL so the wallet never fully drains operational funds.
        """
        size = float(trade.exit_size_sol or 0.0)
        fee_buffer = float(self.fee_buffer_sol)

        if not self.real_trading_enabled or self.jupiter is None:
            return size

        wallet = self.wallet_status(price_usd=snapshot.close_price, force_refresh=True)
        if wallet is None:
            return size
        native_sol = float(wallet.get("sol_balance", 0.0) or 0.0)
        wsol_balance = float(wallet.get("wsol_balance", 0.0) or 0.0)
        sol_balance = native_sol + wsol_balance
        if sol_balance <= 0:
            return size

        # Add a $10 reserve when compound sizing is enabled (price-aware buffer).
        usd_reserve = self.sol_reserve_usd
        price_ref = snapshot.close_price or snapshot.open_price
        if (not price_ref or price_ref <= 0) and sol_balance > 0:
            sol_value_usd = wallet.get("sol_value_usd")
            if sol_value_usd:
                price_ref = sol_value_usd / sol_balance
        reserve_sol_usd = self._usd_reserve_to_sol(price_ref)
        effective_buffer = max(fee_buffer, reserve_sol_usd)

        max_sell = max(sol_balance - effective_buffer, 0.0)
        if size > max_sell:
            if max_sell <= 0:
                LOGGER.warning(
                    "Exit sizing reduced to 0 due to buffer (balance %.4f SOL, buffer %.4f SOL). "
                    "Falling back to simulated exit.",
                    sol_balance,
                    effective_buffer,
                )
                return 0.0
            LOGGER.warning(
                "Exit size capped from %.6f to %.6f SOL to preserve buffer %.4f SOL (balance %.4f).",
                size,
                max_sell,
                effective_buffer,
                sol_balance,
            )
            return max_sell
        return size

    @staticmethod
    def _is_slippage_error(exc: Optional[Exception]) -> bool:
        if exc is None:
            return False
        text = str(exc).lower()
        tokens = (
            "slippage",
            "price impact",
            "would result in trading more than allowed",
            "exceeds slippage tolerance",
            "does not satisfy slippage constraint",
        )
        return any(token in text for token in tokens)

    @staticmethod
    def _is_compute_budget_error(exc: Optional[Exception]) -> bool:
        if exc is None:
            return False
        text = str(exc).lower()
        return ("programfailedtocomplete" in text) or ("exceeded cu" in text) or ("compute unit" in text)

    def _invalidate_wallet_cache(self) -> None:
        self._wallet_cache = None
        self._wallet_cache_ts = 0.0
        self._wallet_cache_dirty = True
        self._next_wallet_refresh_ts = 0.0

    def _schedule_wallet_refresh_delay(self, *, reason: Optional[str] = None) -> None:
        """
        Defer the next RPC balance refresh so post-trade equity snapshots wait for RPC
        settlement. Swap responses update the cache immediately; the RPC poll is delayed.
        """
        if not self.real_trading_enabled:
            return
        target = time.time() + self.wallet_refresh_delay
        # Only push the window forward; do not shorten an existing delay.
        if target > self._next_wallet_refresh_ts:
            self._next_wallet_refresh_ts = target
        # Ensure the next refresh actually re-queries RPC once delay expires.
        self._wallet_cache_dirty = True
        if reason:
            LOGGER.debug("Wallet refresh delayed %.0fs after %s", self.wallet_refresh_delay, reason)

    def spot_price_usd(self, *, price_hint: Optional[float] = None, force_refresh: bool = False) -> Optional[float]:
        """
        Fetch a recent SOL-USD spot price for UI/PNL purposes. Uses a short TTL to avoid
        hammering the endpoint while keeping updates snappy.
        """
        now = time.time()
        if (
            not force_refresh
            and self._spot_cache is not None
            and now - self._spot_cache[0] < self.spot_cache_ttl
        ):
            return self._spot_cache[1]
        price: Optional[float] = None
        try:
            resp = requests.get(
                "https://api.exchange.coinbase.com/products/SOL-USD/ticker",
                timeout=5,
            )
            resp.raise_for_status()
            data = resp.json()
            price = float(data.get("price") or data.get("ask") or data.get("bid"))
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("Spot price fetch failed: %s", exc)
            price = None
        if price is None:
            price = price_hint
        if price is not None:
            self._spot_cache = (now, price)
        return price

    def _top_up_fee_buffer(self, snapshot: SignalSnapshot, wallet: Optional[Dict[str, Any]]) -> None:
        """
        If SOL balance is below the fee buffer but USDC is available, swap a small amount of USDC → SOL
        to cover network fees automatically before attempting live entries.
        """
        if not (self.real_trading_enabled and self.jupiter):
            return
        sol_balance = (wallet or {}).get("sol_balance", 0.0) or 0.0
        if sol_balance >= self.fee_buffer_sol:
            return
        price = snapshot.close_price or snapshot.open_price or 0.0
        if price <= 0:
            LOGGER.warning("Cannot top-up SOL fee buffer: missing price reference.")
            return
        rent_floor_sol = 0.0
        try:
            rent_floor_sol = (self.jupiter.min_token_rent_lamports() / LAMPORTS_PER_SOL) if (self.real_trading_enabled and self.jupiter) else 0.0
        except Exception:  # noqa: BLE001
            rent_floor_sol = 0.0
        reserve_sol = self._usd_reserve_to_sol(price)
        target_buffer_sol = max(self.fee_buffer_sol, rent_floor_sol + self.min_tx_fee_sol + 0.001, reserve_sol)
        need_sol = max(target_buffer_sol - sol_balance, 0.0)
        if need_sol <= 0:
            return
        usdc_needed = need_sol * price * 1.05  # 5% headroom for price move + fees
        # Do not spam microscopic top-ups; require a meaningful deficit.
        MIN_TOPUP_USDC = 1.00
        if usdc_needed < MIN_TOPUP_USDC:
            LOGGER.info(
                "Skipping fee buffer top-up: deficit %.4f SOL (~$%.2f) below $%.2f minimum.",
                need_sol,
                usdc_needed,
                MIN_TOPUP_USDC,
            )
            return
        lamports_usdc = int(max(1, round(usdc_needed * USDC_DECIMALS)))
        LOGGER.warning(
            "Auto top-up fee buffer: swapping %.2f USDC for ~%.5f SOL to reach buffer %.4f SOL (rent floor %.4f).",
            lamports_usdc / USDC_DECIMALS,
            need_sol,
            target_buffer_sol,
            rent_floor_sol,
        )
        try:
            self.ensure_token_account(SOL_MINT)
            self.ensure_token_account(USDC_MINT)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Unable to ensure token accounts before top-up: %s", exc)
        try:
            response, error = self._execute_swap_with_retry(
                direction="fee_topup",
                builder=lambda: self.jupiter.execute_swap_ultra(
                    input_mint=USDC_MINT,
                    output_mint=SOL_MINT,
                    amount=lamports_usdc,
                    swap_mode="ExactIn",
                ),
            )
            if not response and self._is_insufficient_lamports_error(error):
                need_lamports = 0
                if self.jupiter:
                    need_lamports = self.jupiter.min_token_rent_lamports() + int(self.min_tx_fee_sol * LAMPORTS_PER_SOL)
                LOGGER.warning(
                    "Fee top-up blocked by lamport shortfall (balance %.6f SOL, need ≥ %.6f SOL). "
                    "Attempting Jupiter Ultra gasless swap.",
                    sol_balance,
                    need_lamports / LAMPORTS_PER_SOL if need_lamports else 0.0,
                )
                response, error = self._attempt_gasless_swap(
                    direction="fee_topup_gasless",
                    input_mint=USDC_MINT,
                    output_mint=SOL_MINT,
                    amount=lamports_usdc,
                    swap_mode="ExactIn",
                )
                if not response:
                    LOGGER.warning("Gasless fee top-up failed; retrying with shared-accounts v6 swap.")
                    response, error = self._attempt_shared_accounts_swap(
                        direction="fee_topup_shared",
                        input_mint=USDC_MINT,
                        output_mint=SOL_MINT,
                        amount=lamports_usdc,
                        swap_mode="ExactIn",
                    )
        except Exception as exc:  # noqa: BLE001
            LOGGER.error("Fee buffer top-up threw: %s", exc)
            return
        if response:
            sig = response.get("signature")
            LOGGER.info("Fee buffer top-up broadcasted tx %s", sig)
            # Invalidate cache so next wallet_status refreshes balances.
            self._invalidate_wallet_cache()
        else:
            LOGGER.error("Fee buffer top-up failed: %s", error)
            LOGGER.error(
                "Wallet still below rent/fee buffer (%.6f SOL). Please fund at least %.4f SOL once to bootstrap swaps.",
                sol_balance,
                self.fee_buffer_sol,
            )

    def _execute_swap_with_retry(
        self,
        *,
        direction: str,
        builder: Callable[[], Dict[str, Any]],
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Exception]]:
        deadline = time.time() + self.swap_retry_seconds if self.swap_retry_seconds > 0 else None
        attempt = 0
        last_error: Optional[Exception] = None
        while True:
            attempt += 1
            try:
                return builder(), None
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                LOGGER.error("Live %s swap attempt %s failed: %s", direction, attempt, exc)
                if self._is_fatal_swap_error(exc):
                    LOGGER.error("Fatal %s swap error detected; aborting retries and falling back to simulation.", direction)
                    break
                if deadline is not None and time.time() >= deadline:
                    break
                if deadline is None and attempt >= self.max_swap_attempts:
                    break
                time.sleep(min(5.0, 1.0 + attempt))
        if last_error:
            LOGGER.error(
                "Live %s swap exhausted retry window (%.0fs); falling back to simulated fill.",
                direction,
                self.swap_retry_seconds,
            )
        return None, last_error

    def _attempt_gasless_swap(
        self,
        *,
        direction: str,
        input_mint: str,
        output_mint: str,
        amount: int,
        swap_mode: str,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Exception]]:
        """
        One-shot attempt to use Jupiter Ultra gasless flow. We avoid retry loops here because
        Ultra already routes through its own fallback logic.
        """
        if not (self.real_trading_enabled and self.jupiter):
            return None, None
        try:
            resp = self.jupiter.execute_swap_gasless(
                input_mint=input_mint,
                output_mint=output_mint,
                amount=amount,
                swap_mode=swap_mode,
            )
            LOGGER.info("Gasless %s swap broadcasted via Jupiter Ultra.", direction)
            return resp, None
        except Exception as exc:  # noqa: BLE001
            LOGGER.error("Gasless %s swap failed: %s", direction, exc)
            return None, exc

    def _attempt_shared_accounts_swap(
        self,
        *,
        direction: str,
        input_mint: str,
        output_mint: str,
        amount: int,
        swap_mode: str,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Exception]]:
        if not (self.real_trading_enabled and self.jupiter):
            return None, None
        try:
            resp = self.jupiter.execute_swap_ultra(
                input_mint=input_mint,
                output_mint=output_mint,
                amount=amount,
                swap_mode=swap_mode,
            )
            LOGGER.info("%s swap broadcasted via Jupiter Ultra.", direction.capitalize())
            return resp, None
        except Exception as exc:  # noqa: BLE001
            LOGGER.error("%s Ultra swap failed: %s", direction.capitalize(), exc)
            return None, exc

    def evaluate_stop_losses(self, snapshot: SignalSnapshot) -> List[Dict[str, Any]]:
        if not self.stop_loss_percent or self.stop_loss_percent <= 0:
            return []
        events: List[Dict[str, Any]] = []
        current_price = snapshot.close_price
        for trade in self.session.thresholds.active_trades():
            if trade.stop_loss_triggered:
                continue
            entry_price = trade.entry_fill_price or trade.entry_price
            if entry_price is None:
                continue
            stop_price = entry_price * (1.0 - float(self.stop_loss_percent) / 100.0)
            if current_price <= stop_price:
                reason = f"stop-loss {self.stop_loss_percent:.2f}% breached at {current_price:.4f}"
                forced = self.session.thresholds.force_exit(trade.profile_id, current_price, snapshot, reason)
                if forced:
                    trade.stop_loss_triggered = True
                    forced["reason"] = reason
                    events.append(forced)
        return events

    def _reset_pending_budget_state(self, snapshot: SignalSnapshot) -> None:
        self._pending_spend_usdc = 0.0
        self._pending_profile_allocations = {}
        self._active_portfolio_snapshot = self._portfolio_snapshot(snapshot, force_refresh=True)
        self._active_snapshot_ts = snapshot.timestamp

    def _portfolio_snapshot(self, snapshot: SignalSnapshot, *, force_refresh: bool = False) -> Dict[str, float]:
        """
        Build a mark-to-market view of the wallet using the latest balances and price,
        reserving a $10 SOL buffer for rent/fees and exposing the spendable USDC for new entries.
        """
        if (
            not force_refresh
            and self._active_portfolio_snapshot is not None
            and self._active_snapshot_ts == snapshot.timestamp
        ):
            return dict(self._active_portfolio_snapshot)

        price_ref = snapshot.close_price or snapshot.open_price
        wallet = self.wallet_status(price_usd=price_ref, force_refresh=force_refresh)
        if price_ref is None or price_ref <= 0:
            price_ref = self.spot_price_usd(price_hint=price_ref, force_refresh=True)
        if (price_ref is None or price_ref <= 0) and wallet:
            sol_balance = (wallet.get("sol_total_balance") or wallet.get("sol_balance") or 0.0) or 0.0
            if sol_balance > 0:
                sol_value = wallet.get("sol_value_usd")
                if sol_value:
                    price_ref = sol_value / max(sol_balance, 1e-9)

        reserve_sol = max(self._usd_reserve_to_sol(price_ref), self.fee_buffer_sol)
        usdc_balance = float(wallet.get("usdc_balance", 0.0) if wallet else 0.0)
        native_sol = float(wallet.get("sol_balance", 0.0) if wallet else 0.0)
        wsol_balance = float(wallet.get("wsol_balance", 0.0) if wallet else 0.0)
        sol_balance = native_sol + wsol_balance
        usable_sol = max(sol_balance - reserve_sol, 0.0)
        sol_equity = (usable_sol * price_ref) if price_ref else 0.0
        equity_usd = max(usdc_balance, 0.0) + max(sol_equity, 0.0)
        spendable_usdc = max(usdc_balance - self._pending_spend_usdc, 0.0)

        snapshot_dict = {
            "price_usd": float(price_ref or 0.0),
            "usdc_balance": usdc_balance,
            "sol_balance": sol_balance,
            "sol_native_balance": native_sol,
            "wsol_balance": wsol_balance,
            "usable_sol": usable_sol,
            "reserve_sol": reserve_sol,
            "equity_usd": equity_usd,
            "spendable_usdc": spendable_usdc,
        }
        self._active_portfolio_snapshot = dict(snapshot_dict)
        self._active_snapshot_ts = snapshot.timestamp
        return snapshot_dict

    def _record_allocation(self, trade: LiveTrade, allocated_usd: Optional[float]) -> None:
        if allocated_usd is None:
            return
        self._profile_allocations[trade.profile_id] = float(allocated_usd)

    def _release_allocation(self, trade: LiveTrade) -> None:
        self._profile_allocations.pop(trade.profile_id, None)

    def compound_fraction(self, raw: float) -> float:
        """
        Interpret a user-supplied compound sizing value as a fraction of equity.
        Accepts both decimal (0.3 = 30%) and whole-number shorthand (3 = 30%).
        """
        pct = float(raw)
        if pct >= 1.0:
            pct = pct / 10.0
        return pct

    def _resolve_entry_size(self, trade: LiveTrade, snapshot: SignalSnapshot) -> float:
        """
        Determine the SOL size for this entry. When compound sizing is enabled, the configured
        trade_size_sol value is treated as a percentage of live portfolio equity (USDC + SOL MTM,
        excluding the SOL fee buffer), converted to SOL using the current price. Percent may be
        given as whole (5 => 5%) or fraction (0.05 => 5%).
        """
        base = trade.entry_size_sol if trade.entry_size_sol is not None else self.trade_size_sol
        if base is None:
            return 0.0
        # Compound sizing: interpret values as percentages of equity (e.g., 0.03 = 3%, 3 = 3%).
        if not self.compound_sizing or not self.real_trading_enabled:
            return float(base)
        pct = self.compound_fraction(base)
        if pct > 1.0:
            LOGGER.warning(
                "Compound sizing percent %.4f exceeds 100%%; capping at 100%% of equity.",
                pct * 100.0,
            )
            pct = 1.0
        if pct <= 0:
            LOGGER.warning("Compound sizing percentage %.4f is non‑positive; falling back to fixed size %.4f SOL.", base, self.trade_size_sol)
            return float(self.trade_size_sol)
        portfolio = self._portfolio_snapshot(snapshot)
        price_usd = portfolio.get("price_usd") or snapshot.close_price or trade.entry_price or 0.0
        equity_usd = portfolio.get("equity_usd", 0.0)
        spendable_usdc = portfolio.get("spendable_usdc", 0.0)
        if equity_usd <= 0 or price_usd <= 0:
            LOGGER.warning(
                "Compound sizing requested but equity/price unavailable; using fixed size %.4f SOL.",
                float(self.trade_size_sol),
            )
            return float(self.trade_size_sol)
        target_usd = pct * equity_usd
        budget_usd = min(target_usd, spendable_usdc)
        if target_usd - budget_usd > 0.01:
            LOGGER.info(
                "Capping %s target from %.2f to %.2f USD due to spendable USDC %.2f (pending %.2f).",
                trade.profile_label,
                target_usd,
                budget_usd,
                spendable_usdc,
                self._pending_spend_usdc,
            )
        if budget_usd <= 0:
            LOGGER.warning(
                "Compound sizing requested but spendable USDC is 0 (target %.2f, equity %.2f).",
                target_usd,
                equity_usd,
            )
            return 0.0
        trade.entry_budget_usd = budget_usd
        trade.equity_at_entry_usd = equity_usd
        trade.available_usdc_at_entry = spendable_usdc
        self._pending_spend_usdc += budget_usd
        self._pending_profile_allocations[trade.profile_id] = budget_usd
        if self._active_portfolio_snapshot is not None:
            base_usdc = self._active_portfolio_snapshot.get("usdc_balance", 0.0)
            self._active_portfolio_snapshot["spendable_usdc"] = max(base_usdc - self._pending_spend_usdc, 0.0)
        size_sol = budget_usd / price_usd
        trade.entry_budget_usd = budget_usd
        return float(size_sol)

    def _handle_entry(self, trade: LiveTrade, snapshot: SignalSnapshot) -> Tuple[bool, str]:
        trade.entry_size_sol = self._resolve_entry_size(trade, snapshot)
        fill_price = trade.entry_price
        txid = None
        response: Optional[Dict[str, Any]] = None
        error: Optional[str] = None
        success = True
        trade.entry_retry_count += 1
        if trade.entry_slippage_bps <= 0:
            trade.entry_slippage_bps = self.base_slippage_bps
        wallet = self.wallet_status(price_usd=snapshot.close_price, force_refresh=True) if self.real_trading_enabled else None
        sol_balance = wallet.get("sol_balance", 0.0) if wallet else 0.0
        if self.real_trading_enabled and sol_balance < self.fee_buffer_sol:
            self._top_up_fee_buffer(snapshot, wallet)
            wallet = self.wallet_status(price_usd=snapshot.close_price, force_refresh=True)
            sol_balance = wallet.get("sol_balance", 0.0) if wallet else sol_balance
            if sol_balance < self.fee_buffer_sol:
                LOGGER.warning(
                    "SOL balance still low after top-up attempt (%.6f SOL < %.6f buffer). Proceeding with trade.",
                    sol_balance,
                    self.fee_buffer_sol,
                )
                trade.notes.append("low SOL fee buffer before entry")
        pre_entry_sol_total = (
            (wallet.get("sol_balance", 0.0) or 0.0) + (wallet.get("wsol_balance", 0.0) or 0.0) if wallet else 0.0
        )
        if self.real_trading_enabled:
            usdc_balance = wallet.get("usdc_balance", 0.0) if wallet else 0.0
            if usdc_balance <= 0:
                # Refresh balances once more before blocking
                wallet = self.wallet_status(price_usd=snapshot.close_price, force_refresh=True)
                usdc_balance = wallet.get("usdc_balance", 0.0) if wallet else 0.0
            if usdc_balance <= 0:
                err = (
                    "USDC balance unavailable (0 detected). Cannot execute USDC→SOL entry; "
                    "verify RPC or fund USDC/confirm ATA."
                )
                LOGGER.error(err)
                trade.notes.append(err)
                return False, err
        attempt_live = self.real_trading_enabled and self.jupiter and trade.entry_size_sol > 0
        if attempt_live:
            success = False
            try:
                self.jupiter.ensure_token_account(USDC_MINT)
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("Unable to ensure USDC token account before entry: %s", exc)
            price_ref = snapshot.close_price or trade.entry_price or fill_price or 0.0
            usdc_budget = self._determine_entry_usdc_budget(trade, snapshot)
            if usdc_budget <= 0:
                LOGGER.warning("Unable to determine USDC budget for live entry; falling back to simulated fill.")
            else:
                slip_bps = trade.entry_slippage_bps
                priority_cap = int(max(0, min(self.fee_buffer_sol * LAMPORTS_PER_SOL * 0.5, 300000)))
                response, error = self._execute_swap_with_retry(
                    direction="entry",
                    builder=lambda: self.jupiter.execute_swap_ultra(
                        input_mint=USDC_MINT,
                        output_mint=SOL_MINT,
                        amount=max(1, int(usdc_budget * USDC_DECIMALS)),
                        swap_mode="ExactIn",
                    ),
                )
                if not response and self._is_insufficient_lamports_error(error):
                    LOGGER.warning(
                        "Entry swap hit lamport shortfall (%.6f SOL available). Trying gasless Ultra fallback.",
                        sol_balance,
                    )
                    response, error = self._attempt_gasless_swap(
                        direction="entry_gasless",
                        input_mint=USDC_MINT,
                        output_mint=SOL_MINT,
                        amount=max(1, int(usdc_budget * USDC_DECIMALS)),
                        swap_mode="ExactIn",
                    )
                    if not response:
                        LOGGER.warning("Gasless entry fallback failed; retrying with shared-accounts v6 swap.")
                        response, error = self._attempt_shared_accounts_swap(
                            direction="entry_shared",
                            input_mint=USDC_MINT,
                            output_mint=SOL_MINT,
                            amount=max(1, int(usdc_budget * USDC_DECIMALS)),
                            swap_mode="ExactIn",
                        )
        else:
            if self.real_trading_enabled:
                LOGGER.error(
                    "Live entry unavailable (jupiter client missing or zero size). Trade cannot be simulated per policy."
                )
                return False, "live entry unavailable: no jupiter client or zero size"
            response, error = (None, None)

        if response:
            txid = response.get("signature")
            raw_in = response.get("in_amount", 0)
            raw_out = response.get("out_amount", 0)
            try:
                in_amount = float(raw_in) / USDC_DECIMALS
            except Exception:
                in_amount = 0.0
            try:
                out_amount = float(raw_out) / LAMPORTS_PER_SOL
            except Exception:
                out_amount = 0.0
            if out_amount:
                trade.entry_size_sol = out_amount
            if in_amount and trade.entry_size_sol:
                fill_price = in_amount / trade.entry_size_sol
            if in_amount:
                trade.entry_budget_usd = in_amount
                self._record_allocation(trade, in_amount)
                trade.entry_notional_usd = in_amount
            elif trade.entry_budget_usd is not None:
                self._record_allocation(trade, trade.entry_budget_usd)
                trade.entry_notional_usd = trade.entry_budget_usd
            trade.notes.append(f"entry_usdc_spent={in_amount:.2f}")
            trade.entry_slippage_bps = self.base_slippage_bps
            live_price = self.spot_price_usd(price_hint=fill_price, force_refresh=True)
            # Fast wallet cache update from Ultra response to avoid laggy balance RPC.
            self._update_wallet_cache_from_swap(
                input_mint=USDC_MINT,
                output_mint=SOL_MINT,
                in_amount_raw=raw_in,
                out_amount_raw=raw_out,
            )
            # Force a ground-truth refresh after immediate cache bump to keep UI aligned.
            self.wallet_status(price_usd=live_price, force_refresh=True)
            # Wait briefly for RPC to reflect the new SOL so immediate exits size correctly.
            self._await_wallet_ground_truth(expected_sol_delta=trade.entry_size_sol or 0.0)
            success = True
        else:
            is_slip = self._is_slippage_error(error)
            if is_slip:
                trade.entry_slippage_bps = min(
                    self.max_slippage_bps,
                    trade.entry_slippage_bps + self.slippage_step_bps,
                )
            if error:
                LOGGER.error("Entry swap error detail: %s", error)
                trade.notes.append(str(error))
            elif self.real_trading_enabled:
                trade.notes.append("entry execution fallback: retry window expired")
        trade.entry_tx_id = txid
        if not success and self.real_trading_enabled:
            trade.entry_live_filled = False
            trade.entry_snapshot = snapshot
            trade.next_entry_retry_ts = time.time() + self.entry_retry_interval
            details = [
                f"live entry execution failed (attempt {trade.entry_retry_count}); retry in {self.entry_retry_interval:.0f}s",
                f"slippage {trade.entry_slippage_bps:.0f}bps" if trade.entry_slippage_bps != self.base_slippage_bps else "",
            ]
            if self._is_insufficient_lamports_error(error):
                details.append(
                    "fund ≥0.003 SOL once (rent+fees) or ensure DNS to quote-api.jup.ag so gasless/shared fallback can run"
                )
            details = [part for part in details if part]
            LOGGER.error(
                "Entry swap failed for %s #%s: %s",
                trade.profile_label,
                trade.index,
                " | ".join(details),
            )
            return False, " | ".join(details)
        trade.entry_fill_price = fill_price
        entry_reference = trade.entry_price or snapshot.close_price or 0.0
        if entry_reference > 0:
            trade.entry_slippage_pct = ((fill_price - entry_reference) / entry_reference) * 100.0
        if trade.entry_notional_usd is None:
            size = trade.entry_size_sol or self.trade_size_sol or 0.0
            trade.entry_notional_usd = (trade.entry_fill_price or entry_reference) * size if size else None
        trade.entry_fee_pct = self._estimate_fee_pct(trade.entry_price, fill_price, side="buy")
        trade.entry_live_filled = bool(txid) if self.real_trading_enabled else False
        trade.entry_snapshot = snapshot
        trade.next_entry_retry_ts = None
        trade.entry_retry_count = 0
        self._write_legal_doc(trade, side="buy", snapshot=snapshot)
        # Persist the entry so we do not lose trades if the process exits before closing.
        self._append_ledger_entry_row(trade, snapshot)
        with self.trade_series_path.open("a", encoding="utf-8") as handle:
            handle.write(
                f"{snapshot.timestamp.isoformat()} | ENTRY {trade.profile_label} #{trade.index} | "
                f"fill={fill_price:.6f} | size={trade.entry_size_sol:.6f} | tx={txid or 'sim'}\n"
            )
        details: List[str] = [f"fill {fill_price:.4f} ({'live' if txid else 'sim'})", f"size {trade.entry_size_sol:.3f}"]
        if self.real_trading_enabled:
            fee_est = trade.entry_fee_pct
            if fee_est is not None:
                details.append(f"fee≈{fee_est:+.3f}%")
            else:
                slip = trade.entry_slippage_pct
                details.append(f"slip {slip:+.3f}%" if slip is not None else "slip 0.000%")
        else:
            slip = trade.entry_slippage_pct
            details.append(f"slip {slip:+.3f}%" if slip is not None else "slip 0.000%")
        fee_side = f"{FEE_PERCENT_PER_SIDE:.2f}%"
        fee_round = f"{FEE_PERCENT_PER_SIDE * 2:.2f}%"
        details.append(f"fees {fee_side}/side ({fee_round} rt)")
        return True, " | ".join(details)

    def _determine_entry_usdc_budget(self, trade: LiveTrade, snapshot: SignalSnapshot) -> float:
        if trade.entry_budget_usd is not None:
            return trade.entry_budget_usd
        if self.trade_size_usdc is not None:
            return self.trade_size_usdc
        est_price = trade.entry_price or snapshot.close_price or 0.0
        if est_price <= 0:
            return 0.0
        return max(est_price * (trade.entry_size_sol or self.trade_size_sol or 0.0), 0.0)

    def _handle_exit(self, trade: LiveTrade, snapshot: SignalSnapshot) -> Tuple[bool, str]:
        fill_price = trade.exit_price or snapshot.close_price
        txid = None
        trade.exit_retry_count += 1
        if trade.exit_slippage_bps <= 0:
            trade.exit_slippage_bps = self.base_slippage_bps
        # Ensure we have a trustworthy size: prefer cached wallet, but fall back to entry fill size.
        wallet = self.wallet_status(price_usd=snapshot.close_price, force_refresh=True) if self.real_trading_enabled else None
        sol_total = 0.0
        if wallet:
            sol_total = float(wallet.get("sol_total_balance", 0.0) or 0.0)
        trade.exit_size_sol = trade.exit_size_sol or (sol_total if sol_total > 0 else None) or trade.entry_size_sol or self.trade_size_sol
        trade.exit_size_sol = self._apply_fee_buffer_to_exit_size(trade, snapshot)
        # If buffer logic or stale balance reads collapse the size to zero, fall back to the known entry size.
        if self.real_trading_enabled and (not trade.exit_size_sol or trade.exit_size_sol <= 0.0):
            fallback_size = trade.entry_size_sol or self.trade_size_sol
            if sol_total > 0:
                fallback_size = min(fallback_size or sol_total, sol_total)
            if fallback_size and fallback_size > 0:
                LOGGER.warning(
                    "Exit size fell to 0 after buffer/balance check; using fallback %.6f SOL (wallet %.6f).",
                    fallback_size,
                    sol_total,
                )
                trade.exit_size_sol = fallback_size
        # If still zero, wait briefly for balance to surface (avoid empty sells after fresh entry).
        if self.real_trading_enabled and (not trade.exit_size_sol or trade.exit_size_sol <= 0.0) and trade.entry_live_filled:
            self._await_wallet_ground_truth(expected_sol_delta=trade.entry_size_sol or 0.0)
            wallet = self.wallet_status(price_usd=snapshot.close_price, force_refresh=True)
            if wallet:
                sol_total = float(wallet.get("sol_total_balance", 0.0) or 0.0)
                trade.exit_size_sol = sol_total if sol_total > 0 else trade.entry_size_sol

        response: Optional[Dict[str, Any]] = None
        success = True
        error: Optional[Exception] = None
        if self.real_trading_enabled and self.jupiter and trade.exit_size_sol:
            success = False
            try:
                self.jupiter.ensure_token_account(USDC_MINT)
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("Unable to ensure USDC token account before exit: %s", exc)
            slip_bps = trade.exit_slippage_bps
            response, error = self._execute_swap_with_retry(
                direction="exit",
                builder=lambda: self.jupiter.execute_swap_ultra(
                    input_mint=SOL_MINT,
                    output_mint=USDC_MINT,
                    amount=max(1, int(round(trade.exit_size_sol * LAMPORTS_PER_SOL))),
                    swap_mode="ExactIn",
                ),
            )
            if response:
                txid = response.get("signature")
                raw_out = response.get("out_amount", 0)
                raw_in = response.get("in_amount", 0)
                try:
                    out_amount = float(raw_out) / USDC_DECIMALS
                except Exception:
                    out_amount = 0.0
                try:
                    in_amount = float(raw_in) / LAMPORTS_PER_SOL
                except Exception:
                    in_amount = 0.0
                if in_amount:
                    trade.exit_size_sol = in_amount
                if in_amount:
                    fill_price = out_amount / in_amount if in_amount else fill_price
                if out_amount:
                    trade.exit_notional_usd = out_amount
                trade.exit_slippage_bps = self.base_slippage_bps
                live_price = self.spot_price_usd(price_hint=fill_price, force_refresh=True)
                # Fast wallet cache update from Ultra response to avoid laggy balance RPC.
                self._update_wallet_cache_from_swap(
                    input_mint=SOL_MINT,
                    output_mint=USDC_MINT,
                    in_amount_raw=response.get("in_amount", 0),
                    out_amount_raw=response.get("out_amount", 0),
                )
                # Force a ground-truth refresh after immediate cache bump to keep UI aligned.
                self.wallet_status(price_usd=live_price, force_refresh=True)
                self._await_wallet_ground_truth(expected_sol_delta=-(trade.exit_size_sol or 0.0))
                success = True
            else:
                if self._is_slippage_error(error):
                    trade.exit_slippage_bps = min(
                        self.max_slippage_bps,
                        trade.exit_slippage_bps + self.slippage_step_bps,
                    )
                if error:
                    LOGGER.error("Exit swap error detail: %s", error)
                trade.notes.append("exit execution fallback: retry window expired")
        else:
            response, error = (None, None)
        trade.exit_tx_id = txid
        if not success and self.real_trading_enabled:
            trade.exit_pending = True
            trade.exit_snapshot = snapshot
            trade.next_exit_retry_ts = time.time() + self.exit_retry_interval
            details = [
                f"live exit execution failed (attempt {trade.exit_retry_count}); retry in {self.exit_retry_interval:.0f}s",
                f"slippage {trade.exit_slippage_bps:.0f}bps" if trade.exit_slippage_bps != self.base_slippage_bps else "",
            ]
            details = [part for part in details if part]
            LOGGER.error(
                "Exit swap failed for %s #%s: %s",
                trade.profile_label,
                trade.index,
                " | ".join(details),
            )
            return False, " | ".join(details)
        trade.exit_pending = False
        trade.exit_snapshot = None
        trade.next_exit_retry_ts = None
        trade.exit_retry_count = 0
        trade.exit_slippage_bps = self.base_slippage_bps
        trade.exit_fill_price = fill_price
        exit_reference = trade.exit_price or snapshot.close_price or 0.0
        if exit_reference > 0:
            trade.exit_slippage_pct = ((fill_price - exit_reference) / exit_reference) * 100.0
        trade.exit_fee_pct = self._estimate_fee_pct(trade.exit_price or snapshot.close_price, fill_price, side="sell")
        if trade.exit_notional_usd is None:
            size = trade.exit_size_sol or trade.entry_size_sol or self.trade_size_sol or 0.0
            trade.exit_notional_usd = (trade.exit_fill_price or exit_reference) * size if size else None
        trade.realized_pnl_sol, trade.realized_pnl_pct = self._compute_realized(trade)
        # Override realized PnL with wallet delta when available (more reliable).
        if trade.equity_at_entry_usd:
            wallet = self.wallet_status(price_usd=fill_price, force_refresh=False)
            if wallet and wallet.get("total_value_usd") is not None:
                delta = wallet["total_value_usd"] - trade.equity_at_entry_usd
                trade.realized_pnl_usd = delta
                trade.realized_pnl_pct = (delta / trade.equity_at_entry_usd) * 100.0 if trade.equity_at_entry_usd else trade.realized_pnl_pct
        if trade.realized_pnl_pct is not None:
            previous_sim = trade.net_return_pct if trade.net_return_pct is not None else 0.0
            trade.simulated_real_diff_pct = trade.realized_pnl_pct - previous_sim
        diff_component = ""
        if trade.simulated_real_diff_pct is not None:
            diff_component = f" | Δ {trade.simulated_real_diff_pct:+.3f}pp"
        self._write_legal_doc(trade, side="sell", snapshot=snapshot)
        self._append_ledger_row(trade, snapshot)
        real_pct_value = trade.realized_pnl_pct if trade.realized_pnl_pct is not None else 0.0
        exit_size = trade.exit_size_sol or 0.0
        self._release_allocation(trade)
        with self.trade_series_path.open("a", encoding="utf-8") as handle:
            handle.write(
                f"{snapshot.timestamp.isoformat()} | EXIT {trade.profile_label} #{trade.index} | "
                f"fill={fill_price:.6f} | size={exit_size:.6f} | tx={txid or 'sim'} | "
                f"real_pct={real_pct_value:.6f}\n"
            )
        details = [f"fill {fill_price:.4f} ({'live' if txid else 'sim'}){diff_component}"]
        if self.real_trading_enabled:
            fee_est = trade.exit_fee_pct
            if fee_est is not None:
                details.append(f"fee≈{fee_est:+.3f}%")
            else:
                slip = trade.exit_slippage_pct
                details.append(f"slip {slip:+.3f}%" if slip is not None else "slip 0.000%")
        else:
            slip = trade.exit_slippage_pct
            details.append(f"slip {slip:+.3f}%" if slip is not None else "slip 0.000%")
            fee_side = f"{FEE_PERCENT_PER_SIDE:.2f}%"
            fee_round = f"{FEE_PERCENT_PER_SIDE * 2:.2f}%"
            details.append(f"fees {fee_side}/side ({fee_round} rt)")
        return True, " | ".join(details)

    @staticmethod
    def _estimate_fee_pct(model_price: Optional[float], fill_price: Optional[float], *, side: str) -> Optional[float]:
        if model_price is None or fill_price is None or model_price <= 0 or fill_price <= 0:
            return None
        if side == "buy":
            diff = fill_price - model_price
        else:
            diff = model_price - fill_price
        if diff <= 0:
            return 0.0
        return (diff / model_price) * 100.0

    def _compute_realized(self, trade: LiveTrade) -> Tuple[float, float]:
        entry_notional = trade.entry_notional_usd
        exit_notional = trade.exit_notional_usd
        # Preferred: use actual USDC in/out amounts when available.
        if entry_notional is not None and exit_notional is not None and entry_notional > 0:
            profit_usd = exit_notional - entry_notional
            price_ref = trade.exit_fill_price or trade.exit_price or trade.entry_fill_price or trade.entry_price or 0.0
            profit_sol = profit_usd / price_ref if price_ref > 0 else 0.0
            pct = (profit_usd / entry_notional) * 100.0
            trade.realized_pnl_usd = profit_usd
            trade.realized_pnl_sol = profit_sol
            return profit_sol, pct
        # Fallback: derive from prices and size if notional is missing.
        entry_price = trade.entry_fill_price or trade.entry_price or 0.0
        exit_price = trade.exit_fill_price or trade.exit_price or entry_price
        size = trade.exit_size_sol or trade.entry_size_sol or self.trade_size_sol or 0.0
        if entry_price <= 0 or exit_price <= 0 or size <= 0:
            return 0.0, 0.0
        profit_usd = (exit_price - entry_price) * size
        profit_sol = profit_usd / exit_price
        pct = (profit_usd / (entry_price * size)) * 100.0 if entry_price * size else 0.0
        trade.realized_pnl_usd = profit_usd
        trade.realized_pnl_sol = profit_sol
        return profit_sol, pct

    def _write_legal_doc(self, trade: LiveTrade, *, side: str, snapshot: SignalSnapshot) -> None:
        day_dir = self.session._ensure_day_directory(snapshot.timestamp)
        filename = f"{trade.profile_id}_{trade.index:04d}_{side}_{snapshot.timestamp:%Y%m%d_%H%M%S}.txt"
        path = day_dir / filename
        est_zone = self.session.est_zone or timezone(timedelta(hours=-5))
        est_time = snapshot.timestamp.astimezone(est_zone)
        sim_pct = trade.net_return_pct if trade.net_return_pct is not None else 0.0
        real_pct = trade.realized_pnl_pct if trade.realized_pnl_pct is not None else 0.0
        real_sol = trade.realized_pnl_sol if trade.realized_pnl_sol is not None else 0.0
        lines = [
            "Trade Compliance Record",
            "=======================",
            f"Profile: {trade.profile_label} ({trade.profile_id})",
            f"Trade Index: {trade.index}",
            f"Side: {side.upper()}",
            f"UTC Timestamp: {snapshot.timestamp:%Y-%m-%d %H:%M:%S %Z}",
            f"EST Timestamp: {est_time:%Y-%m-%d %H:%M:%S %Z}",
            f"Model Confidence (buy/sell): {trade.entry_confidence:.4f}/{trade.exit_confidence:.4f}"
            if trade.exit_confidence is not None
            else f"Model Confidence (entry): {trade.entry_confidence:.4f}",
            f"Primary Thresholds: buy≥{self.session.buy_threshold:.4f} | sell≥{self.session.sell_threshold:.4f}",
            f"Entry Price (model): {trade.entry_price:.6f}",
            f"Entry Fill Price: {(trade.entry_fill_price or trade.entry_price):.6f}",
            f"Exit Price (model): {(trade.exit_price or 0.0):.6f}",
            f"Exit Fill Price: {(trade.exit_fill_price or trade.exit_price or 0.0):.6f}",
            f"Live Tx Entry: {trade.entry_tx_id or 'N/A'}",
            f"Live Tx Exit: {trade.exit_tx_id or 'N/A'}",
            f"Stop Loss Triggered: {trade.stop_loss_triggered}",
            f"Simulated Net PnL %: {sim_pct:.4f}",
            f"Realised Net PnL %: {real_pct:.4f}",
            f"Realised Net PnL (SOL): {real_sol:.6f}",
        ]
        if trade.simulated_real_diff_pct is not None:
            lines.append(f"Sim vs Real Difference (pct): {trade.simulated_real_diff_pct:.4f}")
        if trade.notes:
            lines.append(f"Notes: {'; '.join(map(str, trade.notes))}")
        with path.open("w", encoding="utf-8") as handle:
            for line in lines:
                handle.write(f"{line}\n")

    def wallet_status(
        self,
        price_usd: Optional[float] = None,
        *,
        force_refresh: bool = False,
        bypass_delay: bool = False,
    ) -> Optional[Dict[str, Any]]:
        if not self.real_trading_enabled or self.jupiter is None:
            return None
        now = time.time()
        cached = self._wallet_cache if self._wallet_cache is not None else None
        # Always prefer cached balances; RPC is only a fallback when cache is stale and explicitly requested.
        if (
            not force_refresh
            and not self._wallet_cache_dirty
            and self._wallet_cache is not None
            and now - self._wallet_cache_ts < self.wallet_cache_ttl
        ):
            cached = self._wallet_cache
        sol_balance = float(cached.get("sol_balance", 0.0)) if cached else 0.0
        wsol_balance = float(cached.get("wsol_balance", 0.0)) if cached else 0.0
        usdc_balance = float(cached.get("usdc_balance", 0.0)) if cached else 0.0

        def _debug_only(msg: str, exc: Exception) -> None:
            LOGGER.debug("%s: %s", msg, exc)

        delay_active = False
        if not bypass_delay and self._next_wallet_refresh_ts:
            remaining = self._next_wallet_refresh_ts - now
            if remaining > 0:
                delay_active = True
                if force_refresh and cached is not None:
                    LOGGER.debug(
                        "Deferring wallet refresh for %.0fs post-trade; using cached balances.",
                        remaining,
                    )

        allow_refresh = not delay_active or cached is None
        if allow_refresh and (
            force_refresh
            or cached is None
            or self._wallet_cache_dirty
            or now - self._wallet_cache_ts >= self.wallet_cache_ttl
        ):
            try:
                sol_balance = float(self.jupiter.get_balance_sol())
            except Exception as exc:  # noqa: BLE001
                _debug_only("Unable to fetch SOL wallet balance", exc)
            try:
                usdc_balance = float(self.jupiter.get_token_balance(USDC_MINT))
            except Exception as exc:  # noqa: BLE001
                # Token balance queries are flaky on some RPCs; keep previous/cached value instead of zeroing out.
                _debug_only("Unable to fetch USDC token balance", exc)
            try:
                wsol_balance = float(self.jupiter.get_token_balance(SOL_MINT))
            except Exception as exc:  # noqa: BLE001
                _debug_only("Unable to fetch wSOL token balance", exc)
            cached = {
                "sol_balance": sol_balance,
                "wsol_balance": wsol_balance,
                "usdc_balance": usdc_balance,
            }
            self._wallet_cache = cached
            self._wallet_cache_ts = now
            self._wallet_cache_dirty = False
            self._next_wallet_refresh_ts = 0.0
        if cached is None:
            cached = {"sol_balance": sol_balance, "wsol_balance": wsol_balance, "usdc_balance": usdc_balance}
            self._wallet_cache = cached
            self._wallet_cache_ts = now
            self._wallet_cache_dirty = False
        info = dict(cached)
        price_ref = price_usd if price_usd is not None else self.spot_price_usd()
        total_sol_balance = float(info.get("sol_balance", 0.0) or 0.0) + float(info.get("wsol_balance", 0.0) or 0.0)
        info["sol_total_balance"] = total_sol_balance
        if price_ref is not None:
            info["sol_value_usd"] = total_sol_balance * price_ref
            info["sol_native_value_usd"] = float(info.get("sol_balance", 0.0) or 0.0) * price_ref
            info["wsol_value_usd"] = float(info.get("wsol_balance", 0.0) or 0.0) * price_ref
            info["usdc_value_usd"] = info["usdc_balance"]  # USDC pegged
            info["total_value_usd"] = info["sol_value_usd"] + info["usdc_value_usd"]
        info["fees_per_side_pct"] = FEE_PERCENT_PER_SIDE
        info["round_trip_fee_pct"] = FEE_PERCENT_PER_SIDE * 2.0
        return info

    def _await_wallet_ground_truth(self, expected_sol_delta: float, *, timeout: float = 8.0) -> None:
        """
        After a live swap, block briefly until RPC reflects the new balances so downstream
        sizing uses ground truth. Respects the fact that balance fetches do not hit Ultra
        rate limits (they're plain RPC).
        """
        if not self.real_trading_enabled or self.jupiter is None:
            return
        if self._next_wallet_refresh_ts and time.time() < self._next_wallet_refresh_ts:
            # Defer RPC polling until the post-trade delay elapses; cache already has swap amounts.
            return
        start = time.time()
        target = abs(expected_sol_delta)
        while time.time() - start < timeout:
            snap = self.wallet_status(force_refresh=True)
            if snap:
                sol_total = snap.get("sol_total_balance") or 0.0
                cached_total = (self._wallet_cache or {}).get("sol_total_balance", 0.0)
                if abs(sol_total - cached_total) >= target * 0.4 or abs(target) < 1e-6:
                    return
            time.sleep(0.8)
        # As a final fallback, trust the expected delta to avoid zero sizing.
        if target > 0:
            cached = (self._wallet_cache or {}).get("sol_total_balance", 0.0)
            self._wallet_cache = {
                "sol_balance": max(cached, target),
                "wsol_balance": 0.0,
                "usdc_balance": (self._wallet_cache or {}).get("usdc_balance", 0.0),
            }
            self._wallet_cache_ts = time.time()

    def _update_wallet_cache_from_swap(
        self,
        *,
        input_mint: str,
        output_mint: str,
        in_amount_raw: Any,
        out_amount_raw: Any,
    ) -> None:
        """
        Fast-path wallet cache update using amounts returned by Jupiter Ultra responses.
        Avoids slow/stale RPC balance reads during rapid shutdown paths.
        """
        try:
            in_amount = float(in_amount_raw or 0.0)
            out_amount = float(out_amount_raw or 0.0)
        except Exception:
            in_amount = 0.0
            out_amount = 0.0

        # Base cache
        cache = dict(self._wallet_cache or {})
        sol_bal = float(cache.get("sol_balance", 0.0) or 0.0)
        wsol_bal = float(cache.get("wsol_balance", 0.0) or 0.0)
        usdc_bal = float(cache.get("usdc_balance", 0.0) or 0.0)

        # Apply delta
        if input_mint == USDC_MINT:
            usdc_bal = max(usdc_bal - (in_amount / USDC_DECIMALS), 0.0)
        elif input_mint == SOL_MINT:
            sol_bal = max(sol_bal - (in_amount / LAMPORTS_PER_SOL), 0.0)

        if output_mint == USDC_MINT:
            usdc_bal += out_amount / USDC_DECIMALS
        elif output_mint == SOL_MINT:
            sol_bal += out_amount / LAMPORTS_PER_SOL

        self._wallet_cache = {
            "sol_balance": sol_bal,
            "wsol_balance": wsol_bal,
            "usdc_balance": usdc_bal,
        }
        self._wallet_cache_ts = time.time()
        # Force a ground-truth refresh on next wallet_status so UI numbers come from RPC once the tx settles.
        self._wallet_cache_dirty = True
        self._schedule_wallet_refresh_delay(reason="swap")

    def _compute_slippage_bps(self, retry_count: int) -> float:
        return min(self.base_slippage_bps + retry_count * self.slippage_step_bps, self.max_slippage_bps)

    def _with_temp_slippage(self, slippage_bps: float, fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
        if self.jupiter is None:
            return fn()
        previous = self.jupiter.slippage_bps
        self.jupiter.slippage_bps = slippage_bps
        try:
            return fn()
        finally:
            self.jupiter.slippage_bps = previous

    def retry_pending_orders(self) -> List[Dict[str, Any]]:
        """
        Continuously retry any pending live entries/exits until they succeed.
        Uses a backoff window but never stops scheduling retries until success.
        """
        events: List[Dict[str, Any]] = []
        if not self.real_trading_enabled or self.jupiter is None:
            return events
        now = time.time()
        for trade in list(self.session.thresholds.active_trades()):
            if not trade.entry_live_filled:
                due = trade.next_entry_retry_ts is None or now >= trade.next_entry_retry_ts
                if not due:
                    continue
                snapshot = trade.entry_snapshot or self.session.last_snapshot
                if snapshot is None:
                    # Reschedule immediately until a snapshot exists.
                    trade.next_entry_retry_ts = time.time() + self.entry_retry_interval
                    continue
                self._reset_pending_budget_state(snapshot)
                LOGGER.info(
                    "Retrying live entry for %s #%s (attempt %s).",
                    trade.profile_label,
                    trade.index,
                    trade.entry_retry_count + 1,
                )
                success, note = self._handle_entry(trade, snapshot)
                if success:
                    trade.entry_live_filled = True
                    trade.next_entry_retry_ts = None
                    LOGGER.info("Entry retry for %s #%s succeeded.", trade.profile_label, trade.index)
                    events.append(
                        {
                            "kind": "open",
                            "message": f"[{trade.profile_label}] Entry retry for trade #{trade.index} succeeded.",
                            "profile_id": trade.profile_id,
                            "profile_label": trade.profile_label,
                            "trade": trade,
                        }
                    )
                else:
                    trade.next_entry_retry_ts = time.time() + self.entry_retry_interval
                    LOGGER.warning(
                        "Entry retry for %s #%s failed (%s); next attempt in %.0fs.",
                        trade.profile_label,
                        trade.index,
                        note,
                        self.entry_retry_interval,
                    )
            elif trade.exit_pending or (trade.next_exit_retry_ts and now >= trade.next_exit_retry_ts):
                due = trade.next_exit_retry_ts is None or now >= trade.next_exit_retry_ts
                if not due:
                    continue
                snapshot = trade.exit_snapshot or self.session.last_snapshot
                if snapshot is None:
                    trade.next_exit_retry_ts = time.time() + self.exit_retry_interval
                    continue
                LOGGER.info(
                    "Retrying live exit for %s #%s (attempt %s).",
                    trade.profile_label,
                    trade.index,
                    trade.exit_retry_count + 1,
                )
                success, note = self._handle_exit(trade, snapshot)
                if success:
                    trade.exit_pending = False
                    trade.next_exit_retry_ts = None
                    trade.exit_snapshot = None
                    LOGGER.info("Exit retry for %s #%s succeeded.", trade.profile_label, trade.index)
                    events.append(
                        {
                            "kind": "close",
                            "message": f"[{trade.profile_label}] Exit retry for trade #{trade.index} succeeded.",
                            "profile_id": trade.profile_id,
                            "profile_label": trade.profile_label,
                            "trade": trade,
                        }
                    )
                else:
                    trade.exit_pending = True
                    trade.exit_snapshot = snapshot
                    trade.next_exit_retry_ts = time.time() + self.exit_retry_interval
                    LOGGER.warning(
                        "Exit retry for %s #%s failed (%s); next attempt in %.0fs.",
                        trade.profile_label,
                        trade.index,
                        note,
                        self.exit_retry_interval,
                    )
        return events
        return events

    def emergency_liquidate(
        self, *, reserve_usd: float = 10.0, price_hint: Optional[float] = None
    ) -> Tuple[Optional[str], Optional[float]]:
        if not self.real_trading_enabled or self.jupiter is None:
            LOGGER.warning("Emergency liquidation requested, but live trading is disabled.")
            return None, None
        target_usd = max(reserve_usd, 0.0)
        fee_buffer_sol = float(self.fee_buffer_sol)
        LOGGER.warning(colour("Keyboard interrupt — initiating emergency liquidation", RED))
        LOGGER.warning(colour(f"Liquidating SOL → USDC, leaving ~$${target_usd:.2f} SOL buffer for fees.", YELLOW))
        try:
            # Pre-create USDC ATA to avoid ATA rent/compute during the panic path.
            self.jupiter.ensure_token_account(USDC_MINT)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning(colour(f"Pre-creating USDC ATA failed (will continue): {exc}", YELLOW))

        attempt = 0
        max_attempts = 5
        settle_checks = 2  # require at least two confirmations before declaring liquidation complete
        chunk_factor = 1.0  # adaptively shrink if compute budget errors occur
        last_sig: Optional[str] = None
        last_fill_price: Optional[float] = None
        estimated_sol_balance: Optional[float] = None
        baseline_remaining: Optional[float] = None
        sold_once = False
        response: Optional[Dict[str, Any]] = None
        error: Optional[Exception] = None
        while attempt < max_attempts:
            attempt += 1
            latest_snapshot_price = (
                self.session.last_snapshot.close_price if self.session.last_snapshot else None
            )
            price_ref = price_hint or latest_snapshot_price
            wallet = self.wallet_status(price_usd=price_ref, force_refresh=False)
            if wallet is None:
                LOGGER.error(colour("Balance read failed; retrying in 5s…", RED))
                if attempt >= max_attempts:
                    LOGGER.error(
                        "Emergency liquidation halted after %d failed balance reads; please check RPC/network and retry manually.",
                        max_attempts,
                    )
                    break
                time.sleep(5.0)
                continue
            native_sol = float(wallet.get("sol_balance", 0.0) or 0.0)
            wsol_balance = float(wallet.get("wsol_balance", 0.0) or 0.0)
            sol_balance = native_sol + wsol_balance
            if sol_balance <= 0.0001:
                # Force-refresh RPC once if cache shows zero.
                wallet = self.wallet_status(price_usd=price_ref, force_refresh=True)
                native_sol = float(wallet.get("sol_balance", 0.0) or 0.0) if wallet else native_sol
                wsol_balance = float(wallet.get("wsol_balance", 0.0) or 0.0) if wallet else wsol_balance
                sol_balance = native_sol + wsol_balance
            open_trades = (
                list(self.session.thresholds.active_trades()) if hasattr(self.session, "thresholds") else []
            )
            est_from_trades = sum(
                t.exit_size_sol
                or t.entry_size_sol
                or self.trade_size_sol
                or 0.0
                for t in open_trades
            )
            if sol_balance <= 0.0001 and est_from_trades > 0:
                LOGGER.warning(
                    colour(
                        f"Wallet read zero SOL; using open-trade size estimate {est_from_trades:.4f} SOL for emergency liquidation.",
                        YELLOW,
                    )
                )
                sol_balance = est_from_trades
                estimated_sol_balance = est_from_trades
            usd_value = wallet.get("sol_value_usd")
            if (not price_ref or price_ref <= 0) and sol_balance > 0 and usd_value:
                price_ref = usd_value / sol_balance
            if not price_ref or price_ref <= 0:
                price_ref = latest_snapshot_price or 0.0
            # Balance estimation strategy:
            # - Before any sale, never underestimate (use the max seen so far).
            # - After selling at least once, never re-inflate the estimate based on a stale higher RPC read.
            observed_balance = max(sol_balance, est_from_trades)
            if baseline_remaining is None:
                baseline_remaining = observed_balance
            if estimated_sol_balance is None:
                estimated_sol_balance = observed_balance
            elif sold_once:
                # Avoid severe underestimation when the wallet lags: allow the open-trade estimate to lift the balance modestly.
                estimated_sol_balance = max(min(estimated_sol_balance, observed_balance), observed_balance * 0.9)
            else:
                estimated_sol_balance = max(estimated_sol_balance, observed_balance)
            reserve_sol = (target_usd / price_ref) if price_ref > 0 else 0.0
            reserve_sol = max(reserve_sol, fee_buffer_sol)
            # Use the baseline_remaining to avoid re-inflating target size after a successful sell.
            baseline_remaining = baseline_remaining if baseline_remaining is not None else estimated_sol_balance
            sell_amount = max(min(estimated_sol_balance, baseline_remaining) - reserve_sol, 0.0)
            if sell_amount <= 0.0005:
                LOGGER.warning(
                    colour(
                        f"Liquidation done — {estimated_sol_balance:.4f} SOL remaining (target {reserve_sol:.4f} SOL).",
                        GREEN,
                    )
                )
                settle_checks -= 1
                if settle_checks > 0:
                    # One more confirmation pass to avoid stopping on a stale/low balance read.
                    time.sleep(0.8)
                    continue
                break
            # Sell everything above the reserve in a single shot to avoid repeated partial fills.
            lamports = int(max(sell_amount, 0.0) * LAMPORTS_PER_SOL)
            if lamports <= 0:
                LOGGER.warning(
                    "Emergency liquidation rounding threshold reached with %.4f SOL; stopping.",
                    sol_balance,
                )
                break
            amount = max(int(lamports * chunk_factor), 1)
            LOGGER.warning(
                colour(
                    f"Attempt {attempt}: swapping {amount / LAMPORTS_PER_SOL:.4f} SOL → USDC "
                    f"(wallet {sol_balance:.4f} SOL | wSOL {wsol_balance:.4f} | reserve {reserve_sol:.4f} | px ~${price_ref or 0:.2f})",
                    CYAN,
                )
            )
            # Prefer shared-accounts swap to avoid ATA creation/compute blowups.
            response, error = self._attempt_shared_accounts_swap(
                direction="emergency_exit_shared",
                input_mint=SOL_MINT,
                output_mint=USDC_MINT,
                amount=amount,
                swap_mode="ExactIn",
            )
            if not response and (self._is_compute_budget_error(error) or self._is_insufficient_lamports_error(error)):
                chunk_factor = max(0.25, chunk_factor * 0.5)
                LOGGER.warning(
                    "Emergency exit sizing failure; reducing chunk to %.2f%% and retrying immediately.",
                    chunk_factor * 100,
                )
                time.sleep(0.5)
                continue
            if not response:
                # Fallback to standard swap builder with retry window.
                response, error = self._execute_swap_with_retry(
                    direction="emergency_exit",
                    builder=lambda: self.jupiter.execute_swap_ultra(
                        input_mint=SOL_MINT,
                        output_mint=USDC_MINT,
                        amount=amount,
                        swap_mode="ExactIn",
                    ),
                )
            if response:
                sig = response.get("signature")
                last_sig = sig or last_sig
                sold_sol = amount / LAMPORTS_PER_SOL
                try:
                    raw_in_amt = response.get("in_amount", 0)
                    raw_out_amt = response.get("out_amount", 0)
                    in_sol = float(raw_in_amt) / LAMPORTS_PER_SOL if raw_in_amt else sold_sol
                    out_usd = float(raw_out_amt) / USDC_DECIMALS if raw_out_amt else None
                    if out_usd is None and out_usd != 0:
                        out_usd = 0.0
                    if in_sol > 0 and out_usd is not None:
                        last_fill_price = out_usd / in_sol if out_usd > 0 else last_fill_price
                    sold_sol = in_sol
                except Exception as exc:  # noqa: BLE001
                    LOGGER.debug("Unable to parse in/out amounts from emergency exit response: %s", exc)
                estimated_sol_balance = max((estimated_sol_balance or sol_balance) - sold_sol, 0.0)
                baseline_remaining = max((baseline_remaining or estimated_sol_balance) - sold_sol, 0.0)
                sold_once = True
                # Instant wallet cache update from Ultra response; trust this over laggy RPC.
                self._update_wallet_cache_from_swap(
                    input_mint=SOL_MINT,
                    output_mint=USDC_MINT,
                    in_amount_raw=response.get("in_amount", 0),
                    out_amount_raw=response.get("out_amount", 0),
                )
                LOGGER.warning(colour(f"Swap broadcasted (Ultra) tx={sig}; awaiting wallet update…", GREEN))
                chunk_factor = 1.0
                # Prime wallet cache with best-effort balances to avoid token query flakiness during shutdown.
                if estimated_sol_balance is not None and out_usd is not None:
                    base_usdc = 0.0
                    if wallet:
                        base_usdc = wallet.get("usdc_balance", 0.0) or 0.0
                    self._wallet_cache = {
                        "sol_balance": estimated_sol_balance,
                        # After a swap we conservatively assume wrapped SOL has been converted; clear wSOL cache.
                        "wsol_balance": 0.0,
                        "usdc_balance": base_usdc + (out_usd if out_usd is not None else 0.0),
                    }
                    self._wallet_cache_ts = time.time()
                    self._wallet_cache_dirty = True
                    self._schedule_wallet_refresh_delay(reason="emergency_exit")
                    status = None
                    try:
                        status = self.jupiter.await_signature_confirmation(sig, timeout=20.0)
                    except Exception as exc:  # noqa: BLE001
                        LOGGER.debug("Signature confirmation wait failed: %s", exc)
                    if status:
                        LOGGER.warning(colour(f"Tx {sig} status: {status}", GREEN))
                    # Trust the broadcast: after one sell, if our estimated balance is at/below reserve, stop (after an extra confirm loop).
                if estimated_sol_balance <= reserve_sol + 0.001:
                    LOGGER.warning(
                        colour(
                            f"Liquidation complete — {estimated_sol_balance:.4f} SOL remaining (target {reserve_sol:.4f}).",
                            GREEN,
                        )
                    )
                    settle_checks -= 1
                    if settle_checks > 0:
                        time.sleep(0.8)
                        continue
                    return last_sig, last_fill_price
                settle_checks = 2  # reset confirmations once we observe remaining balance above reserve
                # Minimal backoff: one lightweight spot/estimate check before next loop.
                live_price = self.spot_price_usd(price_hint=price_ref, force_refresh=False)
                price_ref = live_price or price_ref
                # If token balance fetch fails, keep using estimated_sol_balance on next iteration.
                # One successful broadcast is sufficient; avoid re-selling while RPC lags.
                return last_sig, last_fill_price
            else:
                # If we hit an insufficient-funds style error, shrink the next attempt size aggressively.
                if error and self._is_insufficient_lamports_error(error):
                    # If we've already sold at least once, treat insufficient funds as confirmation that the wallet has drained.
                    if sold_once:
                        LOGGER.warning(
                            "Emergency exit reported insufficient funds after prior sell; assuming balance at/below reserve and stopping.",
                        )
                        return last_sig, last_fill_price
                    chunk_factor = max(0.25, chunk_factor * 0.5)
                    LOGGER.warning(
                        "Emergency exit reported insufficient funds; reducing chunk to %.2f%% and retrying.",
                        chunk_factor * 100,
                    )
                    time.sleep(0.5)
                    continue
                if error and self._is_compute_budget_error(error):
                    LOGGER.error("Emergency exit hit compute budget limits; aborting further emergency attempts.")
                    return last_sig, last_fill_price
                if error and self._is_fatal_swap_error(error):
                    LOGGER.error("Emergency liquidation fatal error detected; aborting further on-chain attempts.")
                    return last_sig, last_fill_price
                if attempt >= max_attempts:
                    LOGGER.error(
                        "Emergency liquidation max attempts (%d) reached; stopping further on-chain retries.",
                        max_attempts,
                    )
                    return last_sig, last_fill_price
                LOGGER.error("Emergency liquidation attempt failed; retrying shortly.")
                time.sleep(1.5)
                # Continue loop to attempt further sells if balance still above reserve.
        # Loop can break without hitting a return (e.g., reserve already met); still surface best-effort results.
        return last_sig, last_fill_price

    def _append_ledger_entry_row(self, trade: LiveTrade, snapshot: SignalSnapshot) -> None:
        """Write an entry-side ledger row so open trades are not lost if the process stops early."""
        entry_price = trade.entry_price or snapshot.close_price or 0.0
        entry_fill = trade.entry_fill_price or entry_price
        row = [
            snapshot.timestamp.isoformat(),
            trade.profile_id,
            str(trade.index),
            "entry",
            f"{entry_price:.6f}",
            "",
            f"{entry_fill:.6f}",
            "",
            "",
            "",
            trade.entry_tx_id or "",
            "",
            ";".join(map(str, trade.notes)),
        ]
        with self.ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(",".join(row) + "\n")

    def _append_ledger_row(self, trade: LiveTrade, snapshot: SignalSnapshot) -> None:
        entry_price = trade.entry_price or 0.0
        exit_price = trade.exit_price or snapshot.close_price
        entry_fill = trade.entry_fill_price or entry_price
        exit_fill = trade.exit_fill_price or exit_price
        real_pct = trade.realized_pnl_pct if trade.realized_pnl_pct is not None else 0.0
        sim_pct = trade.net_return_pct if trade.net_return_pct is not None else 0.0
        row = [
            snapshot.timestamp.isoformat(),
            trade.profile_id,
            str(trade.index),
            "stop" if trade.stop_loss_triggered else "close",
            f"{entry_price:.6f}",
            f"{exit_price:.6f}",
            f"{entry_fill:.6f}",
            f"{exit_fill:.6f}",
            f"{real_pct:.6f}",
            f"{sim_pct:.6f}",
            trade.entry_tx_id or "",
            trade.exit_tx_id or "",
            ";".join(map(str, trade.notes)),
        ]
        with self.ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(",".join(row) + "\n")
        with self.trade_series_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{snapshot.timestamp.isoformat()} | {trade.profile_label} #{trade.index} | stop={trade.stop_loss_triggered}\n")

    def active_trades(self) -> List[LiveTrade]:
        trades: List[LiveTrade] = []
        for tid in self.order:
            tracker = self.trackers.get(tid)
            if tracker and tracker.active is not None:
                trades.append(tracker.active)
        return trades

    def summary(self) -> Dict[str, Any]:
        aggregate: Dict[str, Any] = {
            "profiles": 0,
            "trades_total": 0,
            "trades_closed": 0,
            "trades_open": 0,
            "wins": 0,
            "losses": 0,
            "pnl_sum_pct": 0.0,
            "pnl_sum_pct_sim": 0.0,
            "pnl_avg_pct": 0.0,
            "pnl_avg_pct_sim": 0.0,
            "avg_hold_minutes": 0.0,
        }
        per_threshold: List[Dict[str, Any]] = []
        closed_count = 0
        hold_weight = 0.0
        for tid in self.order:
            tracker = self.trackers.get(tid)
            cfg = self.configs.get(tid)
            if tracker is None or cfg is None:
                continue
            stats = tracker.summary()
            stats.update(
                {
                    "buy_threshold": cfg.buy_threshold,
                    "sell_threshold": cfg.sell_threshold,
                    "is_primary": cfg.is_primary,
                }
            )
            per_threshold.append(stats)
            aggregate["profiles"] += 1
            aggregate["trades_total"] += stats["trades_total"]
            aggregate["trades_closed"] += stats["trades_closed"]
            aggregate["trades_open"] += stats["trades_open"]
            aggregate["wins"] += stats["wins"]
            aggregate["losses"] += stats["losses"]
            aggregate["pnl_sum_pct"] += stats["pnl_sum_pct"]
            aggregate["pnl_sum_pct_sim"] += stats.get("pnl_sum_pct_sim", stats["pnl_sum_pct"])
            closed_count += stats["trades_closed"]
            hold_weight += stats["avg_hold_minutes"] * stats["trades_closed"]
        if closed_count:
            aggregate["pnl_avg_pct"] = aggregate["pnl_sum_pct"] / closed_count
            aggregate["pnl_avg_pct_sim"] = aggregate["pnl_sum_pct_sim"] / closed_count
            aggregate["avg_hold_minutes"] = hold_weight / closed_count
        return {"aggregate": aggregate, "per_threshold": per_threshold}

    def markers_dataframe(self) -> pd.DataFrame:
        frames: List[pd.DataFrame] = []
        for tid in self.order:
            tracker = self.trackers.get(tid)
            if tracker is None:
                continue
            df = tracker.markers_dataframe()
            if not df.empty:
                frames.append(df)
        if not frames:
            return pd.DataFrame(
                columns=[
                    "trade_index",
                    "profile_id",
                    "profile_label",
                    "marker_type",
                    "timestamp",
                    "price",
                    "expected_roi",
                    "confidence",
                    "net_return",
                ]
            )
        combined = pd.concat(frames, ignore_index=True)
        combined.sort_values(["timestamp", "profile_id", "marker_type"], inplace=True)
        combined.reset_index(drop=True, inplace=True)
        return combined

    def threshold_span(self) -> Tuple[float, float, float, float]:
        buys = [cfg.buy_threshold for cfg in self.profiles()]
        sells = [cfg.sell_threshold for cfg in self.profiles()]
        if not buys or not sells:
            return (0.0, 0.0, 0.0, 0.0)
        return (min(buys), max(buys), min(sells), max(sells))

    def count(self) -> int:
        return len(self.order)

    def dashboard_lines(self, limit: int = 10) -> List[str]:
        records = self.summary()["per_threshold"]
        if not records:
            return []
        sorted_records = sorted(records, key=lambda r: r.get("pnl_sum_pct", 0.0), reverse=True)
        lines: List[str] = []
        for idx, rec in enumerate(sorted_records[:limit], start=1):
            marker = "*" if rec.get("is_primary") else "-"
            label = rec.get("profile_label", rec.get("profile_id"))
            pnl_usd = rec.get("pnl_sum_usd", 0.0)
            pnl_pct = rec.get("pnl_return_pct_usd", rec.get("pnl_sum_pct", 0.0))
            pnl_display = f"${pnl_usd:+.2f} ({pnl_pct:+.3f}%)" if pnl_usd or pnl_pct else f"{pnl_pct:+.3f}%"
            trades = rec.get("trades_closed", 0)
            lines.append(
                f"{idx:02d} {marker} {label}: buy≥{rec.get('buy_threshold', 0.0):.4f} | "
                f"sell≥{rec.get('sell_threshold', 0.0):.4f} | "
                f"closed {trades} | PnL {pnl_display}"
            )
        return lines


# --------------------------------------------------------------------------------------
# Trading session
# --------------------------------------------------------------------------------------


class LiveTradingSession:
    def __init__(self, args: argparse.Namespace, status_cb: Optional[Callable[[str], None]] = None) -> None:
        self.args = args
        self._status_cb = status_cb
        self._status("Configuring session…")
        self._stage_desc = "Configuring session"
        self._stage_started = time.time()
        # Allow early hints (e.g., explicit threshold pairs) to force skip_testflight before
        # the later CLI flag parsing is applied.
        self.skip_testflight: bool = False
        # Disable sell-entry alignment to buys by default (empirically worse performance).
        self.align_sell_markers = False
        self.device = ensure_device(args.device)
        LOGGER.info("Using device %s", self.device)
        # Default SELL blend: hazard-only (tp=0, hazard=1).
        self.sell_tp_weight = float(getattr(args, "sell_tp_weight", 0.0))
        self.sell_hazard_weight = float(getattr(args, "sell_hazard_weight", 1.0))
        LOGGER.info("SELL confidence blend → tp_weight=%.3f | hazard_weight=%.3f", self.sell_tp_weight, self.sell_hazard_weight)

        self.private_key = getattr(args, "private_key", None)
        self.live_mode_requires_testflight = bool(self.private_key)
        self.allow_multi_profile_live = bool(getattr(args, "allow_multi_profile_live", False))
        self.slippage_bps = float(getattr(args, "slippage_bps", 50.0))
        self.compound_sizing = bool(getattr(args, "compound", False))
        self.stop_loss_percent = getattr(args, "stop_loss_percent", None)
        self.skip_stoploss_confirm = bool(getattr(args, "manual_stoploss_confirm", False))
        self.test_unloaded = bool(getattr(args, "test_unloaded", False))
        self.dynamic_threshold_mode = bool(getattr(args, "dynamic_thresholds", False))
        variant_count_arg = getattr(args, "threshold_variant_count", None)
        variant_delta_arg = getattr(args, "threshold_variant_delta", None)
        raw_variant_count = variant_count_arg if variant_count_arg is not None else DEFAULT_THRESHOLD_VARIANT_COUNT
        raw_variant_delta = variant_delta_arg if variant_delta_arg is not None else DEFAULT_THRESHOLD_VARIANT_DELTA
        self.threshold_variant_count = max(1, int(raw_variant_count))
        self.threshold_variant_delta = max(0.0, float(raw_variant_delta))
        self.threshold_pairs_source = getattr(args, "threshold_pairs", None)
        if self.threshold_pairs_source:
            LOGGER.info("Explicit threshold pairs provided; skipping startup testflight.")
            self.skip_testflight = True
        adaptive_window_arg = getattr(args, "adaptive_lookback", ADAPTIVE_DEFAULT_LOOKBACK)
        self.adaptive_threshold_lookback = adaptive_window_arg
        self.adaptive_enabled = bool(getattr(args, "adaptive_thresholds", False))
        adaptive_window = adaptive_window_arg if adaptive_window_arg and adaptive_window_arg > 0 else ADAPTIVE_DEFAULT_LOOKBACK
        self.adaptive_lookback = max(int(adaptive_window), 1)
        refresh_arg = getattr(args, "adaptive_refresh", ADAPTIVE_DEFAULT_REFRESH)
        self.adaptive_refresh = max(int(refresh_arg or ADAPTIVE_DEFAULT_REFRESH), 1)
        min_trades_arg = getattr(args, "adaptive_min_trades", ADAPTIVE_MIN_TRADES)
        self.adaptive_min_trades = max(int(min_trades_arg or ADAPTIVE_MIN_TRADES), 1)
        self.catchup_mode = bool(getattr(args, "catchup", False))
        # Avoid lite-api (deprecates Dec 31, 2025); use quote-api by default.
        self.jupiter_url = getattr(args, "jupiter_url", "https://api.jup.ag")
        self.trade_size_sol = float(getattr(args, "trade_size_sol", 1.0))
        raw_profile_sizes = getattr(args, "profile_sizes_sol", None)
        self.profile_trade_sizes = self._parse_profile_sizes(raw_profile_sizes)
        self.dual_profile_live = bool(self.private_key) and len(self.profile_trade_sizes) >= 2
        self.single_profile_live = bool(self.private_key) and not (
            self.allow_multi_profile_live or self.dual_profile_live
        )
        if self.single_profile_live:
            if self.threshold_variant_count != 1:
                LOGGER.info(
                    "Live trading mode detected; restricting threshold variants to a single profile for safety."
                )
            self.threshold_variant_count = 1
            self.threshold_variant_delta = 0.0
            if self.threshold_pairs_source:
                LOGGER.warning(
                    "Live trading mode ignores extra threshold pairs; only the first entry will be used for execution."
                )
        # Track whether the user explicitly asked for multiple profiles/variants so we don't
        # collapse them later when locking thresholds for live trading.
        self.user_threshold_profiles = bool(self.threshold_pairs_source) or self.allow_multi_profile_live or len(self.profile_trade_sizes) > 1 or self.threshold_variant_count > 1
        self.dynamic_last_row_id: Optional[int] = None
        self.dynamic_last_refresh: Optional[datetime] = None
        self.dynamic_eval_data: Optional[Tuple[EvalPredictions, EvalPredictions, pd.DataFrame]] = None
        self.real_mode_threshold_note: Optional[str] = None
        self.real_mode_threshold_table: List[str] = []
        self.random_perturb = float(getattr(args, "random_perturb", 0.15))
        self.swap_retry_seconds = max(float(getattr(args, "swap_retry_seconds", 300.0)), 0.0)
        self.adaptive_status_lines: List[str] = []
        self._adaptive_records: deque[Dict[str, Any]] = deque(
            maxlen=max(self.adaptive_lookback * 2, self.adaptive_lookback + 1)
        )
        self._adaptive_total_samples = 0
        self._adaptive_last_refresh_samples = 0
        self.startup_guard_timestamp: Optional[datetime] = None
        self._startup_guard_notice = False
        self._startup_guard_active = True

        self._status(colour("Preparing log directories…", CYAN))
        self.est_zone = self._resolve_est_zone()
        self.session_root, self.active_day_root = self._prepare_log_directories(getattr(args, "log_root", None))
        self.current_est_day = self._day_token(datetime.now(timezone.utc))
        LOGGER.info("Session logs → %s", self.session_root)

        self.offline_source: Optional[pd.DataFrame] = None
        self.prefer_offline = False
        # Preserve any earlier decision to skip testflight (e.g., threshold pairs) and OR with CLI flag.
        self.skip_testflight = self.skip_testflight or bool(getattr(args, "skip_testflight", False))
        multi_pass_requested = bool(getattr(args, "multi_pass", False))
        # If multi-pass is requested, do not run startup TestFlight
        if multi_pass_requested:
            LOGGER.info("Multi-pass enabled; skipping startup testflight.")
            self.skip_testflight = True
        self.manual_threshold_override = args.buy_threshold is not None or args.sell_threshold is not None
        if self.manual_threshold_override:
            if not self.skip_testflight:
                LOGGER.info("Manual thresholds provided; skipping startup testflight.")
            self.skip_testflight = True
        if getattr(args, "offline_candles", None):
            try:
                self._stage_and_status("Loading offline candles", log=False)
                self.offline_source = load_offline_candles(Path(args.offline_candles))
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"Failed to load offline candles from {args.offline_candles}: {exc}") from exc
            self.offline_source = self.offline_source.copy()
            self.offline_source["open_time"] = pd.to_datetime(self.offline_source["open_time"], utc=True)
            if "timestamp" in self.offline_source.columns:
                self.offline_source["timestamp"] = pd.to_datetime(self.offline_source["timestamp"], utc=True)
            else:
                self.offline_source["timestamp"] = self.offline_source["open_time"]
            LOGGER.info(
                "Loaded %s offline candles from %s.",
                len(self.offline_source),
                args.offline_candles,
            )
            self.prefer_offline = True
            if not self.skip_testflight and not self.live_mode_requires_testflight:
                LOGGER.info("Offline candles supplied; skipping startup testflight.")
                self.skip_testflight = True
            self._patch_feature_builder_history()

        self._stage_and_status("Loading buy bundle", log=True)
        self.buy_bundle: Bundle = load_bundle_fp32("buy")
        self._stage_and_status("Loading sell bundle", log=True)
        self.sell_bundle: Bundle = load_bundle_fp32("sell")
        self.context_len = int(self.buy_bundle.X.shape[1])
        self.feature_dim = int(self.buy_bundle.X.shape[-1])

        LOGGER.info("Context length: %s | Feature dim: %s", self.context_len, self.feature_dim)

        self._stage_and_status("Building buy model", log=True)
        self.buy_model = build_model(self.buy_bundle, self.device)
        self._stage_and_status("Building sell model", log=True)
        self.sell_model = build_model(self.sell_bundle, self.device)

        buy_thresh, sell_thresh = resolve_thresholds(
            args.buy_threshold,
            args.sell_threshold,
            args.thresholds_path,
        )
        LOGGER.info(
            "Thresholds → buy>=%.4f | sell>=%.4f",
            buy_thresh,
            sell_thresh,
        )

        initial_configs = self._build_initial_threshold_configs(buy_thresh, sell_thresh)
        self._stage_and_status("Configuring threshold profiles", log=True)
        self.thresholds = ThresholdManager(max_hold_minutes=args.max_hold_minutes)
        # Allow the threshold manager to reach session state (last_snapshot, etc.)
        self.thresholds.bind_session(self)
        self.thresholds.bootstrap(initial_configs)
        self.current_threshold_configs = initial_configs
        self.latest_threshold_lines = self._render_threshold_lines()
        primary_cfg = self.thresholds.primary()
        self.buy_threshold = primary_cfg.buy_threshold if primary_cfg else buy_thresh
        self.sell_threshold = primary_cfg.sell_threshold if primary_cfg else sell_thresh
        LOGGER.info(
            "Threshold profiles initialised (%s variants) → primary buy>=%.4f | sell>=%.4f",
            self.thresholds.count(),
            self.buy_threshold,
            self.sell_threshold,
        )
        if self.dynamic_threshold_mode:
            self.dynamic_eval_data = self._prepare_dynamic_eval_data()
        self.batch_size = int(getattr(args, "batch_size", 256))
        self.post_close_buffer = max(float(getattr(args, "post_close_buffer", 60.0)), 0.0)
        self.post_close_poll = max(float(getattr(args, "post_close_poll", 1.0)), 0.1)
        history_multiplier = args.history_multiplier or DEFAULT_HISTORY_MULTIPLIER
        self.history_length = max(self.context_len * history_multiplier, self.context_len + 60)
        if args.min_candles and args.min_candles > self.history_length:
            self.history_length = args.min_candles
        self.history_length = max(self.history_length, fb_buy.STRUCT_SUPPORT_WINDOW)
        self.padding = max(self.context_len, 60)
        self.next_boundary: Optional[datetime] = None
        self.next_poll_ready: Optional[datetime] = None
        self._validate_configuration()
        self._stage_and_status("Initialising execution manager", log=True)
        self.execution_manager = ExecutionManager(
            session=self,
            stop_loss_percent=self.stop_loss_percent,
            trade_size_sol=float(getattr(args, "trade_size_sol", 1.0)),
            slippage_bps=self.slippage_bps,
            private_key=self.private_key,
            jupiter_url=self.jupiter_url,
            rpc_url=getattr(args, "solana_rpc", "https://api.mainnet-beta.solana.com"),
            swap_retry_seconds=self.swap_retry_seconds,
            compound_size=self.compound_sizing,
            jup_api_key=getattr(args, "jup_api_key", None),
        )
        # Hand off ledger/log paths so forced exits reuse the same writers.
        self.thresholds.bind_executor(self.execution_manager)
        self._stage_and_status("Validating wallet & RPC", log=True)
        self.execution_manager.initialise()
        self._stage_and_status("Fetching wallet balances", log=True)
        self.session_start_equity_usd: Optional[float] = None
        self.session_start_snapshot_ts: Optional[datetime] = None
        if self.execution_manager.real_trading_enabled:
            wallet0 = self.execution_manager.wallet_status(force_refresh=True)
            if wallet0:
                self.session_start_equity_usd = wallet0.get("total_value_usd")
                self.session_start_snapshot_ts = datetime.now(timezone.utc)
        self._stage_and_status("Loading dashboard", log=False)
        if self.execution_manager.real_trading_enabled and self._startup_guard_active:
            LOGGER.info(
                "Live trading enabled; disabling startup guard so the latest closed candle can be traded immediately."
            )
            self._startup_guard_active = False
            self.startup_guard_timestamp = None
        if self.execution_manager.real_trading_enabled:
            if self.manual_threshold_override or self.user_threshold_profiles:
                LOGGER.info(
                    "Manual/explicit thresholds honoured for live trading → buy≥%.4f | sell≥%.4f (profiles=%d)",
                    self.buy_threshold,
                    self.sell_threshold,
                    self.thresholds.count(),
                )
            elif self.skip_testflight:
                self._configure_real_trading_thresholds()
            else:
                LOGGER.info("Live trading thresholds will be sourced from startup testflight.")
        if self.private_key and self.stop_loss_percent is None:
            if not self.skip_stoploss_confirm and sys.stdin.isatty():
                try:
                    response = input("Enter stop-loss percent for live trading (e.g., 20 for 20%): ").strip()
                    self.stop_loss_percent = float(response)
                except Exception as exc:  # noqa: BLE001
                    raise ValueError("Unable to parse stop-loss percent; supply --stop-loss-percent.") from exc
                self.execution_manager.stop_loss_percent = self.stop_loss_percent
            else:
                raise ValueError(
                    "Live trading requires --stop-loss-percent to be specified when running in non-interactive mode."
                )
        else:
            self.execution_manager.stop_loss_percent = self.stop_loss_percent

        self.last_timestamp: Optional[datetime] = None
        self.stop_requested = False
        self.idle_cycles = 0
        self.last_display_info: Dict[str, Any] = {}
        self.last_spacing_status: str = colour("no samples", YELLOW)
        self.last_snapshot: Optional[SignalSnapshot] = None
        self.testflight_lines: List[str] = []
        self.testflight_report: Optional[Dict[str, Any]] = None
        self.multi_pass = bool(getattr(args, "multi_pass", False))
        self.server_port = int(getattr(args, "server_port", 8765))
        self.target_util = float(getattr(args, "target_utilization", 0.8))
        self.max_passes = int(getattr(args, "max_passes", 9))
        self.concurrency_override = getattr(args, "concurrency", None)
        self._experiments_state: Dict[str, Any] = {
            "status": "idle",
            "updated": datetime.now(timezone.utc).isoformat(),
            "device": str(self.device),
            "best": None,
            "experiments": [],
        }
        self._experiments_lock = threading.Lock()
        self._server_thread: Optional[threading.Thread] = None
        self.latest_experiments_lines: List[str] = []
        self.latest_price_window: Optional[pd.DataFrame] = None
        self.latest_feature_window: Optional[pd.DataFrame] = None
        # Per-profile mapping of sell-model buy-label timestamps for chart overlay.
        self.profile_label_ts: Dict[str, Optional[datetime]] = {}
        if not self.real_mode_threshold_table:
            self.latest_threshold_lines = self._render_threshold_lines()
        self._threshold_prediction_cache: Optional[Tuple[EvalPredictions, EvalPredictions, pd.DataFrame]] = None
        self._threshold_prediction_cache_ts: float = 0.0

    def _status(self, message: str) -> None:
        if self._status_cb:
            self._status_cb(message)

    def _set_stage(self, message: str, *, log: bool = False) -> None:
        """Track the current pipeline stage for the dashboard/meta panel."""
        previous = getattr(self, "_stage_desc", None)
        self._stage_desc = message
        self._stage_started = time.time()
        if log and message != previous:
            LOGGER.info("Stage → %s", message)

    def _stage_and_status(self, message: str, colour_code: str = CYAN, log: bool = False) -> None:
        """Update stage tracker and refresh spinner text; avoid stacking logs."""
        self._set_stage(message, log=log)
        self._status(colour(f"{message}…", colour_code))

    def _stage_line(self) -> str:
        elapsed = time.time() - getattr(self, "_stage_started", time.time())
        desc = getattr(self, "_stage_desc", "idle")
        return f"[cyan]Stage[/] {desc} ({elapsed:4.0f}s)"

    def request_stop(self) -> None:
        self.stop_requested = True
        self._set_stage("Shutdown requested", log=True)

    def emergency_liquidate(self, reserve_usd: float = 10.0) -> Tuple[Optional[str], Optional[float]]:
        try:
            return self.execution_manager.emergency_liquidate(
                reserve_usd=reserve_usd,
                price_hint=self.last_snapshot.close_price if self.last_snapshot else None,
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Emergency liquidation encountered an error: %s", exc)
            return None, None

    def force_close_open_trades(
        self,
        *,
        exit_price: Optional[float] = None,
        exit_tx: Optional[str] = None,
        reason: str = "shutdown",
    ) -> int:
        tm = getattr(self, "thresholds", None)
        if tm is None or not hasattr(tm, "force_close_open_trades"):
            return 0
        try:
            return tm.force_close_open_trades(
                exit_price=exit_price,
                exit_tx=exit_tx,
                reason=reason,
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Failed to force-close open trades: %s", exc)
            return 0

    def _profile_drawdown_pct(self, profile_id: str) -> Optional[float]:
        tracker = self.thresholds.trackers.get(profile_id) if hasattr(self, "thresholds") else None
        if tracker is None:
            return None
        equity = 1.0
        peak = 1.0
        max_dd = 0.0
        for trade in tracker.history:
            if trade.net_return_pct is None:
                continue
            equity *= 1.0 + (trade.net_return_pct / 100.0)
            peak = max(peak, equity)
            drawdown = (equity / peak - 1.0) * 100.0
            max_dd = min(max_dd, drawdown)
        return max_dd if tracker.history else None


    def _resolve_est_zone(self) -> timezone:
        if ZoneInfo is not None:
            try:
                return ZoneInfo("America/New_York")
            except Exception as exc:  # noqa: BLE001
                LOGGER.debug("ZoneInfo failed for America/New_York: %s", exc)
        # Fallback to fixed offset (EST without DST adjustment)
        return timezone(timedelta(hours=-5))

    def _prepare_log_directories(self, override: Optional[Path]) -> Tuple[Path, Path]:
        base_dir = (Path(override) if override else Path(__file__).resolve().parent).expanduser().resolve()
        base_dir.mkdir(parents=True, exist_ok=True)

        session_stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        candidate = base_dir / f"trading_logs_{session_stamp}"
        suffix = 1
        while candidate.exists():
            candidate = base_dir / f"trading_logs_{session_stamp}_{suffix:02d}"
            suffix += 1
        candidate.mkdir(parents=True, exist_ok=False)

        day_root = self._ensure_day_directory(datetime.now(timezone.utc), candidate)
        return candidate, day_root

    def _ensure_day_directory(self, ts: datetime, root: Optional[Path] = None) -> Path:
        target_root = root if root is not None else self.session_root
        est_ts = ts.astimezone(self.est_zone) if hasattr(self, "est_zone") and self.est_zone else ts
        folder_name = f"{est_ts:%Y-%m-%d}_EST"
        path = target_root / folder_name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _day_token(self, ts: datetime) -> str:
        est_ts = ts.astimezone(self.est_zone) if self.est_zone else ts
        return est_ts.strftime("%Y-%m-%d")

    def _maybe_roll_day_directory(self, ts: datetime) -> None:
        day_token = self._day_token(ts)
        if day_token != self.current_est_day:
            self.active_day_root = self._ensure_day_directory(ts)
            self.current_est_day = day_token

    def _validate_configuration(self) -> None:
        if self.threshold_variant_count < 1:
            raise ValueError("--threshold-variant-count must be ≥ 1.")
        if self.threshold_variant_delta < 0:
            raise ValueError("--threshold-variant-delta must be non-negative.")
        if self.stop_loss_percent is not None and self.stop_loss_percent <= 0:
            raise ValueError("--stop-loss-percent must be greater than zero when provided.")
        if self.post_close_poll <= 0:
            raise ValueError("--post-close-poll must be positive.")

    def _build_initial_threshold_configs(self, base_buy: float, base_sell: float) -> List[ThresholdConfig]:
        pairs: List[Tuple[float, float]] = []
        offsets: List[float] = []
        if self.threshold_pairs_source:
            pairs = self._parse_threshold_pairs_source(self.threshold_pairs_source)
            offsets = [0.0 for _ in pairs]
        if not pairs:
            pairs, offsets = self._generate_variant_pairs(base_buy, base_sell)
        limit_override: Optional[int] = None
        if self.single_profile_live and pairs:
            limit_override = 1
        elif self.dual_profile_live and self.profile_trade_sizes:
            limit_override = min(len(self.profile_trade_sizes), len(pairs))
        if limit_override is not None and limit_override >= 0:
            pairs = pairs[:limit_override]
            if offsets:
                offsets = offsets[:limit_override]
            else:
                offsets = [0.0 for _ in range(len(pairs))]
        configs: List[ThresholdConfig] = []
        for idx, (buy, sell) in enumerate(pairs):
            identifier = f"T{idx+1:02d}"
            offset = offsets[idx] if idx < len(offsets) else 0.0
            label_core = "baseline" if abs(offset) < 1e-9 else f"Δ{offset:+.2f}"
            label = f"{identifier} {label_core}"
            trade_size = self.profile_trade_sizes[idx] if idx < len(self.profile_trade_sizes) else None
            configs.append(
                ThresholdConfig(
                    identifier=identifier,
                    buy_threshold=self._clamp_threshold(buy),
                    sell_threshold=self._clamp_threshold(sell),
                    label=label,
                    offset=offset,
                    is_primary=(idx == 0),
                    trade_size_sol=trade_size,
                    slippage_bps=self.slippage_bps,
                )
            )
        return configs

    def _reseed_thresholds(self, base_buy: float, base_sell: float) -> None:
        configs = self._build_initial_threshold_configs(base_buy, base_sell)
        self.current_threshold_configs = configs
        self.thresholds.set_thresholds(configs)
        self.latest_threshold_lines = self._render_threshold_lines()
        primary_cfg = self.thresholds.primary()
        if primary_cfg:
            self.buy_threshold = primary_cfg.buy_threshold
            self.sell_threshold = primary_cfg.sell_threshold
        if self.test_unloaded:
            LOGGER.debug("Reloading models after threshold reseed (--test-unloaded enabled).")
            self._reload_models()

    def _reload_models(self) -> None:
        try:
            del self.buy_model
            del self.sell_model
        except AttributeError:
            pass
        try:
            if isinstance(self.device, torch.device) and self.device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            pass
        self.buy_model = build_model(self.buy_bundle, self.device)
        self.sell_model = build_model(self.sell_bundle, self.device)

    def _render_threshold_lines(self) -> List[str]:
        try:
            renderer = getattr(self.thresholds, "dashboard_lines")
        except AttributeError:
            renderer = None
        if callable(renderer):
            try:
                return list(renderer())  # type: ignore[misc,call-arg]
            except TypeError:
                try:
                    return list(renderer(self.thresholds))  # type: ignore[arg-type]
                except Exception:
                    pass
        summary_bundle = self.thresholds.summary()
        records = summary_bundle.get("per_threshold", [])
        if not records:
            return []
        lines: List[str] = []
        for idx, rec in enumerate(sorted(records, key=lambda r: r.get("pnl_sum_usd", r.get("pnl_sum_pct", 0.0)), reverse=True)[:10], start=1):
            marker = "*" if rec.get("is_primary") else "-"
            label = rec.get("profile_label", rec.get("profile_id"))
            pnl_usd = rec.get("pnl_sum_usd", 0.0)
            pnl_pct = rec.get("pnl_return_pct_usd", rec.get("pnl_sum_pct", 0.0))
            pnl_display = f"${pnl_usd:+.2f} ({pnl_pct:+.3f}%)" if pnl_usd or pnl_pct else f"{pnl_pct:+.3f}%"
            trades = rec.get("trades_closed", 0)
            lines.append(
                f"{idx:02d} {marker} {label}: buy≥{rec.get('buy_threshold', 0.0):.4f} | "
                f"sell≥{rec.get('sell_threshold', 0.0):.4f} | "
                f"closed {trades} | PnL {pnl_display}"
            )
        return lines

    def _prepare_dynamic_eval_data(self) -> Optional[Tuple[EvalPredictions, EvalPredictions, pd.DataFrame]]:
        return self._get_threshold_prediction_cache(refresh=True)

    def _subset_predictions(self, preds: EvalPredictions, row_ids: Iterable[int]) -> EvalPredictions:
        indices: List[int] = []
        for rid in row_ids:
            idx = preds.row_lookup.get(int(rid))
            if idx is not None:
                indices.append(idx)
        if not indices:
            return preds
        idx_array = np.array(indices, dtype=np.int64)
        metadata = preds.metadata.iloc[idx_array].reset_index(drop=True)
        expected_roi = preds.expected_roi[idx_array]
        confidence = preds.confidence[idx_array]
        extras = {key: value[idx_array] for key, value in preds.extras.items()}
        row_ids_np = metadata["base_row_id"].to_numpy(dtype=np.int64, copy=True) if "base_row_id" in metadata.columns else np.array([], dtype=np.int64)
        row_lookup = {int(rid): pos for pos, rid in enumerate(row_ids_np)}
        return EvalPredictions(
            metadata=metadata,
            expected_roi=expected_roi,
            confidence=confidence,
            bundle=preds.bundle,
            extras=extras,
            row_lookup=row_lookup,
            row_ids=row_ids_np,
        )

    def _maybe_refresh_dynamic_thresholds(self, snapshot: SignalSnapshot) -> None:
        if not self.dynamic_threshold_mode:
            return
        cache = self._get_threshold_prediction_cache(refresh=True)
        if cache is None:
            return
        self.dynamic_eval_data = cache
        base_row_id = snapshot.metadata.get("base_row_id")
        if base_row_id is not None and base_row_id == self.dynamic_last_row_id:
            return
        buy_preds, sell_preds, combined = cache
        data_frame = combined
        buy_local = buy_preds
        sell_local = sell_preds
        if self.adaptive_threshold_lookback:
            data_frame = combined.tail(int(self.adaptive_threshold_lookback)).copy()
            if data_frame.empty:
                return
            row_ids = data_frame.get("base_row_id")
            if row_ids is not None:
                row_vals = row_ids.to_numpy(dtype=np.int64, copy=False)
                buy_local = self._subset_predictions(buy_preds, row_vals)
                sell_local = self._subset_predictions(sell_preds, row_vals)
        try:
            best_record, _ = eval_grid_search(buy_local, sell_local, data_frame)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Dynamic threshold grid search failed: %s", exc)
            return
        new_buy = best_record.get("buy_threshold")
        new_sell = best_record.get("sell_threshold")
        if new_buy is None or new_sell is None:
            return
        if math.isclose(float(new_buy), self.buy_threshold, rel_tol=1e-4, abs_tol=1e-4) and math.isclose(
            float(new_sell), self.sell_threshold, rel_tol=1e-4, abs_tol=1e-4
        ):
            self.dynamic_last_row_id = base_row_id
            return
        self._reseed_thresholds(float(new_buy), float(new_sell))
        self.latest_threshold_lines = self._render_threshold_lines()
        self.dynamic_last_refresh = datetime.now(timezone.utc)
        self.dynamic_last_row_id = base_row_id
        LOGGER.info(
            "Dynamic thresholds refreshed → buy>=%.4f | sell>=%.4f (profiles=%s)",
            self.buy_threshold,
            self.sell_threshold,
            self.thresholds.count(),
        )

    def _record_adaptive_sample(self, snapshot: SignalSnapshot) -> None:
        if not self.adaptive_enabled:
            return
        meta = snapshot.metadata or {}
        base_row_id = int(meta.get("base_row_id", self._adaptive_total_samples))
        record = {
            "timestamp": pd.to_datetime(snapshot.timestamp, utc=True),
            "entry_price": float(snapshot.close_price),
            "entry_price_source": "entry_price",
            "exit_price": float(snapshot.close_price),
            "exit_price_source": "sell_entry_price",
            "buy_expected_roi": float(snapshot.buy_expected_roi),
            "sell_expected_roi": float(snapshot.sell_expected_roi),
            "buy_confidence": float(snapshot.buy_confidence),
            "sell_confidence": float(snapshot.sell_confidence),
            "base_row_id": base_row_id,
            "exit_base_row_id": base_row_id,
            "mint": meta.get("mint", "SOL-USD"),
        }
        self._adaptive_records.append(record)
        self._adaptive_total_samples += 1

    def _maybe_refresh_adaptive_thresholds(self) -> None:
        if not self.adaptive_enabled:
            return
        if len(self._adaptive_records) < self.adaptive_lookback:
            remaining = self.adaptive_lookback - len(self._adaptive_records)
            self.adaptive_status_lines = [
                f"[yellow]Adaptive warm-up[/] need {remaining} more candles (lookback {self.adaptive_lookback})."
            ]
            return
        if (self._adaptive_total_samples - self._adaptive_last_refresh_samples) < self.adaptive_refresh:
            return
        window_records = list(self._adaptive_records)[-self.adaptive_lookback :]
        df = pd.DataFrame(window_records)
        if df.empty:
            return
        df.sort_values("timestamp", inplace=True)
        df.reset_index(drop=True, inplace=True)
        best = self._select_adaptive_thresholds(df)
        self._adaptive_last_refresh_samples = self._adaptive_total_samples
        if best is None:
            self.adaptive_status_lines = [
                "[yellow]Adaptive[/] insufficient trades in window; retaining current thresholds."
            ]
            return

        best_buy = best["buy"]
        best_sell = best["sell"]
        stats = best["stats"]
        changed = (
            abs(best_buy - self.buy_threshold) > ADAPTIVE_APPLY_TOLERANCE
            or abs(best_sell - self.sell_threshold) > ADAPTIVE_APPLY_TOLERANCE
        )
        if changed:
            prev_buy, prev_sell = self.buy_threshold, self.sell_threshold
            self._reseed_thresholds(float(best_buy), float(best_sell))
            self.latest_threshold_lines = self._render_threshold_lines()
            LOGGER.info(
                "Adaptive thresholds updated %.4f→%.4f (buy) %.4f→%.4f (sell) | mean %.3f%% | win %.1f%% | trades %d",
                prev_buy,
                self.buy_threshold,
                prev_sell,
                self.sell_threshold,
                stats["mean_roi"],
                stats["win_rate"] * 100.0,
                stats["trades"],
            )

        start_ts = pd.to_datetime(df["timestamp"].iloc[0], utc=True)
        end_ts = pd.to_datetime(df["timestamp"].iloc[-1], utc=True)
        window_line = (
            f"Window {self.adaptive_lookback} bars ({start_ts:%Y-%m-%d %H:%M} → {end_ts:%Y-%m-%d %H:%M})"
        )
        summary_line = (
            f"[cyan]Adaptive[/] buy≥{best_buy:.4f} | sell≥{best_sell:.4f} | mean {stats['mean_roi']:.3f}% | "
            f"win {stats['win_rate'] * 100.0:.1f}% | trades {stats['trades']}"
        )
        dd_line = (
            f"PF {stats['profit_factor']:.2f} | max DD {stats['max_drawdown']:.2f}% | score {stats['score']:.3f}"
        )
        self.adaptive_status_lines = [window_line, summary_line, dd_line]

    def _select_adaptive_thresholds(self, df: pd.DataFrame) -> Optional[Dict[str, Any]]:
        center_buy = float(self.buy_threshold)
        center_sell = float(self.sell_threshold)
        buy_candidates = sorted({self._clamp_threshold(center_buy + delta) for delta in ADAPTIVE_BUY_OFFSETS})
        sell_candidates = sorted({self._clamp_threshold(center_sell + delta) for delta in ADAPTIVE_SELL_OFFSETS})
        best: Optional[Dict[str, Any]] = None
        best_score = -float("inf")
        for buy_thr in buy_candidates:
            for sell_thr in sell_candidates:
                trades, _ = eval_simulate_trades(df, float(buy_thr), float(sell_thr))
                stats = self._adaptive_trade_stats(trades)
                if stats["trades"] < self.adaptive_min_trades:
                    continue
                score = stats["mean_roi"] - ADAPTIVE_DRAWDOWN_PENALTY * max(0.0, -stats["max_drawdown"])
                stats["score"] = score
                if score > best_score:
                    best_score = score
                    best = {"buy": float(buy_thr), "sell": float(sell_thr), "stats": stats}
        return best

    def _adaptive_trade_stats(self, trades: pd.DataFrame) -> Dict[str, float]:
        if trades.empty or "net_return" not in trades:
            return {"trades": 0, "mean_roi": 0.0, "win_rate": 0.0, "profit_factor": 0.0, "max_drawdown": 0.0, "score": 0.0}

        net = trades["net_return"].to_numpy(dtype=np.float64)
        wins = float((net > 0).sum())
        losses = float((net <= 0).sum())
        pos_sum = float(net[net > 0].sum()) if wins else 0.0
        neg_sum = float(-net[net <= 0].sum()) if losses else 0.0
        profit_factor = pos_sum / neg_sum if neg_sum > 0 else float("inf")
        mean_roi = float(net.mean())
        win_rate = float(wins / len(net)) if len(net) else 0.0
        equity = np.cumprod(1.0 + net / 100.0)
        peak = np.maximum.accumulate(equity)
        if peak.size == 0:
            max_dd = 0.0
        else:
            drawdowns = (equity / peak) - 1.0
            max_dd = float(drawdowns.min() * 100.0)
        return {
            "trades": int(len(net)),
            "mean_roi": mean_roi,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "max_drawdown": max_dd,
            "score": 0.0,
        }

    def _clamp_threshold(self, value: float) -> float:
        return float(min(1.0, max(0.0, value)))

    def _generate_variant_pairs(self, base_buy: float, base_sell: float) -> Tuple[List[Tuple[float, float]], List[float]]:
        count = max(1, self.threshold_variant_count)
        delta = float(self.threshold_variant_delta)
        offsets = self._variant_offsets(count)
        pairs: List[Tuple[float, float]] = []
        for offset in offsets:
            factor = 1.0 + offset * delta
            buy = self._clamp_threshold(base_buy * factor)
            sell = self._clamp_threshold(base_sell * factor)
            pairs.append((buy, sell))
        return pairs, offsets

    def _variant_offsets(self, count: int) -> List[float]:
        offsets: List[float] = [0.0]
        step = 1
        while len(offsets) < count:
            offsets.append(float(step))
            if len(offsets) < count:
                offsets.append(float(-step))
            step += 1
        return offsets[:count]

    def _parse_profile_sizes(self, raw: Optional[str]) -> List[float]:
        """Parse comma-separated profile sizes (SOL or % when --compound)."""
        sizes: List[float] = []
        if not raw:
            return sizes
        tokens = str(raw).split(",")
        for token in tokens:
            value = token.strip()
            if not value:
                continue
            try:
                size = float(value)
            except ValueError:
                LOGGER.warning("Invalid profile size '%s'; skipping.", value)
                continue
            if size <= 0:
                LOGGER.warning("Profile size %.4f must be positive; skipping.", size)
                continue
            sizes.append(size)
        return sizes

    def _prepare_recent_live_predictions(
        self,
        candle_target: int,
        *,
        force_coinbase: bool = False,
    ) -> Optional[Tuple[EvalPredictions, EvalPredictions, pd.DataFrame, str]]:
        start_ts = time.time()
        target = max(int(candle_target), 1)
        eval_window = max(self.context_len, target, COINBASE_REPLACEMENT_ROWS)
        hist_padding = max(fb_buy.NEW_HISTORY_CANDLES, fb_sell.NEW_HISTORY_CANDLES) + 5
        prefer_offline = self.prefer_offline and not force_coinbase
        try:
            LOGGER.info(
                "Downloading recent candles for live predictions: target=%s, padding=%s, prefer_offline=%s, force_coinbase=%s",
                target,
                hist_padding,
                prefer_offline,
                force_coinbase,
            )
            raw = download_recent_candles(
                product=self.args.product,
                granularity=self.args.granularity,
                min_count=target + hist_padding,
                padding=self.padding,
                recent_eval_window=eval_window,
                offline_source=self.offline_source,
                prefer_offline=prefer_offline,
                logger=LOGGER,
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Unable to fetch required 5,000-candle history: {exc}") from exc

        if raw.empty:
            LOGGER.warning("Recent candle request returned no rows.")
            return None
        coinbase_cutoff = (
            raw["open_time"].iloc[-COINBASE_REPLACEMENT_ROWS]
            if len(raw) >= COINBASE_REPLACEMENT_ROWS
            else raw["open_time"].iloc[0]
        )
        LOGGER.info(
            "Recent candles downloaded: %s rows (post-trim) in %.2fs. Building features... (head ts=%s tail ts=%s) | coinbase_cutoff=%s",
            len(raw),
            time.time() - start_ts,
            raw["open_time"].iloc[0] if "open_time" in raw else "n/a",
            raw["open_time"].iloc[-1] if "open_time" in raw else "n/a",
            coinbase_cutoff,
        )
        try:
            buy_prepared, sell_prepared = normalise_candles(raw)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Failed to normalise recent candles: %s", exc)
            return None

        if len(buy_prepared) > 1:
            buy_prepared = buy_prepared.iloc[:-1].reset_index(drop=True)
            sell_prepared = sell_prepared.iloc[:-1].reset_index(drop=True)
        needed_rows = fb_buy.STRUCT_SUPPORT_WINDOW + max(eval_window, self.context_len, target) - 1
        if len(buy_prepared) < needed_rows or len(sell_prepared) < needed_rows:
            raise RuntimeError(
                f"Insufficient candles after trimming latest bar (have {len(buy_prepared)}); need {needed_rows}."
            )
        buy_prepared = buy_prepared.tail(needed_rows).reset_index(drop=True)
        sell_prepared = sell_prepared.tail(needed_rows).reset_index(drop=True)
        buy_prepared["timestamp"] = pd.to_datetime(buy_prepared["timestamp"], utc=True)
        sell_prepared["timestamp"] = pd.to_datetime(sell_prepared["timestamp"], utc=True)
        buy_prepared.sort_values("timestamp", inplace=True)
        sell_prepared.sort_values("timestamp", inplace=True)
        LOGGER.info(
            "Normalisation + trim complete in %.2fs. Building bundles (eval_window=%s, prepared_rows=%s)...",
            time.time() - start_ts,
            eval_window,
            len(buy_prepared),
        )

        buy_bundle = self._build_bundle_from_candles(
            buy_prepared, fb_buy, self.buy_bundle.setup_info, eval_window=eval_window
        )
        sell_bundle = self._build_bundle_from_candles(
            sell_prepared, fb_sell, self.sell_bundle.setup_info, eval_window=eval_window
        )
        if buy_bundle is None or sell_bundle is None:
            LOGGER.warning("Insufficient history to build live bundles (%s candles).", len(buy_prepared))
            return None
        LOGGER.info(
            "Bundle build complete in %.2fs (buy=%s, sell=%s sequences).",
            time.time() - start_ts,
            len(buy_bundle.X),
            len(sell_bundle.X),
        )
        buy_bundle = self._tail_bundle(buy_bundle, target)
        sell_bundle = self._tail_bundle(sell_bundle, target)

        def _log_bundle(name: str, bundle: Bundle) -> None:
            ts_series = pd.to_datetime(bundle.metadata.get("timestamp"), utc=True, errors="coerce")
            if ts_series.empty:
                LOGGER.info("%s bundle window timestamps unavailable.", name)
                return
            LOGGER.info(
                "%s bundle → sequences=%s | window %s → %s | coinbase_cutoff=%s | cutoff_hit=%s",
                name,
                len(bundle.X),
                ts_series.min(),
                ts_series.max(),
                coinbase_cutoff,
                ts_series.min() >= coinbase_cutoff,
            )

        _log_bundle("Buy", buy_bundle)
        _log_bundle("Sell", sell_bundle)
        if len(buy_bundle.X) == 0 or len(sell_bundle.X) == 0:
            LOGGER.warning("Bundles empty after trimming to %s candles.", target)
            return None

        preds_buy = self._predictions_from_bundle("buy", buy_bundle, self.buy_model)
        preds_sell = self._predictions_from_bundle("sell", sell_bundle, self.sell_model)
        preds_buy, preds_sell = eval_align_buy_sell(preds_buy, preds_sell)
        combined = eval_prepare_prediction_frame(preds_buy, preds_sell)
        LOGGER.info(
            "Aligned prediction frame size=%s (expected target=%s, eval_window=%s); window %s → %s",
            len(combined),
            target,
            eval_window,
            combined["base_row_id"].min() if not combined.empty else "n/a",
            combined["base_row_id"].max() if not combined.empty else "n/a",
        )
        LOGGER.info(
            "Predictions prepared in %.2fs (combined rows=%s, target=%s).",
            time.time() - start_ts,
            len(combined),
            target,
        )
        if len(combined) > target:
            keep = combined.tail(target).reset_index(drop=True)
            row_ids = keep["base_row_id"].astype(np.int64).to_list() if "base_row_id" in keep.columns else []
            preds_buy = self._slice_predictions(preds_buy, row_ids)
            preds_sell = self._slice_predictions(preds_sell, row_ids)
            combined = keep
        source = "coinbase"
        if prefer_offline and self.offline_source is not None:
            source = "offline"
        return preds_buy, preds_sell, combined, source

    def _describe_prediction_window(self, preds: EvalPredictions) -> str:
        if preds.metadata is None or preds.metadata.empty:
            return "no window"
        ts_series = preds.metadata.get("timestamp")
        if ts_series is None:
            return f"last {len(preds.metadata)} candles"
        parsed = pd.to_datetime(ts_series, utc=True, errors="coerce").dropna()
        if parsed.empty:
            return f"last {len(preds.metadata)} candles"
        return f"{parsed.iloc[0]:%Y-%m-%d %H:%M}→{parsed.iloc[-1]:%Y-%m-%d %H:%M}"

    def _record_live_threshold_summary(
        self,
        *,
        best_record: Dict[str, Any],
        preds: EvalPredictions,
        source: str,
    ) -> None:
        if not self.execution_manager.real_trading_enabled:
            return
        if not best_record:
            return
        trades = int(best_record.get("trades") or best_record.get("trades_total") or 0)
        pnl_val = (
            best_record.get("total_roi")
            if "total_roi" in best_record
            else best_record.get("pnl", 0.0)
        )
        pnl = float(pnl_val or 0.0)
        window_desc = self._describe_prediction_window(preds)
        self.real_mode_threshold_note = (
            f"Live thresholds ({source}) from {window_desc} → trades {trades} | PnL {pnl:.3f}%"
        )
        self.real_mode_threshold_table = [
            f"[red]★[/] buy≥{self.buy_threshold:.4f} | sell≥{self.sell_threshold:.4f} | "
            f"trades {trades} | PnL {pnl:.3f}%"
        ]
        self.latest_threshold_lines = self.real_mode_threshold_table or self._render_threshold_lines()

    def _configure_real_trading_thresholds(self) -> None:
        if self.real_mode_threshold_note is not None:
            return
        if not self.execution_manager.real_trading_enabled:
            return
        eval_candles = max(300, self.context_len + 120)
        LOGGER.info(
            "Real trading mode: locking thresholds via fresh %s-candle Coinbase backtest.",
            eval_candles,
        )
        LOGGER.info("Preparing recent live predictions for threshold lock (target=%s)", eval_candles)
        recent = self._prepare_recent_live_predictions(eval_candles, force_coinbase=True)
        if recent is None:
            LOGGER.warning("Unable to prepare recent predictions for live threshold lock.")
            return
        preds_buy, preds_sell, combined, source = recent
        if combined.empty:
            LOGGER.warning("Aligned prediction frame empty; cannot lock live thresholds.")
            return

        candidates = self._build_threshold_candidates(max(5, self.threshold_variant_count))
        scored = self._score_threshold_candidates(preds_buy, preds_sell, candidates)
        if not scored:
            LOGGER.warning("Live threshold evaluation produced no scored candidates.")
            return

        best = scored[0]
        cfg = ThresholdConfig(
            identifier="LIVE",
            buy_threshold=self._clamp_threshold(best["buy"]),
            sell_threshold=self._clamp_threshold(best["sell"]),
            label="live-lock",
            offset=0.0,
            is_primary=True,
        )
        self.thresholds.set_thresholds([cfg])
        self.current_threshold_configs = [cfg]
        self.buy_threshold = cfg.buy_threshold
        self.sell_threshold = cfg.sell_threshold
        window_desc = self._describe_prediction_window(preds_buy)
        self.real_mode_threshold_note = (
            f"Live thresholds ({source}) from {window_desc} → trades {best['trades']} | "
            f"PnL {best['pnl']:.3f}% | wins {best['wins']}/{best['trades']}"
        )
        lines: List[str] = []
        for idx, rec in enumerate(scored[:10], start=1):
            leader = "[red]★[/]" if idx == 1 else "[grey]#[/]"
            lines.append(
                f"{leader} buy≥{rec['buy']:.4f} | sell≥{rec['sell']:.4f} | "
                f"trades {rec['trades']} | PnL {rec['pnl']:.3f}%"
            )
        self.real_mode_threshold_table = lines
        self.latest_threshold_lines = lines
        LOGGER.info(
            "Live trading thresholds locked → buy>=%.4f | sell>=%.4f (PnL %.3f%% across %s trades).",
            self.buy_threshold,
            self.sell_threshold,
            best["pnl"],
            best["trades"],
        )

    def _score_threshold_candidates(
        self,
        preds_buy: EvalPredictions,
        preds_sell: EvalPredictions,
        pairs: Iterable[Tuple[float, float]],
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for buy_thr, sell_thr in pairs:
            trades_df = self._assemble_trade_dataframe(
                preds_buy,
                preds_sell,
                buy_threshold=buy_thr,
                sell_threshold=sell_thr,
            )
            if trades_df.empty:
                pnl = 0.0
                trades = 0
                wins = 0
                losses = 0
            else:
                pnl = float(trades_df["net_return"].fillna(0.0).sum())
                trades = int(len(trades_df))
                wins = int((trades_df["net_return"] > 0).sum())
                losses = trades - wins
            results.append(
                {
                    "buy": float(buy_thr),
                    "sell": float(sell_thr),
                    "pnl": pnl,
                    "trades": trades,
                    "wins": wins,
                    "losses": losses,
                }
            )
        results.sort(key=lambda entry: (entry["pnl"], entry["trades"]), reverse=True)
        return results

    def _parse_threshold_pairs_source(self, source: str) -> List[Tuple[float, float]]:
        try:
            path_candidate = Path(source)
        except TypeError:
            path_candidate = None
        if path_candidate and path_candidate.exists():
            suffix = path_candidate.suffix.lower()
            try:
                if suffix in {".json", ".js"}:
                    with path_candidate.open("r", encoding="utf-8") as handle:
                        data = json.load(handle)
                    return self._normalise_threshold_records(data)
                if suffix in {".csv", ".txt"}:
                    df = pd.read_csv(path_candidate)
                    cols = {col.lower(): col for col in df.columns}
                    required = {"buy", "sell"}
                    if not required.issubset(cols):
                        raise ValueError(f"CSV file {source} must include buy/sell columns.")
                    buy_col = cols["buy"]
                    sell_col = cols["sell"]
                    return [
                        (float(row[buy_col]), float(row[sell_col]))
                        for _, row in df.iterrows()
                        if pd.notna(row[buy_col]) and pd.notna(row[sell_col])
                    ]
                # Fallback: treat as plain text inline format
                with path_candidate.open("r", encoding="utf-8") as handle:
                    content = handle.read()
                return self._parse_threshold_inline(content)
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("Failed parsing threshold pairs from %s: %s", source, exc)
                return []
        return self._parse_threshold_inline(str(source))

    def _parse_profile_sizes(self, raw: Optional[str]) -> List[float]:
        sizes: List[float] = []
        if not raw:
            return sizes
        tokens = str(raw).split(",")
        for token in tokens:
            value = token.strip()
            if not value:
                continue
            try:
                size = float(value)
            except ValueError:
                LOGGER.warning("Invalid profile size '%s'; skipping.", value)
                continue
            if size <= 0:
                LOGGER.warning("Profile size %.4f must be positive; skipping.", size)
                continue
            sizes.append(size)
        return sizes

    def _normalise_threshold_records(self, data: Any) -> List[Tuple[float, float]]:
        results: List[Tuple[float, float]] = []
        if data is None:
            return results
        if isinstance(data, str):
            return self._parse_threshold_inline(data)
        if isinstance(data, dict):
            if "buy" in data and "sell" in data:
                return [(float(data["buy"]), float(data["sell"]))]
            for value in data.values():
                results.extend(self._normalise_threshold_records(value))
            return results
        if isinstance(data, (list, tuple, set)):
            items = list(data)
            if len(items) == 2 and all(isinstance(x, (int, float, str)) for x in items):
                try:
                    return [(float(items[0]), float(items[1]))]
                except Exception:
                    return []
            for item in items:
                results.extend(self._normalise_threshold_records(item))
            return results
        return results

    def _parse_threshold_inline(self, expr: str) -> List[Tuple[float, float]]:
        pairs: List[Tuple[float, float]] = []
        if not expr:
            return pairs
        tokens = [token.strip() for token in expr.replace("\n", ",").split(",")]
        for token in tokens:
            if not token:
                continue
            if ":" in token:
                buy_str, sell_str = token.split(":", 1)
            elif "/" in token:
                buy_str, sell_str = token.split("/", 1)
            else:
                parts = token.split()
                if len(parts) != 2:
                    continue
                buy_str, sell_str = parts
            try:
                pairs.append((float(buy_str), float(sell_str)))
            except ValueError:
                LOGGER.debug("Skipping malformed threshold token '%s'", token)
        return pairs
    def _start_status_server(self) -> None:
        if self._server_thread is not None:
            return
        session_ref = self
        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A003
                return
            def do_GET(self) -> None:  # type: ignore[override]
                if self.path not in {"/", "/status"}:
                    self.send_response(404)
                    self.end_headers()
                    return
                with session_ref._experiments_lock:
                    payload = json.dumps(session_ref._experiments_state, default=str).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
        def _serve() -> None:
            try:
                with socketserver.TCPServer(("127.0.0.1", session_ref.server_port), _Handler) as httpd:
                    httpd.allow_reuse_address = True
                    httpd.serve_forever()
            except PermissionError as exc:
                LOGGER.warning("Status server disabled (permission error binding port %s): %s", session_ref.server_port, exc)
            except OSError as exc:
                LOGGER.warning("Status server disabled (OS error binding port %s): %s", session_ref.server_port, exc)
        try:
            self._server_thread = threading.Thread(target=_serve, name="multipass-status", daemon=True)
            self._server_thread.start()
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Failed to launch status server thread: %s", exc)

    def _estimate_concurrency(self) -> int:
        if not self.test_unloaded:
            return 1
        if self.concurrency_override is not None:
            return max(1, int(self.concurrency_override))
        if isinstance(self.device, torch.device) and self.device.type == "cuda":
            try:
                torch.cuda.synchronize(self.device)
            except Exception:
                pass
            free_b, total_b = torch.cuda.mem_get_info(self.device.index or 0)
            target_bytes = int(total_b * self.target_util)
            torch.cuda.empty_cache()
            before = torch.cuda.memory_reserved(self.device)
            _tmp_buy = build_model(self.buy_bundle, self.device)
            _tmp_sell = build_model(self.sell_bundle, self.device)
            try:
                run_inference("buy", _tmp_buy, self.buy_bundle.X[:1], self.buy_bundle.A[:1], self.device, batch_size=1)
                run_inference(
                    "sell",
                    _tmp_sell,
                    self.sell_bundle.X[:1],
                    self.sell_bundle.A[:1],
                    self.device,
                    batch_size=1,
                    sell_tp_weight=self.sell_tp_weight,
                    sell_hazard_weight=self.sell_hazard_weight,
                )
            except Exception:
                pass
            after = torch.cuda.memory_reserved(self.device)
            per_pair = max(int(after - before), 1)
            del _tmp_buy, _tmp_sell
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            base_reserved = torch.cuda.memory_reserved(self.device)
            budget = max(target_bytes - base_reserved, 1)
            n = max(1, min(self.max_passes, int(budget // per_pair)))
            return n
        if psutil is not None:
            proc = psutil.Process(os.getpid())
            vm = psutil.virtual_memory()
            target_bytes = int(vm.total * self.target_util)
            before = proc.memory_info().rss
            _tmp_buy = build_model(self.buy_bundle, self.device)
            _tmp_sell = build_model(self.sell_bundle, self.device)
            try:
                run_inference("buy", _tmp_buy, self.buy_bundle.X[:1], self.buy_bundle.A[:1], self.device, batch_size=1)
                run_inference(
                    "sell",
                    _tmp_sell,
                    self.sell_bundle.X[:1],
                    self.sell_bundle.A[:1],
                    self.device,
                    batch_size=1,
                    sell_tp_weight=self.sell_tp_weight,
                    sell_hazard_weight=self.sell_hazard_weight,
                )
            except Exception:
                pass
            after = proc.memory_info().rss
            per_pair = max(int(after - before), 50_000_000)
            del _tmp_buy, _tmp_sell
            budget = max(target_bytes - after, 1)
            n = max(1, min(self.max_passes, int(budget // per_pair)))
            return n
        return max(1, self.max_passes // 3)

    def _build_threshold_candidates(self, count: int) -> List[Tuple[float, float]]:
        base_b = float(self.buy_threshold)
        base_s = float(self.sell_threshold)
        cands = [
            (max(0.0, base_b * 0.95), max(0.0, base_s * 0.95)),
            (base_b, base_s),
            (min(1.0, base_b * 1.05), min(1.0, base_s * 1.05)),
        ]
        rng = random.Random()
        rng.seed(int(datetime.now(timezone.utc).timestamp()))
        while len(cands) < max(1, count):
            f = 1.0 + rng.uniform(-self.random_perturb, self.random_perturb)
            cands.append((float(min(1.0, max(0.0, base_b * f))), float(min(1.0, max(0.0, base_s * f)))))
        return cands[:count]

    def _evaluate_pair_once(
        self,
        buy_thr: float,
        sell_thr: float,
        *,
        cached: Optional[Tuple[EvalPredictions, EvalPredictions]] = None,
    ) -> Dict[str, Any]:
        owns_models = cached is None
        preds_b: EvalPredictions
        preds_s: EvalPredictions
        if cached is None:
            model_b = build_model(self.buy_bundle, self.device)
            model_s = build_model(self.sell_bundle, self.device)
            try:
                preds_b = self._predictions_from_bundle("buy", self.buy_bundle, model_b)
                preds_s = self._predictions_from_bundle("sell", self.sell_bundle, model_s)
                preds_b, preds_s = eval_align_buy_sell(preds_b, preds_s)
            finally:
                if owns_models:
                    del model_b
                    del model_s
                    try:
                        if isinstance(self.device, torch.device) and self.device.type == "cuda":
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
        else:
            preds_b, preds_s = cached

        trades_df = self._assemble_trade_dataframe(
            preds_b,
            preds_s,
            buy_threshold=buy_thr,
            sell_threshold=sell_thr,
        )
        if trades_df.empty:
            metrics = {"trades": 0, "wins": 0, "losses": 0, "total_profit": 0.0}
        else:
            if trades_df.empty:
                metrics = {"trades": 0, "wins": 0, "losses": 0, "total_profit": 0.0}
            else:
                try:
                    summary = eval_summarize_trades(trades_df)
                    metrics = {
                        "trades": int(summary.get("trades", len(trades_df))),
                        "wins": int(summary.get("wins", 0)),
                        "losses": int(summary.get("losses", 0)),
                        "total_profit": float(
                            summary.get(
                                "total_profit",
                                float(trades_df["net_return"].fillna(0.0).sum()),
                            )
                        ),
                    }
                except Exception:
                    metrics = {
                        "trades": int(len(trades_df)),
                        "wins": int((trades_df["net_return"] > 0).sum()) if "net_return" in trades_df else 0,  # type: ignore[attr-defined]
                        "losses": int(len(trades_df)) - int((trades_df["net_return"] > 0).sum()) if "net_return" in trades_df else 0,  # type: ignore[attr-defined]
                        "total_profit": float(trades_df["net_return"].fillna(0.0).sum()) if "net_return" in trades_df else 0.0,
                    }
        return {
            "buy_threshold": float(buy_thr),
            "sell_threshold": float(sell_thr),
            "metrics": metrics,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def _coingecko_id_for_product(self, product: str) -> str:
        mapping = {
            "SOL-USD": "solana",
            "SOL/USD": "solana",
            "SOLUSD": "solana",
        }
        return mapping.get(product.upper(), "solana")

    def _fetch_coingecko_history(self, count: int, granularity: int) -> pd.DataFrame:
        asset_id = self._coingecko_id_for_product(self.args.product)
        now = int(time.time())
        padding = max(int(count * 0.2), 64)
        start = now - granularity * (count + padding)
        url = f"https://api.coingecko.com/api/v3/coins/{asset_id}/market_chart/range"
        params = {"vs_currency": "usd", "from": start, "to": now}
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        prices = data.get("prices") or []
        if not prices:
            raise RuntimeError("Coingecko response did not include price data.")
        price_df = pd.DataFrame(prices, columns=["timestamp_ms", "price"])
        price_df["timestamp"] = pd.to_datetime(price_df["timestamp_ms"], unit="ms", utc=True)
        price_df.set_index("timestamp", inplace=True)
        freq_minutes = max(int(granularity // 60), 1)
        freq = f"{freq_minutes}T"
        ohlc = price_df["price"].resample(freq).ohlc().dropna()

        vol_data = data.get("total_volumes") or []
        if vol_data:
            vol_df = pd.DataFrame(vol_data, columns=["timestamp_ms", "volume"])
            vol_df["timestamp"] = pd.to_datetime(vol_df["timestamp_ms"], unit="ms", utc=True)
            vol_df.set_index("timestamp", inplace=True)
            resampled_volume = vol_df["volume"].resample(freq).last().fillna(method="ffill")
            volume_series = resampled_volume.diff().clip(lower=0.0).reindex(ohlc.index).fillna(0.0)
        else:
            volume_series = pd.Series(0.0, index=ohlc.index)

        candles = ohlc.copy()
        candles["volume"] = volume_series
        candles.reset_index(inplace=True)
        candles.rename(columns={"timestamp": "open_time"}, inplace=True)
        candles["symbol"] = self.args.product
        candles["quote_asset_volume"] = candles["close"] * candles["volume"]
        candles["number_of_trades"] = 0.0
        candles["taker_buy_base_asset_volume"] = 0.0
        candles["taker_buy_quote_asset_volume"] = 0.0
        cleaned = self._select_longest_segment(candles, granularity)
        if cleaned.empty:
            raise RuntimeError("Coingecko history empty after gap removal.")
        trimmed = cleaned.tail(count).reset_index(drop=True)
        return trimmed

    def _select_longest_segment(self, candles: pd.DataFrame, granularity: int) -> pd.DataFrame:
        if candles.empty:
            return candles
        df = candles.sort_values("open_time").reset_index(drop=True)
        timestamps = pd.to_datetime(df["open_time"], utc=True)
        diffs = timestamps.diff().dt.total_seconds().fillna(granularity)
        segments: List[pd.DataFrame] = []
        start = 0
        tolerance = 1.0
        for idx in range(1, len(df)):
            if abs(diffs.iloc[idx] - granularity) > tolerance:
                segments.append(df.iloc[start:idx].copy())
                start = idx
        segments.append(df.iloc[start:].copy())
        if not segments:
            return df
        longest = max(segments, key=len)
        return longest.reset_index(drop=True)

    def _build_bundle_from_candles(
        self,
        candles: pd.DataFrame,
        module,
        setup_info: Dict[str, Any],
        eval_window: Optional[int] = None,
    ) -> Optional[Bundle]:
        sequences: List[np.ndarray] = []
        attn_weights: List[np.ndarray] = []
        metadata_rows: List[pd.Series] = []
        start_idx = 0
        if eval_window is not None and eval_window > 0:
            start_idx = max(0, len(candles) - eval_window)
        for idx in range(start_idx, len(candles)):
            entry = self._build_mode_sequence(module, candles, idx)
            if entry is None:
                continue
            X, A, meta = entry
            sequences.append(X)
            attn_weights.append(A)
            metadata_rows.append(meta)
        if not sequences:
            return None
        X = np.concatenate(sequences, axis=0)
        A = np.concatenate(attn_weights, axis=0)
        metadata = pd.DataFrame(metadata_rows)
        bundle_mode = "buy" if module is fb_buy else "sell"
        setup_copy = dict(setup_info)
        return Bundle(mode=bundle_mode, X=X, A=A, metadata=metadata, setup_info=setup_copy)

    def _tail_bundle(self, bundle: Bundle, count: int) -> Bundle:
        total = len(bundle.X)
        if count <= 0 or total <= count:
            return bundle
        start = total - count
        bundle.X = bundle.X[start:]
        bundle.A = bundle.A[start:]
        bundle.metadata = bundle.metadata.iloc[start:].reset_index(drop=True)
        return bundle

    def _slice_predictions(self, preds: EvalPredictions, row_ids: Iterable[int]) -> EvalPredictions:
        row_list = [int(rid) for rid in row_ids]
        if not row_list:
            return preds
        indices: List[int] = []
        for rid in row_list:
            idx = preds.row_lookup.get(int(rid))
            if idx is not None:
                indices.append(idx)
        if not indices:
            return preds
        idx_array = np.array(indices, dtype=np.int64)
        metadata = preds.metadata.iloc[idx_array].reset_index(drop=True)
        expected_roi = preds.expected_roi[idx_array]
        confidence = preds.confidence[idx_array]
        extras = {key: value[idx_array] for key, value in preds.extras.items()}
        new_row_ids = (
            metadata["base_row_id"].to_numpy(dtype=np.int64, copy=True)
            if "base_row_id" in metadata.columns
            else np.array([], dtype=np.int64)
        )
        row_lookup = {int(rid): pos for pos, rid in enumerate(new_row_ids)}
        return EvalPredictions(
            metadata=metadata,
            expected_roi=expected_roi,
            confidence=confidence,
            bundle=preds.bundle,
            extras=extras,
            row_lookup=row_lookup,
            row_ids=new_row_ids,
        )

    def _prepare_threshold_prediction_cache(self) -> Optional[Tuple[EvalPredictions, EvalPredictions, pd.DataFrame]]:
        """
        Simplified threshold cache: skip Coingecko; rely on stored training bundles
        to keep startup fast and deterministic.
        """
        try:
            fallback_buy = load_bundle_fp32("buy", variant="base")
            fallback_sell = load_bundle_fp32("sell", variant="base")
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Unable to load fallback bundles for threshold cache: %s", exc)
            return None

        preds_b = self._predictions_from_bundle("buy", fallback_buy, self.buy_model)
        preds_s = self._predictions_from_bundle("sell", fallback_sell, self.sell_model)
        preds_b, preds_s = eval_align_buy_sell(preds_b, preds_s)
        combined = eval_prepare_prediction_frame(preds_b, preds_s)

        # Limit cache window to 300 for speed
        if len(combined) > 300:
            keep = combined.tail(300).reset_index(drop=True)
            row_ids = keep["base_row_id"].astype(np.int64).to_list() if "base_row_id" in keep.columns else []
            preds_b = self._slice_predictions(preds_b, row_ids)
            preds_s = self._slice_predictions(preds_s, row_ids)
            combined = keep

        self._threshold_prediction_cache = (preds_b, preds_s, combined)
        self._threshold_prediction_cache_ts = time.time()
        LOGGER.info(
            "Threshold cache prepared using %s candles (source=training bundles).",
            len(combined),
        )
        return self._threshold_prediction_cache

    def _get_threshold_prediction_cache(
        self,
        refresh: bool = False,
    ) -> Optional[Tuple[EvalPredictions, EvalPredictions, pd.DataFrame]]:
        max_age = max(int(self.args.granularity), 60)
        if (
            refresh
            or self._threshold_prediction_cache is None
            or (time.time() - self._threshold_prediction_cache_ts) > max_age
        ):
            return self._prepare_threshold_prediction_cache()
        return self._threshold_prediction_cache

    def run_multipass(self) -> None:
        self._start_status_server()
        with self._experiments_lock:
            self._experiments_state["status"] = "running"
            self._experiments_state["updated"] = datetime.now(timezone.utc).isoformat()
        concurrency = self._estimate_concurrency()
        candidate_count = max(1, self.threshold_variant_count)
        if self.test_unloaded:
            candidate_count = min(candidate_count, concurrency)
        candidate_count = max(1, min(self.max_passes, candidate_count))
        cands = self._build_threshold_candidates(candidate_count)
        results: List[Dict[str, Any]] = []
        cache_entry: Optional[Tuple[EvalPredictions, EvalPredictions, pd.DataFrame]] = None
        if not self.test_unloaded:
            cache_entry = self._get_threshold_prediction_cache(refresh=True)
        for buy_thr, sell_thr in cands:
            rec = self._evaluate_pair_once(
                buy_thr,
                sell_thr,
                cached=cache_entry[:2] if cache_entry else None,
            )
            results.append(rec)
        def _score(r: Dict[str, Any]) -> Tuple[float, int]:
            m = r.get("metrics", {})
            return float(m.get("total_profit", 0.0)), int(m.get("trades", 0))
        results.sort(key=_score, reverse=True)
        best = results[0] if results else None
        top_lines: List[str] = []
        for idx, r in enumerate(results[: min(3, len(results))], start=1):
            m = r["metrics"]
            top_lines.append(
                f"[white]{idx}.[/white] buy≥{r['buy_threshold']:.4f} | sell≥{r['sell_threshold']:.4f} — trades {m.get('trades',0)} | PnL {m.get('total_profit',0.0):.3f}%"
            )
        with self._experiments_lock:
            self._experiments_state["status"] = "done"
            self._experiments_state["updated"] = datetime.now(timezone.utc).isoformat()
            self._experiments_state["best"] = best
            self._experiments_state["experiments"] = results
        self.latest_experiments_lines = top_lines

        signal.signal(signal.SIGINT, self._handle_stop)
        signal.signal(signal.SIGTERM, self._handle_stop)

    def _append_setup_features_live(self, X: np.ndarray, setup_info: Dict[str, Any], meta: pd.Series) -> np.ndarray:
        mode = (setup_info.get("mode") or "").lower()
        use_bin = mode == "sell"
        bin_cols = list(setup_info.get("bin_columns", []) or []) if use_bin else []
        cont_cols = list(setup_info.get("cont_columns", []) or [])
        if not bin_cols and not cont_cols:
            return X

        bin_vals = np.array([meta.get(col, 0.0) for col in bin_cols], dtype=np.float32) if bin_cols else None

        cont_vals: Optional[np.ndarray]
        if cont_cols:
            mean_arr = np.asarray(setup_info.get("cont_mean", np.zeros(len(cont_cols))), dtype=np.float32)
            std_arr = np.asarray(setup_info.get("cont_std", np.ones(len(cont_cols))), dtype=np.float32)
            std_arr = np.where(np.abs(std_arr) < 1e-6, 1.0, std_arr)
            raw_vals = np.array([meta.get(col, 0.0) for col in cont_cols], dtype=np.float32)
            cont_vals = np.clip((raw_vals - mean_arr) / std_arr, -10.0, 10.0)
        else:
            cont_vals = None

        parts = []
        if bin_vals is not None:
            parts.append(bin_vals.astype(np.float32, copy=False))
        if cont_vals is not None:
            parts.append(cont_vals.astype(np.float32, copy=False))
        if not parts:
            return X
        setup_flat = np.concatenate(parts, dtype=np.float32) if len(parts) > 1 else parts[0]

        setup_feat = setup_flat[np.newaxis, np.newaxis, np.newaxis, :]
        setup_feat = np.repeat(setup_feat, X.shape[1], axis=1)
        setup_feat = np.repeat(setup_feat, X.shape[2], axis=2)
        return np.concatenate([X, setup_feat.astype(X.dtype)], axis=-1)

    def _handle_stop(self, signum, frame):  # noqa: D401,N803 (signal handler signature)
        _ = frame
        LOGGER.warning("Received signal %s: stopping after current iteration.", signum)
        self.stop_requested = True

    def _patch_feature_builder_history(self) -> None:
        if self.offline_source is None:
            return

        def _dispatch(product: str, start_ts: Any, end_ts: Any, granularity: int = 900, timeout: int = 10) -> pd.DataFrame:  # noqa: ARG001
            return self._offline_fetch_history(product, start_ts, end_ts, granularity)

        fb_buy.fetch_coinbase_history = _dispatch  # type: ignore[attr-defined]
        fb_sell.fetch_coinbase_history = _dispatch  # type: ignore[attr-defined]

    def _offline_fetch_history(self, product: str, start_ts: Any, end_ts: Any, granularity: int = 900) -> pd.DataFrame:
        if self.offline_source is None:
            raise RuntimeError("Offline history requested without offline data.")
        start = pd.to_datetime(start_ts, utc=True)
        end = pd.to_datetime(end_ts, utc=True)
        if start >= end:
            raise ValueError("start_ts must be earlier than end_ts for offline history.")
        df = self.offline_source
        mask = (df["timestamp"] >= start) & (df["timestamp"] <= end)
        subset = df.loc[mask, ["timestamp", "open", "high", "low", "close", "volume"]].copy()
        if subset.empty:
            raise RuntimeError(
                f"Offline candles contain no data for {product} during {start.isoformat()}→{end.isoformat()}"
            )
        subset["mint"] = product
        subset.sort_values("timestamp", inplace=True)
        subset.reset_index(drop=True, inplace=True)
        return subset

    def run(self, dashboard: TerminalDashboard) -> None:
        if self.args.pygame and not self.args.oneshot:
            LOGGER.warning("--pygame implies --oneshot; forcing oneshot mode.")
            self.args.oneshot = True

        self._stage_and_status(f"Priming first history fetch (target {self.history_length} candles)", log=False)
        while not self.stop_requested:
            info = self._process_iteration()
            dashboard.update(info)

            if self.args.oneshot:
                break

            wait_seconds = self._compute_sleep_seconds(info.get("processed", False))
            self._sleep_with_updates(wait_seconds, dashboard)

        if self.args.pygame and self.latest_price_window is not None:
            self.launch_viewer()

    def _compute_sleep_seconds(self, processed: bool) -> float:
        now = datetime.now(timezone.utc)

        if self.last_timestamp is None and not processed:
            return max(5.0, self.post_close_poll)

        # If we failed to process a new candle after the boundary + buffer, poll aggressively.
        if (
            not processed
            and self.last_timestamp is not None
            and now >= (self.last_timestamp + timedelta(seconds=self.args.granularity + self.post_close_buffer))
        ):
            return max(self.post_close_poll, 1.0)

        if processed or self.next_poll_ready is None:
            reference = self.last_timestamp or now
            if self.last_timestamp is not None:
                boundary = reference + timedelta(seconds=self.args.granularity)
            else:
                boundary = self._next_boundary_after(reference)
            while boundary + timedelta(seconds=self.post_close_buffer) <= now:
                boundary += timedelta(seconds=self.args.granularity)
            self.next_boundary = boundary
            self.next_poll_ready = boundary + timedelta(seconds=self.post_close_buffer)

        target = self.next_poll_ready or now
        wait = (target - now).total_seconds()
        if wait > 0:
            return wait
        return max(self.post_close_poll, 0.5)

    def _next_boundary_after(self, reference: datetime) -> datetime:
        granularity = max(int(self.args.granularity), 1)
        epoch = int(reference.timestamp())
        next_epoch = ((epoch // granularity) + 1) * granularity
        return datetime.fromtimestamp(next_epoch, tz=timezone.utc)

    def _process_iteration(self) -> Dict[str, Any]:
        iter_start = time.perf_counter()
        self._stage_and_status(
            f"Fetching ~{self.history_length} candles (15m) [padding {self.padding}] from Bitfinex/Coinbase",
            log=False,
        )
        download_start = time.perf_counter()
        raw = download_recent_candles(
            product=self.args.product,
            granularity=self.args.granularity,
            min_count=self.history_length,
            padding=self.padding,
            offline_source=self.offline_source,
            prefer_offline=self.prefer_offline,
            logger=LOGGER,
        )
        _log_timing(
            "Loop download_recent_candles",
            time.perf_counter() - download_start,
            rows=len(raw),
            warn_threshold=10.0,
            logger=LOGGER,
        )

        self._stage_and_status(f"Normalising {len(raw)} candles and building feature tensors", log=False)
        normalise_start = time.perf_counter()
        candles_buy, candles_sell = normalise_candles(raw)
        _log_timing(
            "Loop normalise_candles",
            time.perf_counter() - normalise_start,
            rows=len(candles_buy),
            warn_threshold=8.0,
            logger=LOGGER,
        )
        if len(candles_buy) > 1:
            candles_buy = candles_buy.iloc[:-1].reset_index(drop=True)
            candles_sell = candles_sell.iloc[:-1].reset_index(drop=True)
        candles_primary = candles_buy.copy()
        candles_primary["timestamp"] = pd.to_datetime(candles_primary["timestamp"], utc=True)

        if candles_primary.empty:
            return self._build_wait_info("[red]No data returned from Coinbase after trimming in-progress candle.[/red]")

        spacing_status = self._analyse_spacing(candles_primary)
        self.last_spacing_status = spacing_status

        timestamps = candles_primary["timestamp"].tolist()
        if not timestamps:
            return self._build_wait_info("[red]No data returned from Coinbase.[/red]")

        latest_ts = timestamps[-1].to_pydatetime()
        if self.last_timestamp and latest_ts <= self.last_timestamp:
            return self._build_wait_info("[yellow]Waiting for next closed candle…[/yellow]")

        snapshots: List[SignalSnapshot] = []
        events: List[Dict[str, Any]] = []

        if self.last_timestamp is None:
            new_indices = [len(candles_primary) - 1]
        else:
            new_indices = [idx for idx, ts in enumerate(timestamps) if ts.to_pydatetime() > self.last_timestamp]
            if not new_indices:
                return self._build_wait_info("[yellow]No index exceeded last timestamp; retrying…[/yellow]")

        self._stage_and_status(f"Scoring {len(new_indices)} closed candle(s) and applying thresholds", log=False)
        required_hist = max(fb_buy.NEW_HISTORY_CANDLES, fb_sell.NEW_HISTORY_CANDLES)
        for idx in new_indices:
            per_signal_start = time.perf_counter()
            if idx < required_hist - 1:
                continue
            fallback_ts = pd.to_datetime(timestamps[idx], utc=True, errors="coerce").to_pydatetime()
            for pid, tracker in self.thresholds.trackers.items():
                if tracker and tracker.active and tracker.active.entry_time:
                    try:
                        self.profile_label_ts[pid] = pd.to_datetime(tracker.active.entry_time, utc=True).to_pydatetime()
                    except Exception:
                        self.profile_label_ts[pid] = tracker.active.entry_time
                else:
                    self.profile_label_ts[pid] = fallback_ts
            primary_tracker = self.thresholds.primary_tracker()
            active_entry_ts = None
            if primary_tracker and primary_tracker.active is not None:
                active_entry_ts = pd.to_datetime(primary_tracker.active.entry_time, utc=True)

            buy_entry = self._build_mode_sequence(fb_buy, candles_buy, idx)
            if buy_entry is None:
                _log_timing(
                    f"Loop per-candle pipeline idx={idx} (skipped: insufficient window)",
                    time.perf_counter() - per_signal_start,
                    warn_threshold=5.0,
                    logger=LOGGER,
                )
                continue

            ts_val = pd.to_datetime(buy_entry[2]["timestamp"], utc=True).to_pydatetime()
            raw_window = self._build_price_window(candles_primary, idx, required_hist)

            inf_start = time.perf_counter()
            buy_preds = run_inference("buy", self.buy_model, buy_entry[0], buy_entry[1], self.device, batch_size=1)
            buy_conf = float(torch.sigmoid(torch.from_numpy(buy_preds["logits"])).cpu().numpy().squeeze())

            entry_ts_for_sell: Optional[pd.Timestamp] = None
            sell_entry = self._build_mode_sequence(fb_sell, candles_sell, idx, entry_timestamp=entry_ts_for_sell)
            if sell_entry is None:
                _log_timing(
                    f"Loop per-candle pipeline idx={idx} (skipped: insufficient window)",
                    time.perf_counter() - per_signal_start,
                    warn_threshold=5.0,
                    logger=LOGGER,
                )
                continue
            sell_marker_ts = sell_entry[2].get("entry_marker_ts")
            if sell_marker_ts is not None and pd.notna(sell_marker_ts):
                try:
                    marker_dt = pd.to_datetime(sell_marker_ts, utc=True, errors="coerce").to_pydatetime()
                    if primary_tracker is not None:
                        self.profile_label_ts[primary_tracker.profile_id] = marker_dt
                except Exception:
                    pass

            sell_preds = run_inference(
                "sell",
                self.sell_model,
                sell_entry[0],
                sell_entry[1],
                self.device,
                batch_size=1,
                sell_tp_weight=self.sell_tp_weight,
                sell_hazard_weight=self.sell_hazard_weight,
            )

            signal_snapshot = self._score_sequences(
                (buy_entry[0], buy_entry[1]),
                (sell_entry[0], sell_entry[1]),
                buy_entry[2],
                sell_entry[2],
                raw_window,
                ts_val,
                buy_preds=buy_preds,
                sell_preds=sell_preds,
                inference_elapsed=time.perf_counter() - inf_start,
            )
            allow_trading = True
            if self._startup_guard_active:
                if self.startup_guard_timestamp is None:
                    self.startup_guard_timestamp = signal_snapshot.timestamp
                    allow_trading = False
                elif signal_snapshot.timestamp <= self.startup_guard_timestamp:
                    allow_trading = False
                else:
                    self._startup_guard_active = False
                    self.startup_guard_timestamp = None
            if allow_trading:
                event_list = self.thresholds.on_signal(signal_snapshot)
                if event_list:
                    self.execution_manager.handle_events(event_list, signal_snapshot)
            else:
                event_list = []
                if not self._startup_guard_notice:
                    LOGGER.info(
                        "Startup guard active — waiting for the first new closed candle before executing trades."
                    )
                    self._startup_guard_notice = True

            self.last_timestamp = ts_val
            self.latest_price_window = raw_window
            self.latest_feature_window = compute_indicator_frame(raw_window)
            self.latest_threshold_lines = self._render_threshold_lines()
            # Update per-profile label positions: active trades use entry_time, otherwise stick to latest closed candle.
            for pid, tracker in self.thresholds.trackers.items():
                if tracker.active and tracker.active.entry_time:
                    try:
                        self.profile_label_ts[pid] = pd.to_datetime(tracker.active.entry_time, utc=True).to_pydatetime()
                    except Exception:
                        self.profile_label_ts[pid] = tracker.active.entry_time
                elif pid not in self.profile_label_ts or self.profile_label_ts[pid] is None:
                    self.profile_label_ts[pid] = ts_val
            _log_timing(
                f"Loop per-candle pipeline ts={ts_val.isoformat()}",
                time.perf_counter() - per_signal_start,
                warn_threshold=5.0,
                logger=LOGGER,
            )

            snapshots.append(signal_snapshot)
            for event in event_list:
                events.append({"timestamp": signal_snapshot.timestamp, **event})

        if snapshots:
            stop_events = self.execution_manager.evaluate_stop_losses(snapshots[-1])
            if stop_events:
                self.execution_manager.handle_events(stop_events, snapshots[-1])
                for event in stop_events:
                    events.append({"timestamp": snapshots[-1].timestamp, **event})

        if snapshots:
            for signal in snapshots:
                self._record_adaptive_sample(signal)
            self._maybe_refresh_adaptive_thresholds()

        if snapshots and self.dynamic_threshold_mode:
            self._maybe_refresh_dynamic_thresholds(snapshots[-1])

        retry_events = self.execution_manager.retry_pending_orders()
        for event in retry_events:
            events.append({"timestamp": datetime.now(timezone.utc), **event})

        if snapshots:
            self.idle_cycles = 0
            self.last_snapshot = snapshots[-1]
            info = self._build_display_info(snapshots, events, spacing_status)
            self.last_display_info = info
            _log_timing(
                "Loop iteration total",
                time.perf_counter() - iter_start,
                warn_threshold=12.0,
                logger=LOGGER,
            )
            return info

        self.idle_cycles += 1
        _log_timing(
            "Loop iteration total (no snapshots)",
            time.perf_counter() - iter_start,
            warn_threshold=12.0,
            logger=LOGGER,
        )
        return self._build_wait_info("[yellow]Context insufficient for new candle yet.[/yellow]")

    def run_testflight(self, sample_candles: int = 0) -> Dict[str, Any]:
        start_time = time.time()

        target_candles = COINBASE_REPLACEMENT_ROWS  # use full Coinbase replacement span (350) for testflight
        force_coinbase = self.execution_manager.real_trading_enabled or self.live_mode_requires_testflight
        recent = self._prepare_recent_live_predictions(target_candles, force_coinbase=force_coinbase)
        prediction_source = "coinbase" if recent is not None else "training"
        if recent is not None:
            buy_predictions, sell_predictions, _, prediction_source = recent
        else:
            if force_coinbase:
                raise RuntimeError("Live trading requires a recent Coinbase window for testflight.")
            buy_bundle = load_bundle_fp32("buy", variant="base")
            sell_bundle = load_bundle_fp32("sell", variant="base")
            buy_predictions = self._predictions_from_bundle("buy", buy_bundle, self.buy_model)
            sell_predictions = self._predictions_from_bundle("sell", sell_bundle, self.sell_model)

        buy_predictions, sell_predictions = eval_align_buy_sell(buy_predictions, sell_predictions)
        combined = eval_prepare_prediction_frame(buy_predictions, sell_predictions)
        if len(combined) > target_candles:
            keep = combined.tail(target_candles).reset_index(drop=True)
            row_ids = keep["base_row_id"].astype(np.int64).to_list() if "base_row_id" in keep.columns else []
            buy_predictions = self._slice_predictions(buy_predictions, row_ids)
            sell_predictions = self._slice_predictions(sell_predictions, row_ids)
            combined = keep

        best_record: Dict[str, Any] = {}
        try:
            best_record, _ = eval_grid_search(buy_predictions, sell_predictions, combined)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Grid search failed during testflight: %s", exc)
            best_record = {}

        candidate_buy_threshold = best_record.get("buy_threshold")
        candidate_sell_threshold = best_record.get("sell_threshold")

        summary_stats: Dict[str, Any] = {}
        buy_thresh = candidate_buy_threshold if candidate_buy_threshold is not None else self.buy_threshold
        sell_thresh = candidate_sell_threshold if candidate_sell_threshold is not None else self.sell_threshold

        trades_df, _ = eval_simulate_trades(combined, buy_thresh, sell_thresh)
        has_exit_cols = {"sell_stability_exit_minutes", "sell_fallback_exit_minutes"}.issubset(trades_df.columns)
        exit_data_available = has_exit_cols and trades_df[[
            "sell_stability_exit_minutes",
            "sell_fallback_exit_minutes",
        ]].notna().any().any()

        if trades_df.empty:
            summary = {
                "trades_total": 0,
                "trades_closed": 0,
                "trades_open": 0,
                "wins": 0,
                "losses": 0,
                "pnl_sum_pct": 0.0,
            }
            trade_events: List[Dict[str, Any]] = []
        elif exit_data_available:
            summary_stats = eval_summarize_trades(trades_df)
            summary = {
                "trades_total": summary_stats["trades"],
                "trades_closed": summary_stats["trades"],
                "trades_open": 0,
                "wins": summary_stats.get("wins", 0),
                "losses": summary_stats.get("losses", 0),
                "pnl_sum_pct": summary_stats.get("total_profit", 0.0),
            }
            trade_events = self._build_testflight_events(trades_df, summary_stats)
        else:
            LOGGER.warning("Testflight: sell exit metadata missing; skipping ROI summary.")
            summary = {
                "trades_total": int(len(trades_df)),
                "trades_closed": 0,
                "trades_open": 0,
                "wins": 0,
                "losses": 0,
                "pnl_sum_pct": 0.0,
            }
            trade_events = self._build_testflight_events(trades_df, summary_stats)

        duration = time.time() - start_time
        if "timestamp" in buy_predictions.metadata.columns:
            ts_series = pd.to_datetime(buy_predictions.metadata["timestamp"], utc=True, errors="coerce").dropna()
        else:
            ts_series = pd.Series(dtype="datetime64[ns, UTC]")
        if not ts_series.empty:
            start_ts = ts_series.min().to_pydatetime()
            end_ts = ts_series.max().to_pydatetime()
        else:
            start_ts = None
            end_ts = None

        candles_count = int(len(combined))

        updated_thresholds = {
            "buy": candidate_buy_threshold if candidate_buy_threshold is not None else self.buy_threshold,
            "sell": candidate_sell_threshold if candidate_sell_threshold is not None else self.sell_threshold,
        }
        if candidate_buy_threshold is not None and candidate_sell_threshold is not None:
            if self.manual_threshold_override or self.threshold_pairs_source:
                LOGGER.info(
                    "Testflight suggested buy=%.4f sell=%.4f but user-provided thresholds/profiles are pinned; leaving them unchanged.",
                    float(candidate_buy_threshold),
                    float(candidate_sell_threshold),
                )
            else:
                self._reseed_thresholds(float(candidate_buy_threshold), float(candidate_sell_threshold))
                LOGGER.info(
                    "Applied dynamic thresholds from testflight → buy>=%.4f | sell>=%.4f",
                    self.buy_threshold,
                    self.sell_threshold,
                )
        if self.execution_manager.real_trading_enabled:
            self._record_live_threshold_summary(
                best_record=best_record,
                preds=buy_predictions,
                source=prediction_source,
            )

        return {
            "candles": candles_count,
            "snapshots": int(len(buy_predictions.metadata)),
            "events": trade_events,
            "summary": summary,
            "trades": trades_df.tail(50).to_dict("records") if not trades_df.empty else [],
            "open_trade": None,
            "start": start_ts,
            "end": end_ts,
            "duration_seconds": duration,
            "sample_candles": candles_count,
            "thresholds": updated_thresholds,
            "metrics": summary_stats if not trades_df.empty else {},
            "best_record": best_record,
        }

    def _score_sequences(
        self,
        buy_seq: Tuple[np.ndarray, np.ndarray],
        sell_seq: Tuple[np.ndarray, np.ndarray],
        meta_buy: pd.Series,
        meta_sell: pd.Series,
        price_window: pd.DataFrame,
        ts_final: datetime,
        *,
        buy_preds: Optional[Dict[str, Any]] = None,
        sell_preds: Optional[Dict[str, Any]] = None,
        inference_elapsed: Optional[float] = None,
    ) -> SignalSnapshot:
        X_buy, A_buy = buy_seq
        X_sell, A_sell = sell_seq
        if buy_preds is None or sell_preds is None:
            inf_start = time.perf_counter()
            buy_preds = run_inference("buy", self.buy_model, X_buy, A_buy, self.device, batch_size=1)
            sell_preds = run_inference(
                "sell",
                self.sell_model,
                X_sell,
                A_sell,
                self.device,
                batch_size=1,
                sell_tp_weight=self.sell_tp_weight,
                sell_hazard_weight=self.sell_hazard_weight,
            )
            inference_elapsed = time.perf_counter() - inf_start
        if inference_elapsed is not None:
            _log_timing(
                "Inference (buy+sell)",
                inference_elapsed,
                warn_threshold=3.0,
                logger=LOGGER,
            )

        buy_conf = float(torch.sigmoid(torch.from_numpy(buy_preds["logits"])).cpu().numpy().squeeze())
        sell_conf = float(torch.sigmoid(torch.from_numpy(sell_preds["logits"])).cpu().numpy().squeeze())
        tp_prob = float(np.squeeze(sell_preds.get("tp_prob", np.array([sell_conf]))))
        hazard_prob = float(np.squeeze(sell_preds.get("hazard_prob", np.array([0.0]))))
        combined_prob = float(np.squeeze(sell_preds.get("combined_prob", np.array([sell_conf]))))

        buy_fill = float(meta_buy.get("entry_price", float("nan")))
        if not np.isfinite(buy_fill):
            buy_fill = float(meta_buy.get("close_price", price_window["close"].iloc[-1]))
        # Training-consistent: sell entry price is the current bar close of the sell window.
        sell_fill = float(meta_sell.get("close_price", price_window["close"].iloc[-1]))

        snapshot = SignalSnapshot(
            timestamp=ts_final,
            open_price=float(price_window["open"].iloc[-1]),
            high_price=float(price_window["high"].iloc[-1]),
            low_price=float(price_window["low"].iloc[-1]),
            close_price=float(price_window["close"].iloc[-1]),
            volume=float(price_window["volume"].iloc[-1]),
            buy_confidence=buy_conf,
            buy_expected_roi=float(buy_preds["expected_roi"].squeeze()),
            sell_confidence=sell_conf,
            sell_expected_roi=float(sell_preds["expected_roi"].squeeze()),
            risk_logit=float(buy_preds.get("risk_logit", np.array([0.0])).squeeze()),
            metadata={
                "base_row_id": int(meta_buy["base_row_id"]),
                "mint": meta_buy["mint"],
                "sell_mint": meta_sell.get("mint"),
                "entry_price": buy_fill,
                "entry_price_source": meta_buy.get("entry_price_source", "close"),
                "exit_price": sell_fill,
                "exit_price_source": meta_sell.get("entry_price_source", "close"),
                "sell_tp_prob": tp_prob,
                "sell_hazard_prob": hazard_prob,
                "sell_combined_prob": combined_prob,
                "sell_tp_weight": self.sell_tp_weight,
                "sell_hazard_weight": self.sell_hazard_weight,
                "sell_entry_marker_ts": meta_sell.get("entry_marker_ts"),
                "sell_entry_marker_idx": meta_sell.get("entry_marker_idx"),
                "buy_entry_marker_ts": meta_buy.get("entry_marker_ts"),
                "buy_entry_marker_idx": meta_buy.get("entry_marker_idx"),
            },
        )
        buy_dump = meta_buy.get("_feature_dump") if hasattr(meta_buy, "get") else None
        sell_dump = meta_sell.get("_feature_dump") if hasattr(meta_sell, "get") else None
        if isinstance(buy_dump, dict):
            snapshot.metadata["buy_feature_dump"] = buy_dump
        if isinstance(sell_dump, dict):
            snapshot.metadata["sell_feature_dump"] = sell_dump
        return snapshot

    def _build_mode_sequence(
        self,
        module,
        candles: pd.DataFrame,
        idx: int,
        entry_timestamp: Optional[pd.Timestamp] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, pd.Series]]:
        align_sell = bool(getattr(self, "align_sell_markers", False))
        hist = module.NEW_HISTORY_CANDLES
        if idx < hist - 1:
            return None
        if hasattr(module, "STRUCT_SUPPORT_WINDOW") and idx < module.STRUCT_SUPPORT_WINDOW - 1:
            return None
        window = candles.iloc[idx - hist + 1 : idx + 1].copy()
        # Normalise timestamps to UTC for alignment checks.
        window["timestamp"] = pd.to_datetime(window["timestamp"], utc=True, errors="coerce")
        ts_series = window["timestamp"]
        ts_values = ts_series.view("int64")
        finite_mask = ts_values != pd.NaT.value
        finite_ts = ts_values[finite_mask]
        step_ns: Optional[int] = None
        if len(finite_ts) > 1:
            diffs = np.diff(finite_ts[-5:])
            finite_diffs = diffs[np.isfinite(diffs)]
            if len(finite_diffs) > 0:
                step_ns = int(np.median(finite_diffs))

        # Enforce the same minimum in-window volatility used during training.
        price_series = window["close_raw"] if "close_raw" in window.columns else window["close"]
        mean_price = float(np.nanmean(price_series))
        price_span = float(np.nanmax(price_series) - np.nanmin(price_series)) if len(price_series) else 0.0
        range_bps = (price_span / mean_price * 10000.0) if mean_price > 0 else 0.0
        min_range_bps = float(getattr(module, "MIN_WINDOW_RANGE_BPS", getattr(module, "DEFAULT_MIN_WINDOW_RANGE_BPS", 5.0)))
        if not np.isfinite(range_bps) or range_bps < min_range_bps:
            return None

        features = window[module.NEW_KLINE_NUMERIC_COLUMNS].to_numpy(np.float32)
        entry_indicator = np.zeros((hist, 1), dtype=np.float32)
        entry_idx: Optional[int] = None
        if entry_timestamp is not None and (module is fb_buy or align_sell):
            entry_ts = pd.to_datetime(entry_timestamp, utc=True, errors="coerce")
            entry_val = entry_ts.value
            matches = np.nonzero(finite_mask & (ts_values == entry_val))[0]
            if matches.size:
                entry_idx = int(matches[0])
            elif step_ns:
                # Common live case: buy candle is one step behind the newest bar (we trim the in-progress bar).
                expected_prev = finite_ts[-1] - step_ns if len(finite_ts) else None
                if expected_prev is not None and abs(entry_val - expected_prev) <= max(step_ns // 4, 1):
                    entry_idx = len(ts_values) - 2 if len(ts_values) >= 2 else None
        # Training-consistent fallback: place on the last timestep of the window.
        if entry_idx is None:
            entry_idx = hist - 1
        entry_indicator[entry_idx, 0] = 1.0

        seq = np.concatenate([features, entry_indicator], axis=1)
        X = seq[np.newaxis, :, np.newaxis, :]

        attn = np.full(hist, module.ATTN_BASE_WEIGHT, dtype=np.float32)
        recent = getattr(module, "RECENT_ATTENTION_CANDLES", 0)
        if recent:
            attn[-recent:] = module.ATTN_RECENT_WEIGHT
        A = attn[np.newaxis, :, np.newaxis]

        ts = ts_series.iloc[-1]
        next_idx = idx + 1
        open_col = "open_raw" if "open_raw" in candles.columns else "open"
        next_open = float("nan")
        if next_idx < len(candles):
            try:
                next_open = float(candles[open_col].iloc[next_idx])
            except Exception:
                next_open = float("nan")
        meta_dict: Dict[str, Any] = {
            "timestamp": ts,
            "mint": window["mint"].iloc[-1],
            "open_price": float(window.get("open_raw", window["open"]).iloc[-1]),
            "high_price": float(window.get("high_raw", window["high"]).iloc[-1]),
            "low_price": float(window.get("low_raw", window["low"]).iloc[-1]),
            "close_price": float(window.get("close_raw", window["close"]).iloc[-1]),
            "volume_raw": float(window.get("quote_asset_volume_raw", window["quote_asset_volume"]).iloc[-1]),
            "base_row_id": self._timestamp_to_base_row_id(ts),
            # Training-consistent: entry price is the current bar's close (after trimming live in-progress bar).
            "entry_price": float(window.get("close_raw", window["close"]).iloc[-1]),
            "entry_price_source": "close",
        }
        if entry_idx is not None:
            meta_dict["entry_marker_ts"] = ts_series.iloc[entry_idx]
            meta_dict["entry_marker_idx"] = entry_idx
            # Align sells to buys similarly to training metadata.
            if module is fb_sell and align_sell:
                meta_dict["linked_buy_row_id"] = self._timestamp_to_base_row_id(ts_series.iloc[entry_idx])

        if hasattr(module, "compute_setup_vectors"):
            try:
                setup_bin_df, setup_cont_df = module.compute_setup_vectors(window)
                if not setup_cont_df.empty:
                    cont_last = setup_cont_df.iloc[-1]
                    for col in module.SETUP_CONT_BASE_COLS:
                        meta_dict[f"setup_cont_{col}"] = float(cont_last[col])
                if not setup_bin_df.empty:
                    bin_last = setup_bin_df.iloc[-1]
                    for col in module.SETUP_BIN_BASE_COLS:
                        meta_dict[f"setup_bin_{col}"] = float(bin_last[col])
            except Exception as exc:  # noqa: BLE001
                LOGGER.debug("Failed to compute setup vectors for live window: %s", exc, exc_info=True)

        setup_info = self.buy_bundle.setup_info if module is fb_buy else self.sell_bundle.setup_info
        record_features = bool(getattr(self.args, "oneshot", False))
        cont_cols: List[str] = []
        bin_cols: List[str] = []
        if setup_info:
            cont_cols = list(setup_info.get("cont_columns", []) or [])
            if (setup_info.get("mode") or "").lower() == "sell":
                bin_cols = list(setup_info.get("bin_columns", []) or [])
        feature_names: Optional[List[str]] = None
        raw_dump: Optional[OrderedDict[str, float]] = None
        if record_features:
            feature_names = list(module.NEW_KLINE_NUMERIC_COLUMNS)
            feature_names.append("entry_indicator")
            if bin_cols:
                feature_names.extend(bin_cols)
            if cont_cols:
                feature_names.extend(cont_cols)
            raw_dump = self._build_raw_feature_dump(
                module=module,
                window=window,
                cont_cols=cont_cols,
                bin_cols=bin_cols,
                meta=meta_dict,
            )

        meta_series = pd.Series(meta_dict)
        X = self._append_setup_features_live(X, setup_info, meta_series)

        if record_features:
            if not raw_dump:
                if feature_names is None or len(feature_names) != X.shape[-1]:
                    feature_names = [f"feature_{i}" for i in range(X.shape[-1])]
                raw_dump = self._capture_feature_vector(X, feature_names)
            meta_dict["_feature_dump"] = raw_dump
            meta_series = pd.Series(meta_dict)

        return X, A, meta_series

    def _capture_feature_vector(self, tensor: np.ndarray, names: List[str]) -> OrderedDict[str, float]:
        if tensor.ndim != 4:
            flat = tensor.reshape(-1)
            return OrderedDict((names[i], float(flat[i])) for i in range(min(len(names), flat.size)))
        last_step = tensor[0, -1, 0]
        feature_count = min(len(names), last_step.shape[-1])
        return OrderedDict((names[i], float(last_step[i])) for i in range(feature_count))

    def _build_raw_feature_dump(
        self,
        *,
        module,
        window: pd.DataFrame,
        cont_cols: List[str],
        bin_cols: List[str],
        meta: Dict[str, Any],
    ) -> OrderedDict[str, float]:
        dump: OrderedDict[str, float] = OrderedDict()
        for col in module.NEW_KLINE_NUMERIC_COLUMNS:
            dump[col] = self._safe_number(self._extract_raw_feature_value(window, meta, col))
        dump["entry_indicator"] = 1.0
        for col in bin_cols:
            source_keys = [col]
            if not col.startswith("setup_bin_"):
                source_keys.append(f"setup_bin_{col}")
            value = None
            for key in source_keys:
                if key in meta:
                    value = meta[key]
                    break
            dump[col] = self._safe_number(value)
        for col in cont_cols:
            source_keys = [col]
            if not col.startswith("setup_cont_"):
                source_keys.append(f"setup_cont_{col}")
            value = None
            for key in source_keys:
                if key in meta:
                    value = meta[key]
                    break
            dump[col] = self._safe_number(value)
        return dump

    def _extract_raw_feature_value(self, window: pd.DataFrame, meta: Dict[str, Any], column: str) -> Any:
        raw_col = f"{column}_raw"
        if raw_col in window.columns:
            return window[raw_col].iloc[-1]
        if column in window.columns:
            return window[column].iloc[-1]
        return meta.get(column)

    def _safe_number(self, value: Any) -> float:
        if value is None:
            return float("nan")
        if isinstance(value, (float, int, np.floating, np.integer)):
            return float(value)
        try:
            return float(value)
        except (TypeError, ValueError):
            return float("nan")

    def _build_feature_table(self, label: str, features: Dict[str, float]) -> Table:
        table = Table(title=label, padding=(0, 1))
        table.add_column("#", justify="right")
        table.add_column("Feature", justify="left", overflow="fold")
        table.add_column("Value", justify="right")
        for idx, (name, value) in enumerate(features.items(), start=1):
            colourized, formatted = self._format_feature_value(name, value)
            table.add_row(f"{idx:02d}", name, formatted if colourized is None else colourized)
        return table

    def _format_feature_value(self, name: str, value: float) -> Tuple[Optional[str], str]:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None, str(value)

        def _colour_text(text: str, colour_code: str) -> str:
            return f"[{colour_code}]{text}[/]"

        def _format_money(val: float) -> str:
            return f"${val:,.4f}"

        def _format_large(val: float, suffix: str = "") -> str:
            magnitude = abs(val)
            for unit in ("", "K", "M", "B", "T"):
                if magnitude < 1000.0:
                    break
                magnitude /= 1000.0
                val /= 1000.0
            return f"{val:.2f}{unit}{suffix}"

        base_name = name
        if base_name.startswith("setup_cont_"):
            base_name = base_name[len("setup_cont_") :]

        if name.endswith("regime_bias"):
            regime_map = {
                -1.0: ("Trend down", "red"),
                -0.2: ("Range low", "yellow"),
                0.0: ("Range mid", "cyan"),
                0.2: ("Range high", "yellow"),
                1.0: ("Trend up", "green"),
            }
            label, colour_code = regime_map.get(round(numeric, 1), (f"{numeric:.6f}", "magenta"))
            return _colour_text(label, colour_code), label

        if name.endswith("volatility_context"):
            pct = numeric * 100.0
            colour_code = "green" if pct <= 30 else "yellow" if pct <= 70 else "red"
            label = f"{pct:.1f}% vol pct"
            return _colour_text(label, colour_code), label

        if name.endswith("confidence"):
            pct = numeric * 100.0
            colour_code = "green" if pct >= 70 else "yellow" if pct >= 40 else "red"
            label = f"{pct:.1f}% prob"
            return _colour_text(label, colour_code), label

        if name.endswith("stability_delta"):
            colour_code = "green" if numeric <= 1.0 else "yellow" if numeric <= 3.0 else "red"
            label = f"{numeric:.3f} Δ%"
            return _colour_text(label, colour_code), label

        if name.endswith("inverse_time_to_low") or name.endswith("inverse_time_to_peak"):
            colour_code = "green" if numeric >= 0.8 else "yellow" if numeric >= 0.5 else "red"
            label = f"{numeric:.3f} imminence"
            return _colour_text(label, colour_code), label

        if name.endswith("low_band_z") or name.endswith("peak_band_z"):
            polarity = "above" if numeric >= 0 else "below"
            colour_code = "green" if numeric >= 1.0 else "yellow" if abs(numeric) < 1.0 else "red"
            label = f"Z={numeric:.3f} ({polarity})"
            return _colour_text(label, colour_code), label

        volume_target = base_name
        if volume_target.endswith("volume") or volume_target.endswith("asset_volume"):
            unit = " USD" if "quote" in name else " SOL"
            label = _format_large(numeric, unit)
            return _colour_text(label, "cyan"), label

        if "price" in base_name or base_name in {"open", "high", "low", "close"}:
            label = _format_money(numeric)
            return _colour_text(label, "cyan"), label

        if "number_of_trades" in base_name:
            label = f"{int(round(numeric)):,} trades"
            return _colour_text(label, "cyan"), label

        if name == "entry_indicator":
            label = "target bar"
            return _colour_text(label, "magenta"), label

        if base_name == "recent_low_distance_pct":
            colour_code = "green" if numeric >= 0 else "red"
            label = f"{numeric:.2f}% vs recent low"
            return _colour_text(label, colour_code), label

        if base_name == "recent_low_age":
            hours = numeric * (self.args.granularity / 3600.0)
            label = f"{numeric:.1f} bars (~{hours:.1f}h)"
            return _colour_text(label, "cyan"), label

        if base_name == "linfit_close_60":
            colour_code = "green" if numeric >= 0 else "red"
            label = f"slope {numeric:.3f}"
            return _colour_text(label, colour_code), label

        if base_name == "dir_vol_ratio_60":
            colour_code = "green" if numeric >= 1.0 else "red" if numeric <= 0.5 else "yellow"
            label = f"{numeric:.3f} dir/vol"
            return _colour_text(label, colour_code), label

        candle_pct_map = {
            "cndl_body_pct_of_range": "% body",
            "cndl_upper_wick_pct": "% upper wick",
            "cndl_lower_wick_pct": "% lower wick",
        }
        if base_name in candle_pct_map:
            label = f"{numeric:.2f}{candle_pct_map[base_name]}"
            colour_code = "green" if numeric >= 50 else "yellow" if numeric >= 20 else "red"
            return _colour_text(label, colour_code), label

        if base_name == "cndl_direction":
            mapping = {1.0: ("Bull", "green"), 0.0: ("Doji", "yellow"), -1.0: ("Bear", "red")}
            label, colour = mapping.get(round(numeric), (f"dir {numeric:.2f}", "magenta"))
            return _colour_text(label, colour), label

        if base_name.startswith("ret_log_"):
            horizon = base_name.split("_")[-1]
            pct = numeric * 100.0
            colour_code = "green" if pct >= 0.0 else "red"
            label = f"{pct:+.2f}% / {horizon} bars"
            return _colour_text(label, colour_code), label

        if base_name in {"vol_tr", "vol_atr_14", "vol_atr_50"}:
            label = f"range {_format_money(numeric)}"
            return _colour_text(label, "cyan"), label

        if base_name.startswith("ema_dev_"):
            period = base_name.split("_")[-1]
            label = f"{numeric:.2f}% vs EMA{period}"
            colour_code = "green" if numeric >= 0 else "red"
            return _colour_text(label, colour_code), label

        if base_name == "bb_z_20":
            colour_code = "green" if abs(numeric) <= 1 else "red"
            label = f"BB z {numeric:.2f}"
            return _colour_text(label, colour_code), label

        if base_name == "don_pos_20":
            pct = numeric * 100.0
            label = f"{pct:.1f}% Donchian"
            colour_code = "green" if 30 <= pct <= 70 else "yellow"
            return _colour_text(label, colour_code), label

        if base_name in {"mom_rsi_14", "mom_stoch_k_14", "mom_stoch_d_3", "vol_mfi_14"}:
            label = f"{numeric:.1f}"
            colour_code = "green" if 40 <= numeric <= 60 else "yellow" if 30 <= numeric < 40 or 60 < numeric <= 70 else "red"
            return _colour_text(f"{label} score", colour_code), f"{label} score"

        if base_name == "mom_wr_14":
            label = f"{numeric:.1f}%R"
            colour_code = "green" if numeric >= -20 else "yellow" if numeric >= -50 else "red"
            return _colour_text(label, colour_code), label

        if base_name in {"mom_macd", "mom_macd_signal", "mom_macd_hist"}:
            label = f"{numeric:.4f}"
            colour_code = "green" if numeric >= 0 else "red"
            suffix = {
                "mom_macd": "MACD",
                "mom_macd_signal": "Signal",
                "mom_macd_hist": "Hist",
            }[base_name]
            text = f"{suffix} {label}"
            return _colour_text(text, colour_code), text

        if base_name in {"trend_plus_di", "trend_minus_di", "trend_adx"}:
            label = f"{numeric:.1f}"
            colour_code = "green" if numeric >= 25 else "yellow" if numeric >= 20 else "red"
            trend_labels = {
                "trend_plus_di": "DI+",
                "trend_minus_di": "DI-",
                "trend_adx": "ADX",
            }
            text = f"{trend_labels.get(base_name, base_name)} {label}"
            return _colour_text(text, colour_code), text

        if base_name == "vol_obv":
            label = _format_large(numeric)
            return _colour_text(f"OBV {label}", "cyan"), f"OBV {label}"

        if base_name in {"vol_garman_klass_20", "vol_realized_20"}:
            pct = numeric * 100.0
            label = f"{pct:.2f}% σ"
            colour_code = "green" if pct <= 50 else "yellow" if pct <= 80 else "red"
            return _colour_text(label, colour_code), label

        if base_name == "ha_dir":
            mapping = {1.0: ("HA up", "green"), 0.0: ("HA flat", "yellow"), -1.0: ("HA down", "red")}
            label, colour = mapping.get(round(numeric), (f"HA {numeric:.2f}", "magenta"))
            return _colour_text(label, colour), label

        if base_name in {"pos_vs_bb_mid", "pos_vs_kelt_mid", "pos_vs_ema20"}:
            label = f"{numeric:.2f}% offset"
            colour_code = "green" if numeric >= 0 else "red"
            return _colour_text(label, colour_code), label

        if base_name in {"time_mod_sin", "time_mod_cos", "time_dow_sin", "time_dow_cos"}:
            deg = math.degrees(math.asin(max(min(numeric, 1.0), -1.0)))
            label = f"{numeric:.3f} (≈{deg:.0f}°)"
            return _colour_text(label, "cyan"), label

        formatted = f"{numeric:.6f}"
        return None, formatted

    def emit_oneshot_feature_dump(self) -> None:
        if not getattr(self.args, "oneshot", False):
            return
        snapshot = self.last_snapshot
        if snapshot is None:
            LOGGER.info("Oneshot feature dump requested but no snapshot was processed.")
            return
        buy_features = snapshot.metadata.get("buy_feature_dump")
        sell_features = snapshot.metadata.get("sell_feature_dump")
        if not buy_features and not sell_features:
            LOGGER.info("Oneshot feature dump unavailable — feature tensors were not captured.")
            return
        tables: List[Table] = []
        if isinstance(buy_features, dict) and buy_features:
            tables.append(self._build_feature_table("Buy Model", buy_features))
        if isinstance(sell_features, dict) and sell_features:
            tables.append(self._build_feature_table("Sell Model", sell_features))
        if not tables:
            LOGGER.info("Oneshot feature dump contained no numeric entries.")
            return
        title = f"Feature Snapshot {snapshot.timestamp:%Y-%m-%d %H:%M} UTC"
        if len(tables) == 1:
            console.print(Panel(tables[0], title=title, border_style="magenta"))
        else:
            console.print(Panel(Group(*tables), title=title, border_style="magenta"))

    def _timestamp_to_base_row_id(self, ts: pd.Timestamp) -> int:
        if not isinstance(ts, pd.Timestamp):
            ts = pd.to_datetime(ts, utc=True)
        else:
            ts = ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")
        return int(ts.value // (self.args.granularity * 1_000_000_000))

    def _predictions_from_bundle(
        self,
        mode: str,
        bundle: Bundle,
        model: torch.nn.Module,
    ) -> EvalPredictions:
        preds = run_inference(mode, model, bundle.X, bundle.A, self.device, batch_size=self.batch_size)
        base_row_ids = bundle.metadata["base_row_id"].to_numpy(dtype=np.int64)
        sort_index = np.argsort(base_row_ids)

        metadata = bundle.metadata.iloc[sort_index].reset_index(drop=True)
        bundle.metadata = metadata
        bundle.X = bundle.X[sort_index]
        bundle.A = bundle.A[sort_index]

        row_ids = metadata["base_row_id"].to_numpy(dtype=np.int64)
        expected_roi = preds["expected_roi"][sort_index]
        logits = preds["logits"][sort_index]
        confidence = expit(logits)
        extras = {key: value[sort_index] for key, value in preds.items() if key not in {"expected_roi", "logits"}}
        row_lookup = {int(row_id): idx for idx, row_id in enumerate(row_ids)}

        return EvalPredictions(
            metadata=metadata,
            expected_roi=expected_roi,
            confidence=confidence,
            bundle=bundle,
            extras=extras,
            row_lookup=row_lookup,
            row_ids=row_ids,
        )

    def _build_price_window(self, candles: pd.DataFrame, idx: int, hist: int) -> pd.DataFrame:
        start = idx - hist + 1
        if start < 0:
            start = 0
        window = candles.iloc[start : idx + 1].copy()
        window = window[
            [
                "timestamp",
                "open_raw",
                "high_raw",
                "low_raw",
                "close_raw",
                "volume_raw",
            ]
        ].rename(
            columns={
                "open_raw": "open",
                "high_raw": "high",
                "low_raw": "low",
                "close_raw": "close",
                "volume_raw": "volume",
            }
        )
        window.reset_index(drop=True, inplace=True)
        return window

    def _assemble_trade_dataframe(
        self,
        buy_preds: EvalPredictions,
        sell_preds: EvalPredictions,
        *,
        buy_threshold: Optional[float] = None,
        sell_threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        buy_thresh = self.buy_threshold if buy_threshold is None else buy_threshold
        sell_thresh = self.sell_threshold if sell_threshold is None else sell_threshold

        buy_conf = buy_preds.confidence
        sell_conf = sell_preds.confidence
        trade_mask = buy_conf >= buy_thresh
        if not np.any(trade_mask):
            return pd.DataFrame()

        exit_mask = sell_conf >= sell_thresh
        sell_meta = sell_preds.metadata.copy()

        should_exit_arr = sell_meta.get("should_exit_label")
        best_exit = sell_meta.get("best_exit_return_pct")
        fallback = sell_meta.get("fallback_exit_return_pct")

        global _SELL_EXIT_WARNING_EMITTED

        if should_exit_arr is not None and best_exit is not None and fallback is not None:
            should_exit_arr = should_exit_arr.to_numpy(dtype=bool)
            best_exit = best_exit.to_numpy(dtype=np.float32)
            fallback = fallback.to_numpy(dtype=np.float32)
            selected_exit = np.where(exit_mask & should_exit_arr, best_exit, fallback)
            net_returns = selected_exit - 2 * FEE_PERCENT_PER_SIDE
        else:
            if not _SELL_EXIT_WARNING_EMITTED:
                LOGGER.warning(
                    "Sell metadata missing exit annotations; testflight will report confidence only."
                )
                _SELL_EXIT_WARNING_EMITTED = True
            should_exit_arr = np.zeros(len(sell_meta), dtype=bool)
            selected_exit = np.full(len(sell_meta), np.nan, dtype=np.float32)
            net_returns = np.full(len(sell_meta), np.nan, dtype=np.float32)

        idx = np.where(trade_mask)[0]
        buy_sub = buy_preds.metadata.iloc[idx].reset_index(drop=True)
        sell_sub = sell_meta.iloc[idx].reset_index(drop=True)

        df = pd.concat(
            [
                buy_sub.add_prefix("buy_"),
                sell_sub.add_prefix("sell_"),
            ],
            axis=1,
        )
        df.sort_values("buy_timestamp", inplace=True)
        df.reset_index(drop=True, inplace=True)
        df["net_return"] = net_returns[idx]
        df["raw_exit_return"] = selected_exit[idx]
        df["exit_signal_fired"] = exit_mask[idx]
        df["should_exit_label"] = should_exit_arr[idx]
        df["buy_confidence"] = buy_conf[idx]
        df["sell_confidence"] = sell_conf[idx]
        df["buy_expected_roi"] = buy_preds.expected_roi[idx]
        df["sell_expected_roi"] = sell_preds.expected_roi[idx]
        df["buy_threshold"] = buy_thresh
        df["sell_threshold"] = sell_thresh
        return df

    def _build_testflight_events(
        self,
        trades_df: pd.DataFrame,
        summary_stats: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        if trades_df.empty:
            return events

        recent = trades_df.tail(min(len(trades_df), 3))
        for idx, row in recent.iterrows():
            trade_number = idx + 1
            buy_ts = pd.to_datetime(row["buy_timestamp"], utc=True).to_pydatetime()
            sell_ts_raw = row.get("sell_timestamp", row["buy_timestamp"])
            sell_ts = pd.to_datetime(sell_ts_raw, utc=True).to_pydatetime()
            exit_minutes = (
                row.get("sell_best_exit_minutes")
                if row.get("exit_signal_fired")
                else row.get("sell_fallback_exit_minutes")
            )
            exit_minutes = float(exit_minutes) if pd.notna(exit_minutes) else 0.0
            net_return = float(row.get("net_return", 0.0))
            buy_price = float(row.get("buy_entry_price", 0.0))
            sell_price = row.get("sell_entry_price")
            if pd.notna(sell_price):
                sell_price_str = f"{float(sell_price):.4f}"
            elif buy_price:
                sell_price_str = f"{buy_price * (1 + net_return / 100.0):.4f}"
            else:
                sell_price_str = "--"

            events.append(
                {
                    "timestamp": buy_ts,
                    "kind": "open",
                    "message": (
                        f"Opened trade #{trade_number} @ {buy_price:.4f} | "
                        f"conf {row['buy_confidence']:.3f}"
                    ),
                    "reason": f"confidence {row['buy_confidence']:.4f} ≥ threshold {self.buy_threshold:.4f}",
                }
            )
            exit_reason = "signal" if row["exit_signal_fired"] else "fallback"
            if row["exit_signal_fired"]:
                reason_detail = (
                    f"{exit_reason} confidence {row['sell_confidence']:.4f} ≥ threshold {self.sell_threshold:.4f}"
                )
            else:
                reason_detail = f"{exit_reason} fallback"
            events.append(
                {
                    "timestamp": sell_ts,
                    "kind": "close",
                    "message": (
                        f"Closed trade #{trade_number} @ {sell_price_str} | "
                        f"net {net_return:.3f}% | hold {exit_minutes:.1f}m"
                    ),
                    "reason": reason_detail,
                }
            )
        return events

    def _analyse_spacing(self, candles: pd.DataFrame) -> str:
        if len(candles) < 2:
            return colour("insufficient data", YELLOW)
        ts_sec = (candles["timestamp"].astype("int64") // 1_000_000_000).to_numpy()
        diffs = np.diff(ts_sec)
        if diffs.size == 0:
            return colour("single candle only", YELLOW)
        window = diffs[-min(len(diffs), self.context_len) :]
        expected = self.args.granularity
        anomalies = window[window != expected]
        if anomalies.size:
            unique, counts = np.unique(anomalies, return_counts=True)
            details = ", ".join(f"{int(val)}s×{int(cnt)}" for val, cnt in zip(unique, counts))
            return colour(f"anomalies → {details}", RED)
        return colour(f"{int(expected)}s spacing OK ({len(window)} samples)", GREEN)

    def _build_candle_chart_lines(self, window: Optional[pd.DataFrame]) -> List[Text]:
        if window is None or window.empty:
            return [Text.from_markup("[dim]No price window available.[/dim]")]

        df = window.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp", "open", "high", "low", "close"])
        if df.empty:
            return [Text.from_markup("[dim]No price window available.[/dim]")]

        df = df.tail(60)
        min_price = float(df["low"].min())
        max_price = float(df["high"].max())
        span = max(max_price - min_price, 1e-9)
        levels = 18
        step = span / max(levels - 1, 1)

        marker_lookup: Dict[datetime, str] = {}
        label_counts: Dict[datetime, int] = {}
        markers_df = self.thresholds.markers_dataframe()
        for row in markers_df.itertuples(index=False):
            ts = getattr(row, "timestamp")
            if isinstance(ts, pd.Timestamp):
                ts_dt = ts.to_pydatetime()
            else:
                ts_dt = ts
            if ts_dt.tzinfo is None:
                ts_dt = ts_dt.replace(tzinfo=timezone.utc)
            ts_key = ts_dt.astimezone(timezone.utc).replace(second=0, microsecond=0)
            current = marker_lookup.get(ts_key)
            symbol = "▲" if getattr(row, "marker_type") == "buy" else "▼"
            if current and current != symbol:
                symbol = "✚"
            marker_lookup[ts_key] = symbol
        for ts in self.profile_label_ts.values():
            if ts is None:
                continue
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            ts_key = ts.astimezone(timezone.utc).replace(second=0, microsecond=0)
            label_counts[ts_key] = label_counts.get(ts_key, 0) + 1

        timestamps: List[datetime] = []
        candles: List[Tuple[float, float, float, float]] = []
        for _, row in df.iterrows():
            ts = row["timestamp"].to_pydatetime().replace(second=0, microsecond=0)
            timestamps.append(ts)
            candles.append(
                (
                    float(row["open"]),
                    float(row["high"]),
                    float(row["low"]),
                    float(row["close"]),
                )
            )

        grid_lines: List[Text] = []
        for level_idx in range(levels):
            row_top = max_price - level_idx * step
            row_bottom = row_top - step
            cells: List[str] = []
            for open_p, high_p, low_p, close_p in candles:
                if high_p < row_bottom or low_p > row_top:
                    cells.append(" ")
                    continue
                body_top = max(open_p, close_p)
                body_bottom = min(open_p, close_p)
                bull = close_p >= open_p
                in_body = body_bottom <= row_top and body_top >= row_bottom
                above_body = row_top > body_top and row_bottom <= high_p
                below_body = row_bottom < body_bottom and row_top >= low_p
                if in_body:
                    style = "green" if bull else "red"
                    cells.append(f"[{style}]█[/]")
                else:
                    if above_body and not below_body:
                        cells.append("[grey50]╷[/]")
                    elif below_body and not above_body:
                        cells.append("[grey50]╵[/]")
                    elif above_body and below_body:
                        dist_top = row_top - body_top
                        dist_bottom = body_bottom - row_bottom
                        if dist_top >= dist_bottom:
                            cells.append("[grey50]╷[/]")
                        else:
                            cells.append("[grey50]╵[/]")
                    else:
                        cells.append(" ")
            label = f"{row_top:>8.4f}" if level_idx % 2 == 0 else "        "
            grid_lines.append(Text.from_markup(f"{label} ║ {' '.join(cells)}"))

        marker_cells: List[str] = []
        for ts, (open_p, high_p, low_p, close_p) in zip(timestamps, candles):
            val = marker_lookup.get(ts, " ")
            if val == "▲":
                marker_cells.append("[green]▲[/]")
            elif val == "▼":
                marker_cells.append("[red]▼[/]")
            elif val == "✚":
                marker_cells.append("[magenta]✚[/]")
            else:
                marker_cells.append(" ")
        marker_row = Text.from_markup(f"        ║ {' '.join(marker_cells)}")
        label_cells: List[str] = []
        for ts in timestamps:
            count = label_counts.get(ts, 0)
            if count <= 0:
                label_cells.append(" ")
            elif count == 1:
                label_cells.append("[green]●[/]")
            else:
                label_cells.append(f"[green]●{count}[/]")
        label_row = Text.from_markup(f"        ║ {' '.join(label_cells)}")

        first_ts = df["timestamp"].iloc[0].to_pydatetime()
        last_ts = df["timestamp"].iloc[-1].to_pydatetime()
        range_line = Text.from_markup(
            f"[grey]Range[/] {min_price:.4f} → {max_price:.4f}"
        )
        times_line = Text.from_markup(
            f"[grey]{first_ts:%m-%d %H:%M} … {last_ts:%m-%d %H:%M}[/grey]"
        )

        return grid_lines + [marker_row, label_row, range_line, times_line]

    def _build_display_info(
        self,
        snapshots: List[SignalSnapshot],
        events: List[Dict[str, Any]],
        spacing_status: str,
    ) -> Dict[str, Any]:
        last = snapshots[-1]
        now = datetime.now(timezone.utc)
        boundary = self._next_boundary_after(last.timestamp)
        target = boundary + timedelta(seconds=self.post_close_buffer)
        eta = max((target - now).total_seconds(), 0.0)

        context_seconds = self.args.granularity * max(self.context_len - 1, 1)
        context_start = last.timestamp - timedelta(seconds=context_seconds)

        context_line = (
            f"[cyan]Context[/] {context_start:%Y-%m-%d %H:%M} → {last.timestamp:%Y-%m-%d %H:%M} "
            f"({self.context_len} bars)"
        )
        candle_line = (
            f"[cyan]Candle[/] {last.timestamp:%Y-%m-%d %H:%M} | open {last.open_price:.4f} | "
            f"high {last.high_price:.4f} | low {last.low_price:.4f} | close [bold]{last.close_price:.4f}[/bold]"
        )
        signals_line = self._format_signal_line(last)

        event_lines: List[str] = []
        for entry in events or []:
            timestamp = entry.get("timestamp")
            ts_str = timestamp.strftime("%H:%M") if isinstance(timestamp, datetime) else "--"
            colour_code = GREEN if entry.get("kind") == "open" else RED
            message = entry.get("message", "")
            reason = entry.get("reason")
            if reason:
                event_lines.append(
                    f"[grey]{ts_str}[/] — {colour(message, colour_code)} [grey]({reason})[/]"
                )
            else:
                event_lines.append(f"[grey]{ts_str}[/] — {colour(message, colour_code)}")
        if not event_lines:
            event_lines = ["[dim]No trade actions in this period.[/dim]"]

        summary_bundle = self.thresholds.summary()
        aggregate = summary_bundle["aggregate"]
        spot_price = self.execution_manager.spot_price_usd(price_hint=last.close_price)
        price_for_unreal = spot_price or last.close_price
        trade_lines = [
            f"[cyan]Profiles[/] {aggregate['profiles']} running",
            f"[cyan]Trades[/] total {aggregate['trades_total']} (closed {aggregate['trades_closed']} / open {aggregate['trades_open']})",
            f"[cyan]PnL (sim)[/] ${aggregate.get('pnl_sum_usd', 0.0):+.2f} "
            f"({self._format_percent(aggregate.get('pnl_return_pct_usd', 0.0))}) | "
            f"[cyan]Avg[/] {self._format_percent(aggregate['pnl_avg_pct'])} | "
            f"[cyan]Sim[/] {self._format_percent(aggregate.get('pnl_sum_pct_sim', aggregate['pnl_sum_pct']))}",
            f"[cyan]Wins[/] {aggregate['wins']} | [cyan]Losses[/] {aggregate['losses']}",
        ]
        if self.execution_manager.real_trading_enabled and self.session_start_equity_usd is not None:
            wallet_snap = self.execution_manager.wallet_status(
                price_usd=spot_price or last.close_price, force_refresh=False
            )
            if wallet_snap and wallet_snap.get("total_value_usd") is not None:
                current_equity = wallet_snap["total_value_usd"]
                delta_equity = current_equity - self.session_start_equity_usd
                pnl_pct_wallet = (delta_equity / self.session_start_equity_usd) * 100.0 if self.session_start_equity_usd else 0.0
                trade_lines.insert(
                    1,
                    f"[cyan]Equity[/] ${current_equity:,.2f} (Δ {delta_equity:+.2f} from start)",
                )
                trade_lines.insert(
                    2,
                    f"[cyan]PnL (wallet)[/] {self._format_percent(pnl_pct_wallet)} (delay-aware)",
                )
        diff_real_sim = aggregate['pnl_sum_pct'] - aggregate.get('pnl_sum_pct_sim', aggregate['pnl_sum_pct'])
        trade_lines.append(f"[cyan]Δ Real−Sim[/] {self._format_percent(diff_real_sim)}")
        if self.execution_manager.real_trading_enabled:
            trade_lines.insert(
                0,
                "[bold red]REAL CAPITAL MODE[/] Wallet connected; fills executed on-chain.",
            )
        active_trades = self.thresholds.active_trades()
        if active_trades:
            for trade in active_trades[:3]:
                status_tag = "[green]ACTIVE[/]" if trade.entry_live_filled else "[yellow]PENDING[/]"
                elapsed = (snapshots[-1].timestamp - trade.entry_time).total_seconds() / 60.0
                unrealised = (
                    (price_for_unreal - (trade.entry_fill_price or trade.entry_price)) / (trade.entry_fill_price or trade.entry_price) * 100.0
                    if (trade.entry_fill_price or trade.entry_price) and price_for_unreal
                    else 0.0
                )
                trade_size = trade.entry_size_sol or self.trade_size_sol
                ref_price = price_for_unreal or last.close_price or 0.0
                position_value = trade_size * ref_price
                if self.execution_manager.real_trading_enabled:
                    if trade.entry_fee_pct is not None:
                        fee_text = f"fee≈{trade.entry_fee_pct:+.3f}%"
                    else:
                        fee_text = f"slip {self._format_percent(trade.entry_slippage_pct or 0.0)}"
                else:
                    fee_side = f"{FEE_PERCENT_PER_SIDE:.2f}%"
                    fee_round = f"{FEE_PERCENT_PER_SIDE * 2:.2f}%"
                    fee_text = (
                        f"slip {self._format_percent(trade.entry_slippage_pct or 0.0)} | "
                        f"fees {fee_side}/side ({fee_round} rt)"
                    )
                if not trade.entry_live_filled:
                    fee_text = f"awaiting fill • retry in {max((trade.next_entry_retry_ts or time.time()) - time.time(), 0.0):.0f}s"
                trade_lines.append(
                    f"{status_tag} {trade.profile_label} #{trade.index} @ {trade.entry_price:.4f} "
                    f"(fill {(trade.entry_fill_price or trade.entry_price):.4f}) | "
                    f"held {elapsed:.1f} min | entry conf {self._colour_confidence(trade.entry_confidence)} | "
                    f"unreal {self._format_percent(unrealised)} | size {trade_size:.3f} SOL (~${position_value:,.2f}) | "
                    f"{fee_text}"
                )
            remaining = len(active_trades) - 3
            if remaining > 0:
                trade_lines.append(f"[dim]+{remaining} additional active trades[/dim]")
        else:
            trade_lines.append("[dim]No open trades.[/dim]")

        meta_lines = [spacing_status]
        buy_min, buy_max, sell_min, sell_max = self.thresholds.threshold_span()
        meta_lines.append(
            f"[magenta]Confidence baseline[/] buy≥{self.buy_threshold:.4f} | sell≥{self.sell_threshold:.4f} "
            f"(range buy {buy_min:.4f}–{buy_max:.4f}, sell {sell_min:.4f}–{sell_max:.4f})"
        )
        meta_lines.append(
            f"[cyan]Next poll target[/] {eta:4.0f}s (candle {boundary:%H:%M} UTC +{int(self.post_close_buffer)}s)"
        )
        wallet_meta = self.execution_manager.wallet_status(
            price_usd=spot_price or last.close_price, force_refresh=False
        )
        meta_lines.append(
            self._format_trade_size_line(
                price_usd=spot_price or last.close_price,
                wallet=wallet_meta,
            )
        )
        if wallet_meta:
            sol_total = wallet_meta.get("sol_total_balance", wallet_meta.get("sol_balance", 0.0) or 0.0)
            sol_native = wallet_meta.get("sol_balance", 0.0) or 0.0
            wsol_balance = wallet_meta.get("wsol_balance", 0.0) or 0.0
            usdc_balance = wallet_meta.get("usdc_balance", 0.0)
            total_value = wallet_meta.get("total_value_usd")
            sol_value = wallet_meta.get("sol_value_usd")
            usdc_value = wallet_meta.get("usdc_value_usd")
            wallet_line = (
                f"[cyan]Wallet[/] {sol_total:.4f} SOL"
                f"{f' (~${sol_value:,.2f})' if sol_value is not None else ''}"
                f" + {usdc_balance:,.2f} USDC"
                f"{f' (~${usdc_value:,.2f})' if usdc_value is not None else ''}"
            )
            # Show native vs wrapped split when meaningful.
            if wsol_balance > 0.0001:
                wallet_line += f" [dim](native {sol_native:.4f} / wSOL {wsol_balance:.4f})[/dim]"
            if total_value is not None:
                wallet_line += f" = ${total_value:,.2f}"
            meta_lines.append(wallet_line)
            if not self.execution_manager.real_trading_enabled:
                meta_lines.append(
                    f"[cyan]Fees[/] {wallet_meta['fees_per_side_pct']:.2f}% per side | "
                    f"{wallet_meta['round_trip_fee_pct']:.2f}% round trip"
                )
        if self.real_mode_threshold_note:
            meta_lines.append(f"[red]Live lock[/] {self.real_mode_threshold_note}")
        if self._startup_guard_active:
            meta_lines.append("[yellow]Startup guard[/] waiting for first new candle before executing trades.")
        meta_lines.append(self._state_descriptor(last))

        chart_lines = self._build_candle_chart_lines(self.latest_price_window)
        experiments_lines = getattr(self, "latest_experiments_lines", [])
        if self.real_mode_threshold_table:
            threshold_lines = self.real_mode_threshold_table
        else:
            threshold_lines = self.latest_threshold_lines or self._render_threshold_lines()

        info: Dict[str, Any] = {
            "processed": True,
            "now": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "stage": self._stage_line(),
            "context": context_line,
            "candle": candle_line,
            "signals": signals_line,
            "events": event_lines,
            "trade_summary": trade_lines,
            "meta": meta_lines,
            "chart_lines": chart_lines,
            "experiments": experiments_lines,
        }
        if threshold_lines:
            info["thresholds"] = threshold_lines
        if self.testflight_lines:
            info["testflight"] = self.testflight_lines.copy()
            self.testflight_lines.clear()
        else:
            info.pop("testflight", None)

        return info

    def _build_wait_info(self, note: str, countdown: Optional[float] = None) -> Dict[str, Any]:
        if self.last_display_info:
            base = copy.deepcopy(self.last_display_info)
        else:
            base = {
                "processed": False,
                "now": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "stage": self._stage_line(),
                "context": "[cyan]Context[/] awaiting initial candle",
                "candle": "[cyan]Candle[/] --",
                "signals": "[cyan]Signals[/] buy conf -- | sell conf --",
                "events": ["[dim]No trade actions yet.[/dim]"],
                "trade_summary": ["[dim]No trades yet.[/dim]"],
                "meta": [],
            }
            base["signals"] = (
                f"[cyan]Signals[/] buy conf -- (needs ≥{self.buy_threshold:.4f}) ‖ "
                f"sell conf -- (needs ≥{self.sell_threshold:.4f}) "
                f"(tp -- | hz -- | exit -- | w {self.sell_tp_weight:.2f}/{self.sell_hazard_weight:.2f})"
            )
        base["processed"] = False
        base["now"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        base["stage"] = self._stage_line()
        poll_seconds = 0.0
        if self.next_poll_ready is not None:
            poll_seconds = max((self.next_poll_ready - datetime.now(timezone.utc)).total_seconds(), 0.0)
            boundary_str = self.next_boundary.strftime("%H:%M") if self.next_boundary else "--"
            target_line = (
                f"[cyan]Poll target[/] {poll_seconds:4.0f}s (candle {boundary_str} UTC +{int(self.post_close_buffer)}s)"
            )
        else:
            target_line = "[cyan]Poll target[/] aligning…"
        countdown_value = poll_seconds if countdown is None else max(countdown, 0.0)
        countdown_text = f"[cyan]Next check in[/] {countdown_value:4.0f}s"
        thresholds_line = (
            f"[magenta]Confidence baseline[/] buy≥{self.buy_threshold:.4f} | sell≥{self.sell_threshold:.4f} "
            f"(tp {self.sell_tp_weight:.2f} | hz {self.sell_hazard_weight:.2f})"
        )
        buy_min, buy_max, sell_min, sell_max = self.thresholds.threshold_span()
        range_line = (
            f"[magenta]Range[/] buy {buy_min:.4f}–{buy_max:.4f} | sell {sell_min:.4f}–{sell_max:.4f}"
        )
        state_line = self._state_descriptor(self.last_snapshot)
        if self.next_boundary:
            self._set_stage(
                f"Waiting for {self.args.granularity//60 if self.args.granularity else 15}m close at "
                f"{self.next_boundary:%H:%M:%S} UTC (+{int(self.post_close_buffer)}s buffer)",
                log=False,
            )
        spot_price = self.execution_manager.spot_price_usd(
            price_hint=(self.last_snapshot.close_price if self.last_snapshot else None)
        )
        wallet_meta = self.execution_manager.wallet_status(
            price_usd=spot_price or (self.last_snapshot.close_price if self.last_snapshot else None),
            force_refresh=self.execution_manager._wallet_cache_dirty,
        )
        trade_size_line = self._format_trade_size_line(
            price_usd=spot_price or (self.last_snapshot.close_price if self.last_snapshot else None),
            wallet=wallet_meta,
        )
        meta_lines = [
            self.last_spacing_status,
            thresholds_line,
            range_line,
            target_line,
            countdown_text,
            note,
            state_line,
            trade_size_line,
        ]
        if wallet_meta:
            sol_total = wallet_meta.get("sol_total_balance", wallet_meta.get("sol_balance", 0.0) or 0.0)
            sol_native = wallet_meta.get("sol_balance", 0.0) or 0.0
            wsol_balance = wallet_meta.get("wsol_balance", 0.0) or 0.0
            usdc_balance = wallet_meta.get("usdc_balance", 0.0)
            total_value = wallet_meta.get("total_value_usd")
            sol_value = wallet_meta.get("sol_value_usd")
            usdc_value = wallet_meta.get("usdc_value_usd")
            wallet_line = (
                f"[cyan]Wallet[/] {sol_total:.4f} SOL"
                f"{f' (~${sol_value:,.2f})' if sol_value is not None else ''}"
                f" + {usdc_balance:,.2f} USDC"
                f"{f' (~${usdc_value:,.2f})' if usdc_value is not None else ''}"
            )
            if wsol_balance > 0.0001:
                wallet_line += f" [dim](native {sol_native:.4f} / wSOL {wsol_balance:.4f})[/dim]"
            if total_value is not None:
                wallet_line += f" = ${total_value:,.2f}"
            meta_lines.append(wallet_line)
            if not self.execution_manager.real_trading_enabled:
                meta_lines.append(
                    f"[cyan]Fees[/] {wallet_meta['fees_per_side_pct']:.2f}% per side | "
                    f"{wallet_meta['round_trip_fee_pct']:.2f}% round trip"
                )
        if self.testflight_lines:
            base["testflight"] = self.testflight_lines.copy()
            self.testflight_lines.clear()
        else:
            base.pop("testflight", None)
        base["meta"] = meta_lines
        if self.latest_threshold_lines:
            base["thresholds"] = self.latest_threshold_lines.copy()
        if self.adaptive_status_lines:
            base["adaptive"] = self.adaptive_status_lines.copy()
        return base

    def _sleep_with_updates(self, duration: float, dashboard: TerminalDashboard) -> None:
        remaining = float(max(duration, 0.0))
        while remaining > 0 and not self.stop_requested:
            dashboard.update(self._build_wait_info("[dim]Monitoring…[/dim]", countdown=remaining))
            self.execution_manager.retry_pending_orders()
            now = datetime.now(timezone.utc)
            if self.next_poll_ready and now >= self.next_poll_ready:
                step = min(self.post_close_poll, remaining)
            else:
                step = min(max(5.0, self.post_close_poll), remaining)
            time.sleep(step)
            remaining -= step

    def _format_signal_line(self, snapshot: SignalSnapshot) -> str:
        buy_conf = self._colour_confidence(snapshot.buy_confidence)
        sell_conf = self._colour_confidence(snapshot.sell_confidence, is_sell=True)
        buy_met = snapshot.buy_confidence >= self.buy_threshold
        sell_met = snapshot.sell_confidence >= self.sell_threshold
        buy_status = colour("triggered", GREEN) if buy_met else colour("waiting", YELLOW)
        sell_status = colour("triggered", RED) if sell_met else colour("idle", YELLOW)
        meta = snapshot.metadata or {}
        tp_prob = float(meta.get("sell_tp_prob", snapshot.sell_confidence))
        hz_prob = float(meta.get("sell_hazard_prob", 0.0))
        combined_prob = float(meta.get("sell_combined_prob", snapshot.sell_confidence))
        weight_str = f"w {self.sell_tp_weight:.2f}/{self.sell_hazard_weight:.2f}"
        return (
            "[cyan]Signals[/] "
            f"buy conf {buy_conf} (needs ≥{self.buy_threshold:.4f} → {buy_status}) ‖ "
            f"sell conf {sell_conf} (needs ≥{self.sell_threshold:.4f} → {sell_status}) "
            f"(tp {tp_prob:.3f} | hz {hz_prob:.3f} | exit {combined_prob:.3f} | {weight_str})"
        )

    def _format_testflight_lines(self, report: Dict[str, Any]) -> List[str]:
        if not report:
            return []
        summary = report.get("summary", {})
        start_ts = report.get("start")
        end_ts = report.get("end")
        timeframe = ""
        if isinstance(start_ts, datetime) and isinstance(end_ts, datetime):
            timeframe = (
                f"{start_ts:%Y-%m-%d %H:%M} → {end_ts:%Y-%m-%d %H:%M}"
            )
        lines: List[str] = []
        if timeframe:
            lines.append(
                f"[yellow]Testflight[/] {timeframe} ({report.get('candles', 0)} candles)"
            )
        else:
            lines.append(f"[yellow]Testflight[/] {report.get('candles', 0)} candles")

        trades_total = summary.get("trades_total", 0)
        trades_closed = summary.get("trades_closed", 0)
        trades_open = summary.get("trades_open", 0)
        pnl = summary.get("pnl_sum_pct", 0.0)
        lines.append(
            f"[cyan]Trades[/] total {trades_total} (closed {trades_closed} / open {trades_open}) | "
            f"PnL {self._format_percent(pnl)}"
        )

        wins = summary.get("wins", 0)
        losses = summary.get("losses", 0)
        duration = report.get("duration_seconds", 0.0)
        lines.append(
            f"[cyan]Wins[/] {wins} | [cyan]Losses[/] {losses} | "
            f"[cyan]Runtime[/] {duration:.1f}s"
        )
        return lines

    def _colour_confidence(self, value: float, *, is_sell: bool = False) -> str:
        if value >= 0.75:
            code = RED if is_sell else GREEN
        elif value >= 0.5:
            code = YELLOW
        else:
            code = GRAY
        return colour(f"{value:.3f}", code)

    def _format_percent(self, value: float) -> str:
        if value > 0:
            code = GREEN
        elif value < 0:
            code = RED
        else:
            code = YELLOW
        return colour(f"{value:.3f}%", code)

    def _format_trade_size_line(
        self,
        price_usd: Optional[float] = None,
        wallet: Optional[Dict[str, Any]] = None,
    ) -> str:
        profile_size_lines: List[str] = []
        equity_usd = (wallet or {}).get("total_value_usd")
        trade_size_usdc = getattr(self.execution_manager, "trade_size_usdc", None)

        def _pct_text(raw: float) -> Tuple[str, Optional[float], Optional[float]]:
            frac = self.execution_manager.compound_fraction(raw)
            pct = max(min(frac, 1.0), 0.0) * 100.0
            approx_usd = (pct / 100.0) * equity_usd if equity_usd is not None else None
            approx_sol = (approx_usd / price_usd) if (approx_usd is not None and price_usd) else None
            return f"{pct:.1f}% equity", approx_usd, approx_sol

        for cfg in self.thresholds.profiles():
            raw = cfg.trade_size_sol
            if raw is None:
                continue
            if self.compound_sizing and self.execution_manager.real_trading_enabled:
                pct_text, approx_usd, approx_sol = _pct_text(raw)
                detail = pct_text
                if approx_sol is not None:
                    detail += f" (~{approx_sol:.3f} SOL"
                    if approx_usd is not None:
                        detail += f" ≈ ${approx_usd:,.2f}"
                    detail += ")"
                profile_size_lines.append(f"{cfg.identifier}={detail}")
            elif trade_size_usdc is not None:
                profile_size_lines.append(
                    f"{cfg.identifier}=${trade_size_usdc:,.2f} USDC/entry"
                )
            else:
                detail = f"{raw:.3f} SOL"
                if price_usd:
                    detail += f" (~${raw * price_usd:,.2f})"
                profile_size_lines.append(f"{cfg.identifier}={detail}")

        if profile_size_lines:
            trade_size_line = f"[cyan]Trade size[/] {' | '.join(profile_size_lines)}"
        else:
            if self.compound_sizing and self.execution_manager.real_trading_enabled:
                pct_text, approx_usd, approx_sol = _pct_text(self.trade_size_sol)
                trade_size_line = f"[cyan]Trade size[/] {pct_text}"
                if approx_sol is not None:
                    trade_size_line += f" (~{approx_sol:.3f} SOL"
                    if approx_usd is not None:
                        trade_size_line += f" ≈ ${approx_usd:,.2f}"
                    trade_size_line += ")"
                trade_size_line += " (excl SOL reserve, recomputed each entry)"
            elif trade_size_usdc is not None:
                trade_size_line = f"[cyan]Trade size[/] ${trade_size_usdc:,.2f} USDC per entry"
                if price_usd:
                    sol_equiv = trade_size_usdc / price_usd
                    trade_size_line += f" (~{sol_equiv:.3f} SOL)"
            else:
                trade_size_line = f"[cyan]Trade size[/] {self.trade_size_sol:.3f} SOL"
                if price_usd is not None:
                    trade_size_line += f" (~${self.trade_size_sol * price_usd:,.2f})"
        if self.compound_sizing and not self.execution_manager.real_trading_enabled:
            trade_size_line += " [dim](paper mode: compound flag ignored for sizing)[/dim]"
        if self.execution_manager.real_trading_enabled:
            trade_size_line += " [bold red]LIVE[/bold red]"
        return trade_size_line

    def _state_descriptor(self, last: Optional[SignalSnapshot]) -> str:
        active = self.thresholds.active_trades()
        if active:
            return f"{colour('IN TRADE', GREEN)} monitoring {len(active)} profile(s)"
        if last is None:
            return f"{colour('WAITING', YELLOW)} awaiting initial candle"
        margin = last.buy_confidence - self.buy_threshold
        if margin >= 0:
            return f"{colour('ENTRY READY', GREEN)} buy confidence ≥ trigger"
        return f"{colour('WAITING', YELLOW)} buy confidence below trigger"

    def launch_viewer(self) -> None:
        if self.latest_price_window is None or self.latest_feature_window is None:
            LOGGER.warning("No data available for viewer.")
            return

        markers_df = self.thresholds.markers_dataframe()

        from analyze import launch_pygame_viewer  # pylint: disable=import-outside-toplevel

        legend = [
            "Candles depict raw 15 m SOL-USD price action.",
            "Green triangles: buy entries; Red triangles: sell exits.",
            "Dashed connectors illustrate trade-duration linking between markers.",
        ]

        LOGGER.info("Launching pygame viewer with %s candles and %s markers.", len(self.latest_price_window), len(markers_df))
        launch_pygame_viewer(
            self.latest_price_window.reset_index(drop=True),
            self.latest_feature_window.reset_index(drop=True),
            legend,
            markers_df,
        )


# --------------------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------------------


def resolve_thresholds(
    buy_override: Optional[float],
    sell_override: Optional[float],
    path_override: Optional[Path],
) -> Tuple[float, float]:
    def _safe_threshold(label: str, candidate: Optional[float], stats: Optional[Dict[str, Any]], source: str) -> Optional[float]:
        if candidate is None:
            return None
        try:
            value = float(candidate)
        except (TypeError, ValueError):
            LOGGER.warning("Ignoring %s threshold from %s (non-numeric: %r)", label.lower(), source, candidate)
            return None
        if not math.isfinite(value):
            LOGGER.warning("Ignoring %s threshold from %s (non-finite: %.6f)", label.lower(), source, value)
            return None
        if stats:
            max_val = stats.get("max")
            min_val = stats.get("min")
            eps = 1e-6
            if max_val is not None and value > float(max_val) + eps:
                LOGGER.warning(
                    "%s threshold %.4f from %s exceeds observed max confidence %.4f; discarding.",
                    label,
                    value,
                    source,
                    float(max_val),
                )
                return None
            if min_val is not None and value < float(min_val) - eps:
                LOGGER.warning(
                    "%s threshold %.4f from %s falls below observed min confidence %.4f; discarding.",
                    label,
                    value,
                    source,
                    float(min_val),
                )
                return None
        return value

    def _fallback(label: str, stats: Optional[Dict[str, Any]]) -> Optional[float]:
        if not stats:
            return None
        key = "p820" if label == "Buy" else "p900"
        # stored quantiles use thousandth formatting; gracefully handle missing keys
        return stats.get(key) or stats.get("median") or stats.get("mean")

    if buy_override is not None and sell_override is not None:
        return float(buy_override), float(sell_override)

    paths: List[Path] = []
    if path_override:
        paths.append(Path(path_override))
    default_json = Path("buy_sell_combined_evaluation.json")
    if default_json.exists():
        paths.append(default_json)

    for path in paths:
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            LOGGER.warning("Failed to parse %s", path)
            continue
        stats = data.get("confidence_summary") or {}
        thresholds = data.get("thresholds") or {}
        best = data.get("best") or {}

        buy_candidate = thresholds.get("buy", best.get("buy_threshold"))
        sell_candidate = thresholds.get("sell", best.get("sell_threshold"))
        buy_stats = stats.get("buy") if isinstance(stats, dict) else None
        sell_stats = stats.get("sell") if isinstance(stats, dict) else None

        buy_value = _safe_threshold("Buy", buy_candidate, buy_stats, str(path))
        sell_value = _safe_threshold("Sell", sell_candidate, sell_stats, str(path))

        if buy_value is not None and sell_value is not None:
            LOGGER.info("Loaded thresholds from %s", path)
            return buy_value, sell_value

        # Fall back to quantile defaults stored in the report if available.
        buy_fallback = _fallback("Buy", buy_stats)
        sell_fallback = _fallback("Sell", sell_stats)
        if buy_fallback is not None and sell_fallback is not None:
            LOGGER.warning(
                "Using fallback confidence quantiles from %s → buy≥%.4f | sell≥%.4f",
                path,
                float(buy_fallback),
                float(sell_fallback),
            )
            return float(buy_fallback), float(sell_fallback)

    LOGGER.warning("Falling back to neutral thresholds (0.0) – consider providing overrides.")
    return 0.0, 0.0


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time Coinbase scorer for 15m SOL buy/sell models.")
    parser.add_argument("--device", default=None, help="Torch device (default: auto)")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for inference (kept for compatibility with evaluation helpers).",
    )
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=None,
        help="Deprecated: legacy sleep duration; retained for CLI compatibility (ignored).",
    )
    parser.add_argument(
        "--idle-wait-seconds",
        type=float,
        default=None,
        help="Deprecated: legacy idle sleep duration; retained for CLI compatibility (ignored).",
    )
    parser.add_argument(
        "--retry-checks",
        type=int,
        default=None,
        help="Deprecated: legacy retry counter; retained for CLI compatibility (ignored).",
    )
    parser.add_argument(
        "--product",
        default=COINBASE_PRODUCT_DEFAULT,
        help="Coinbase product symbol to monitor (default: SOL-USD).",
    )
    parser.add_argument(
        "--granularity",
        type=int,
        default=COINBASE_GRANULARITY,
        help="Candle granularity in seconds (default: 900 = 15 minutes).",
    )
    parser.add_argument(
        "--history-multiplier",
        type=int,
        default=None,
        help="Multiply the model context length by this value to determine how many candles to request each poll (default: 4×).",
    )
    parser.add_argument(
        "--min-candles",
        type=int,
        default=None,
        help="Override the absolute minimum number of candles fetched each poll (takes precedence over --history-multiplier).",
    )
    parser.add_argument(
        "--max-hold-minutes",
        type=int,
        default=None,
        help="Force close any open trade after this many minutes even if the sell model has not triggered.",
    )
    parser.add_argument(
        "--buy-threshold",
        type=float,
        default=None,
        help="Override the buy confidence threshold used for live entries (0-1 range).",
    )
    parser.add_argument(
        "--sell-threshold",
        type=float,
        default=None,
        help="Override the sell confidence threshold used for exits (0-1 range).",
    )
    parser.add_argument(
        "--sell-tp-weight",
        type=float,
        default=0.0,
        help="Blend weight for the take-profit head in SELL confidence (default: 0.0).",
    )
    parser.add_argument(
        "--sell-hazard-weight",
        type=float,
        default=1.0,
        help="Blend weight for the hazard head in SELL confidence (default: 1.0).",
    )
    parser.add_argument(
        "--thresholds-path",
        type=Path,
        default=None,
        help="Path to a buy/sell evaluation JSON file that stores the default thresholds.",
    )
    parser.add_argument(
        "--threshold-pairs",
        type=str,
        default=None,
        help="Seed multiple threshold pairs (comma separated buy:sell or path to JSON/CSV).",
    )
    parser.add_argument(
        "--threshold-variant-count",
        type=int,
        default=None,
        help="Concurrent threshold variants maintained around the baseline (default: 100).",
    )
    parser.add_argument(
        "--threshold-variant-delta",
        type=float,
        default=None,
        help="Fractional delta for symmetric threshold perturbations, e.g. 0.05 ⇒ ±5%% (default: 0.05).",
    )
    parser.add_argument(
        "--dynamic-thresholds",
        action="store_true",
        help="Recompute best thresholds each candle and refresh variants automatically.",
    )
    parser.add_argument(
        "--adaptive-lookback",
        type=int,
        default=ADAPTIVE_DEFAULT_LOOKBACK,
        help=(
            "Number of recent closed candles retained for adaptive threshold search"
            f" (default: {ADAPTIVE_DEFAULT_LOOKBACK})."
        ),
    )
    parser.add_argument(
        "--adaptive-refresh",
        type=int,
        default=ADAPTIVE_DEFAULT_REFRESH,
        help=(
            "Closed candles between adaptive recalibration attempts"
            f" (default: {ADAPTIVE_DEFAULT_REFRESH})."
        ),
    )
    parser.add_argument(
        "--adaptive-min-trades",
        type=int,
        default=ADAPTIVE_MIN_TRADES,
        help=(
            "Minimum trades required inside the adaptive lookback window before applying"
            " a candidate threshold pair (default: 25)."
        ),
    )
    parser.add_argument(
        "--adaptive-thresholds",
        dest="adaptive_thresholds",
        action="store_true",
        help="Enable the rolling adaptive threshold logic (static thresholds are the default).",
    )
    parser.add_argument(
        "--no-adaptive-thresholds",
        dest="adaptive_thresholds",
        action="store_false",
        help="Explicitly disable the rolling adaptive threshold logic.",
    )
    parser.set_defaults(adaptive_thresholds=False)
    parser.add_argument(
        "--offline-candles",
        type=Path,
        default=None,
        help="Load candles from a local parquet/csv file instead of querying Coinbase.",
    )
    parser.add_argument(
        "--skip-testflight",
        action="store_true",
        help="Skip the startup unseen inference warm-up.",
    )
    parser.add_argument(
        "--pygame",
        action="store_true",
        help="Open the analyze.py pygame viewer after processing (auto-enables --oneshot).",
    )
    parser.add_argument(
        "--catchup",
        action="store_true",
        help="On startup, process backlog candles sequentially until caught up to the most recent close.",
    )
    parser.add_argument(
        "--oneshot",
        action="store_true",
        help="Process the most recent closed candle(s) once and exit instead of running as a loop.",
    )
    parser.add_argument(
        "--private-key",
        type=str,
        default=None,
        help="Base58-encoded Solana private key for live Jupiter execution (handle with extreme care).",
    )
    parser.add_argument(
        "--stop-loss-percent",
        type=float,
        default=None,
        help="Manual stop-loss drawdown percentage to honour for live trades (e.g. 20 = stop at -20%%).",
    )
    parser.add_argument(
        "--swap-retry-seconds",
        type=float,
        default=300.0,
        help="Maximum seconds to keep retrying on-chain fills before falling back to a simulated fill (default: 300).",
    )
    parser.add_argument(
        "--manual-stoploss-confirm",
        action="store_true",
        help="Skip interactive confirmation of the provided stop-loss percentage (headless mode).",
    )
    parser.add_argument(
        "--test-unloaded",
        action="store_true",
        help="Force rebuild/unload of models after each threshold mutation during testing.",
    )
    parser.add_argument(
        "--jupiter-url",
        type=str,
        default="https://api.jup.ag",
        help="Base Jupiter host (omit path; client appends /swap/v1 automatically).",
    )
    parser.add_argument(
        "--jup-api-key",
        type=str,
        default=None,
        help="Jupiter Ultra API key (required for Ultra order/execute).",
    )
    parser.add_argument(
        "--solana-rpc",
        type=str,
        default="https://api.mainnet-beta.solana.com",
        help="Solana RPC endpoint for signing/broadcasting live transactions.",
    )
    parser.add_argument(
        "--trade-size-sol",
        type=float,
        default=1.0,
        help="Nominal SOL size per live trade when executing with a hot wallet.",
    )
    parser.add_argument(
        "--compound",
        action="store_true",
        help="Interpret --trade-size-sol (and any --profile-sizes-sol values) as a percentage of live portfolio equity (USDC + SOL mark-to-market, after SOL reserve), converted to SOL at entry price.",
    )
    parser.add_argument(
        "--profile-sizes-sol",
        type=str,
        default=None,
        help="Comma-separated sizes (in order) for live threshold profiles; with --compound these are equity percentages (e.g. 3 or 0.3 = 30%%), otherwise fixed SOL sizes.",
    )
    parser.add_argument(
        "--trade-size-usdc",
        type=float,
        default=None,
        help="Optional USDC budget per live entry; when set, entries spend this USDC amount (ExactIn) before buying SOL.",
    )
    parser.add_argument(
        "--slippage-bps",
        type=float,
        default=50.0,
        help="Slippage tolerance in basis points for Jupiter swaps (default 50 bps).",
    )
    parser.add_argument(
        "--allow-multi-profile-live",
        action="store_true",
        help="Permit multiple threshold variants while live trading (default: disabled; only primary profile executes).",
    )
    parser.add_argument(
        "--log-root",
        type=Path,
        default=None,
        help="Directory to place trading session logs (default: alongside trading.py).",
    )
    parser.add_argument(
        "--post-close-buffer",
        type=float,
        default=60.0,
        help="Seconds to wait after the candle boundary before polling for the closed bar (default: 60).",
    )
    parser.add_argument(
        "--post-close-poll",
        type=float,
        default=1.0,
        help="Polling cadence in seconds once the buffer has elapsed and data is pending (default: 1).",
    )
    parser.add_argument("--log-level", default="WARNING", help="Logging level (DEBUG, INFO, WARNING, ...).")
    parser.add_argument("--multi-pass", action="store_true", help="Enable multi‑pass experiment mode: load multiple model copies, test varied thresholds, and serve JSON.")
    parser.add_argument("--server-port", type=int, default=8765, help="HTTP status server port for multi‑pass JSON.")
    parser.add_argument("--target-utilization", type=float, default=0.8, help="Target GPU/RAM utilization fraction for concurrency probe.")
    parser.add_argument("--max-passes", type=int, default=9, help="Hard cap on number of model copies to evaluate.")
    parser.add_argument("--random-perturb", type=float, default=0.15, help="Amplitude for random threshold perturbation around baseline.")
    parser.add_argument("--concurrency", type=int, default=None, help="Override the automatically estimated concurrency.")
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s.%(msecs)03d %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def display_testflight_report(report: Dict[str, Any]) -> None:
    if not report:
        return

    summary = report.get("summary", {})
    start = report.get("start")
    end = report.get("end")
    if isinstance(start, datetime) and isinstance(end, datetime):
        timeframe = f"{start:%Y-%m-%d %H:%M} → {end:%Y-%m-%d %H:%M}"
    else:
        timeframe = "--"

    metrics = Table.grid(padding=(0, 2))
    metrics.add_column(style="cyan", justify="left")
    metrics.add_column(style="white", justify="left")
    metrics.add_row("Candles", str(report.get("candles", 0)))
    metrics.add_row("Snapshots", str(report.get("snapshots", 0)))
    metrics.add_row("Timeframe", timeframe)
    thresholds = report.get("thresholds", {})
    if thresholds:
        metrics.add_row(
            "Thresholds",
            f"buy ≥{thresholds.get('buy', 0.0):.4f} | sell ≥{thresholds.get('sell', 0.0):.4f}",
        )
    trades_total = summary.get("trades_total", 0)
    trades_closed = summary.get("trades_closed", 0)
    trades_open = summary.get("trades_open", 0)
    metrics.add_row("Trades", f"{trades_total} (closed {trades_closed} / open {trades_open})")
    pnl = summary.get("pnl_sum_pct", 0.0)
    metrics.add_row("PnL (net %)", f"{pnl:.3f}")
    wins = summary.get("wins", 0)
    losses = summary.get("losses", 0)
    metrics.add_row("Wins / Losses", f"{wins} / {losses}")
    runtime = report.get("duration_seconds", 0.0)
    metrics.add_row("Runtime", f"{runtime:.2f}s")

    events = report.get("events", [])
    event_panel = None
    if events:
        event_table = Table.grid(padding=(0, 1))
        event_table.add_column(justify="left")
        sample = events[-3:]
        for entry in sample:
            ts = entry.get("timestamp")
            ts_str = ts.strftime("%Y-%m-%d %H:%M") if isinstance(ts, datetime) else "--"
            message = entry.get("message", "")
            reason = entry.get("reason")
            if reason:
                event_table.add_row(f"{ts_str} — {message} ({reason})")
            else:
                event_table.add_row(f"{ts_str} — {message}")
        event_panel = Panel(event_table, title="Recent Signals", border_style="green")

    segments = [metrics]
    if event_panel is not None:
        segments.append(event_panel)
    console.print(
        Panel(Group(*segments), title="Startup Testflight", border_style="yellow")
    )

def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    configure_logging(args.log_level)

    compact_startup = logging.getLogger().getEffectiveLevel() > logging.INFO
    spinner = StartupSpinner(enabled=compact_startup)
    # Enter alternate screen immediately to keep the spinner/logs from stacking.
    console.set_alt_screen(True)
    spinner.start(colour("Loading trading session — models, thresholds, wallet", CYAN))

    session = None
    shutdown_performed = False

    def _perform_shutdown(reason: str, spinner_message: Optional[str] = None) -> None:
        nonlocal shutdown_performed
        if shutdown_performed:
            return
        shutdown_performed = True
        try:
            spinner.stop(spinner_message, success=False)
        except Exception:  # noqa: BLE001
            pass
        if session is None:
            return
        session.request_stop()
        thresholds = getattr(session, "thresholds", None)
        open_trades = len(thresholds.active_trades()) if thresholds else 0
        sig: Optional[str] = None
        fill_price: Optional[float] = None
        exec_mgr = getattr(session, "execution_manager", None)
        try:
            if exec_mgr and getattr(exec_mgr, "real_trading_enabled", False) and open_trades:
                liq_spinner = StartupSpinner(enabled=True, stream=sys.stdout)
                liq_spinner.start("Emergency liquidation in progress…")
                sig, fill_price = session.emergency_liquidate(reserve_usd=10.0)
                liq_spinner.stop("Emergency liquidation complete", success=True)
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Emergency liquidation during shutdown failed: %s", exc)
        try:
            forced = session.force_close_open_trades(
                exit_price=fill_price,
                exit_tx=sig,
                reason=reason,
            )
            if forced:
                LOGGER.warning("Forced exit recorded for %d open trades during %s.", forced, reason)
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Force-close during shutdown failed: %s", exc)

    try:
        # Silence noisy stdout prints (e.g., model architecture banners) while spinner is active.
        with _StdoutSilencer(enabled=compact_startup):
            spinner.update(colour("Loading models (buy/sell)…", CYAN))
            session = LiveTradingSession(args, status_cb=spinner.update)

        def _log_startup_summary() -> None:
            wallet = session.execution_manager.wallet_status(force_refresh=True)
            total_val = wallet.get("total_value_usd") if wallet else None
            sol_val = wallet.get("sol_value_usd") if wallet else None
            usdc_val = wallet.get("usdc_value_usd") if wallet else None
            wallet_str = (
                f"${total_val:,.2f} (SOL ${sol_val:,.2f}, USDC ${usdc_val:,.2f})"
                if total_val is not None and sol_val is not None and usdc_val is not None
                else "unavailable"
            )
            LOGGER.info(
                colour(
                    "Startup: device=%s | granularity=%ss | context=auto | thresholds buy>=%.4f sell>=%.4f | wallet %s | logdir=%s",
                    CYAN,
                ),
                args.device,
                getattr(args, "granularity", None),
                session.buy_threshold,
                session.sell_threshold,
                wallet_str,
                session.session_root,
            )

        _log_startup_summary()

        if not session.skip_testflight:
            spinner.update(colour("Running startup testflight…", YELLOW))
            try:
                LOGGER.info("Starting startup testflight using context_len=%s", session.context_len)
                report = session.run_testflight()
            except Exception as exc:  # noqa: BLE001
                spinner.update("Startup testflight failed; continuing…")
                LOGGER.exception("Startup testflight failed: %s", exc)
                session.testflight_report = None
                session.testflight_lines = [f"[red]Testflight failed[/] {exc}"]
                console.print(Panel(f"Startup testflight failed: {exc}", border_style="red"))
            else:
                spinner.update("Startup testflight complete.")
                session.testflight_report = report
                session.testflight_lines = session._format_testflight_lines(report)
                display_testflight_report(report)
        else:
            spinner.update(colour("Skipping startup testflight…", YELLOW))
            session.testflight_report = None
            if session.prefer_offline:
                note = "[yellow]Testflight skipped (offline candles).[/]"
            else:
                note = "[yellow]Testflight skipped by user request.[/]"
            session.testflight_lines = [note]

        if getattr(args, "multi_pass", False):
            spinner.update(colour("Launching multi-pass experiments…", CYAN))
            try:
                session.run_multipass()
            except Exception as exc:  # noqa: BLE001
                spinner.update("Multi-pass failed; continuing…")
                LOGGER.exception("Multi‑pass phase failed: %s", exc)
                with session._experiments_lock:
                    session._experiments_state["status"] = "error"
                    session._experiments_state["error"] = str(exc)
                    session._experiments_state["updated"] = datetime.now(timezone.utc).isoformat()

        spinner.stop(colour("Startup complete — launching dashboard", GREEN), success=True)
        # Emit concise run-state snapshot before the TUI takes over (INFO to reduce noise).
        LOGGER.info(
            "Startup snapshot → product=%s granularity=%ss history_len=%d padding=%d context=%d feature_dim=%d "
            "thresholds buy>=%.4f sell>=%.4f profiles=%d post_close_buffer=%ds",
            getattr(args, "product", COINBASE_PRODUCT_DEFAULT),
            getattr(args, "granularity", COINBASE_GRANULARITY),
            session.history_length,
            session.padding,
            session.context_len,
            session.feature_dim,
            session.buy_threshold,
            session.sell_threshold,
            session.thresholds.count() if hasattr(session, "thresholds") else 0,
            int(session.post_close_buffer),
        )
        if session.session_start_equity_usd is not None:
            LOGGER.info(
                "Starting wallet snapshot: equity=$%.2f (captured pre-dashboard)",
                session.session_start_equity_usd,
            )
    except BaseException:
        _perform_shutdown("startup_failure", spinner_message="Startup failed")
        raise
    try:
        with TerminalDashboard() as dashboard:
            session.run(dashboard)
    except KeyboardInterrupt:
        LOGGER.warning("Keyboard interrupt received — requesting shutdown and liquidating SOL holdings.")
        _perform_shutdown("shutdown_interrupt")
        LOGGER.warning("Shutdown complete.")
    except BaseException:
        LOGGER.exception("Fatal error encountered; performing emergency shutdown.")
        _perform_shutdown("shutdown_error")
        raise
    finally:
        if session is not None and not shutdown_performed:
            _perform_shutdown("shutdown_flush")
        if session is not None:
            session.emit_oneshot_feature_dump()


if __name__ == "__main__":
    main(sys.argv[1:])
