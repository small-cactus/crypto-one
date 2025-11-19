#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from rich.console import Console
from rich.table import Table
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


# NOTE: Designed for streaming over very large CSVs. Avoids loading entire file.


@dataclass
class TokenAggregate:
    """Per-token aggregation to enable token-level insights."""
    trade_count: int = 0
    sum_pnl: float = 0.0
    sum_roi: float = 0.0
    wins: int = 0
    losses: int = 0


@dataclass
class Aggregates:
    total_trades: int = 0

    # time/hold
    sum_hold_slots: float = 0.0
    sum_hold_seconds: float = 0.0
    min_hold_slots: Optional[int] = None
    max_hold_slots: Optional[int] = None

    # roi
    sum_roi: float = 0.0
    min_roi: Optional[float] = None
    max_roi: Optional[float] = None

    # absolute PnL in quote units
    sum_profit_abs_pos: float = 0.0
    count_profit_pos: int = 0
    sum_profit_abs_neg: float = 0.0  # store absolute value for negatives
    count_profit_neg: int = 0
    max_abs_profit: Optional[float] = None
    min_abs_profit: Optional[float] = None

    # roi split
    sum_roi_pos: float = 0.0
    count_roi_pos: int = 0
    sum_roi_neg: float = 0.0
    count_roi_neg: int = 0

    # optional winsorized sums (only populated if caps provided)
    sum_roi_wins: float = 0.0
    sum_profit_abs_pos_wins: float = 0.0
    sum_profit_abs_neg_wins: float = 0.0

    # per-token (mint) aggregates
    per_mint: Dict[str, TokenAggregate] = field(default_factory=dict)

    # filtered aggregates (exclude extreme positive ROI above threshold and long holds)
    sum_roi_filtered: float = 0.0
    count_roi_filtered: int = 0
    min_roi_filtered: Optional[float] = None
    max_roi_filtered: Optional[float] = None

    sum_profit_abs_pos_filtered: float = 0.0
    count_profit_pos_filtered: int = 0
    sum_profit_abs_neg_filtered: float = 0.0
    count_profit_neg_filtered: int = 0
    min_abs_profit_filtered: Optional[float] = None
    max_abs_profit_filtered: Optional[float] = None
    
    # filtered winsorized aggregates
    sum_roi_wins_filtered: float = 0.0
    sum_profit_abs_pos_wins_filtered: float = 0.0
    sum_profit_abs_neg_wins_filtered: float = 0.0

    # hold time filtering stats
    excluded_long_holds: int = 0

    # filtered hold metrics
    sum_hold_slots_filtered: float = 0.0
    sum_hold_seconds_filtered: float = 0.0
    min_hold_slots_filtered: Optional[float] = None
    max_hold_slots_filtered: Optional[float] = None

    # per-token filtered aggregates
    per_mint_filtered: Dict[str, TokenAggregate] = field(default_factory=dict)

    # timing insights for filtered trades around ROI thresholds
    hold_win3_slots_sum_filtered: float = 0.0
    hold_win3_seconds_sum_filtered: float = 0.0
    hold_win3_count_filtered: int = 0
    hold_loss3_slots_sum_filtered: float = 0.0
    hold_loss3_seconds_sum_filtered: float = 0.0
    hold_loss3_count_filtered: int = 0

    # pnl insights for filtered trades around ROI thresholds
    sum_profit_pos_win3_filtered: float = 0.0
    count_profit_pos_win3_filtered: int = 0
    sum_profit_abs_neg_loss3_filtered: float = 0.0
    count_profit_neg_loss3_filtered: int = 0

    # roi insights for filtered trades around ROI thresholds
    sum_roi_win3_filtered: float = 0.0
    count_roi_win3_filtered: int = 0
    sum_roi_loss3_filtered: float = 0.0
    count_roi_loss3_filtered: int = 0


def parse_float(value: str) -> Optional[float]:
    if value is None:
        return None
    v = value.strip()
    if not v or v == "\\N":
        return None
    try:
        return float(v)
    except Exception:
        return None


def parse_int(value: str) -> Optional[int]:
    if value is None:
        return None
    v = value.strip()
    if not v or v == "\\N":
        return None
    try:
        # some columns may be floats that represent ints
        if "." in v or "e" in v or "E" in v:
            f = float(v)
            if math.isnan(f) or math.isinf(f):
                return None
            return int(f)
        return int(v)
    except Exception:
        try:
            f = float(v)
            if math.isnan(f) or math.isinf(f):
                return None
            return int(f)
        except Exception:
            return None


def update_min(current: Optional[float], value: float) -> float:
    return value if current is None or value < current else current


def update_max(current: Optional[float], value: float) -> float:
    return value if current is None or value > current else current


def format_seconds(seconds: float) -> Tuple[str, str]:
    # Return a pair (largest_unit_label, formatted_value)
    if seconds >= 3600:
        hours = seconds / 3600.0
        return ("hours", f"{hours:.2f}")
    if seconds >= 60:
        minutes = seconds / 60.0
        return ("minutes", f"{minutes:.2f}")
    return ("seconds", f"{seconds:.2f}")


def analyze_stream(
    csv_path: str,
    delimiter: str = ",",
    quotechar: str = '"',
    limit: Optional[int] = None,
    show_progress: bool = True,
    progress_every_seconds: float = 5.0,
    roi_cap: Optional[float] = None,
    pnl_cap: Optional[float] = None,
    exclude_roi_above: Optional[float] = 5.0,
    exclude_hold_above_minutes: Optional[float] = 15.0,
) -> Aggregates:
    """Stream over matched_trades.csv and compute aggregate stats.

    Parameters
    - csv_path: path to trades CSV.
    - delimiter/quotechar: CSV parsing options.
    - limit: optional max number of trades to process.
    - show_progress: print periodic progress to stderr.
    - progress_every_seconds: cadence for progress updates.
    - roi_cap: winsorization cap for ROI (applied to averaged ROI when provided).
    - pnl_cap: winsorization cap for per-trade PnL magnitudes when provided.
    """
    aggr = Aggregates()

    # Read header to map indices for speed
    file_size = None
    try:
        file_size = os.path.getsize(csv_path)
    except OSError:
        file_size = None

    with open(csv_path, "r", newline="") as f:
        reader = csv.reader(f, delimiter=delimiter, quotechar=quotechar)
        try:
            header = next(reader)
        except StopIteration:
            return aggr

        name_to_idx: Dict[str, int] = {name: i for i, name in enumerate(header)}

        required_cols = [
            "mint",
            "buy_time_ms",
            "sell_time_ms",
            "hold_slots",
            "roi",
            "buy_amount",
            "buy_price",
            "sell_amount",
            "sell_price",
        ]
        missing = [c for c in required_cols if c not in name_to_idx]
        if missing:
            raise RuntimeError(
                f"Missing required columns in {csv_path}: {', '.join(missing)}"
            )

        i_mint = name_to_idx["mint"]
        i_buy_time = name_to_idx["buy_time_ms"]
        i_sell_time = name_to_idx["sell_time_ms"]
        i_hold_slots = name_to_idx["hold_slots"]
        i_roi = name_to_idx["roi"]
        i_buy_amount = name_to_idx["buy_amount"]
        i_buy_price = name_to_idx["buy_price"]
        i_sell_amount = name_to_idx["sell_amount"]
        i_sell_price = name_to_idx["sell_price"]

        start_time = time.time()
        last_progress = start_time

        for row_idx, row in enumerate(reader, start=1):
            if limit is not None and aggr.total_trades >= limit:
                break
            if not row:
                continue

            # periodic progress updates
            if show_progress:
                now = time.time()
                if now - last_progress >= progress_every_seconds:
                    last_progress = now
                    try:
                        offset = f.tell()
                    except Exception:
                        offset = None
                    if file_size and offset is not None and file_size > 0:
                        pct = 100.0 * (offset / file_size)
                        elapsed = now - start_time
                        rate = offset / max(1e-9, elapsed)
                        remaining = (file_size - offset) / max(1e-9, rate)
                        sys.stderr.write(
                            f"Progress: {pct:6.2f}%  lines={aggr.total_trades:,}  "
                            f"elapsed={elapsed:,.0f}s  eta={remaining:,.0f}s\n"
                        )
                        sys.stderr.flush()

            buy_ms = parse_float(row[i_buy_time])
            sell_ms = parse_float(row[i_sell_time])
            hold_slots = parse_int(row[i_hold_slots])
            roi = parse_float(row[i_roi])
            buy_amount = parse_float(row[i_buy_amount])
            buy_price = parse_float(row[i_buy_price])
            sell_amount = parse_float(row[i_sell_amount])
            sell_price = parse_float(row[i_sell_price])
            mint = row[i_mint].strip() if i_mint < len(row) else ""

            # Skip trades missing critical fields
            if (
                buy_ms is None
                or sell_ms is None
                or hold_slots is None
                or roi is None
                or buy_amount is None
                or buy_price is None
                or sell_amount is None
                or sell_price is None
            ):
                continue

            aggr.total_trades += 1

            hold_seconds = max(0.0, (sell_ms - buy_ms) / 1000.0)
            aggr.sum_hold_slots += float(hold_slots)
            aggr.sum_hold_seconds += hold_seconds
            aggr.min_hold_slots = update_min(aggr.min_hold_slots, float(hold_slots))
            aggr.max_hold_slots = update_max(aggr.max_hold_slots, float(hold_slots))

            aggr.sum_roi += roi
            aggr.min_roi = update_min(aggr.min_roi, roi)
            aggr.max_roi = update_max(aggr.max_roi, roi)

            if roi > 0:
                aggr.sum_roi_pos += roi
                aggr.count_roi_pos += 1
            elif roi < 0:
                aggr.sum_roi_neg += roi
                aggr.count_roi_neg += 1

            # Absolute PnL in quote units
            buy_value = buy_amount * buy_price
            sell_value = sell_amount * sell_price
            pnl = sell_value - buy_value

            # winsorized values if caps provided
            if roi_cap is not None:
                roi_capped = max(-roi_cap, min(roi, roi_cap))
                aggr.sum_roi_wins += roi_capped
            if pnl_cap is not None:
                pnl_capped = max(-pnl_cap, min(pnl, pnl_cap))
            else:
                pnl_capped = pnl

            if pnl > 0:
                aggr.sum_profit_abs_pos += pnl
                aggr.count_profit_pos += 1
                if pnl_cap is not None:
                    aggr.sum_profit_abs_pos_wins += max(0.0, pnl_capped)
            elif pnl < 0:
                aggr.sum_profit_abs_neg += -pnl
                aggr.count_profit_neg += 1
                if pnl_cap is not None:
                    aggr.sum_profit_abs_neg_wins += max(0.0, -pnl_capped)

            aggr.max_abs_profit = update_max(aggr.max_abs_profit, pnl)
            aggr.min_abs_profit = update_min(aggr.min_abs_profit, pnl)

            # per-token aggregates
            if mint:
                t = aggr.per_mint.get(mint)
                if t is None:
                    t = TokenAggregate()
                    aggr.per_mint[mint] = t
                t.trade_count += 1
                t.sum_pnl += pnl
                t.sum_roi += roi
                if pnl > 0:
                    t.wins += 1
                elif pnl < 0:
                    t.losses += 1

            # filtered aggregates: exclude extreme winners and long holds
            include_filtered = True
            
            # Check ROI threshold
            if exclude_roi_above is not None and roi is not None and roi > exclude_roi_above:
                include_filtered = False
            
            # Check hold time threshold
            if exclude_hold_above_minutes is not None and hold_seconds > (exclude_hold_above_minutes * 60):
                include_filtered = False
                aggr.excluded_long_holds += 1
            
            if include_filtered:
                aggr.count_roi_filtered += 1
                aggr.sum_roi_filtered += roi
                aggr.min_roi_filtered = update_min(aggr.min_roi_filtered, roi)
                aggr.max_roi_filtered = update_max(aggr.max_roi_filtered, roi)

                # filtered hold stats
                aggr.sum_hold_slots_filtered += float(hold_slots)
                aggr.sum_hold_seconds_filtered += hold_seconds
                aggr.min_hold_slots_filtered = update_min(
                    aggr.min_hold_slots_filtered, float(hold_slots)
                )
                aggr.max_hold_slots_filtered = update_max(
                    aggr.max_hold_slots_filtered, float(hold_slots)
                )

                # filtered pnl
                if pnl > 0:
                    aggr.sum_profit_abs_pos_filtered += pnl
                    aggr.count_profit_pos_filtered += 1
                elif pnl < 0:
                    aggr.sum_profit_abs_neg_filtered += -pnl
                    aggr.count_profit_neg_filtered += 1

                aggr.max_abs_profit_filtered = update_max(
                    aggr.max_abs_profit_filtered, pnl
                )
                aggr.min_abs_profit_filtered = update_min(
                    aggr.min_abs_profit_filtered, pnl
                )

                # filtered winsorized
                if roi_cap is not None:
                    aggr.sum_roi_wins_filtered += roi_capped
                if pnl_cap is not None:
                    if pnl > 0:
                        aggr.sum_profit_abs_pos_wins_filtered += max(0.0, pnl_capped)
                    elif pnl < 0:
                        aggr.sum_profit_abs_neg_wins_filtered += max(0.0, -pnl_capped)

                # hold time by outcome @ 3% threshold
                if roi is not None:
                    if roi >= 0.03:
                        aggr.hold_win3_slots_sum_filtered += float(hold_slots)
                        aggr.hold_win3_seconds_sum_filtered += hold_seconds
                        aggr.hold_win3_count_filtered += 1
                        aggr.sum_roi_win3_filtered += roi
                        aggr.count_roi_win3_filtered += 1
                        if pnl > 0:
                            aggr.sum_profit_pos_win3_filtered += pnl
                            aggr.count_profit_pos_win3_filtered += 1
                    elif roi <= -0.03:
                        aggr.hold_loss3_slots_sum_filtered += float(hold_slots)
                        aggr.hold_loss3_seconds_sum_filtered += hold_seconds
                        aggr.hold_loss3_count_filtered += 1
                        aggr.sum_roi_loss3_filtered += roi
                        aggr.count_roi_loss3_filtered += 1
                        if pnl < 0:
                            aggr.sum_profit_abs_neg_loss3_filtered += -pnl
                            aggr.count_profit_neg_loss3_filtered += 1

                # per-token aggregates (filtered)
                if mint:
                    tf = aggr.per_mint_filtered.get(mint)
                    if tf is None:
                        tf = TokenAggregate()
                        aggr.per_mint_filtered[mint] = tf
                    tf.trade_count += 1
                    tf.sum_pnl += pnl
                    tf.sum_roi += roi
                    if pnl > 0:
                        tf.wins += 1
                    elif pnl < 0:
                        tf.losses += 1

    return aggr


def print_summary(
    aggr: Aggregates,
    *,
    roi_cap: Optional[float] = None,
    pnl_cap: Optional[float] = None,
    token_min_trades: int = 1,
    exclude_roi_above: Optional[float] = 5.0,
    exclude_hold_above_minutes: Optional[float] = 15.0,
) -> None:
    """Clear, readable summary with smart formatting for extreme values."""
    if aggr.total_trades == 0:
        Console().print("[bold red]No valid trades processed.[/bold red]")
        return

    console = Console()
    
    # Basic stats
    avg_hold_slots = aggr.sum_hold_slots / aggr.total_trades
    avg_hold_seconds = aggr.sum_hold_seconds / aggr.total_trades
    unit, unit_val = format_seconds(avg_hold_seconds)

    win_rate = (
        aggr.count_profit_pos / (aggr.count_profit_pos + aggr.count_profit_neg)
        if (aggr.count_profit_pos + aggr.count_profit_neg) > 0
        else 0.0
    )

    # Unfiltered overview
    console.print(f"\n[bold cyan]📊 Trade Analysis Summary (Unfiltered)[/bold cyan]")
    overview_raw = Table(show_header=False, box=None, padding=(0, 2))
    overview_raw.add_column("Metric", style="white", min_width=17)
    overview_raw.add_column("Value", style="bold")
    overview_raw.add_row("Total Trades", f"{aggr.total_trades:,}")
    overview_raw.add_row("Unique Tokens", f"{len(aggr.per_mint):,}")
    overview_raw.add_row("Win Rate", f"{win_rate*100:.1f}% (w={aggr.count_profit_pos:,}, l={aggr.count_profit_neg:,})")
    overview_raw.add_row("Avg Hold Time", f"{avg_hold_slots:,.0f} slots (~{unit_val} {unit})")
    overview_raw.add_row("Hold Range", f"{aggr.min_hold_slots:.0f} - {aggr.max_hold_slots:,} slots")
    console.print(overview_raw)

    # Filtered overview
    console.print(f"\n[bold cyan]📊 Trade Analysis Summary (Filtered)[/bold cyan]")
    if aggr.count_roi_filtered > 0:
        avg_hold_slots_f = aggr.sum_hold_slots_filtered / aggr.count_roi_filtered
        avg_hold_seconds_f = aggr.sum_hold_seconds_filtered / aggr.count_roi_filtered
        unit_f, unit_val_f = format_seconds(avg_hold_seconds_f)
        wins_f = aggr.count_profit_pos_filtered
        losses_f = aggr.count_profit_neg_filtered
        win_rate_f = wins_f / (wins_f + losses_f) if (wins_f + losses_f) > 0 else 0.0
        overview_f = Table(show_header=False, box=None, padding=(0, 2))
        overview_f.add_column("Metric", style="white", min_width=17)
        overview_f.add_column("Value", style="bold")
        overview_f.add_row("Trades Used", f"{aggr.count_roi_filtered:,}")
        overview_f.add_row("Unique Tokens", f"{len(aggr.per_mint_filtered):,}")
        overview_f.add_row("Win Rate", f"{win_rate_f*100:.1f}% (w={wins_f:,}, l={losses_f:,})")
        overview_f.add_row("Avg Hold Time", f"{avg_hold_slots_f:,.0f} slots (~{unit_val_f} {unit_f})")
        overview_f.add_row("Hold Range", f"{aggr.min_hold_slots_filtered:.0f} - {aggr.max_hold_slots_filtered:,} slots")
        console.print(overview_f)
    else:
        console.print("[dim]No trades remained after filtering.[/dim]")

    # ROI Analysis with smart handling of extreme values
    console.print(f"\n[bold yellow]💰 Returns Analysis[/bold yellow]")
    
    # Filtered averages (exclude extreme winners)
    avg_roi_filtered = (
        aggr.sum_roi_filtered / aggr.count_roi_filtered if aggr.count_roi_filtered else 0.0
    )
    avg_roi_filtered_pct = avg_roi_filtered * 100.0
    
    roi_table = Table(show_header=False, box=None, padding=(0, 2))
    roi_table.add_column("Metric", style="white", min_width=18)
    roi_table.add_column("Value", style="bold")
    
    # Main ROI metric
    if avg_roi_filtered_pct >= 0:
        roi_color = "green"
        roi_desc = "gain"
    else:
        roi_color = "red"
        roi_desc = "loss"
    
    roi_table.add_row(
        "Average Return",
        f"[{roi_color}]{avg_roi_filtered_pct:.1f}%[/{roi_color}] typical {roi_desc}",
    )
    
    # Filtering explanation
    if exclude_roi_above is not None or exclude_hold_above_minutes is not None:
        excluded_count = aggr.total_trades - aggr.count_roi_filtered
        excluded_pct = (excluded_count / aggr.total_trades) * 100.0 if aggr.total_trades > 0 else 0.0
        
        roi_table.add_row(
            "Data Quality", 
            f"Used {aggr.count_roi_filtered:,} of {aggr.total_trades:,} trades ({100-excluded_pct:.1f}% kept)"
        )
        
        if exclude_hold_above_minutes is not None and aggr.excluded_long_holds > 0:
            hold_pct = (aggr.excluded_long_holds / aggr.total_trades) * 100.0
            roi_table.add_row(
                "Excluded Trades", 
                f"{excluded_count:,} outliers: {aggr.excluded_long_holds:,} long holds ({hold_pct:.1f}%), "
                f"{excluded_count - aggr.excluded_long_holds:,} extreme gains"
            )
    
    # ROI extremes with smart formatting (filtered only)
    min_roi_pct = (aggr.min_roi_filtered if aggr.min_roi_filtered is not None else 0.0) * 100.0
    max_roi_pct = (aggr.max_roi_filtered if aggr.max_roi_filtered is not None else 0.0) * 100.0
    
    if max_roi_pct > 1000:  # > 10x  
        max_display = f"{max_roi_pct/100:.1f}x"
    else:
        max_display = f"{max_roi_pct:.1f}%"
        
    roi_table.add_row("Return Range", f"{min_roi_pct:.1f}% loss to {max_display} gain")
    
    if roi_cap is not None:
        avg_roi_wins = aggr.sum_roi_wins / aggr.total_trades
        roi_table.add_row("Capped Average", f"{avg_roi_wins*100.0:.1f}% (extreme outliers capped at ±{roi_cap:.0f}%)")
    
    console.print(roi_table)

    # Profit/Loss Analysis
    console.print(f"\n[bold green]💵 Trading Performance[/bold green]")
    
    # Filtered P/L
    avg_profit_pos_filtered = (
        aggr.sum_profit_abs_pos_filtered / aggr.count_profit_pos_filtered
        if aggr.count_profit_pos_filtered
        else 0.0
    )
    avg_loss_neg_filtered = (
        aggr.sum_profit_abs_neg_filtered / aggr.count_profit_neg_filtered
        if aggr.count_profit_neg_filtered
        else 0.0
    )
    
    pnl_table = Table(show_header=False, box=None, padding=(0, 2))
    pnl_table.add_column("Metric", style="white", min_width=20)
    pnl_table.add_column("Value", style="bold")
    
    # Show filtered as main metrics with user-friendly language
    pnl_table.add_row("When You Win", f"[green]+{avg_profit_pos_filtered:.4f}[/green] average gain (quote units)")
    pnl_table.add_row("When You Lose", f"[red]-{avg_loss_neg_filtered:.4f}[/red] average loss (quote units)")
    
    profit_factor = avg_profit_pos_filtered / avg_loss_neg_filtered if avg_loss_neg_filtered > 0 else float('inf')
    if profit_factor == float('inf'):
        pf_display = "∞ (no losses in dataset)"
        pf_interpretation = ""
    elif profit_factor > 1.0:
        pf_display = f"{profit_factor:.2f}"
        pf_interpretation = " [green](profitable strategy)[/green]"
    else:
        pf_display = f"{profit_factor:.2f}"
        pf_interpretation = " [red](losing strategy)[/red]"
    
    pnl_table.add_row("Strategy Quality", f"{pf_display}{pf_interpretation}")
    
    # Simplified range using filtered data
    min_pnl_f = aggr.min_abs_profit_filtered if aggr.min_abs_profit_filtered is not None else 0.0
    max_pnl_f = aggr.max_abs_profit_filtered if aggr.max_abs_profit_filtered is not None else 0.0
    
    pnl_table.add_row("Best/Worst Trade", f"{min_pnl_f:.3f} to {max_pnl_f:.3f} quote units")
    
    if pnl_cap is not None:
        avg_profit_pos_w = (
            aggr.sum_profit_abs_pos_wins_filtered / aggr.count_profit_pos_filtered 
            if aggr.count_profit_pos_filtered else 0.0
        )
        avg_loss_neg_w = (
            aggr.sum_profit_abs_neg_wins_filtered / aggr.count_profit_neg_filtered 
            if aggr.count_profit_neg_filtered else 0.0
        )
        pnl_table.add_row("Capped Performance", f"win +{avg_profit_pos_w:.4f}, loss -{avg_loss_neg_w:.4f} (outliers capped)")
    
    # Hold time insights for >3% winners and <-3% losers (filtered dataset)
    win3_avg_slots = (
        aggr.hold_win3_slots_sum_filtered / aggr.hold_win3_count_filtered
        if aggr.hold_win3_count_filtered else 0.0
    )
    win3_avg_seconds = (
        aggr.hold_win3_seconds_sum_filtered / aggr.hold_win3_count_filtered
        if aggr.hold_win3_count_filtered else 0.0
    )
    loss3_avg_slots = (
        aggr.hold_loss3_slots_sum_filtered / aggr.hold_loss3_count_filtered
        if aggr.hold_loss3_count_filtered else 0.0
    )
    loss3_avg_seconds = (
        aggr.hold_loss3_seconds_sum_filtered / aggr.hold_loss3_count_filtered
        if aggr.hold_loss3_count_filtered else 0.0
    )
    unit_w, unit_val_w = format_seconds(win3_avg_seconds)
    unit_l, unit_val_l = format_seconds(loss3_avg_seconds)
    pnl_table.add_row(
        "Avg Hold if >3% Win",
        f"[green]{win3_avg_slots:,.0f} slots (~{unit_val_w} {unit_w})[/green]"
        if aggr.hold_win3_count_filtered else "[dim]n/a[/dim]",
    )
    pnl_table.add_row(
        "Avg Hold if < -3% Loss",
        f"[red]{loss3_avg_slots:,.0f} slots (~{unit_val_l} {unit_l})[/red]"
        if aggr.hold_loss3_count_filtered else "[dim]n/a[/dim]",
    )

    # Avg ROI for >3% winners and <-3% losers (filtered)
    avg_roi_win3_pct = (
        (aggr.sum_roi_win3_filtered / aggr.count_roi_win3_filtered) * 100.0
        if aggr.count_roi_win3_filtered else 0.0
    )
    avg_roi_loss3_pct = (
        (aggr.sum_roi_loss3_filtered / aggr.count_roi_loss3_filtered) * 100.0
        if aggr.count_roi_loss3_filtered else 0.0
    )
    pnl_table.add_row(
        "Avg Return if >3% Win",
        f"[green]{avg_roi_win3_pct:.1f}%[/green]"
        if aggr.count_roi_win3_filtered else "[dim]n/a[/dim]",
    )
    pnl_table.add_row(
        "Avg Return if < -3% Loss",
        f"[red]{avg_roi_loss3_pct:.1f}%[/red]"
        if aggr.count_roi_loss3_filtered else "[dim]n/a[/dim]",
    )

    console.print(pnl_table)
    
    # Simplified note
    console.print(f"[dim]📝 Analysis excludes extreme outliers (ROI > {exclude_roi_above*100:.0f}% or holds > {exclude_hold_above_minutes:.0f} min) to show typical performance.[/dim]")

    # Top tokens
    if len(aggr.per_mint) > 0:
        console.print(f"\n[bold magenta]🏆 Top Performing Tokens[/bold magenta]")
        
        eligible = [
            (mint, t) for mint, t in aggr.per_mint.items() if t.trade_count >= token_min_trades
        ]
        if not eligible:
            eligible = list(aggr.per_mint.items())
        
        # Sort by total PnL
        sorted_tokens = sorted(eligible, key=lambda kv: kv[1].sum_pnl, reverse=True)
        
        tok_table = Table(show_header=True, box=None)
        tok_table.add_column("Rank", justify="center", style="cyan", width=4)
        tok_table.add_column("Token", style="magenta", min_width=35)
        tok_table.add_column("Trades", justify="right", style="white")
        tok_table.add_column("Total P/L", justify="right", style="bold")
        tok_table.add_column("Avg P/L", justify="right")
        tok_table.add_column("Win Rate", justify="right")
        
        # Show top 3 and bottom 2
        show_tokens = sorted_tokens[:3] + sorted_tokens[-2:] if len(sorted_tokens) >= 5 else sorted_tokens
        
        for i, (mint, tg) in enumerate(show_tokens):
            if i < 3:
                rank = f"#{i+1}" 
                rank_style = "green" if i == 0 else "yellow" if i == 1 else "blue"
            else:
                rank = f"#{len(sorted_tokens) - (len(show_tokens) - i - 1)}"
                rank_style = "red"
            
            wr = (tg.wins / tg.trade_count) * 100.0 if tg.trade_count else 0.0
            avg_pnl = tg.sum_pnl / tg.trade_count if tg.trade_count else 0.0
            
            # Truncate mint for display
            display_mint = mint[:35] + "..." if len(mint) > 35 else mint
            
            pnl_color = "green" if tg.sum_pnl > 0 else "red"
            avg_color = "green" if avg_pnl > 0 else "red"
            
            tok_table.add_row(
                f"[{rank_style}]{rank}[/{rank_style}]",
                display_mint,
                f"{tg.trade_count:,}",
                f"[{pnl_color}]{tg.sum_pnl:,.4f}[/{pnl_color}]",
                f"[{avg_color}]{avg_pnl:,.4f}[/{avg_color}]",
                f"{wr:.1f}%"
            )
        
        console.print(tok_table)
        
        if len(sorted_tokens) > 5:
            console.print(f"[dim]... and {len(sorted_tokens) - 5} more tokens[/dim]")
    
    console.print()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Stream over matched_trades.csv and compute aggregate stats without loading it into memory."
        )
    )
    p.add_argument(
        "--input",
        type=str,
        default=os.path.join(
            os.path.dirname(__file__), "..", "raw-data", "matched_trades.csv"
        ),
        help="Path to matched_trades.csv",
    )
    p.add_argument(
        "--delimiter", type=str, default=",", help="CSV delimiter (default ',')"
    )
    p.add_argument(
        "--quotechar", type=str, default='"', help="CSV quotechar (default '\"')"
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of trades to process (for quick tests)",
    )
    p.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable periodic progress output to stderr",
    )
    p.add_argument(
        "--progress-every-seconds",
        type=float,
        default=1.0,
        help="Seconds between progress updates (default 1.0)",
    )
    p.add_argument(
        "--roi-cap",
        type=float,
        default=300.0,
        help=(
            "Winsorize ROI to ±cap for robust averages (default 300.0). "
            "Set to None to disable."
        ),
    )
    p.add_argument(
        "--pnl-cap",
        type=float,
        default=300.0,
        help=(
            "Winsorize per-trade PnL to ±cap before averaging profit/loss magnitudes (default 300.0)."
        ),
    )
    p.add_argument(
        "--exclude-roi-above",
        type=float,
        default=500.0,
        help=(
            "Exclude trades with ROI above this percent from averages (default 500)."
        ),
    )
    p.add_argument(
        "--exclude-hold-above-minutes",
        type=float,
        default=15.0,
        help=(
            "Exclude trades held longer than this many minutes from averages (default 15)."
        ),
    )
    p.add_argument(
        "--token-min-trades",
        type=int,
        default=5,
        help=(
            "Minimum trades per token to consider in best/worst token summaries (default 5)."
        ),
    )
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    exclude_roi_ratio = (
        None if args.exclude_roi_above is None else args.exclude_roi_above / 100.0
    )
    aggr = analyze_stream(
        csv_path=args.input,
        delimiter=args.delimiter,
        quotechar=args.quotechar,
        limit=args.limit,
        show_progress=(not args.no_progress),
        progress_every_seconds=args.progress_every_seconds,
        roi_cap=args.roi_cap,
        pnl_cap=args.pnl_cap,
        exclude_roi_above=exclude_roi_ratio,
        exclude_hold_above_minutes=args.exclude_hold_above_minutes,
    )
    print_summary(
        aggr,
        roi_cap=args.roi_cap,
        pnl_cap=args.pnl_cap,
        token_min_trades=args.token_min_trades,
        exclude_roi_above=exclude_roi_ratio,
        exclude_hold_above_minutes=args.exclude_hold_above_minutes,
    )


if __name__ == "__main__":
    main()


