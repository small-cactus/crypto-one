use anyhow::{Context, Result};
use chrono::{TimeZone, Utc};
use csv::StringRecordsIntoIter;
use fxhash::{FxHashMap, FxHashSet};
use serde::Serialize;
use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Debug, Default, Clone)]
struct Carry {
    values: FxHashMap<String, f32>,
}

#[derive(Serialize)]
struct SnapshotOut {
    user: String,
    mint: String,
    buy_tx: String,
    buy_slot: i64,
    sell_tx: String,
    sell_slot: i64,
    slot: i64,
    block_time_ms: i64,
    snapshot_time: String,
    // numeric features
    price: Option<f32>,
    volume_m5: Option<f32>,
    vwap_distance: Option<f32>,
    volume_accel: Option<f32>,
    trend5m: Option<f32>,
    trend15m: Option<f32>,
    price_delta_pct: Option<f32>,
    price_velocity_3s: Option<f32>,
    price_accel: Option<f32>,
    rsi14: Option<f32>,
    rsi14_delta: Option<f32>,
    macd_fast: Option<f32>,
    macd_slow: Option<f32>,
    macd_hist: Option<f32>,
    macd_hist_delta: Option<f32>,
    buys_per_min: Option<f32>,
    buyer_sell_gap: Option<f32>,
    liquidity: Option<f32>,
    drawdown_5s: Option<f32>,
    buyers_total: Option<f32>,
    sellers_total: Option<f32>,
    buyers_total_log: Option<f32>,
    sellers_total_log: Option<f32>,
    age_min: Option<f32>,
    pair_age_log: Option<f32>,
    seconds_elapsed: Option<f32>,
}

fn parse_opt_f32(s: &str) -> Option<f32> {
    let t = s.trim();
    if t.is_empty() || t == "\\N" { return None; }
    t.parse::<f32>().ok()
}

fn parse_opt_i64(s: &str) -> Option<i64> {
    let t = s.trim();
    if t.is_empty() || t == "\\N" { return None; }
    t.parse::<i64>().ok()
}

fn fill_with_carry<'a>(key: &str, val: Option<f32>, carry: &'a mut Carry) -> Option<f32> {
    match val {
        Some(v) => { carry.values.insert(key.to_string(), v); Some(v) }
        None => carry.values.get(key).copied()
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: rust_ingest <input_csv> <output_jsonl> [max_rows] [whitelist] [exclude_users] [summary_csv] [max_trades]");
        std::process::exit(1);
    }
    let input = &args[1];
    let output = &args[2];
    let max_rows_parsed: Option<isize> = if args.len() >= 4 { args[3].parse::<isize>().ok() } else { None };
    let max_rows: Option<usize> = match max_rows_parsed { Some(v) if v > 0 => Some(v as usize), _ => None };
    let whitelist_path: Option<&str> = if args.len() >= 5 { Some(&args[4]) } else { None };
    let exclude_users_path: Option<&str> = if args.len() >= 6 { Some(&args[5]) } else { None };
    let summary_csv_path: Option<&str> = if args.len() >= 7 { Some(&args[6]) } else { None };
    let max_trades: Option<usize> = if args.len() >= 8 { args[7].parse::<usize>().ok() } else { None };

    let rdr = csv::ReaderBuilder::new()
        .has_headers(true)
        .from_path(input)
        .with_context(|| format!("open {}", input))?;

    let mut out = BufWriter::new(File::create(output)?);

    // Optional whitelist: can contain full keys (user|mint|buy_tx), users, or mints
    let mut wl_keys: Option<FxHashSet<String>> = None;
    let mut wl_users: Option<FxHashSet<String>> = None;
    let mut wl_mints: Option<FxHashSet<String>> = None;
    if let Some(path) = whitelist_path {
        if !path.is_empty() && Path::new(path).exists() {
            let mut keys: FxHashSet<String> = FxHashSet::default();
            let mut users: FxHashSet<String> = FxHashSet::default();
            let mut mints: FxHashSet<String> = FxHashSet::default();
            let content = std::fs::read_to_string(path)?;
            for line in content.lines() {
                let k = line.trim();
                if k.is_empty() { continue; }
                if k.contains('|') { keys.insert(k.to_string()); }
                else if k.len() == 44 { mints.insert(k.to_string()); } // likely mint
                else { users.insert(k.to_string()); }
            }
            if !keys.is_empty() { wl_keys = Some(keys); }
            if !users.is_empty() { wl_users = Some(users); }
            if !mints.is_empty() { wl_mints = Some(mints); }
        }
    }

    // Optional exclude users list
    let mut exclude_users: FxHashSet<String> = FxHashSet::default();
    if let Some(path) = exclude_users_path {
        if !path.is_empty() && Path::new(path).exists() {
            let content = std::fs::read_to_string(path)?;
            for line in content.lines() {
                let u = line.trim();
                if !u.is_empty() { exclude_users.insert(u.to_string()); }
            }
        }
    }

    let mut carry_by_mint: FxHashMap<String, Carry> = FxHashMap::default();
    let mut first_snapshot_time_by_mint: FxHashMap<String, i64> = FxHashMap::default();
    // Carry for identifier fields (strings and sell_slot)
    let mut last_user_by_mint: FxHashMap<String, String> = FxHashMap::default();
    let mut last_buy_tx_by_mint: FxHashMap<String, String> = FxHashMap::default();
    let mut last_sell_slot_by_mint: FxHashMap<String, i64> = FxHashMap::default();

    // Optional summary maps: key -> hold_slots, roi (fraction)
    let mut hold_map: FxHashMap<String, usize> = FxHashMap::default();
    let mut roi_map: FxHashMap<String, f64> = FxHashMap::default();
    if let Some(path) = summary_csv_path {
        if !path.is_empty() && Path::new(path).exists() {
            let mut rs = csv::ReaderBuilder::new().has_headers(true).from_path(path)
                .with_context(|| format!("open {}", path))?;
            for rec in rs.records() {
                if let Ok(rr) = rec {
                    let user = rr.get(0).unwrap_or("");
                    let mint = rr.get(1).unwrap_or("");
                    let buy_tx = rr.get(2).unwrap_or("");
                    let roi_s = rr.get(12).unwrap_or(""); // roi (fraction)
                    let hs = rr.get(13).unwrap_or(""); // hold_slots
                    if user.is_empty() || mint.is_empty() || buy_tx.is_empty() { continue; }
                    if let Ok(slots) = hs.parse::<f64>() {
                        let key = format!("{}|{}|{}", user, mint, buy_tx);
                        hold_map.insert(key.clone(), slots.max(0.0) as usize);
                        if let Ok(rv) = roi_s.parse::<f64>() { roi_map.insert(key, rv); }
                    }
                }
            }
        }
    }

    let mut processed: usize = 0; // input rows scanned
    let mut written: usize = 0;   // output rows written
    let mut completed_trades: usize = 0;
    let mut active_keys: FxHashSet<String> = FxHashSet::default();
    let mut key_sell_slot: FxHashMap<String, i64> = FxHashMap::default();
    let mut it = rdr.into_records();
    while let Some(rec) = it.next() {
        let r = rec?;
        // columns by name
        let mut user = r.get(0).unwrap_or_default().to_string();
        let mint = r.get(1).unwrap_or_default().to_string();
        let mut buy_tx = r.get(2).unwrap_or_default().to_string();
        let buy_slot = parse_opt_i64(r.get(3).unwrap_or("" )).unwrap_or(0);
        let sell_tx = r.get(4).unwrap_or_default().to_string();
        let mut sell_slot = parse_opt_i64(r.get(5).unwrap_or("" )).unwrap_or(0);
        // Carry-forward identifiers per mint (CSV uses \N or empty to save space)
        if user.is_empty() {
            if let Some(u) = last_user_by_mint.get(&mint) { user = u.clone(); }
        } else {
            last_user_by_mint.insert(mint.clone(), user.clone());
        }
        if buy_tx.is_empty() {
            if let Some(b) = last_buy_tx_by_mint.get(&mint) { buy_tx = b.clone(); }
        } else {
            last_buy_tx_by_mint.insert(mint.clone(), buy_tx.clone());
        }
        if sell_slot == 0 {
            if let Some(s) = last_sell_slot_by_mint.get(&mint) { sell_slot = *s; }
        } else {
            last_sell_slot_by_mint.insert(mint.clone(), sell_slot);
        }
        if !exclude_users.is_empty() && exclude_users.contains(&user) { processed += 1; continue; }
        let slot = parse_opt_i64(r.get(6).unwrap_or("" )).unwrap_or(0);
        let block_time_ms = parse_opt_i64(r.get(7).unwrap_or("" )).unwrap_or(0);
        let snapshot_time = Utc.timestamp_millis_opt(block_time_ms).unwrap().to_rfc3339();

        let volume_5m = parse_opt_f32(r.get(9).unwrap_or(""));
        let mut carry = carry_by_mint.entry(mint.clone()).or_default().clone();

        let price = fill_with_carry("price", parse_opt_f32(r.get(8).unwrap_or("")), &mut carry);
        let volume_m5 = fill_with_carry("volume_m5", volume_5m, &mut carry);
        let vwap_distance = fill_with_carry("vwap_distance", parse_opt_f32(r.get(10).unwrap_or("")), &mut carry);
        let volume_accel = fill_with_carry("volume_accel", parse_opt_f32(r.get(11).unwrap_or("")), &mut carry);
        let trend5m = fill_with_carry("trend5m", parse_opt_f32(r.get(12).unwrap_or("")), &mut carry);
        let trend15m = fill_with_carry("trend15m", parse_opt_f32(r.get(13).unwrap_or("")), &mut carry);
        let price_delta_pct = fill_with_carry("price_delta_pct", parse_opt_f32(r.get(14).unwrap_or("")), &mut carry);
        let price_velocity_3s = fill_with_carry("price_velocity_3s", parse_opt_f32(r.get(15).unwrap_or("")), &mut carry);
        let price_accel = fill_with_carry("price_accel", parse_opt_f32(r.get(16).unwrap_or("")), &mut carry);
        let rsi14 = fill_with_carry("rsi14", parse_opt_f32(r.get(17).unwrap_or("")), &mut carry);
        let rsi14_delta = fill_with_carry("rsi14_delta", parse_opt_f32(r.get(18).unwrap_or("")), &mut carry);
        let macd_fast = fill_with_carry("macd_fast", parse_opt_f32(r.get(19).unwrap_or("")), &mut carry);
        let macd_slow = fill_with_carry("macd_slow", parse_opt_f32(r.get(20).unwrap_or("")), &mut carry);
        let macd_hist = fill_with_carry("macd_hist", parse_opt_f32(r.get(21).unwrap_or("")), &mut carry);
        let macd_hist_delta = fill_with_carry("macd_hist_delta", parse_opt_f32(r.get(22).unwrap_or("")), &mut carry);
        let buys_per_min = fill_with_carry("buys_per_min", parse_opt_f32(r.get(23).unwrap_or("")), &mut carry);
        let buyer_sell_gap = fill_with_carry("buyer_sell_gap", parse_opt_f32(r.get(24).unwrap_or("")), &mut carry);
        let liquidity = fill_with_carry("liquidity", parse_opt_f32(r.get(25).unwrap_or("")), &mut carry);
        let drawdown_5s = fill_with_carry("drawdown_5s", parse_opt_f32(r.get(26).unwrap_or("")), &mut carry);
        let buyers_total = fill_with_carry("buyers_total", parse_opt_f32(r.get(27).unwrap_or("")), &mut carry);
        let sellers_total = fill_with_carry("sellers_total", parse_opt_f32(r.get(28).unwrap_or("")), &mut carry);
        let buyers_total_log = fill_with_carry("buyers_total_log", parse_opt_f32(r.get(29).unwrap_or("")), &mut carry);
        let sellers_total_log = fill_with_carry("sellers_total_log", parse_opt_f32(r.get(30).unwrap_or("")), &mut carry);
        let age_min = fill_with_carry("age_min", parse_opt_f32(r.get(31).unwrap_or("")), &mut carry);
        let pair_age_log = fill_with_carry("pair_age_log", parse_opt_f32(r.get(32).unwrap_or("")), &mut carry);
        let seconds_elapsed = fill_with_carry("seconds_elapsed", parse_opt_f32(r.get(33).unwrap_or("")), &mut carry);

        // seconds_elapsed: if missing, compute from first ts per mint
        let sec_elapsed = if let Some(se) = seconds_elapsed { se } else {
            let first = first_snapshot_time_by_mint.entry(mint.clone()).or_insert(block_time_ms);
            ((block_time_ms - *first) as f32) / 1000.0
        };

        // commit carry back
        carry_by_mint.insert(mint.clone(), carry);

        let out_row = SnapshotOut {
            user: user.clone(), mint: mint.clone(), buy_tx: buy_tx.clone(), buy_slot, sell_tx, sell_slot,
            slot, block_time_ms, snapshot_time,
            price, volume_m5, vwap_distance, volume_accel, trend5m, trend15m,
            price_delta_pct, price_velocity_3s, price_accel,
            rsi14, rsi14_delta, macd_fast, macd_slow, macd_hist, macd_hist_delta,
            buys_per_min, buyer_sell_gap, liquidity, drawdown_5s,
            buyers_total, sellers_total, buyers_total_log, sellers_total_log,
            age_min, pair_age_log, seconds_elapsed: Some(sec_elapsed),
        };

        // Whitelist filter
        // Whitelist logic: prefer exact key match if keys are provided; otherwise fallback to user/mint
        let mut allowed = true;
        if let Some(ref keys) = wl_keys {
            let key = format!("{}|{}|{}", user, mint, buy_tx);
            allowed = keys.contains(&key);

        } else {
            if let Some(ref users) = wl_users { allowed = users.contains(&user); }
            if !allowed {
                if let Some(ref mints) = wl_mints { allowed = mints.contains(&mint); }
            }
        }
        // Max trades gating: avoid starting new trades beyond the limit
        let key = format!("{}|{}|{}", user, mint, buy_tx);
        // Apply summary-based eligibility: hold <= 15m and roi <= 5.0 (500%)
        if let Some(slots) = hold_map.get(&key) {
            let hold_secs = (*slots as f64) * 0.4;
            if hold_secs > 900.0 { allowed = false; }
        }
        if let Some(rv) = roi_map.get(&key) {
            if *rv > 5.0 { allowed = false; }
        }
        if allowed {
            if !active_keys.contains(&key) {
                if let Some(limit) = max_trades {
                    // Only allow opening new trades while completed < limit
                    if completed_trades >= limit { allowed = false; }
                }
            }
        }
        if !allowed {
            // Attempt to fast-skip the rest of this trade using summary hold_slots
            if let Some(slots) = hold_map.get(&key) {
                let mut to_skip = slots.saturating_sub(1);
                while to_skip > 0 {
                    if it.next().is_none() { break; }
                    processed += 1;
                    to_skip -= 1;
                }
                continue;
            }
            processed += 1; continue;
        }

        // Mark key active and remember sell_slot on first sight
        if !active_keys.contains(&key) { active_keys.insert(key.clone()); }
        if !key_sell_slot.contains_key(&key) { key_sell_slot.insert(key.clone(), sell_slot); }

        serde_json::to_writer(&mut out, &out_row)?;
        out.write_all(b"\n")?;
        processed += 1;
        written += 1;
        if let Some(limit) = max_rows {
            if written >= limit { break; }
        }
        // If we've reached the sell_slot for this trade, count completion
        if let Some(ss) = key_sell_slot.get(&key) {
            if *ss != 0 && slot == *ss {
                if active_keys.remove(&key) { completed_trades += 1; }
                if let Some(tlim) = max_trades { if completed_trades >= tlim { break; } }
            }
        }
        if processed % 2_000_000 == 0 {
            eprintln!("[rust_ingest] scanned={} written={} completed={} • last_mint={} • last_slot={}", processed, written, completed_trades, mint, slot);
        }
    }

    out.flush()?;
    Ok(())
}


