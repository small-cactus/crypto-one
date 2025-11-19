use anyhow::{anyhow, Result};
use ahash::{AHashMap, AHashSet};
use clap::Parser;
use csv::StringRecord;
use regex::Regex;
use serde::Serialize;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

#[derive(Parser, Debug)]
#[command(name = "rust_ingest", version, about = "Fast CSV -> JSONL ingest for sell/buy features")]
struct Args {
    /// Path to matched-slots CSV
    csv_path: String,
    /// Output JSONL path
    jsonl_path: String,
    /// Max rows to scan (0 = no limit)
    #[arg(default_value_t = 0)]
    max_rows: usize,
    /// Whitelist file (optional): lines of keys or users or mints
    #[arg(default_value_t = String::new())]
    whitelist_path: String,
    /// Exclude users file (optional)
    #[arg(default_value_t = String::new())]
    exclude_users_path: String,
    /// Max trades (optional)
    #[arg(default_value_t = 0)]
    _max_trades: usize,
    /// Minimum slots per trade (hint for prefilter; not strictly enforced here)
    #[arg(default_value_t = 0)]
    _min_slots: usize,
}

#[derive(Serialize, Default)]
struct RowOut {
    user: String,
    mint: String,
    buy_tx: String,
    buy_slot: i64,
    sell_tx: String,
    sell_slot: i64,
    slot: i64,
    block_time_ms: i64,
    snapshot_time: String,
    // core numeric
    price: f64,
    volume_m5: Option<f64>,
    vwap_distance: Option<f64>,
    volume_accel: Option<f64>,
    trend5m: Option<f64>,
    trend15m: Option<f64>,
    price_delta_pct: Option<f64>,
    price_velocity_3s: Option<f64>,
    price_accel: Option<f64>,
    rsi14: Option<f64>,
    rsi14_delta: Option<f64>,
    macd_fast: Option<f64>,
    macd_slow: Option<f64>,
    macd_hist: Option<f64>,
    macd_hist_delta: Option<f64>,
    buys_per_min: Option<f64>,
    buyer_sell_gap: Option<f64>,
    liquidity: Option<f64>,
    drawdown_5s: Option<f64>,
    buyers_total: Option<f64>,
    sellers_total: Option<f64>,
    buyers_total_log: Option<f64>,
    sellers_total_log: Option<f64>,
    age_min: Option<f64>,
    pair_age_log: Option<f64>,
    seconds_elapsed: Option<f64>,
}

fn load_set(path: &str) -> Result<AHashSet<String>> {
    if path.is_empty() || !Path::new(path).exists() {
        return Ok(AHashSet::new());
    }
    let f = File::open(path)?;
    let rdr = BufReader::new(f);
    let mut s = AHashSet::new();
    for line in rdr.lines() {
        let l = line?;
        let t = l.trim();
        if !t.is_empty() {
            s.insert(t.to_string());
        }
    }
    Ok(s)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let whitelist = load_set(&args.whitelist_path)?;
    let exclude_users = load_set(&args.exclude_users_path)?;

    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(true)
        .from_path(&args.csv_path)?;

    let headers = rdr.headers()?.clone();
    let mut out = File::create(&args.jsonl_path)?;
    let mut seen = AHashMap::<String, usize>::new();
    let mut nrows = 0usize;

    // snapshot_time derivation: block_time_ms → RFC3339
    let ts_re = Regex::new(r"^(?P<ms>\d+)$").unwrap();

    for rec in rdr.records() {
        if args.max_rows > 0 && nrows >= args.max_rows { break; }
        let rec = rec?;
        nrows += 1;

        // Fast field lookup
        let idx = |name: &str| headers.iter().position(|h| h == name);
    let get = |name: &str, r: &StringRecord| -> String {
        match idx(name).and_then(|i| r.get(i)) {
            Some(v) => v.to_string(),
            None => String::new(),
        }
    };

        let user = get("user", &rec);
        let mint = get("mint", &rec);
        let buy_tx = get("buy_tx", &rec);
        if user.is_empty() || mint.is_empty() || buy_tx.is_empty() { continue; }
        if exclude_users.contains(&user) { continue; }
        let key = format!("{}|{}|{}", user, mint, buy_tx);
        if !whitelist.is_empty() && !whitelist.contains(&key) && !whitelist.contains(&user) && !whitelist.contains(&mint) {
            continue;
        }

        let parse_i64 = |name: &str| -> i64 { get(name, &rec).parse::<f64>().unwrap_or(0.0) as i64 };
        let parse_f64 = |name: &str| -> Option<f64> {
            let v = get(name, &rec);
            if v.is_empty() || v == "\\N" { return None; }
            v.parse::<f64>().ok()
        };

        let block_time_ms = parse_i64("block_time_ms");
        let snapshot_time = if ts_re.is_match(&block_time_ms.to_string()) {
            // Seconds conversion: ms to seconds, then RFC3339 (UTC)
            let secs = (block_time_ms as f64 / 1000.0) as i64;
            // Basic RFC3339; let downstream parse as needed
            format!("{}", chrono::NaiveDateTime::from_timestamp_opt(secs, 0)
                .unwrap_or(chrono::NaiveDateTime::from_timestamp_opt(0,0).unwrap())
                .and_utc().to_rfc3339())
        } else { String::new() };

        let price = parse_f64("price").unwrap_or(0.0);
        let mut volume_m5 = parse_f64("volume_m5");
        if volume_m5.is_none() {
            // Some CSVs have volume_5m
            volume_m5 = parse_f64("volume_5m");
        }

        let row = RowOut {
            user, mint, buy_tx,
            buy_slot: parse_i64("buy_slot"),
            sell_tx: get("sell_tx", &rec),
            sell_slot: parse_i64("sell_slot"),
            slot: parse_i64("slot"),
            block_time_ms,
            snapshot_time,
            price,
            volume_m5,
            vwap_distance: parse_f64("vwap_distance"),
            volume_accel: parse_f64("volume_accel"),
            trend5m: parse_f64("trend5m"),
            trend15m: parse_f64("trend15m"),
            price_delta_pct: parse_f64("price_delta_pct"),
            price_velocity_3s: parse_f64("price_velocity_3s"),
            price_accel: parse_f64("price_accel"),
            rsi14: parse_f64("rsi14"),
            rsi14_delta: parse_f64("rsi14_delta"),
            macd_fast: parse_f64("macd_fast"),
            macd_slow: parse_f64("macd_slow"),
            macd_hist: parse_f64("macd_hist"),
            macd_hist_delta: parse_f64("macd_hist_delta"),
            buys_per_min: parse_f64("buys_per_min"),
            buyer_sell_gap: parse_f64("buyer_sell_gap"),
            liquidity: parse_f64("liquidity"),
            drawdown_5s: parse_f64("drawdown_5s"),
            buyers_total: parse_f64("buyers_total"),
            sellers_total: parse_f64("sellers_total"),
            buyers_total_log: parse_f64("buyers_total_log"),
            sellers_total_log: parse_f64("sellers_total_log"),
            age_min: parse_f64("age_min"),
            pair_age_log: parse_f64("pair_age_log"),
            seconds_elapsed: parse_f64("seconds_elapsed"),
        };

        serde_json::to_writer(&mut out, &row)?;
        out.write_all(b"\n")?;

        *seen.entry(key).or_insert(0) += 1;
    }

    Ok(())
}
