use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write, Seek, SeekFrom};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::thread;
use serde_json;

#[derive(Clone, Debug)]
struct TradeRecord {
    user: String,
    mint: String,
    buy_tx: String,
    buy_slot: i64,
    sell_slot: i64,
    current_slot: i64,
    price: f64,
    position_in_trade: f64,
    features: HashMap<String, f64>,
}

#[derive(Debug)]
struct TradeSequence {
    trade_key: String,
    records: Vec<TradeRecord>,
    min_price: f64,
    min_price_idx: usize,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: {} <input.csv> <output.jsonl> [--buy-sequences|--survival-labels|--multi-token-survival]", args[0]);
        eprintln!("  --buy-sequences: Generate buy training sequences (proximity scoring)");
        eprintln!("  --survival-labels: Generate survival modeling labels (time-to-event)");
        eprintln!("  --multi-token-survival: Generate multi-token survival data (200+ tokens, 50k+ examples)");
        std::process::exit(1);
    }

    let input_path = &args[1];
    let output_path = &args[2];
    let buy_mode = args.len() > 3 && args[3] == "--buy-sequences";
    let survival_mode = args.len() > 3 && args[3] == "--survival-labels";
    let multi_token_mode = args.len() > 3 && args[3] == "--multi-token-survival";

    println!("Processing large CSV file: {}", input_path);
    println!("Output: {}", output_path);
    if buy_mode {
        println!("Mode: Progressive buy sequence generation (sliding window, 1 timestep at a time)");
    } else if survival_mode {
        println!("Mode: Survival modeling labels (discrete time-to-event prediction)");
    } else if multi_token_mode {
        println!("Mode: Multi-token survival data generation (200+ tokens, 50k+ examples)");
    }

    let output_file = File::create(output_path).expect("Failed to create output file");
    let mut writer = BufWriter::new(output_file);
    let target_trades = 500;

    if buy_mode {
        // Enhanced buy sequence processing - do everything in Rust
        process_buy_sequences_complete(input_path, &mut writer, target_trades);
    } else if survival_mode {
        // Survival modeling label generation
        process_survival_labels_complete(input_path, &mut writer, target_trades);
    } else if multi_token_mode {
        // Multi-token survival data generation
        process_multi_token_survival(input_path, &mut writer);
    } else {
        let input_file = File::open(input_path).expect("Failed to open input file");
        let reader = BufReader::new(input_file);
        // Standard processing - original line-by-line approach
        let mut lines_processed = 0;
        let mut header_parsed = false;
        let mut column_indices = HashMap::new();

        for line in reader.lines() {
            let line = line.expect("Failed to read line");
            
            if !header_parsed {
                parse_header(&line, &mut column_indices);
                header_parsed = true;
                continue;
            }

            if let Some(processed_line) = process_standard(&line, &column_indices) {
                writeln!(writer, "{}", processed_line).expect("Failed to write line");
            }

            lines_processed += 1;
            if lines_processed % 1_000_000 == 0 {
                println!("Processed {} million lines...", lines_processed / 1_000_000);
            }
        }
        
        println!("Completed! Processed {} lines total.", lines_processed);
    }

    writer.flush().expect("Failed to flush output");
}

fn process_buy_sequences_complete(input_path: &str, writer: &mut BufWriter<File>, _target_trades: usize) {
    println!("Processing buy sequences with INTELLIGENT TRADE-BOUNDARY JUMPING...");
    
    let input_file = File::open(input_path).expect("Failed to open input file");
    let reader = BufReader::new(input_file);
    let mut lines_processed = 0;
    let mut header_parsed = false;
    let mut column_indices = HashMap::new();
    
    // INTELLIGENT JUMPING APPROACH: Use trade spans to skip efficiently
    let mut token_sequences: HashMap<String, Vec<TradeRecord>> = HashMap::new();
    let mut completed_tokens: HashSet<String> = HashSet::new();
    let mut total_examples_generated = 0;
    let sequences_per_token = 5;  // Reduced due to stricter filtering
    let target_tokens = 50;
    let max_lines_to_process = 100_000_000; // Very high limit since we're jumping
    
    // Track trade boundaries for intelligent skipping
    let mut current_trade_key = String::new();
    let mut current_trade_end_slot = 0i64;
    let mut skip_until_slot = 0i64;
    
    // ALL AVAILABLE FEATURES - comprehensive feature set for buy sequence modeling
    let meaningful_features = vec![
        "price", "volume_5m", "vwap_distance", "volume_accel", 
        "trend5m", "trend15m", "price_delta_pct", "price_velocity_3s", 
        "price_accel", "rsi14", "rsi14_delta", "macd_fast", "macd_slow", 
        "macd_hist", "macd_hist_delta", "buys_per_min", "buyer_sell_gap",
        "liquidity", "drawdown_5s", "buyers_total", "sellers_total",
        "buyers_total_log", "sellers_total_log", "age_min", "pair_age_log",
        "seconds_elapsed"
    ];
    
    for line in reader.lines() {
        let line = line.expect("Failed to read line");
        
        if !header_parsed {
            parse_header(&line, &mut column_indices);
            header_parsed = true;
            println!("Header parsed, starting INTELLIGENT JUMPING processing...");
            continue;
        }
        
        lines_processed += 1;
        
        // HARD LIMIT: Stop after processing max lines
        if lines_processed >= max_lines_to_process {
            println!("⏰ Reached max line limit ({}), processing collected tokens...", max_lines_to_process);
            break;
        }
        
        if let Some(record) = parse_trade_record(&line, &column_indices) {
            let token = record.mint.clone();
            let trade_key = format!("{}|{}|{}", record.user, record.mint, record.buy_tx);
            let current_slot = record.current_slot;
            let sell_slot = record.sell_slot;
            
            // INTELLIGENT SKIPPING: If we're in a skip zone, check if we can exit
            if skip_until_slot > 0 && current_slot < skip_until_slot {
                continue; // Still skipping this trade
            } else if skip_until_slot > 0 && current_slot >= skip_until_slot {
                skip_until_slot = 0; // Reset skip zone
            }
            
            // Quick check: if this token is completed, skip immediately without detailed processing
            if completed_tokens.contains(&token) {
                skip_until_slot = sell_slot;
                continue;
            }
            
            // Check if this is a new trade
            if trade_key != current_trade_key {
                current_trade_key = trade_key.clone();
                current_trade_end_slot = sell_slot;
                
                // Check if this token already has enough sequences
                let token_has_enough = token_sequences.contains_key(&token) && {
                    let mut trades: HashSet<String> = HashSet::new();
                    for rec in &token_sequences[&token] {
                        trades.insert(format!("{}|{}|{}", rec.user, rec.mint, rec.buy_tx));
                    }
                    trades.len() >= sequences_per_token
                };
                
                if token_has_enough {
                    skip_until_slot = sell_slot;
                    continue;
                } else {
                    if !token_sequences.contains_key(&token) {
                        println!("  📥 New token {} - collecting trade {}...", &token[..8], &trade_key[..20]);
                    }
                }
            }
            
            // If we're here, we want to collect this record
            let was_new_token = !token_sequences.contains_key(&token);
            token_sequences.entry(token.clone()).or_insert_with(Vec::new).push(record);
            
            // Check if any tokens are ready to process
            let tokens_to_process: Vec<String> = token_sequences.iter()
                .filter_map(|(tok, records)| {
                    let mut trades: HashSet<String> = HashSet::new();
                    for rec in records {
                        trades.insert(format!("{}|{}|{}", rec.user, rec.mint, rec.buy_tx));
                    }
                    if trades.len() >= sequences_per_token {
                        Some(tok.clone())
                    } else {
                        None
                    }
                })
                .collect();
            
            // Process all ready tokens immediately
            for ready_token in tokens_to_process {
                if completed_tokens.contains(&ready_token) {
                    continue;
                }
                
                println!("🔄 Processing ready token {} with {} trade sequences...", 
                         &ready_token[..8], sequences_per_token);
                
                let token_data = token_sequences.remove(&ready_token).unwrap();
                let examples = process_token_sequences(
                    &token_data, 
                    &meaningful_features,
                    writer
                );
                
                if examples > 0 {
                    total_examples_generated += examples;
                    println!("✅ Generated {} examples from token {}", examples, &ready_token[..8]);
                } else {
                    println!("❌ Token {} had no optimal points - excluded", &ready_token[..8]);
                }
                
                completed_tokens.insert(ready_token.clone());
                
                // Check if we have enough tokens
                if completed_tokens.len() >= target_tokens {
                    println!("🎯 Reached target of {} tokens with {} total examples", target_tokens, total_examples_generated);
                    break;
                }
            }
            
            // Early exit if we have enough tokens
            if completed_tokens.len() >= target_tokens {
                break;
            }
        }
        
        // Frequent progress reporting
        if lines_processed % 100_000 == 0 {
            println!("📊 Processed {} lines, completed {} tokens, collecting {} tokens, skip_until: {}", 
                     lines_processed, completed_tokens.len(), token_sequences.len(), skip_until_slot);
                     
            if !token_sequences.is_empty() {
                let current_tokens: Vec<String> = token_sequences.keys().take(5).map(|k| k[..8.min(k.len())].to_string()).collect();
                println!("    📋 Active tokens: {:?}, examples so far: {}", current_tokens, total_examples_generated);
            }
        }
    }
    
    // Process any remaining tokens that have some data
    println!("🔄 Processing remaining {} tokens...", token_sequences.len());
    for (remaining_token, token_data) in token_sequences {
        if completed_tokens.len() >= target_tokens {
            break;
        }
        
        let mut trades: HashSet<String> = HashSet::new();
        for rec in &token_data {
            trades.insert(format!("{}|{}|{}", rec.user, rec.mint, rec.buy_tx));
        }
        
        if trades.len() >= 5 {  // Lower threshold for remaining tokens
            println!("🔄 Processing remaining token {} with {} sequences...", &remaining_token[..8], trades.len());
            
            let examples = process_token_sequences(
                &token_data, 
                &meaningful_features,
                writer
            );
            
            if examples > 0 {
                total_examples_generated += examples;
                println!("✅ Generated {} examples from remaining token {}", examples, &remaining_token[..8]);
            }
            
            completed_tokens.insert(remaining_token);
        }
    }
    
    println!("Streaming processing complete:");
    println!("  Completed tokens: {}", completed_tokens.len());
    println!("  Total examples generated: {}", total_examples_generated);
}

fn process_token_sequences(token_records: &[TradeRecord], meaningful_features: &[&str], writer: &mut BufWriter<File>) -> usize {
    // Group records by trade sequence
    let mut trades: HashMap<String, Vec<TradeRecord>> = HashMap::new();
    for record in token_records {
        let trade_key = format!("{}|{}|{}", record.user, record.mint, record.buy_tx);
        trades.entry(trade_key).or_insert_with(Vec::new).push(record.clone());
    }
    
    let min_seq_len = 300;  // Minimum 300 slots (more inclusive)
    let max_seq_len = 3000; // Maximum 3000 slots (to capture wide range of actual trades)
    let max_window = 256;
    let max_examples_per_token = 1000;
    let max_examples_per_trade = 100;   // Increased since we have longer sequences
    let mut total_examples = 0;
    let mut has_optimal_points = false;
    
    let token_name = if !token_records.is_empty() {
        &token_records[0].mint[..8.min(token_records[0].mint.len())]
    } else {
        "unknown"
    };
    let total_trades = trades.len();
    println!("  Processing {} trade sequences for token {} (length filter: {}-{})...", 
             total_trades, token_name, min_seq_len, max_seq_len);
    
    let mut trade_count = 0;
    for (trade_key, mut records) in trades {
        trade_count += 1;
        
        // Check token-level limit first
        if total_examples >= max_examples_per_token {
            println!("  Token {} reached max examples limit ({}), stopping early", token_name, max_examples_per_token);
            break;
        }
        
        if trade_count % 5 == 0 {
            println!("    Processing trade {}/{} for token {}", trade_count, total_trades, token_name);
        }
        
        // Sort by current_slot
        records.sort_by_key(|r| r.current_slot);
        
        // STRICT length filtering: 300-800 sequences only
        if records.len() < min_seq_len || records.len() > max_seq_len {
            println!("      ❌ Skipping: wrong length ({} not in {}-{})", records.len(), min_seq_len, max_seq_len);
            continue;
        }
        
        // ENHANCED FILTERING AND ANALYSIS
        let prices: Vec<f64> = records.iter().map(|r| r.price).collect();
        let min_price = prices.iter().fold(f64::INFINITY, |a, &b| f64::min(a, b));
        let max_price = prices.iter().fold(0.0_f64, |a, &b| f64::max(a, b));
        
        // Filter 1: Skip if no significant price movement
        let volatility_pct = (max_price / min_price - 1.0) * 100.0;
        if volatility_pct < 15.0 {
            println!("      ❌ Skipping: insufficient volatility ({:.2}%)", volatility_pct);
            continue;
        }
        
        // Filter 2: Detect price manipulation patterns
        if detect_manipulation(&prices) {
            println!("      ❌ Skipping: detected artificial price pattern");
            continue;
        }
        
        // Filter 3: Find sustained bottom periods (not single minimums)
        let bottom_period_start = find_sustained_bottom_period(&prices, min_price);
        
        if bottom_period_start.is_none() {
            println!("      ❌ Skipping: no sustained bottom period found");
            continue;
        }
        
        let bottom_start_idx = bottom_period_start.unwrap();
        
        // Require at least 50 examples BEFORE the bottom period starts
        if bottom_start_idx < 50 {
            println!("      ❌ Skipping: insufficient lead time to bottom period ({} < 50)", bottom_start_idx);
            continue;
        }
        
        // Filter 4: Require sufficient data after bottom period starts for context
        if records.len() - bottom_start_idx < 20 {
            println!("      ❌ Skipping: insufficient context after bottom period");
            continue;
        }
        
        println!("      ✅ Trade {}: {} records, volatility {:.2}%, bottom period starts at {}", 
                 &trade_key[..20], records.len(), volatility_pct, bottom_start_idx);
        
        let mut trade_examples = 0;
        
        // CRITICAL: Only generate examples with sufficient lead time to bottom period
        // End timestep must be at least 40 steps before bottom period for prediction value
        let max_valid_end_timestep = if bottom_start_idx >= 40 {
            (bottom_start_idx - 39).min(records.len())  // At least 40 steps before bottom period
        } else {
            0  // Should have been filtered out above, but safety check
        };
        
        let max_end_timestep = max_valid_end_timestep.min(max_examples_per_trade + 256);
        let generation_start = 256.max(max_examples_per_trade); // Calculate generation_start here
        
        if max_end_timestep <= generation_start {
            println!("      ❌ No valid timesteps for gradient generation (max_end={}, gen_start={})", max_end_timestep, generation_start);
            continue;
        }
        
        println!("      📊 Generating examples from timestep {} to {} (bottom period at {})", 
                 generation_start, max_end_timestep, bottom_start_idx);
        
        // Generate progressive sequences with proper lead time at slot resolution
        // Start from reasonable window size, not min_seq_len (which is for filtering)
        for end_timestep in generation_start..max_end_timestep {
            // Check both token and trade limits
            if total_examples >= max_examples_per_token || trade_examples >= max_examples_per_trade {
                if trade_examples >= max_examples_per_trade {
                    println!("    Trade {} reached limit ({} examples), moving to next trade", &trade_key[..20], trade_examples);
                }
                break;
            }
            let current_timestep = end_timestep - 1;
            let current_price = records[current_timestep].price;
            
            // Calculate window bounds (sliding window logic)
            let window_start = if end_timestep <= max_window {
                0 // Growing window
            } else {
                end_timestep - max_window // Sliding window
            };
            
            // Extract features for the window
            let mut sequence_features = Vec::new();
            for i in window_start..end_timestep {
                let mut feature_vec = Vec::new();
                for feat_name in meaningful_features {
                    let val = records[i].features.get(*feat_name).unwrap_or(&0.0);
                    feature_vec.push(*val);
                }
                sequence_features.push(feature_vec);
            }
            
            // ENHANCED GRADIENT PROXIMITY SCORE: Distance-based scoring from bottom period start
            let proximity_score = calculate_bottom_proximity_score(
                current_timestep,
                bottom_start_idx,
                &records,
                current_price,
                min_price
            );
            
            // Track if this token has any optimal points (adjusted for bottom period scoring)
            if proximity_score > 0.05 {
                has_optimal_points = true;
            }
            
            // Calculate auxiliary labels
            let next_price = if current_timestep + 1 < records.len() {
                records[current_timestep + 1].price
            } else {
                current_price
            };
            
            let price_delta = (next_price - current_price) / current_price;
            
            let remaining_min = records[current_timestep..].iter()
                .map(|r| r.price)
                .fold(f64::INFINITY, f64::min);
            let drawdown_risk = if current_price > remaining_min {
                (current_price - remaining_min) / current_price
            } else {
                0.0
            };
            
            // Output progressive sequence
            let features_json: Vec<String> = sequence_features.iter()
                .map(|feat_vec| {
                    format!("[{}]", feat_vec.iter()
                        .map(|v| format!("{:.12}", v))
                        .collect::<Vec<_>>()
                        .join(","))
                })
                .collect();
            
            // Calculate additional metrics for output
            let lifecycle_position = current_timestep as f64 / records.len() as f64;
            let steps_to_bottom = if bottom_start_idx > current_timestep {
                bottom_start_idx - current_timestep
            } else {
                0
            };
            let distance_factor = if steps_to_bottom > 0 {
                (steps_to_bottom as f64).min(50.0) / 50.0
            } else {
                0.0
            };
            
            let output_record = format!(
                "{{\"trade_key\":\"{}\",\"end_timestep\":{},\"window_start\":{},\"window_size\":{},\"features\":[{}],\"proximity_score\":{:.6},\"price_delta\":{:.6},\"drawdown_risk\":{:.6},\"current_price\":{:.12},\"min_price\":{:.12},\"bottom_start_idx\":{},\"lifecycle_position\":{:.4},\"steps_to_bottom\":{},\"distance_factor\":{:.4}}}",
                trade_key,
                end_timestep,
                window_start,
                sequence_features.len(),
                features_json.join(","),
                proximity_score,
                price_delta,
                drawdown_risk,
                current_price,
                min_price,
                bottom_start_idx,
                lifecycle_position,
                steps_to_bottom,
                distance_factor
            );
            
            writeln!(writer, "{}", output_record).expect("Failed to write record");
            total_examples += 1;
            trade_examples += 1;
            
            // Progress logging every 500 examples
            if total_examples % 500 == 0 {
                println!("      Token {}: {} examples generated (trade {}/{}, timestep {})", 
                         token_name, total_examples, trade_count, total_trades, end_timestep);
            }
            
            // Show progress through individual trade sequences
            if trade_examples % 25 == 0 && trade_examples > 0 {
                println!("        Trade progress: {}/{} examples", trade_examples, max_examples_per_trade);
            }
        }
    }
    
    // Final status for this token
    println!("  Token {} finished: {} total examples, has_optimal_points: {}", 
             token_name, total_examples, has_optimal_points);
    
    // Return number of examples only if token has optimal points
    if has_optimal_points { total_examples } else { 0 }
}

fn process_survival_labels_complete(input_path: &str, writer: &mut BufWriter<File>, _target_trades: usize) {
    println!("Processing survival labels with time-to-event modeling...");
    
    let input_file = File::open(input_path).expect("Failed to open input file");
    let reader = BufReader::new(input_file);
    let mut lines_processed = 0;
    let mut header_parsed = false;
    let mut column_indices = HashMap::new();
    
    // Use same intelligent jumping approach
    let mut token_sequences: HashMap<String, Vec<TradeRecord>> = HashMap::new();
    let mut completed_tokens: HashSet<String> = HashSet::new();
    let mut total_examples_generated = 0;
    let sequences_per_token = 5;
    let target_tokens = 50;
    let max_lines_to_process = 100_000_000;
    
    // Track trade boundaries for intelligent skipping
    let mut current_trade_key = String::new();
    let mut skip_until_slot = 0i64;
    
    // ALL AVAILABLE FEATURES - comprehensive feature set for survival modeling
    let meaningful_features = vec![
        "price", "volume_5m", "vwap_distance", "volume_accel", 
        "trend5m", "trend15m", "price_delta_pct", "price_velocity_3s", 
        "price_accel", "rsi14", "rsi14_delta", "macd_fast", "macd_slow", 
        "macd_hist", "macd_hist_delta", "buys_per_min", "buyer_sell_gap",
        "liquidity", "drawdown_5s", "buyers_total", "sellers_total",
        "buyers_total_log", "sellers_total_log", "age_min", "pair_age_log",
        "seconds_elapsed"
    ];
    
    for line in reader.lines() {
        let line = line.expect("Failed to read line");
        
        if !header_parsed {
            parse_header(&line, &mut column_indices);
            header_parsed = true;
            println!("Header parsed, starting survival label processing...");
            continue;
        }
        
        lines_processed += 1;
        
        if lines_processed >= max_lines_to_process {
            println!("⏰ Reached max line limit ({}), processing collected tokens...", max_lines_to_process);
            break;
        }
        
        if let Some(record) = parse_trade_record(&line, &column_indices) {
            let token = record.mint.clone();
            let trade_key = format!("{}|{}|{}", record.user, record.mint, record.buy_tx);
            let current_slot = record.current_slot;
            let sell_slot = record.sell_slot;
            
            // INTELLIGENT SKIPPING logic (same as buy sequences)
            if skip_until_slot > 0 && current_slot < skip_until_slot {
                continue;
            } else if skip_until_slot > 0 && current_slot >= skip_until_slot {
                skip_until_slot = 0;
            }
            
            if completed_tokens.contains(&token) {
                skip_until_slot = sell_slot;
                continue;
            }
            
            if trade_key != current_trade_key {
                current_trade_key = trade_key.clone();
                
                let token_has_enough = token_sequences.contains_key(&token) && {
                    let mut trades: HashSet<String> = HashSet::new();
                    for rec in &token_sequences[&token] {
                        trades.insert(format!("{}|{}|{}", rec.user, rec.mint, rec.buy_tx));
                    }
                    trades.len() >= sequences_per_token
                };
                
                if token_has_enough {
                    skip_until_slot = sell_slot;
                    continue;
                } else {
                    if !token_sequences.contains_key(&token) {
                        println!("  📥 New token {} - collecting trade {}...", &token[..8], &trade_key[..20]);
                    }
                }
            }
            
            token_sequences.entry(token.clone()).or_insert_with(Vec::new).push(record);
            
            // Check if any tokens are ready to process
            let tokens_to_process: Vec<String> = token_sequences.iter()
                .filter_map(|(tok, records)| {
                    let mut trades: HashSet<String> = HashSet::new();
                    for rec in records {
                        trades.insert(format!("{}|{}|{}", rec.user, rec.mint, rec.buy_tx));
                    }
                    if trades.len() >= sequences_per_token {
                        Some(tok.clone())
                    } else {
                        None
                    }
                })
                .collect();
            
            // Process all ready tokens immediately
            for ready_token in tokens_to_process {
                if completed_tokens.contains(&ready_token) {
                    continue;
                }
                
                println!("🔄 Processing ready token {} for survival labels...", &ready_token[..8]);
                
                let token_data = token_sequences.remove(&ready_token).unwrap();
                let examples = process_token_survival_labels(
                    &token_data, 
                    &meaningful_features,
                    writer
                );
                
                if examples > 0 {
                    total_examples_generated += examples;
                    println!("✅ Generated {} survival examples from token {}", examples, &ready_token[..8]);
                } else {
                    println!("❌ Token {} had no valid bottom events - excluded", &ready_token[..8]);
                }
                
                completed_tokens.insert(ready_token.clone());
                
                if completed_tokens.len() >= target_tokens {
                    println!("🎯 Reached target of {} tokens with {} total survival examples", target_tokens, total_examples_generated);
                    break;
                }
            }
            
            if completed_tokens.len() >= target_tokens {
                break;
            }
        }
        
        if lines_processed % 100_000 == 0 {
            println!("📊 Processed {} lines, completed {} tokens, survival examples: {}", 
                     lines_processed, completed_tokens.len(), total_examples_generated);
        }
    }
    
    // Process remaining tokens
    println!("🔄 Processing remaining {} tokens for survival labels...", token_sequences.len());
    for (remaining_token, token_data) in token_sequences {
        if completed_tokens.len() >= target_tokens {
            break;
        }
        
        let mut trades: HashSet<String> = HashSet::new();
        for rec in &token_data {
            trades.insert(format!("{}|{}|{}", rec.user, rec.mint, rec.buy_tx));
        }
        
        if trades.len() >= 5 {
            println!("🔄 Processing remaining token {} for survival labels...", &remaining_token[..8]);
            
            let examples = process_token_survival_labels(
                &token_data, 
                &meaningful_features,
                writer
            );
            
            if examples > 0 {
                total_examples_generated += examples;
                println!("✅ Generated {} survival examples from remaining token {}", examples, &remaining_token[..8]);
            }
            
            completed_tokens.insert(remaining_token);
        }
    }
    
    println!("Survival label processing complete:");
    println!("  Completed tokens: {}", completed_tokens.len());
    println!("  Total survival examples generated: {}", total_examples_generated);
}

fn process_token_survival_labels(token_records: &[TradeRecord], meaningful_features: &[&str], writer: &mut BufWriter<File>) -> usize {
    // Group records by trade sequence
    let mut trades: HashMap<String, Vec<TradeRecord>> = HashMap::new();
    for record in token_records {
        let trade_key = format!("{}|{}|{}", record.user, record.mint, record.buy_tx);
        trades.entry(trade_key).or_insert_with(Vec::new).push(record.clone());
    }
    
    let min_seq_len = 300;
    let max_seq_len = 3000;
    let max_window = 256;
    let max_horizon = 60; // Maximum prediction horizon for survival model (increased to capture events at 49)
    let target_offset = 5; // 2 seconds = 5 slots at 400ms
    let max_examples_per_token = 1000;
    let max_examples_per_trade = 100;
    let mut total_examples = 0;
    let mut has_valid_events = false;
    
    let token_name = if !token_records.is_empty() {
        &token_records[0].mint[..8.min(token_records[0].mint.len())]
    } else {
        "unknown"
    };
    let total_trades = trades.len();
    println!("  Processing {} trade sequences for survival labels (token {})...", total_trades, token_name);
    
    let mut trade_count = 0;
    for (trade_key, mut records) in trades {
        trade_count += 1;
        
        if total_examples >= max_examples_per_token {
            println!("  Token {} reached max examples limit ({}), stopping early", token_name, max_examples_per_token);
            break;
        }
        
        if trade_count % 5 == 0 {
            println!("    Processing trade {}/{} for token {}", trade_count, total_trades, token_name);
        }
        
        // Sort by current_slot
        records.sort_by_key(|r| r.current_slot);
        
        // Apply same filtering as buy sequences
        if records.len() < min_seq_len || records.len() > max_seq_len {
            println!("      ❌ Skipping: wrong length ({} not in {}-{})", records.len(), min_seq_len, max_seq_len);
            continue;
        }
        
        let prices: Vec<f64> = records.iter().map(|r| r.price).collect();
        let min_price = prices.iter().fold(f64::INFINITY, |a, &b| f64::min(a, b));
        let max_price = prices.iter().fold(0.0_f64, |a, &b| f64::max(a, b));
        
        let volatility_pct = (max_price / min_price - 1.0) * 100.0;
        if volatility_pct < 15.0 {
            println!("      ❌ Skipping: insufficient volatility ({:.2}%)", volatility_pct);
            continue;
        }
        
        if detect_manipulation(&prices) {
            println!("      ❌ Skipping: detected artificial price pattern");
            continue;
        }
        
        // Find all bottom events in this sequence
        let bottom_events = find_all_bottom_events(&prices, min_price);
        
        if bottom_events.is_empty() {
            println!("      ❌ Skipping: no sustained bottom events found");
            continue;
        }
        
        println!("      ✅ Trade {}: {} records, {} bottom events, volatility {:.2}%", 
                 &trade_key[..20], records.len(), bottom_events.len(), volatility_pct);
        
        let mut trade_examples = 0;
        
        // Generate survival labels for each timestep
        for t in 0..records.len() {
            if total_examples >= max_examples_per_token || trade_examples >= max_examples_per_trade {
                break;
            }
            
            // Calculate window bounds (same as buy sequences)
            let end_timestep = t + 1;
            let window_start = if end_timestep <= max_window {
                0
            } else {
                end_timestep - max_window
            };
            
            // Skip if window is too small
            if end_timestep - window_start < 32 {
                continue;
            }
            
            // Extract features for the window
            let mut sequence_features = Vec::new();
            for i in window_start..end_timestep {
                let mut feature_vec = Vec::new();
                for feat_name in meaningful_features {
                    let val = records[i].features.get(*feat_name).unwrap_or(&0.0);
                    feature_vec.push(*val);
                }
                sequence_features.push(feature_vec);
            }
            
            // Find next bottom event after current timestep
            let (time_to_bottom, censored, is_action_time) = calculate_survival_labels(
                t, 
                &bottom_events, 
                max_horizon, 
                target_offset
            );
            
            // Track if this token has any valid events
            if !censored {
                has_valid_events = true;
            }
            
            // Format features as nested array
            let features_json: Vec<String> = sequence_features.iter()
                .map(|feat_vec| {
                    format!("[{}]", feat_vec.iter()
                        .map(|v| format!("{:.12}", v))
                        .collect::<Vec<_>>()
                        .join(","))
                })
                .collect();
            
            // Output survival record
            let output_record = format!(
                "{{\"trade_key\":\"{}\",\"timestep\":{},\"features\":[{}],\"time_to_bottom\":{},\"censored\":{},\"is_action_time\":{},\"current_price\":{:.12}}}",
                trade_key,
                t,
                features_json.join(","),
                time_to_bottom,
                censored,
                is_action_time,
                records[t].price
            );
            
            writeln!(writer, "{}", output_record).expect("Failed to write record");
            total_examples += 1;
            trade_examples += 1;
            
            if total_examples % 500 == 0 {
                println!("      Token {}: {} survival examples generated", token_name, total_examples);
            }
        }
    }
    
    println!("  Token {} finished: {} total survival examples, has_valid_events: {}", 
             token_name, total_examples, has_valid_events);
    
    if has_valid_events { total_examples } else { 0 }
}

fn find_all_bottom_events(prices: &[f64], _min_price: f64) -> Vec<usize> {
    // ROBUST BOTTOM DETECTION ALGORITHM - using curvature + drawdown + rebound
    find_bottoms_robust(prices, 5, 0.003, 0.001, 20)
}

fn find_bottoms_robust(prices: &[f64], radius: usize, min_dd: f64, rebound: f64, lookahead: usize) -> Vec<usize> {
    let mut bottoms = Vec::new();
    let n = prices.len();
    
    if n < 2 * radius + lookahead {
        return bottoms;
    }
    
    for i in radius..(n - radius) {
        let window_start = i - radius;
        let window_end = i + radius + 1;
        let window = &prices[window_start..window_end];
        
        // Check if this is a local minimum within radius
        if prices[i] != window.iter().fold(f64::INFINITY, |a, &b| f64::min(a, b)) {
            continue;
        }
        
        // Calculate drawdown from previous peak
        let lookback_window = 20.min(i);
        if lookback_window > 0 {
            let prev_max = prices[i.saturating_sub(lookback_window)..=i]
                .iter()
                .fold(0.0_f64, |a, &b| f64::max(a, b));
            let drawdown_pct = (prev_max - prices[i]) / prev_max.max(1e-9);
            
            if drawdown_pct < min_dd {
                continue;
            }
        }
        
        // Check rebound after the bottom
        if i + lookahead < n {
            let future_prices = &prices[i+1..=(i+lookahead).min(n-1)];
            let future_max = future_prices.iter().fold(0.0_f64, |a, &b| f64::max(a, b));
            let rebound_pct = (future_max - prices[i]) / prices[i].max(1e-9);
            
            if rebound_pct < rebound {
                continue;
            }
        }
        
        bottoms.push(i);
    }
    
    bottoms
}

fn calculate_survival_labels(
    current_timestep: usize,
    bottom_events: &[usize],
    max_horizon: usize,
    target_offset: usize
) -> (usize, bool, bool) {
    // Find next bottom event after current timestep - this is the real Δ = bottom_index - t
    let next_bottom = bottom_events.iter()
        .find(|&&bottom_idx| bottom_idx > current_timestep)
        .copied();
    
    match next_bottom {
        Some(bottom_idx) => {
            // Real time-to-bottom calculation: Δ = bottom_index - current_timestep
            let delta = bottom_idx - current_timestep;
            
            if delta <= max_horizon {
                // Within prediction horizon - not censored (real ground truth)
                let censored = false;
                
                // More flexible action time: within ±2 of target offset for better training signal
                let is_action_time = delta >= (target_offset.saturating_sub(2)) && 
                                   delta <= (target_offset + 2);
                
                (delta, censored, is_action_time)
            } else {
                // Beyond prediction horizon - censored (Δ > K)
                (max_horizon + 1, true, false)
            }
        }
        None => {
            // No future bottom event found - censored
            (max_horizon + 1, true, false)
        }
    }
}

fn parse_trade_record(line: &str, column_indices: &HashMap<String, usize>) -> Option<TradeRecord> {
    let fields: Vec<&str> = line.split(',').collect();
    
    // Extract key fields
    let user = get_field(&fields, "user", column_indices)?.to_string();
    let mint = get_field(&fields, "mint", column_indices)?.to_string();
    let buy_tx = get_field(&fields, "buy_tx", column_indices)?.to_string();
    let buy_slot = get_field(&fields, "buy_slot", column_indices)?.parse::<i64>().ok()?;
    let sell_slot = get_field(&fields, "sell_slot", column_indices)?.parse::<i64>().ok()?;
    let current_slot = get_field(&fields, "slot", column_indices)?.parse::<i64>().ok()?;
    let price = get_field(&fields, "price", column_indices)?.parse::<f64>().ok()?;
    
    // Only process data within the trade window
    if current_slot < buy_slot || current_slot > sell_slot {
        return None;
    }
    
    // Calculate position in trade sequence
    let trade_length = sell_slot - buy_slot;
    if trade_length <= 0 {
        return None;
    }
    
    let position_in_trade = (current_slot - buy_slot) as f64 / trade_length as f64;
    
    // Extract all features
    let mut features = HashMap::new();
    let feature_columns = [
        "price", "volume_5m", "vwap_distance", "volume_accel", 
        "trend5m", "trend15m", "price_delta_pct", "price_velocity_3s", 
        "price_accel", "rsi14", "rsi14_delta", "macd_fast", "macd_slow", 
        "macd_hist", "macd_hist_delta", "buys_per_min", "buyer_sell_gap",
        "liquidity", "drawdown_5s", "buyers_total", "sellers_total",
        "buyers_total_log", "sellers_total_log", "age_min", "pair_age_log",
        "seconds_elapsed"
    ];
    
    for col in &feature_columns {
        if let Some(val_str) = get_field(&fields, col, column_indices) {
            if let Ok(val) = val_str.parse::<f64>() {
                features.insert(col.to_string(), val);
            }
        }
    }
    
    Some(TradeRecord {
        user,
        mint,
        buy_tx,
        buy_slot,
        sell_slot,
        current_slot,
        price,
        position_in_trade,
        features,
    })
}

fn parse_header(header: &str, column_indices: &mut HashMap<String, usize>) {
    for (i, column) in header.split(',').enumerate() {
        let clean_col = column.trim().trim_matches('"');
        column_indices.insert(clean_col.to_string(), i);
    }
    
    println!("Found {} columns in CSV header", column_indices.len());
    
    // Check for required columns
    let required_cols = ["user", "mint", "buy_tx", "buy_slot", "sell_slot", "slot", "price"];
    for col in &required_cols {
        if !column_indices.contains_key(*col) {
            eprintln!("Warning: Required column '{}' not found", col);
        }
    }
}

fn get_field<'a>(fields: &'a [&str], column: &str, indices: &HashMap<String, usize>) -> Option<&'a str> {
    let index = indices.get(column)?;
    let field = fields.get(*index)?;
    let cleaned = field.trim().trim_matches('"');
    
    // Skip empty or null values
    if cleaned.is_empty() || cleaned == "\\N" {
        return None;
    }
    
    Some(cleaned)
}

fn process_standard(line: &str, column_indices: &HashMap<String, usize>) -> Option<String> {
    // Standard processing - just convert CSV to JSONL
    let fields: Vec<&str> = line.split(',').collect();
    
    let user = get_field(&fields, "user", column_indices)?;
    let mint = get_field(&fields, "mint", column_indices)?;
    let slot = get_field(&fields, "slot", column_indices)?;
    let price = get_field(&fields, "price", column_indices)?;

    let record = format!(
        "{{\"user\":\"{}\",\"mint\":\"{}\",\"slot\":{},\"price\":{}}}",
        escape_json(user),
        escape_json(mint),
        slot,
        price
    );

    Some(record)
}

fn detect_manipulation(prices: &[f64]) -> bool {
    if prices.len() < 20 {
        return false;
    }
    
    // Test 1: Detect sine wave patterns (artificial manipulation)
    let mut sine_score = 0.0;
    let window_size = 10;
    for i in window_size..(prices.len() - window_size) {
        let before_avg = prices[i-window_size..i].iter().sum::<f64>() / window_size as f64;
        let after_avg = prices[i..i+window_size].iter().sum::<f64>() / window_size as f64;
        let current = prices[i];
        
        // Check for oscillation pattern
        if (current - before_avg).abs() > (after_avg - before_avg).abs() * 2.0 {
            sine_score += 1.0;
        }
    }
    
    let sine_ratio = sine_score / (prices.len() - 2 * window_size) as f64;
    if sine_ratio > 0.3 {
        return true; // Likely artificial sine wave
    }
    
    // Test 2: Detect perfect mathematical progressions
    let mut perfect_steps = 0;
    for i in 1..prices.len()-1 {
        let diff1 = prices[i] - prices[i-1];
        let diff2 = prices[i+1] - prices[i];
        if (diff1 - diff2).abs() < 1e-12 && diff1.abs() > 1e-12 {
            perfect_steps += 1;
        }
    }
    
    if perfect_steps > prices.len() / 3 {
        return true; // Too many perfect step sizes
    }
    
    // Test 3: Detect unrealistic volatility spikes
    let price_changes: Vec<f64> = prices.windows(2)
        .map(|w| (w[1] - w[0]) / w[0])
        .collect();
    
    let extreme_changes = price_changes.iter()
        .filter(|&&change| change.abs() > 0.5) // 50% moves
        .count();
    
    if extreme_changes > prices.len() / 10 {
        return true; // Too many extreme moves
    }
    
    // Test 4: Detect flat periods (bot trading)
    let mut flat_periods = 0;
    for i in 1..prices.len() {
        if (prices[i] - prices[i-1]).abs() < 1e-12 {
            flat_periods += 1;
        }
    }
    
    if flat_periods > prices.len() / 2 {
        return true; // Too many identical prices
    }
    
    false
}

fn find_sustained_bottom_period(prices: &[f64], min_price: f64) -> Option<usize> {
    if prices.len() < 50 {
        return None;
    }
    
    // Define bottom threshold as within 15% of absolute minimum
    let bottom_threshold = min_price * 1.15;
    let min_bottom_duration = 20; // Minimum 20 consecutive timesteps in bottom zone
    
    // Find periods where price stays below threshold for sustained time
    let mut longest_bottom_start = None;
    let mut longest_bottom_duration = 0;
    
    let mut current_bottom_start = None;
    let mut current_bottom_duration = 0;
    
    for (i, &price) in prices.iter().enumerate() {
        if price <= bottom_threshold {
            // We're in the bottom zone
            if current_bottom_start.is_none() {
                current_bottom_start = Some(i);
                current_bottom_duration = 1;
            } else {
                current_bottom_duration += 1;
            }
        } else {
            // We've exited the bottom zone
            if let Some(start_idx) = current_bottom_start {
                if current_bottom_duration >= min_bottom_duration && current_bottom_duration > longest_bottom_duration {
                    longest_bottom_start = Some(start_idx);
                    longest_bottom_duration = current_bottom_duration;
                }
            }
            current_bottom_start = None;
            current_bottom_duration = 0;
        }
    }
    
    // Check final period if we ended in bottom zone
    if let Some(start_idx) = current_bottom_start {
        if current_bottom_duration >= min_bottom_duration && current_bottom_duration > longest_bottom_duration {
            longest_bottom_start = Some(start_idx);
            longest_bottom_duration = current_bottom_duration;
        }
    }
    
    if longest_bottom_duration >= min_bottom_duration {
        println!("      🎯 Found sustained bottom period: start={}, duration={} steps", 
                 longest_bottom_start.unwrap(), longest_bottom_duration);
        longest_bottom_start
    } else {
        None
    }
}

fn calculate_bottom_proximity_score(
    current_timestep: usize,
    bottom_start_timestep: usize, // Start of sustained bottom period
    records: &[TradeRecord],
    current_price: f64,
    min_price: f64
) -> f64 {
    // Rule 1: Never give high scores if we're at or after the bottom period
    if current_timestep >= bottom_start_timestep {
        // We're in or after the bottom period - give low recovery-based score
        let steps_after_bottom = current_timestep - bottom_start_timestep;
        if steps_after_bottom <= 15 {
            // Early in bottom period - some value but low
            let recovery_factor = 1.0 - (steps_after_bottom as f64 / 15.0);
            return 0.08 * recovery_factor; // Max 0.08 for being in bottom period
        } else {
            return 0.02; // Very low for being past bottom period
        }
    }
    
    // Rule 2: Calculate distance-based score for BEFORE bottom period (predictive)
    let steps_to_bottom = bottom_start_timestep - current_timestep;
    
    // Base gradient: closer to bottom period start = higher score
    let distance_score = if steps_to_bottom <= 10 {
        // Very close approach zone: 1-10 steps before bottom
        let normalized_distance = (10 - steps_to_bottom) as f64 / 10.0;
        0.8 + normalized_distance * 0.2 // 0.8 to 1.0 range - very high scores
    } else if steps_to_bottom <= 25 {
        // Close approach zone: 10-25 steps before bottom
        let normalized_distance = (25 - steps_to_bottom) as f64 / 15.0;
        0.4 + normalized_distance * 0.4 // 0.4 to 0.8 range
    } else if steps_to_bottom <= 50 {
        // Medium approach zone: 25-50 steps before bottom
        let normalized_distance = (50 - steps_to_bottom) as f64 / 25.0;
        0.15 + normalized_distance * 0.25 // 0.15 to 0.4 range
    } else if steps_to_bottom <= 100 {
        // Far approach zone: 50-100 steps before bottom
        let normalized_distance = (100 - steps_to_bottom) as f64 / 50.0;
        0.05 + normalized_distance * 0.1 // 0.05 to 0.15 range
    } else {
        // Very far - minimal signal
        0.02
    };
    
    // Rule 3: Adjust based on downward price momentum (is price trending toward bottom?)
    let momentum_factor = if current_timestep >= 10 {
        let lookback_window = 10.min(current_timestep);
        let recent_prices: Vec<f64> = records[current_timestep-lookback_window..current_timestep]
            .iter()
            .map(|r| r.price)
            .collect();
        
        if recent_prices.len() >= 5 {
            // Calculate if price is trending downward (toward bottom)
            let recent_trend = (recent_prices.last().unwrap() - recent_prices.first().unwrap()) / recent_prices.first().unwrap();
            
            if recent_trend < -0.05 {
                // Strong downward trend - boost score
                1.4
            } else if recent_trend < -0.02 {
                // Mild downward trend
                1.1
            } else if recent_trend > 0.02 {
                // Upward trend - reduce score
                0.7
            } else {
                // Sideways - neutral
                1.0
            }
        } else {
            1.0
        }
    } else {
        1.0
    };
    
    // Rule 4: Adjust based on current price relative to minimum 
    let price_position_factor = if min_price > 0.0 {
        let price_ratio = current_price / min_price;
        if price_ratio > 3.0 {
            // Current price much higher - excellent buy signal potential
            1.3
        } else if price_ratio > 1.5 {
            // Good elevation above minimum
            1.1
        } else if price_ratio < 1.1 {
            // Too close to minimum already - less predictive value
            0.6
        } else {
            1.0
        }
    } else {
        1.0
    };
    
    // Final score calculation
    let raw_score = distance_score * momentum_factor * price_position_factor;
    
    // Clamp to valid range
    raw_score.max(0.0).min(1.0)
}

fn calculate_gradient_proximity_score(
    current_timestep: usize,
    optimal_timestep: usize, // min_price_idx
    records: &[TradeRecord],
    current_price: f64,
    optimal_price: f64
) -> f64 {
    // Rule 1: Never give high scores if we're at or very near the optimal point
    let distance_from_optimal = (current_timestep as i32 - optimal_timestep as i32).abs();
    if distance_from_optimal < 5 {
        return 0.0; // Too close to optimal - not predictive
    }
    
    // Rule 2: Only score points that are BEFORE the optimal point (predictive)
    if current_timestep >= optimal_timestep {
        // We're after the optimal point - give recovery-based score only
        let steps_after_optimal = current_timestep - optimal_timestep;
        if steps_after_optimal <= 10 {
            // Early recovery phase - some value but low
            let recovery_factor = 1.0 - (steps_after_optimal as f64 / 10.0);
            return 0.05 * recovery_factor; // Max 0.05 for post-optimal
        } else {
            return 0.0; // Too far after optimal
        }
    }
    
    // Rule 3: Calculate distance-based gradient for predictive signals
    let steps_to_optimal = optimal_timestep - current_timestep;
    
    // Base gradient: closer to optimal = higher score, but not too close
    let distance_score = if steps_to_optimal <= 5 {
        0.0 // Too close - no predictive value
    } else if steps_to_optimal <= 15 {
        // Close approach zone: 5-15 steps before optimal
        let normalized_distance = (15 - steps_to_optimal) as f64 / 10.0;
        0.8 + normalized_distance * 0.2 // 0.8 to 1.0 range
    } else if steps_to_optimal <= 30 {
        // Medium approach zone: 15-30 steps before optimal
        let normalized_distance = (30 - steps_to_optimal) as f64 / 15.0;
        0.4 + normalized_distance * 0.4 // 0.4 to 0.8 range
    } else if steps_to_optimal <= 50 {
        // Far approach zone: 30-50 steps before optimal
        let normalized_distance = (50 - steps_to_optimal) as f64 / 20.0;
        0.1 + normalized_distance * 0.3 // 0.1 to 0.4 range
    } else {
        // Very far - minimal signal
        0.05
    };
    
    // Rule 4: Adjust based on price trajectory leading to optimal
    let price_momentum_factor = if current_timestep > 5 {
        let lookback_window = 5.min(current_timestep);
        let recent_prices: Vec<f64> = records[current_timestep-lookback_window..current_timestep]
            .iter()
            .map(|r| r.price)
            .collect();
        
        // Check if price is trending toward optimal
        let trend_toward_optimal: f64 = if recent_prices.len() >= 3 {
            let recent_avg = recent_prices.iter().sum::<f64>() / recent_prices.len() as f64;
            let price_vs_recent = (current_price - recent_avg) / recent_avg;
            let optimal_vs_recent = (optimal_price - recent_avg) / recent_avg;
            
            // If current price movement is in same direction as optimal, boost score
            if price_vs_recent * optimal_vs_recent > 0.0 {
                1.2 // Boost for good momentum
            } else {
                0.8 // Reduce for wrong momentum
            }
        } else {
            1.0
        };
        
        trend_toward_optimal.max(0.5_f64).min(1.5_f64) // Clamp factor
    } else {
        1.0
    };
    
    // Rule 5: Adjust based on current price relative to optimal
    let price_position_factor = if optimal_price > 0.0 {
        let price_ratio = current_price / optimal_price;
        if price_ratio < 0.8 {
            0.5 // Current price too low relative to optimal - less predictive
        } else if price_ratio > 2.0 {
            1.5 // Current price much higher - more valuable signal
        } else {
            1.0 // Reasonable range
        }
    } else {
        1.0
    };
    
    // Final score calculation
    let raw_score = distance_score * price_momentum_factor * price_position_factor;
    
    // Clamp to valid range
    raw_score.max(0.0).min(1.0)
}

fn escape_json(s: &str) -> String {
    s.replace('\\', "\\\\")
     .replace('"', "\\\"")
     .replace('\n', "\\n")
     .replace('\r', "\\r")
     .replace('\t', "\\t")
}

fn process_multi_token_survival(input_path: &str, writer: &mut BufWriter<File>) {
    println!("🚀 MULTI-TOKEN SURVIVAL DATA GENERATION");
    println!("Target: 200+ tokens, 50k+ examples");
    
    let input_file = File::open(input_path).expect("Failed to open input file");
    let reader = BufReader::new(input_file);
    let mut lines_processed = 0;
    let mut header_parsed = false;
    let mut column_indices = HashMap::new();
    
    // Multi-token sampling strategy
    let mut token_sequences: HashMap<String, Vec<TradeRecord>> = HashMap::new();
    let mut completed_tokens: HashSet<String> = HashSet::new();
    let mut unique_tokens_seen: HashSet<String> = HashSet::new();
    let mut total_examples_generated = 0;
    
    let target_tokens = 250;  // Target number of tokens
    let examples_per_token = 200;  // Target examples per token
    let max_examples_total = 50000;  // Hard limit
    let max_lines_to_process = 200_000_000;  // Generous line limit
    
    // Sampling parameters  
    let sequences_per_token = 10;  // More sequences per token
    let line_skip_factor = 1000;  // Skip lines for efficiency
    let mut line_counter = 0;
    
    println!("📊 Strategy: Sample every {}th line to efficiently cover diverse tokens", line_skip_factor);
    
    for line in reader.lines() {
        let line = line.expect("Failed to read line");
        
        if !header_parsed {
            parse_header(&line, &mut column_indices);
            header_parsed = true;
            println!("Header parsed, starting MULTI-TOKEN sampling...");
            continue;
        }
        
        line_counter += 1;
        lines_processed += 1;
        
        // Skip lines for efficiency (sample every Nth line)
        if line_counter % line_skip_factor != 0 {
            continue;
        }
        
        // Hard limits
        if lines_processed >= max_lines_to_process {
            println!("⏰ Reached max line limit, finalizing tokens...");
            break;
        }
        
        if total_examples_generated >= max_examples_total {
            println!("🎯 Reached target examples ({}), stopping...", max_examples_total);
            break;
        }
        
        if completed_tokens.len() >= target_tokens {
            println!("🎯 Reached target tokens ({}), stopping...", target_tokens);
            break;
        }
        
        if let Some(record) = parse_trade_record(&line, &column_indices) {
            let token = record.mint.clone();
            unique_tokens_seen.insert(token.clone());
            
            // Skip if this token is already completed
            if completed_tokens.contains(&token) {
                continue;
            }
            
            // Group records by token
            token_sequences.entry(token.clone()).or_insert_with(Vec::new).push(record);
            
            // Process token when we have enough data
            let current_sequence = token_sequences.get(&token).unwrap();
            if current_sequence.len() >= 1000 {  // Process with substantial data
                let examples = generate_multi_token_survival_examples(current_sequence, &token, examples_per_token);
                
                for example in examples {
                    if total_examples_generated >= max_examples_total {
                        break;
                    }
                    
                    writeln!(writer, "{}", example).expect("Failed to write survival example");
                    total_examples_generated += 1;
                }
                
                completed_tokens.insert(token.clone());
                token_sequences.remove(&token);  // Free memory
                
                println!("✅ Completed token {} | Examples: {} | Total tokens: {}/{}", 
                        token, examples_per_token, completed_tokens.len(), target_tokens);
            }
        }
        
        // Progress reporting
        if lines_processed % 10_000_000 == 0 {
            println!("📈 Progress: {}M lines | {} unique tokens seen | {} completed | {} examples generated",
                    lines_processed / 1_000_000, unique_tokens_seen.len(), completed_tokens.len(), total_examples_generated);
        }
    }
    
    // Process remaining partial tokens
    println!("🔄 Processing remaining partial tokens...");
    for (token, sequence) in token_sequences.iter() {
        if completed_tokens.contains(token) || sequence.len() < 300 {
            continue;  // Skip small sequences
        }
        
        let remaining_budget = max_examples_total - total_examples_generated;
        if remaining_budget <= 0 {
            break;
        }
        
        let examples_to_generate = remaining_budget.min(examples_per_token / 2);  // Reduced for partial tokens
        let examples = generate_multi_token_survival_examples(sequence, token, examples_to_generate);
        
        for example in examples {
            if total_examples_generated >= max_examples_total {
                break;
            }
            
            writeln!(writer, "{}", example).expect("Failed to write survival example");
            total_examples_generated += 1;
        }
        
        completed_tokens.insert(token.clone());
        println!("✅ Partial token {} | Examples: {} | Total: {}", 
                token, examples_to_generate, total_examples_generated);
    }
    
    println!("🎉 MULTI-TOKEN SURVIVAL GENERATION COMPLETED!");
    println!("📊 Final stats:");
    println!("   🔸 Unique tokens seen: {}", unique_tokens_seen.len());
    println!("   🔸 Completed tokens: {}", completed_tokens.len());
    println!("   🔸 Total examples generated: {}", total_examples_generated);
    println!("   🔸 Lines processed: {}", lines_processed);
    println!("   🔸 Average examples per token: {:.1}", total_examples_generated as f64 / completed_tokens.len() as f64);
}

fn generate_multi_token_survival_examples(sequence: &[TradeRecord], token: &str, target_count: usize) -> Vec<String> {
    let mut examples = Vec::new();
    
    if sequence.len() < 64 {  // Need minimum sequence length
        return examples;
    }
    
    // Detect bottom events using curvature + drawdown analysis
    let prices: Vec<f64> = sequence.iter().map(|r| r.price).collect();
    let bottom_events = find_bottoms_robust(&prices, 3, 0.02, 0.01, 5);
    
    if bottom_events.is_empty() {
        return examples;
    }
    
    let seq_len = 64;  // Fixed sequence length
    let max_horizon = 24;  // Match training config
    let target_offset = 5;  // 2 seconds at 400ms slots
    
    // Generate examples around bottom events and random sampling
    let mut examples_generated = 0;
    let step_size = sequence.len() / (target_count * 2).max(1);  // Ensure good coverage
    
    for i in (seq_len..sequence.len()).step_by(step_size) {
        if examples_generated >= target_count {
            break;
        }
        
        // Extract sequence window
        let start_idx = i - seq_len;
        let window = &sequence[start_idx..i];
        
        // Convert to feature sequence
        let mut feature_sequence = Vec::new();
        for record in window {
            let mut features = vec![
                record.price,
                record.features.get("volume_5m").copied().unwrap_or(0.0),
                record.features.get("vwap_distance").copied().unwrap_or(0.0),
                record.features.get("volume_accel").copied().unwrap_or(0.0),
                record.features.get("trend5m").copied().unwrap_or(0.0),
                record.features.get("trend15m").copied().unwrap_or(0.0),
                record.features.get("price_delta_pct").copied().unwrap_or(0.0),
                record.features.get("price_velocity_3s").copied().unwrap_or(0.0),
                record.features.get("price_accel").copied().unwrap_or(0.0),
                record.features.get("rsi14").copied().unwrap_or(50.0),
                record.features.get("rsi14_delta").copied().unwrap_or(0.0),
                record.features.get("macd_fast").copied().unwrap_or(0.0),
                record.features.get("macd_slow").copied().unwrap_or(0.0),
                record.features.get("macd_hist").copied().unwrap_or(0.0),
                record.features.get("macd_hist_delta").copied().unwrap_or(0.0),
                record.features.get("buys_per_min").copied().unwrap_or(0.0),
                record.features.get("buyer_sell_gap").copied().unwrap_or(0.0),
                record.features.get("liquidity").copied().unwrap_or(0.0),
                record.features.get("drawdown_5s").copied().unwrap_or(0.0),
                record.features.get("buyers_total").copied().unwrap_or(0.0),
                record.features.get("sellers_total").copied().unwrap_or(0.0),
                record.features.get("buyers_total_log").copied().unwrap_or(0.0),
                record.features.get("sellers_total_log").copied().unwrap_or(0.0),
                record.features.get("age_min").copied().unwrap_or(0.0),
                record.features.get("pair_age_log").copied().unwrap_or(0.0),
                record.features.get("seconds_elapsed").copied().unwrap_or(0.0),
            ];
            
            // Ensure we have exactly 26 features
            features.resize(26, 0.0);
            feature_sequence.push(features);
        }
        
        // Calculate survival labels
        let current_timestep = i;
        let (time_to_bottom, censored, is_action_time) = calculate_survival_labels(
            current_timestep, 
            &bottom_events, 
            max_horizon, 
            target_offset
        );
        
        // Create trade key
        let trade_key = format!("{}|{}|{}", 
                              window[0].user, token, window[0].buy_tx);
        
        // Create JSON record
        let json_record = format!(
            r#"{{"trade_key":"{}","timestep":{},"features":{},"time_to_bottom":{},"censored":{},"is_action_time":{},"current_price":{}}}"#,
            escape_json(&trade_key),
            current_timestep,
            serde_json::to_string(&feature_sequence).unwrap_or_default(),
            time_to_bottom,
            censored,
            is_action_time,
            window.last().unwrap().price
        );
        
        examples.push(json_record);
        examples_generated += 1;
    }
    
    examples
}